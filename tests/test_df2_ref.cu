#include "../src/dflash2_sm75.hpp"
#include "../src/gguf.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace q4sm75;

static void deq_q4_0_mat(const uint8_t* raw, int M, int K, std::vector<float>& out) {
    out.resize((size_t)M * K);
    for (int r = 0; r < M; ++r) {
        const uint8_t* rp = raw + (size_t)r * (K / 32) * 18;
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t* blk = rp + (size_t)b * 18;
            float d = fp16_to_fp32(read_u16(blk));
            for (int j = 0; j < 16; ++j) {
                out[(size_t)r * K + b * 32 + j]      = (float)((int)(blk[2 + j] & 15) - 8) * d;
                out[(size_t)r * K + b * 32 + 16 + j] = (float)((int)(blk[2 + j] >> 4) - 8) * d;
            }
        }
    }
}

static void matmul_ref(const std::vector<float>& X, const std::vector<float>& W, std::vector<float>& Y, int T, int M, int K) {
    Y.assign((size_t)T * M, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < M; ++m) {
            double s = 0;
            const float* xp = &X[(size_t)t * K];
            const float* wp = &W[(size_t)m * K];
            for (int k = 0; k < K; ++k) s += (double)xp[k] * (double)wp[k];
            Y[(size_t)t * M + m] = (float)s;
        }
    }
}

static void rms_ref(const float* x, const float* g, float* y, int T, int N, float eps) {
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int i = 0; i < N; ++i) ss += (double)x[t * N + i] * x[t * N + i];
        float sc = 1.0f / std::sqrt((float)(ss / N) + eps);
        for (int i = 0; i < N; ++i) y[t * N + i] = x[t * N + i] * sc * g[i];
    }
}

static void rope_ref(float* v, int pos, float theta) {
    const double two_pi = 6.283185307179586476925286766559;
    float tmp[128];
    for (int i = 0; i < 64; ++i) {
        double inv = std::pow((double)theta, -(double)(2 * i) / 128.0);
        double ang = (double)pos * inv;
        ang -= two_pi * std::rint(ang / two_pi);
        float c = (float)std::cos(ang), s = (float)std::sin(ang);
        tmp[i]      = v[i] * c - v[i + 64] * s;
        tmp[i + 64] = v[i + 64] * c + v[i] * s;
    }
    std::memcpy(v, tmp, 128 * 4);
}

static double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

int main() {
    // Compare Dflash2Sm75 GPU vs pure CPU FP32 reference on 1 context chunk (n_ctx=6) + 1 block (anchor_pos=6)!
    std::string trunk = R"(C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\converted\trunk40.gguf)";
    std::string pack  = R"(C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\draft\qwen4-dflash2-q4-selector.pack)";
    std::string err;
    GgufFile gf;
    if (!gf.open(trunk, err)) { printf("gf err: %s\n", err.c_str()); return 1; }
    TokenEmbedRam emb;
    if (!emb.init(gf, err)) { printf("emb err: %s\n", err.c_str()); return 1; }

    // Load LM head (Q6_K)
    const GgufTensor* t_lm = gf.find_tensor("output.weight");
    std::vector<uint8_t> raw_lm((size_t)t_lm->nbytes());
    gf.read_tensor(*t_lm, raw_lm.data());
    RepackedMatrixHost h_lm;
    repack_ggml_to_sm75(t_lm->type, raw_lm.data(), (int)t_lm->dims[1], (int)t_lm->dims[0], h_lm);
    uint8_t* d_lm = nullptr; cudaMalloc(&d_lm, h_lm.blob.size());
    cudaMemcpy(d_lm, h_lm.blob.data(), h_lm.blob.size(), cudaMemcpyHostToDevice);
    Sm75Matrix lm = bind_sm75_matrix(h_lm, d_lm);

    cudaStream_t st; cudaStreamCreate(&st);
    Dflash2Sm75 df2;
    if (!df2.init(pack, lm, emb, st, err)) { printf("df2 err: %s\n", err.c_str()); return 1; }

    // Create synthetic taps [6, 10240]
    const int nctx = 6, N = 2048, I = 6144, NH = 16, NKV = 2, HD = 128;
    std::vector<float> h_taps((size_t)nctx * 5 * N);
    for (size_t i = 0; i < h_taps.size(); ++i) h_taps[i] = 0.25f * std::sin((float)(i * 0.071f + 0.3f));
    float* d_taps = nullptr; cudaMalloc(&d_taps, h_taps.size() * 4);
    cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 4, cudaMemcpyHostToDevice);

    df2.ingest_context(d_taps, nctx, 0);
    int32_t gpu_toks[7]; float gpu_probs[7];
    df2.draft_round(d_taps, 0, nctx, 11, nctx, gpu_toks, gpu_probs);

    // Pure CPU FP32 reference of DFlash2!
    FILE* f = fopen(pack.c_str(), "rb");
    char mg[4]; uint32_t ver, ilen;
    fread(mg, 1, 4, f); fread(&ver, 4, 1, f); fread(&ilen, 4, 1, f);
    std::string idx(ilen, 0); fread(idx.data(), 1, ilen, f);
    int64_t base = 12 + (int64_t)ilen;
    struct TI { std::string dt; int r, c; uint64_t off, bytes; };
    std::unordered_map<std::string, TI> tm;
    std::istringstream iss(idx); std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ls(line); std::string k; ls >> k;
        if (k == "t") { std::string nm; TI ti; ls >> nm >> ti.dt >> ti.r >> ti.c >> ti.off >> ti.bytes; tm[nm] = ti; }
    }
    auto get_mat = [&](const std::string& nm) {
        auto ti = tm[nm]; std::vector<uint8_t> raw(ti.bytes);
        _fseeki64(f, base + (long long)ti.off, SEEK_SET); fread(raw.data(), 1, ti.bytes, f);
        std::vector<float> out; deq_q4_0_mat(raw.data(), ti.r, ti.c, out); return out;
    };
    auto get_f32 = [&](const std::string& nm) {
        auto ti = tm[nm]; std::vector<float> out(ti.bytes / 4);
        _fseeki64(f, base + (long long)ti.off, SEEK_SET); fread(out.data(), 1, ti.bytes, f);
        return out;
    };

    // Context
    std::vector<float> fcy, hctx(nctx * N);
    matmul_ref(h_taps, get_mat("fc.weight"), fcy, nctx, N, 5 * N);
    rms_ref(fcy.data(), get_f32("hidden_norm.weight").data(), hctx.data(), nctx, N, 1e-6f);
    std::vector<float> kring[5], vring[5];
    for (int l = 0; l < 5; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        matmul_ref(hctx, get_mat(p + "self_attn.k_proj.weight"), kring[l], nctx, 256, N);
        matmul_ref(hctx, get_mat(p + "self_attn.v_proj.weight"), vring[l], nctx, 256, N);
        auto kn = get_f32(p + "self_attn.k_norm.weight");
        for (int r = 0; r < nctx; ++r) {
            for (int h = 0; h < 2; ++h) {
                float* kp = &kring[l][(r * 2 + h) * 128];
                rms_ref(kp, kn.data(), kp, 1, 128, 1e-6f);
                rope_ref(kp, r, 1e7f);
            }
        }
    }

    // Block
    std::vector<float> h(8 * N), xn(8 * N);
    int32_t ids[8] = {11, 248077, 248077, 248077, 248077, 248077, 248077, 248077};
    emb.gather(ids, 8, h.data());
    rms_ref(h.data(), get_f32("layers.0.input_layernorm.weight").data(), xn.data(), 8, N, 1e-6f);

    auto do_conv = [&](const std::vector<float>& x, const std::vector<float>& dyn, int dyn_off, const std::vector<float>& bk, int bk_off) {
        std::vector<float> out(8 * N, 0.0f);
        for (int b = 0; b < 8; ++b) {
            for (int c = 0; c < N; ++c) {
                float acc = 0;
                for (int o = 0; o < 2; ++o) {
                    if (b - o >= 0) {
                        float k = bk[(bk_off + o) * N + c] + dyn[b * 512 + dyn_off + o * 128 + c / 16];
                        acc += k * x[(b - o) * N + c];
                    }
                }
                out[b * N + c] = acc;
            }
        }
        return out;
    };

    for (int l = 0; l < 5; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto base_a = get_f32(p + "attention_conv.base_kernel");
        auto base_m = get_f32(p + "mlp_conv.base_kernel");
        std::vector<float> dyn, q, k, v, o, gate, up, mlp;
        matmul_ref(xn, get_mat(p + "attention_conv.kernel_projection.weight"), dyn, 8, 512, N);
        auto xc = do_conv(xn, dyn, 0, base_a, 0);
        matmul_ref(xc, get_mat(p + "self_attn.q_proj.weight"), q, 8, 2048, N);
        matmul_ref(xc, get_mat(p + "self_attn.k_proj.weight"), k, 8, 256, N);
        matmul_ref(xc, get_mat(p + "self_attn.v_proj.weight"), v, 8, 256, N);
        auto qn_w = get_f32(p + "self_attn.q_norm.weight");
        auto kn_w = get_f32(p + "self_attn.k_norm.weight");
        for (int r = 0; r < 8; ++r) {
            for (int hh = 0; hh < 16; ++hh) { rms_ref(&q[(r*16+hh)*128], qn_w.data(), &q[(r*16+hh)*128], 1, 128, 1e-6f); rope_ref(&q[(r*16+hh)*128], nctx + r, 1e7f); }
            for (int hh = 0; hh < 2; ++hh)  { rms_ref(&k[(r*2+hh)*128], kn_w.data(), &k[(r*2+hh)*128], 1, 128, 1e-6f); rope_ref(&k[(r*2+hh)*128], nctx + r, 1e7f); }
        }
        std::vector<float> ao(8 * N, 0.0f);
        for (int r = 0; r < 8; ++r) {
            for (int hh = 0; hh < 16; ++hh) {
                int kvh = hh / 8;
                int nk = nctx + r + 1; // CAUSAL!
                std::vector<float> sc(nk);
                float mx = -1e30f;
                for (int j = 0; j < nk; ++j) {
                    const float* kp = (j < nctx) ? &kring[l][(j*2+kvh)*128] : &k[((j-nctx)*2+kvh)*128];
                    double s = 0; for (int d = 0; d < 128; ++d) s += q[(r*16+hh)*128+d] * kp[d];
                    sc[j] = (float)(s / std::sqrt(128.0));
                    if (sc[j] > mx) mx = sc[j];
                }
                double ls = 0; for (int j = 0; j < nk; ++j) { sc[j] = std::exp(sc[j] - mx); ls += sc[j]; }
                for (int d = 0; d < 128; ++d) {
                    double acc = 0;
                    for (int j = 0; j < nk; ++j) {
                        const float* vp = (j < nctx) ? &vring[l][(j*2+kvh)*128] : &v[((j-nctx)*2+kvh)*128];
                        acc += sc[j] * vp[d];
                    }
                    ao[(r*16+hh)*128+d] = (float)(acc / ls);
                }
            }
        }
        matmul_ref(ao, get_mat(p + "self_attn.o_proj.weight"), o, 8, N, N);
        auto oc = do_conv(o, dyn, 256, base_a, 2);
        for (size_t i = 0; i < h.size(); ++i) h[i] += oc[i];
        rms_ref(h.data(), get_f32(p + "post_attention_layernorm.weight").data(), xn.data(), 8, N, 1e-6f);

        matmul_ref(xn, get_mat(p + "mlp_conv.kernel_projection.weight"), dyn, 8, 512, N);
        auto mc = do_conv(xn, dyn, 0, base_m, 0);
        matmul_ref(mc, get_mat(p + "mlp.gate_proj.weight"), gate, 8, I, N);
        matmul_ref(mc, get_mat(p + "mlp.up_proj.weight"), up, 8, I, N);
        std::vector<float> sw(8 * I);
        for (size_t i = 0; i < sw.size(); ++i) sw[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        matmul_ref(sw, get_mat(p + "mlp.down_proj.weight"), mlp, 8, N, I);
        auto mlc = do_conv(mlp, dyn, 256, base_m, 2);
        for (size_t i = 0; i < h.size(); ++i) h[i] += mlc[i];
        std::string next_ln = (l + 1 < 5) ? ("layers." + std::to_string(l + 1) + ".input_layernorm.weight") : "norm.weight";
        rms_ref(h.data(), get_f32(next_ln).data(), xn.data(), 8, N, 1e-6f);
    }

    // Compare CPU final normed xn[1..7] vs GPU d_fn_[1..7] by checking GPU logits/hsel or directly computing CPU argmax on LM head?
    // Even cleaner: run GPU LM head on CPU xn[1..7] and compare top1 + selector!
    float *d_cpu_fn, *d_cpu_logits;
    cudaMalloc(&d_cpu_fn, 7 * N * 4);
    cudaMalloc(&d_cpu_logits, (size_t)7 * 248320 * 4);
    cudaMemcpy(d_cpu_fn, xn.data() + N, 7 * N * 4, cudaMemcpyHostToDevice);
    QuantAct qa; qa.max_T = 8; qa.max_K = N;
    cudaMalloc(&qa.q_dp, 8 * N); cudaMalloc(&qa.q_tc, (N/16)*32*4); cudaMalloc(&qa.ds, 8*(N/32)*8);
    quantize_act_sm75(d_cpu_fn, 7, N, qa, st);
    sm75_matmul(lm, qa, nullptr, d_cpu_logits, 7, nullptr, st);
    cudaStreamSynchronize(st);
    std::vector<float> cpu_logits((size_t)7 * 248320);
    cudaMemcpy(cpu_logits.data(), d_cpu_logits, cpu_logits.size() * 4, cudaMemcpyDeviceToHost);

    printf("GPU df2 toks: "); for (int i = 0; i < 7; ++i) printf("%d(%.2f) ", gpu_toks[i], gpu_probs[i]); printf("\n");
    printf("CPU top1 tok: ");
    for (int r = 0; r < 7; ++r) {
        int bi = 0; float bv = -1e30f;
        for (int v = 0; v < 248320; ++v) if (cpu_logits[(size_t)r*248320+v] > bv) { bv = cpu_logits[(size_t)r*248320+v]; bi = v; }
        printf("%d(%.2f) ", bi, bv);
    }
    printf("\n");
    // Also dump first 8 floats of CPU xn[1] vs GPU d_fn[1]
    printf("CPU fn[1][0..7]: "); for (int i = 0; i < 8; ++i) printf("%.4f ", xn[N + i]); printf("\n");
    return 0;
}
