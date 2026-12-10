#include "../src/gguf.hpp"
#include "../src/sm75_types.hpp"
#include "../src/sm75_gemm.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

using namespace q4sm75;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static void ref_matmul(uint32_t ggml_type, const uint8_t* raw, int M, int K,
                       const float* X, int T, float* Y_ref) {
    std::vector<float> row_f(K);
    size_t rb = 0;
    if (ggml_type == GGML_Q8_0) rb = (K / 32) * 34;
    else if (ggml_type == GGML_Q4_K) rb = (K / 256) * 144;
    else if (ggml_type == GGML_Q5_K) rb = (K / 256) * 176;
    else if (ggml_type == GGML_Q6_K) rb = (K / 256) * 210;
    else if (ggml_type == GGML_IQ4_XS) rb = (K / 256) * 136;
    else if (ggml_type == GGML_F32) rb = K * 4;
    else if (ggml_type == GGML_BF16) rb = K * 2;

    for (int r = 0; r < M; ++r) {
        const uint8_t* p = raw + (size_t)r * rb;
        if (ggml_type == GGML_Q8_0) {
            for (int b = 0; b < K / 32; ++b) dequant_q8_0(p + b * 34, row_f.data() + b * 32);
        } else if (ggml_type == GGML_Q4_K) {
            for (int sb = 0; sb < K / 256; ++sb) dequant_q4_K(p + sb * 144, row_f.data() + sb * 256);
        } else if (ggml_type == GGML_Q5_K) {
            for (int sb = 0; sb < K / 256; ++sb) dequant_q5_K(p + sb * 176, row_f.data() + sb * 256);
        } else if (ggml_type == GGML_Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) dequant_q6_K(p + sb * 210, row_f.data() + sb * 256);
        } else if (ggml_type == GGML_IQ4_XS) {
            for (int sb = 0; sb < K / 256; ++sb) dequant_iq4_xs(p + sb * 136, row_f.data() + sb * 256);
        } else if (ggml_type == GGML_F32) {
            std::memcpy(row_f.data(), p, K * 4);
        } else if (ggml_type == GGML_BF16) {
            const uint16_t* b = (const uint16_t*)p;
            for (int k = 0; k < K; ++k) row_f[k] = bf16_to_fp32(b[k]);
        }
        for (int t = 0; t < T; ++t) {
            double s = 0.0;
            const float* xt = X + (size_t)t * K;
            for (int k = 0; k < K; ++k) s += (double)row_f[k] * (double)xt[k];
            Y_ref[(size_t)t * M + r] = (float)s;
        }
    }
}

template <class F>
static float bench_ms(F&& fn, int warm, int iters) {
    for (int i = 0; i < warm; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms / iters;
}

int main() {
    GgufFile gf;
    std::string err;
    const std::string path = R"(C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\converted\trunk40.gguf)";
    if (!gf.open(path, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    printf("Opened %s (%zu tensors)\n", path.c_str(), gf.tensors().size());

    // Allocate shared activation & split buffers
    QuantAct act;
    act.max_T = 16; act.max_K = 8192;
    CK(cudaMalloc(&act.q_dp, 16 * 8192));
    CK(cudaMalloc(&act.q_tc, 2 * (8192 / 16) * 32 * 4));
    CK(cudaMalloc(&act.ds,   16 * (8192 / 32) * sizeof(float2)));
    float *d_x, *d_y, *d_split;
    CK(cudaMalloc(&d_x, 16 * 8192 * 4));
    CK(cudaMalloc(&d_y, 16ULL * 248320 * 4));
    CK(cudaMalloc(&d_split, 16ULL * 16 * 8192 * 4));

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_x(16 * 8192);
    for (float& v : h_x) v = dist(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    struct Case { const char* name; int exp_slice; bool check_all_rows; };
    Case cases[] = {
        {"blk.0.hc_attn_down.weight", -1, true},  // Q8_0 (256 x 8192)
        {"blk.0.hc_attn_up.weight",   -1, true},  // Q6_K (8192 x 256)
        {"blk.0.attn_qkv.weight",     -1, true},  // Q5_K (8192 x 2048)
        {"blk.0.ssm_out.weight",      -1, true},  // Q8_0 (2048 x 4096)
        {"blk.0.ffn_gate_exps.weight", 0, true},  // IQ4_XS (512 x 2048) expert 0
        {"blk.0.ffn_down_exps.weight", 0, true},  // Q4_K (2048 x 512) expert 0
        {"blk.0.ffn_gate_inp.weight", -1, true},  // F32 -> FP16 (256 x 2048)
        {"output.weight",             -1, false}, // Q6_K (248320 x 2048) - check first 1024 rows + bench!
    };

    bool all_ok = true;
    for (auto& cs : cases) {
        const GgufTensor* t = gf.find_tensor(cs.name);
        if (!t) { fprintf(stderr, "Missing tensor %s\n", cs.name); return 1; }
        int K = (int)t->dims[0];
        int M = (int)t->dims[1];
        size_t slice_bytes = (size_t)t->nbytes();
        uint64_t off = gf.data_offset() + t->offset;
        if (cs.exp_slice >= 0) {
            slice_bytes /= (size_t)t->dims[2];
            off += (uint64_t)cs.exp_slice * slice_bytes;
        }
        std::vector<uint8_t> raw(slice_bytes);
        if (!gf.read_at(off, raw.data(), slice_bytes)) { fprintf(stderr, "Read failed\n"); return 1; }

        RepackedMatrixHost rep;
        repack_ggml_to_sm75(t->type, raw.data(), M, K, rep);
        uint8_t* d_w = nullptr;
        CK(cudaMalloc(&d_w, rep.blob.size()));
        CK(cudaMemcpy(d_w, rep.blob.data(), rep.blob.size(), cudaMemcpyHostToDevice));
        Sm75Matrix W = bind_sm75_matrix(rep, d_w);

        int M_chk = cs.check_all_rows ? M : 1024;
        std::vector<float> y_ref(12 * M_chk);
        ref_matmul(t->type, raw.data(), M_chk, K, h_x.data(), 12, y_ref.data());

        printf("\n=== %-30s (M=%6d, K=%4d, type=%2u, rep=%.2f MB) ===\n",
               cs.name, M, K, t->type, rep.blob.size() / 1e6);

        for (int T : {1, 4, 8, 12}) {
            quantize_act_sm75(d_x, T, K, act, 0);
            sm75_matmul(W, act, d_x, d_y, T, d_split, 0);
            CK(cudaDeviceSynchronize());

            std::vector<float> y_gpu((size_t)T * M);
            CK(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost));

            double num = 0, den = 0, max_abs = 0;
            for (int tk = 0; tk < T; ++tk) {
                for (int r = 0; r < M_chk; ++r) {
                    float g = y_gpu[(size_t)tk * M + r];
                    float f = y_ref[(size_t)tk * M_chk + r];
                    double d = fabs((double)g - (double)f);
                    num += d * d;
                    den += (double)f * (double)f;
                    if (d > max_abs) max_abs = d;
                }
            }
            double rel_l2 = sqrt(num / (den + 1e-12));
            int it = (M > 100000) ? 20 : 150;
            float ms = bench_ms([&]{ sm75_matmul(W, act, d_x, d_y, T, d_split, 0); }, 10, it);
            double gbs = (rep.blob.size() / 1e9) / (ms / 1e3);
            bool ok = rel_l2 < 0.015; // Q8_1 activation quant noise is ~0.005 rel L2
            if (!ok) all_ok = false;
            printf("  T=%2d: relL2=%.5f maxAbs=%.4f | %7.2f us (%5.1f GB/s) %s\n",
                   T, rel_l2, max_abs, ms * 1e3, gbs, ok ? "PASS" : "FAIL!!");
        }
        CK(cudaFree(d_w));
    }

    printf("\nOVERALL: %s\n", all_ok ? "ALL PASSED!!" : "FAILED!!");
    return all_ok ? 0 : 1;
}
