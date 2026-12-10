#include "../src/sm75_gemm.cuh"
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

static void deq_q4_0_row(const uint8_t* src, int K, float* dst) {
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = src + (size_t)b * 18;
        float d = fp16_to_fp32(read_u16(blk));
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j]      = (float)((int)(blk[2 + j] & 15) - 8) * d;
            dst[b * 32 + 16 + j] = (float)((int)(blk[2 + j] >> 4) - 8) * d;
        }
    }
}

int main() {
    std::string p = R"(C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\draft\qwen4-dflash2-q4-selector.pack)";
    FILE* f = fopen(p.c_str(), "rb");
    char magic[4]; uint32_t ver, ilen;
    fread(magic, 1, 4, f); fread(&ver, 4, 1, f); fread(&ilen, 4, 1, f);
    std::string idx(ilen, 0); fread(idx.data(), 1, ilen, f);
    int64_t base = 12 + (int64_t)ilen;

    struct TInfo { std::string dt; int r, c; uint64_t off, bytes; };
    std::unordered_map<std::string, TInfo> tm;
    std::istringstream iss(idx); std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ls(line); std::string k; ls >> k;
        if (k == "t") { std::string nm; TInfo ti; ls >> nm >> ti.dt >> ti.r >> ti.c >> ti.off >> ti.bytes; tm[nm] = ti; }
    }

    auto test_one = [&](const std::string& nm, int T) {
        auto ti = tm[nm];
        std::vector<uint8_t> raw(ti.bytes);
        _fseeki64(f, base + (long long)ti.off, SEEK_SET);
        fread(raw.data(), 1, ti.bytes, f);

        RepackedMatrixHost h;
        repack_ggml_to_sm75(GGML_Q4_0, raw.data(), ti.r, ti.c, h, false, false);
        uint8_t* d_w = nullptr; cudaMalloc(&d_w, h.blob.size());
        cudaMemcpy(d_w, h.blob.data(), h.blob.size(), cudaMemcpyHostToDevice);
        Sm75Matrix W = bind_sm75_matrix(h, d_w);

        std::vector<float> hx((size_t)T * ti.c);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin((float)(i * 0.137f + 0.5f));

        float *d_x, *d_y, *d_sp;
        cudaMalloc(&d_x, hx.size() * 4);
        cudaMalloc(&d_y, (size_t)T * ti.r * 4);
        cudaMalloc(&d_sp, (size_t)16 * 16 * 8192 * 4);
        cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);

        QuantAct qa;
        qa.max_T = 16; qa.max_K = ti.c;
        cudaMalloc(&qa.q_dp, (size_t)16 * ti.c);
        cudaMalloc(&qa.q_tc, (size_t)2 * (ti.c / 16) * 32 * 4);
        cudaMalloc(&qa.ds,   (size_t)16 * (ti.c / 32) * sizeof(float2));

        quantize_act_sm75(d_x, T, ti.c, qa, nullptr);
        sm75_matmul(W, qa, nullptr, d_y, T, d_sp, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> hy((size_t)T * ti.r);
        cudaMemcpy(hy.data(), d_y, hy.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<float> wrow(ti.c);
        double num = 0, den = 0;
        for (int r = 0; r < std::min(ti.r, 128); ++r) {
            deq_q4_0_row(raw.data() + (size_t)r * (ti.c / 32) * 18, ti.c, wrow.data());
            for (int t = 0; t < T; ++t) {
                double ref = 0;
                for (int k = 0; k < ti.c; ++k) ref += (double)wrow[k] * (double)hx[(size_t)t * ti.c + k];
                double diff = (double)hy[(size_t)t * ti.r + r] - ref;
                num += diff * diff; den += ref * ref;
            }
        }
        printf("%-45s T=%2d [%4d x %5d] relL2=%.6f\n", nm.c_str(), T, ti.r, ti.c, std::sqrt(num / den));
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_sp);
        cudaFree(qa.q_dp); cudaFree(qa.q_tc); cudaFree(qa.ds);
    };

    test_one("fc.weight", 1);
    test_one("fc.weight", 3);
    test_one("fc.weight", 8);
    test_one("layers.0.self_attn.q_proj.weight", 8);
    test_one("layers.0.mlp.gate_proj.weight", 8);
    test_one("layers.0.mlp.down_proj.weight", 8);
    test_one("candidate_selector.hidden_projection.weight", 7);
    fclose(f);
    return 0;
}
