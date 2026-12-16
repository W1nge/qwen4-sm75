#pragma once

#include "cpu_moe.hpp"
#include "engine.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace q4sm75 {

struct VramPlanReport {
    std::string tier;
    std::string ptx_path;
    double real_free_gb = 0.0;
    double eff_free_gb  = 0.0;
    double host_tot_gb  = 0.0;
    double host_avail_gb = 0.0;
    bool   cpu_avx_vnni = false;
    bool   recommend_shared_df2_head = false;
};

namespace detail {

inline void probe_host_ram_gb(double& tot_gb, double& avail_gb) {
    tot_gb = 0.0;
    avail_gb = 0.0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        tot_gb   = (double)ms.ullTotalPhys / 1073741824.0;
        avail_gb = (double)ms.ullAvailPhys / 1073741824.0;
    }
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemTotal:")     tot_gb   = (double)kb / 1048576.0;
        if (key == "MemAvailable:") avail_gb = (double)kb / 1048576.0;
    }
#endif
}

inline std::string find_default_imat(const std::string& exe_dir) {
    const std::string cands[8] = {
        exe_dir + "qwen4_v10.imat",
        exe_dir + "models/qwen4_v10.imat",
        std::string("qwen4_v10.imat"),
        std::string("models/qwen4_v10.imat"),
        exe_dir + "qwen4_v7.imat",
        exe_dir + "models/qwen4_v7.imat",
        std::string("qwen4_v7.imat"),
        std::string("models/qwen4_v7.imat"),
    };
    for (const auto& c : cands) {
        std::ifstream f(c, std::ios::binary);
        if (f.good()) return c;
    }
    return std::string();
}

inline double est_dense_weights_gb(const EngineConfig& cfg) {
    if (cfg.dense_qmode == 0 && !cfg.w4_hc && !cfg.w4_lm) return 2.94;
    if (cfg.dense_qmode >= 1 && cfg.w4_hc && cfg.w4_lm)   return 1.88;
    return 2.35;
}

inline double est_moe_full_gb(const EngineConfig& cfg) {
    const double hf = std::clamp((double)cfg.hot_frac, 0.0, 1.0);
    switch (cfg.moe_qmode) {
        case 0:  return 15.55;                  // Lossless UD-IQ4_XS GU + Q4_K DN
        case 1:  return 11.98;                  // IQ3_S mid-36 + 4-bit edges
        case 2:  return 10.55;                  // Q2K GU + IQ3S DN mid-32
        case 3:  return 9.10;                   // Q2K mid-32
        case 4:  return 9.00 + 3.00 * hf;       // Mixed IQ3S/IQ2S mid-32
        case 5:  return 10.40;                  // IQ2S GU + IQ3S DN mid-32
        case 6:  return 10.40 + 1.60 * hf;      // Mixed GU + IQ3S DN mid-32
        default: return 15.55;
    }
}

inline double est_kv_gb(int max_ctx, int kv_qmode) {
    const double bpt = (kv_qmode == 2) ? 6400.0 : ((kv_qmode == 1) ? 10880.0 : 20480.0);
    return (double)std::max(0, max_ctx) * bpt / 1073741824.0;
}

inline double est_runtime_fixed_gb(const EngineConfig& cfg, bool shared_df2_head) {
    const double gdn_scratch_pf = cfg.gdn_fp16 ? 0.48 : 0.55;
    const double df2_gb = shared_df2_head ? 0.26 : 0.42;
    return gdn_scratch_pf + df2_gb;
}

inline std::string format_ptx_path(int bin_ver, int ptx_ver, const cudaDeviceProp& dprop) {
    const int dev_sm = dprop.major * 10 + dprop.minor;
    const int eff_ptx = (ptx_ver > 0) ? ptx_ver : dev_sm;
    const int eff_bin = (bin_ver > 0) ? bin_ver : dev_sm;
    if (eff_ptx >= 80) {
        std::string s = "SM" + std::to_string(eff_ptx) + "-WideMMA";
        if (eff_bin > eff_ptx) s += "-JIT(sm_" + std::to_string(eff_bin) + ")";
        return s;
    }
    return "SM75-Turing";
}

inline const char* kv_mode_str(int kv_qmode) {
    return (kv_qmode == 2) ? "Q4_0" : ((kv_qmode == 1) ? "Q8_0" : "FP16");
}

inline const char* moe_mode_short(const EngineConfig& cfg) {
    if (cfg.moe_qmode == 0 && cfg.dense_qmode == 0 && !cfg.w4_hc && !cfg.w4_lm &&
        !cfg.gdn_fp16 && !cfg.core_lm_head && cfg.moe_topk == 8 && cfg.moe_topk_mid == 0) {
        return "Lossless";
    }
    if (cfg.moe_qmode == 1 && cfg.dense_qmode == 0 && !cfg.w4_hc && !cfg.w4_lm) {
        return "IQ3S-Adaptive";
    }
    if (cfg.moe_qmode > 0 || cfg.moe_topk_mid > 0) {
        return "Crazy";
    }
    return "Surgical";
}

} // namespace detail

// V20 Pillar III: Auto-VRAM & Hardware Tier Planner (12 GB -> 80 GB zero-config OOM guard)
// Rule: Explicit user CLI flags ALWAYS win; only unset fields are auto-tuned.
inline bool apply_vram_planner(EngineConfig& cfg,
                               const cudaDeviceProp& dprop,
                               size_t vfree0,
                               size_t vtot0,
                               int active_bin_ver,
                               int active_ptx_ver,
                               VramPlanReport& rep,
                               std::string& err) {
    (void)vtot0;
    rep = VramPlanReport{};
    rep.real_free_gb = (double)vfree0 / 1073741824.0;
    rep.eff_free_gb  = (cfg.vram_cap_gb > 0.0f)
                           ? std::min(rep.real_free_gb, (double)cfg.vram_cap_gb)
                           : rep.real_free_gb;
    detail::probe_host_ram_gb(rep.host_tot_gb, rep.host_avail_gb);
    rep.cpu_avx_vnni = CpuColdMoeEngine::host_has_avx_vnni();
    rep.ptx_path = detail::format_ptx_path(active_bin_ver, active_ptx_ver, dprop);

    const double vf = rep.eff_free_gb;
    if (vf >= 29.0)      rep.tier = "32GB+-FullGPU";
    else if (vf >= 22.5) rep.tier = "24GB-FullGPU";
    else if (vf >= 19.5) rep.tier = "22GB-Golden";
    else if (vf >= 14.0) rep.tier = "16GB-HybridCold";
    else if (vf >= 10.0) rep.tier = "12GB-Adaptive";
    else                 rep.tier = "Insufficient";

    char cap_buf[32];
    if (cfg.vram_cap_gb > 0.0f) std::snprintf(cap_buf, sizeof(cap_buf), "%.1fG", cfg.vram_cap_gb);
    else                        std::snprintf(cap_buf, sizeof(cap_buf), "none");

    if (!cfg.auto_vram) {
        std::fprintf(stderr,
                     "[vram-planner] Tier=Manual(%s) | PTX=%s | VRAM=%.2f GiB free (cap=%s, host=%.1f GiB) -> %s cold_ram=%d%% kv=%s ctx=%d\n",
                     rep.tier.c_str(), rep.ptx_path.c_str(), vf, cap_buf, rep.host_tot_gb,
                     detail::moe_mode_short(cfg), cfg.cold_exp_ram_pct,
                     detail::kv_mode_str(cfg.kv_qmode), cfg.max_ctx);
        return true;
    }

    if (vf < 10.0) {
        // Allow extreme manual configurations that explicitly requested compact precision + heavy offload
        if (cfg.user_set_mode && cfg.user_set_cold && cfg.cold_exp_ram_pct >= 40) {
            std::fprintf(stderr,
                         "[vram-planner] WARNING: Low VRAM (%.2f GiB < 10.0 GiB) proceeding due to explicit mode + cold_ram=%d%%\n",
                         vf, cfg.cold_exp_ram_pct);
        } else {
            char msg[320];
            std::snprintf(msg, sizeof(msg),
                          "Insufficient free GPU VRAM (%.2f GiB free < 10.0 GiB minimum for Qwen4-35B-A3B). "
                          "Close other GPU applications or pass --no-auto-vram --crazy --cold-exp-ram 60.",
                          vf);
            err = msg;
            return false;
        }
    } else if (vf >= 29.0) {
        // >= 29.0 GiB (A100 40G/80G, PG199 32G, RTX 5090 32G): 100% GPU Lossless
        if (!cfg.user_set_ctx && cfg.max_ctx <= 0) cfg.max_ctx = 262144;
        if (!cfg.user_set_kv && cfg.max_ctx >= 32768) {
            cfg.kv_qmode = (cfg.max_ctx >= 524288 && vf < 34.0) ? 2 : 1;
        }
    } else if (vf >= 22.5) {
        // 22.5 - 28.9 GiB (RTX 3090 24G, RTX 4090 24G): 100% GPU Lossless + Q8_0 KV for long ctx
        if (!cfg.user_set_ctx && cfg.max_ctx <= 0) cfg.max_ctx = 262144;
        if (!cfg.user_set_kv && cfg.max_ctx >= 16384) {
            cfg.kv_qmode = 1;
        }
        if (!cfg.user_set_ctx && cfg.max_ctx > 262144) {
            cfg.max_ctx = 262144;
        }
    } else if (vf >= 19.5) {
        // 19.5 - 22.4 GiB (RTX 2080 Ti 22G Golden Path): preserve V19 Zenith exact defaults when full headroom exists;
        // on desktop WDDM systems where browsers/IDEs occupy >0.5 GiB VRAM, offload a tiny 6-20% coldest MoE slice
        // to CPU RAM (global imatrix -> <0.4% routing mass!) so Prefill slab + CUDA Graphs NEVER spill to WDDM Shared
        // PCIe memory (which otherwise causes a 10x prefill slowdown: 289 tok/s vs ~2,800 tok/s!).
        if (!cfg.user_set_ctx && cfg.max_ctx <= 0) {
            cfg.max_ctx = 262144;
            if (!cfg.user_set_kv) cfg.kv_qmode = 1;
        }
        if (!cfg.user_set_cold && cfg.moe_qmode == 0) {
#ifdef _WIN32
            // Windows WDDM: Lossless 262K + DF2 + Graphs + Prefill slab needs ~20.85 GiB + ~0.75 GiB WDDM anti-paging cushion
            constexpr double kZeroColdFreeGb = 21.60;
#else
            constexpr double kZeroColdFreeGb = 21.00;
#endif
            if (vf < kZeroColdFreeGb) {
                const double deficit_gb = kZeroColdFreeGb - vf;
                const int need_pct = (int)std::ceil((deficit_gb / 16.56) * 100.0);
                cfg.cold_exp_ram_pct = std::clamp(need_pct, 6, 20);
                if (cfg.moe_imatrix.empty()) {
                    std::string im = detail::find_default_imat(cfg.exe_dir);
                    if (!im.empty()) cfg.moe_imatrix = im;
                }
            }
        }
    } else if (vf >= 14.0) {
        // 14.0 - 19.4 GiB (RTX 4080 / 5070 Ti / 5080 / 4060 Ti 16G): Lossless + CPU AVX-VNNI Cold Experts
        if (!cfg.user_set_ctx && cfg.max_ctx <= 0) cfg.max_ctx = 65536;
        if (!cfg.user_set_kv) {
            cfg.kv_qmode = 1;
        }
        if (!cfg.user_set_ctx && cfg.max_ctx > 65536) {
            cfg.max_ctx = 65536;
        }
        if (!cfg.user_set_cold) {
            const double dense_gb  = detail::est_dense_weights_gb(cfg);
            const double moe_gb    = detail::est_moe_full_gb(cfg);
            const double fixed_gb  = detail::est_runtime_fixed_gb(cfg, false);
            const double kv_est    = std::min(detail::est_kv_gb(cfg.max_ctx, cfg.kv_qmode), 0.70);
            const double kv_budget = std::max(kv_est, 0.35);
            const double safety_gb = 1.15;
            const double avail_moe = vf - dense_gb - fixed_gb - kv_budget - safety_gb;
            if (avail_moe < moe_gb) {
                const int need_pct = (int)std::ceil((1.0 - std::max(0.0, avail_moe) / moe_gb) * 100.0);
                cfg.cold_exp_ram_pct = std::clamp(need_pct, 20, 50);
                if (cfg.moe_imatrix.empty()) {
                    std::string im = detail::find_default_imat(cfg.exe_dir);
                    if (!im.empty()) cfg.moe_imatrix = im;
                }
            }
        }
    } else {
        // 10.0 - 13.9 GiB (RTX 3060 / 4070 / 3080 Ti 12G): Adaptive IQ3_S or Lossless + Cold Experts (up to 75%)
        rep.recommend_shared_df2_head = true;
        if (!cfg.user_set_ctx && cfg.max_ctx <= 0) cfg.max_ctx = 65536;
        if (!cfg.user_set_kv) {
            cfg.kv_qmode = 1;
        }
        if (!cfg.user_set_ctx && cfg.max_ctx > 65536) {
            cfg.max_ctx = 65536;
        }
        if (cfg.moe_imatrix.empty()) {
            std::string im = detail::find_default_imat(cfg.exe_dir);
            if (!im.empty()) cfg.moe_imatrix = im;
        }
        if (!cfg.user_set_mode && cfg.moe_qmode == 0) {
            // On AVX-VNNI CPUs with >=24 GiB RAM (>=12 GiB avail), Lossless + CPU AVX-VNNI cold experts
            // is BOTH 100% weight-lossless AND 1.5-1.8x faster than IQ3_S + GPU-UVA!
            const bool fast_cpu_lossless = rep.cpu_avx_vnni &&
                (rep.host_tot_gb <= 0.1 || rep.host_tot_gb >= 23.0) &&
                (rep.host_avail_gb <= 0.1 || rep.host_avail_gb >= 12.0);
            if (!cfg.prefer_lossless && !fast_cpu_lossless && !cfg.moe_imatrix.empty()) {
                cfg.moe_qmode = 1; // Hessian-guided IQ3_S fallback for non-AVX-VNNI or tight-RAM hosts
                cfg.moe_fwht  = false;
            }
            // Otherwise keep Lossless (moe_qmode=0) and offload coldest experts to CPU AVX-VNNI RAM!
        }
        if (!cfg.user_set_cold) {
            const double dense_gb  = detail::est_dense_weights_gb(cfg);
            const double moe_gb    = detail::est_moe_full_gb(cfg);
            const double fixed_gb  = detail::est_runtime_fixed_gb(cfg, true);
            const double kv_est    = std::min(detail::est_kv_gb(cfg.max_ctx, cfg.kv_qmode), 0.70);
            const double kv_budget = std::max(kv_est, 0.35);
            const double safety_gb = 0.95;
            const double avail_moe = vf - dense_gb - fixed_gb - kv_budget - safety_gb;
            if (avail_moe < moe_gb) {
                const int need_pct = (int)std::ceil((1.0 - std::max(0.0, avail_moe) / moe_gb) * 100.0);
                cfg.cold_exp_ram_pct = std::clamp(need_pct, 15, 75);
            }
        }
        // Host-RAM guard (16-32 GB hosts under heavy cold offload): switch PLE to mmap so CPU cold experts NEVER pagefile-thrash!
    }

    // Unified Host-RAM OOM / pagefile-thrash guard across 12 GB & 16 GB hybrid-cold tiers
    if (cfg.cold_exp_ram_pct > 0 && !cfg.user_set_ple_ram && cfg.ple_in_ram) {
        const double cold_ram_gb = (cfg.cold_exp_ram_pct / 100.0) * (cfg.moe_qmode == 0 ? 16.8 : 12.0);
        const double need_with_ple_gb = 10.73 + cold_ram_gb + 4.0; // PLE + cold experts + embed/WDDM/OS headroom
        const bool tight_avail = (rep.host_avail_gb > 0.1 && need_with_ple_gb > rep.host_avail_gb);
        const bool tight_tot   = (rep.host_tot_gb   > 0.1 && need_with_ple_gb > rep.host_tot_gb * 0.80);
        if (tight_avail || tight_tot) {
            cfg.ple_in_ram = false;
        }
    }

    std::fprintf(stderr,
                 "[vram-planner] Tier=%s | PTX=%s | VRAM=%.2f GiB free (cap=%s, host=%.1f/%.1f GiB) -> %s cold_ram=%d%% kv=%s ctx=%d ple=%s\n",
                 rep.tier.c_str(), rep.ptx_path.c_str(), vf, cap_buf, rep.host_avail_gb, rep.host_tot_gb,
                 detail::moe_mode_short(cfg), cfg.cold_exp_ram_pct,
                 detail::kv_mode_str(cfg.kv_qmode), cfg.max_ctx, cfg.ple_in_ram ? "ram" : "mmap");
    return true;
}

} // namespace q4sm75
