#pragma once

#include "sm75_types.hpp"
#include "cpu_moe.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace q4sm75 {

// Configure target GPU SM count (68 on RTX 2080 Ti, 108 on A100/PG199, 82 on 3090, 128 on 4090)
void sm75_set_gpu_sm_count(int sm_count);

// Quantized activation buffer holding BOTH DP4A (contiguous) & TC (m8n8k16 B-fragment) layouts
struct QuantAct {
    int8_t*  q_dp = nullptr; // [T, K] contiguous int8 (for T=1..3 DP4A and MoE gather)
    int32_t* q_tc = nullptr; // [T_tiles, K/16, 32] (for T=4..16 m8n8k16.s8, T_tiles = ceil(T/8))
    float2*  ds   = nullptr; // [T, K/32] -> .x = d_x (or d_sb in SB256), .y = d_x * sum(q_x)
    int16_t* q_s16 = nullptr;// [T, K/32] optional integer qsum per 32-dim block (for Q8_SB256 IMAD -min!)
    bool     is_sb256 = false;// true when quantized with unified 256-dim d_sb!
    int max_T = 0;
    int max_K = 0;
};

// Quantize float X[T, K] into QuantAct (inline TC-pad zeroing -> ZERO k_zero_tc_pad launches!)
void quantize_act_sm75(const float* d_x, int T, int K, QuantAct& act, cudaStream_t stream);

// Unified SM75 Matrix Multiply: Y[T, M] = X[T, K] @ W[M, K]^T
void sm75_matmul(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                 float* d_y, int T, float* d_split_buf, cudaStream_t stream);

// Split-K exposed matmul: returns SK (1 if output written directly to d_y; >1 if SK partials in d_split_buf!)
// Allows the downstream kernel (e.g. HC_down_silu_quant or HC_inject) to FUSE Split-K reduction!
int sm75_matmul_splitk(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                       float* d_y, int T, float* d_split_buf, cudaStream_t stream);

// Fused HC_up (8192x256) + HC_mix (4 channels -> D=2048) + optional Q8_1 quantization!
// Eliminates d_hc_gate_ global round-trip and 81 separate k_hc_mix_quant launches!
void hc_up_mix_quant_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                          const float* d_xn, float* d_mixed, QuantAct* act_d_opt,
                          int T, int D, int HC, cudaStream_t stream, bool fwht_d = false);

// v4 High-Occupancy Zero-Spin-Barrier Fused HC_down (260x8192) + SiLU + Q8_1 Quant for ALL T=1..16!
// Uses 272 blocks (= 4.0 x 68 SMs, 50% occupancy) + per-32-row-group atomic last-block reduction!
void hc_down_silu_quant_v4_sm75(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                float* d_inj_opt, QuantAct& act_lr,
                                float* d_split, int32_t* d_bar_grp,
                                int T, cudaStream_t stream);

// Odyssey Canto I: Router v2 (pure FP32 reference & 1-wave 68-CTA HMMA.1688.F32 for T=2..16!)
void router_topk_v2_fp32_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              struct MoeGroupPlan& plan, int32_t* d_bar_cnt,
                              int T, int n_exp, int top_k, cudaStream_t stream, float drop_w = 0.0f);
void router_topk_v2_hmma_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              struct MoeGroupPlan& plan, float* d_split, int32_t* d_bar_cnt,
                              int T, int n_exp, int top_k, cudaStream_t stream, float drop_w = 0.0f);
void router_topk_v1_ref_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                             float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                             struct MoeGroupPlan& plan, int32_t* d_bar_cnt,
                             int T, int n_exp, int top_k, cudaStream_t stream, float drop_w = 0.0f);

// Fused Zero-Split-K gdn_out/qsa_out [2048, 4096] + HC Residual Inject + 128-tile Partial Sum-of-Squares!
// Eliminates 40x SK=4 d_split_ roundtrips & 4-block k_hc_inject_norm_quant bottleneck!
void sm75_out_proj_hc_inject(const Sm75Matrix& W_out, const QuantAct& act_4096,
                             const float* d_inj, float* d_R, float* d_hc_ss_part,
                             int T, cudaStream_t stream);

// All-in-one 68-block L2-coherent (__ldcg) zero-spin Mega-Fused HC kernel (v7 Pillar 2, T=1..16!)
// Collapses hc_norm_quant_hiocc + hc_down_silu_quant + hc_up_mix_quant (242 -> 81 Graph nodes, 0 act_lr DRAM roundtrip!)
bool hc_mega_supported();
bool hc_mega_v2_supported();
bool hc_mega_sm75(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                  const float* d_R_opt, const float* d_hc_ss_part_opt,
                  const float* d_wnorm_opt, float eps,
                  float* d_xn, QuantAct& act_hd,
                  float* d_inj_opt, float* d_mixed, QuantAct* act_d_opt,
                  float* d_split, int32_t* d_bar_state,
                  int T, int D, cudaStream_t stream, bool fwht_d = false,
                  const Sm75Matrix* W_router_sh_opt = nullptr,
                  float* d_rlogits = nullptr, int32_t* d_topk_ids = nullptr,
                  float* d_topk_w = nullptr, float* d_sh_gate = nullptr,
                  int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
                  const uint8_t* d_exp_is_cold_layer = nullptr,
                  CpuMoeMailbox* d_cpu_mb = nullptr,
                  GpuCpuSync* d_cpu_sync = nullptr, int cpu_layer = 0);

// Odyssey Canto I: 512-thread (16 warps/SM = 2x occupancy!) Mega-HC v2 + Fused Router (T=1..8!)
bool hc_mega_v2_sm75(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                     const float* d_R_opt, const float* d_hc_ss_part_opt,
                     const float* d_wnorm_opt, float eps,
                     float* d_xn, QuantAct& act_hd,
                     float* d_inj_opt, float* d_mixed, QuantAct* act_d_opt,
                     float* d_split, int32_t* d_bar_state,
                     int T, int D, cudaStream_t stream, bool fwht_d = false,
                     const Sm75Matrix* W_router_sh_opt = nullptr,
                     float* d_rlogits = nullptr, int32_t* d_topk_ids = nullptr,
                     float* d_topk_w = nullptr, float* d_sh_gate = nullptr,
                     struct MoeGroupPlan* plan_opt = nullptr,
                     int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
                     const uint8_t* d_exp_is_cold_layer = nullptr,
                     CpuMoeMailbox* d_cpu_mb = nullptr,
                     GpuCpuSync* d_cpu_sync = nullptr, int cpu_layer = 0);

// Fused Router FP16 GEMV + Top-K (4..8) + optional min-weight drop + SharedGate + Group-Build (ZERO spin-wait!)
// Optional fused T=1 CPU cold-expert mailbox kick eliminates all 40 k_moe_cpu_kick_t1 Graph nodes!
void router_topk_fused_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                            float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                            struct MoeGroupPlan& plan, int32_t* d_bar_cnt,
                            int T, int n_exp, int top_k, cudaStream_t stream, float drop_w = 0.0f,
                            const uint8_t* d_exp_is_cold_layer = nullptr,
                            const QuantAct* act_x_opt = nullptr,
                            CpuMoeMailbox* d_cpu_mb = nullptr,
                            GpuCpuSync* d_cpu_sync = nullptr,
                            int layer = 0, int D = 0,
                            float* d_split = nullptr);

// Fused Target LM Head + Online Argmax + optional SpecAccept / TreeWalk (ZERO d_logits_ VRAM write/read!)
void sm75_matmul_argmax(const Sm75Matrix& W_lm, const QuantAct& act,
                        float* d_arg_val, int32_t* d_arg_idx,
                        int32_t* d_argmax, const int32_t* d_draft_ids,
                        int32_t* d_keep, int32_t* d_next_tok,
                        int T, bool spec_accept, cudaStream_t stream, bool core_152k = false,
                        const int32_t* d_tree_parent = nullptr, int32_t* d_win_path = nullptr);

// V20.3: Fused Target LM Head + Exact Top-128 Candidate Extraction (ZERO T*V d_logits_ write/read!)
// Reuses d_scratch (>= 2.5 MiB, e.g. d_samp_logits_) with 0 extra VRAM.
// Writes exact descending Top-128 into d_top_ids [T,128], d_top_vals [T,128], and d_stats [T,3]
// (d_stats[t*3+0]=row_max, d_stats[t*3+1]=1.0f, d_stats[t*3+2]=(float)cand_cnt).
bool sm75_matmul_top128(const Sm75Matrix& W_lm, const QuantAct& act,
                        void* d_scratch,
                        int32_t* d_top_ids, float* d_top_vals, float* d_stats,
                        int T, cudaStream_t stream, bool core_152k = false);

// Fused Shared Expert Gate+Up+SwiGLU+Quant (ZERO d_sh_gu_ DRAM round-trip, -40 Graph nodes!)
void shexp_gu_swiglu_quant_sm75(const Sm75Matrix& W_gu, const QuantAct& act_in,
                                QuantAct& act_out, int T, int I, cudaStream_t stream);

// Fused DFlash2 Q4_0 Gate+Up+SwiGLU+Quant (T=8, ZERO d_gu_ VRAM write/read!)
void df2_gu_swiglu_quant_q4_0(const Sm75Matrix& W_gu, const QuantAct& act_in,
                              QuantAct& act_out, int I, cudaStream_t stream);

// Zero-Split-K DFlash2 Q4_0 Matmul (T=8, in-block SMEM K-reduction -> ZERO d_split_ DRAM roundtrip!)
// Zero-Split-K DFlash2 Q4_0 TC Matmul (T=8, NW=8 in-block K-reduction -> 0 d_split_ roundtrips!)
void df2_mat_q4_0_t8(const Sm75Matrix& W, const QuantAct& act_in, float* d_y, cudaStream_t stream);

// Split-K=2 DFlash2 Q4_0 TC Matmul for M=512 (64 blocks = 94% of 68 SMs -> 2x SM fill on akp/mkp!)
void df2_mat_q4_0_t8_sk2(const Sm75Matrix& W, const QuantAct& act_in, float* d_split, cudaStream_t stream);

// Fused DFlash2 Q4_0 Matmul + Post-Conv + Residual + Partial Sum-of-Squares (T=8, NW=8 -> 0 d_o_/d_mlp_ I/O!)
void df2_mat_conv_res_q4_0_t8(const Sm75Matrix& W, const QuantAct& act_in,
                              const float* d_dyn_base, int dyn_off, int dyn_stride, int sk_dyn,
                              const float* d_base_post, float* d_h, float* d_ss_part,
                              int group, cudaStream_t stream);

// Fused DFlash2 Draft LM Head + Online Top-16 per block (T=7, Q2K/Q4K/Q6K, ZERO d_logits_ VRAM write/read!)
void df2_lm_topk16_sm75(const Sm75Matrix& W_lm, const QuantAct& act,
                        float* d_cval, int32_t* d_cidx, int n_blocks, cudaStream_t stream);

// ============================================================================
// Token-Grouped Weight-Reuse MoE Kernels (100% GPU Resident, ZERO CPU Sync!)
// ============================================================================
struct MoeGroupPlan {
    int32_t* n_unique    = nullptr;
    int32_t* uniq_exp    = nullptr;
    int32_t* grp_start   = nullptr;
    int32_t* grp_count   = nullptr;
    int32_t* pair_tok    = nullptr;
    int32_t* pair_slot   = nullptr;
    // v16 Pillar III-B + v18 Pillar II-A: Split-T work-queues (64-tok for MoE_DN, 48-tok for 2-CTA/SM SB256 MoE_GU!)
    int32_t* n_tiles     = nullptr;
    int32_t* tile_g      = nullptr;
    int32_t* tile_toff   = nullptr;
    int32_t* n_tiles48   = nullptr;
    int32_t* tile_g48    = nullptr;
    int32_t* tile_toff48 = nullptr;
    int      max_tiles   = 0;
    int32_t* gu_x_tc     = nullptr;
    float2*  gu_x_ds     = nullptr;
    float*   gu_out      = nullptr; // [max_pairs, 2 * I]
    int8_t*  dn_x_dp     = nullptr; // [max_pairs, I]
    int32_t* dn_x_tc     = nullptr;
    float2*  dn_x_ds     = nullptr; // [max_pairs, I/32]
    float*   dn_out      = nullptr; // [max_pairs, D] (FP32 path: decode / cpu_moe)
    half*    dn_out_h    = nullptr; // [max_pairs, D] (v12 Phase 1 FP16 prefill path: -32 MiB VRAM & -2.68 GB R/W!)
};

void moe_build_groups(const int32_t* d_topk_ids, int T, int top_k, MoeGroupPlan& plan, cudaStream_t stream);

// Ultra-lean T=1 dedicated MoE kernels (2 warps/block, superblock-hoisted, ZERO local spills!)
void moe_t1_gu_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                     const QuantAct& act_x, const int32_t* d_topk_ids,
                     float* d_gu_out, int top_k, int I, int D, cudaStream_t stream);

void moe_t1_dn_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                   const int8_t* d_dn_x_dp, const float2* d_dn_x_ds,
                   const int32_t* d_topk_ids, float* d_dn_out,
                   int top_k, int I, int D, cudaStream_t stream,
                   Sm75Format exp_fmt = Sm75Format::Q4K,
                   const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr);

// Fused T=1 MoE + SharedExpert (0 extra SharedExp nodes! 0 gu_out/dn_out/sh_y DRAM traffic!)
void moe_t1_gu_swiglu_quant_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                  const QuantAct& act_x, const int32_t* d_topk_ids,
                                  int8_t* d_dn_x_dp, float2* d_dn_x_ds,
                                  int top_k, int I, int D, cudaStream_t stream,
                                  const Sm75Matrix* W_shexp_gu = nullptr,
                                  int8_t* sh_dn_x_dp = nullptr, float2* sh_dn_x_ds = nullptr,
                                  Sm75Format exp_fmt = Sm75Format::IQ4XS,
                                  const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr,
                                  bool fwht_dn = false);

void moe_t1_dn_combine_inject_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                  const int8_t* d_dn_x_dp, const float2* d_dn_x_ds,
                                  const int32_t* d_topk_ids, const float* d_topk_w,
                                  const float* d_sh_y, int sh_SK, const float* d_sh_gate,
                                  const float* d_inj, float* d_R,
                                  int top_k, int I, int D, cudaStream_t stream,
                                  const Sm75Matrix* W_shexp_dn = nullptr,
                                  const int8_t* sh_dn_x_dp = nullptr, const float2* sh_dn_x_ds = nullptr,
                                  float* d_hc_ss_part = nullptr,
                                  Sm75Format exp_fmt = Sm75Format::Q4K,
                                  const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr,
                                  GpuCpuSync* d_cpu_sync = nullptr,
                                  const CpuMoeMailbox* d_cpu_mb = nullptr);

// v9.5 v3 CPU+GPU Parallel Cold-Expert Mailbox Kick / Fused Single-Poller Wait-Scatter
void moe_cpu_kick_t1(int32_t* d_topk_ids, const uint8_t* d_exp_is_cold_layer,
                     const QuantAct& act_x, CpuMoeMailbox* d_mb,
                     GpuCpuSync* d_sync,
                     int layer, int top_k, int D, cudaStream_t stream);

void moe_cpu_kick_grouped(MoeGroupPlan& plan, const uint8_t* d_exp_is_cold_layer,
                          const QuantAct& act_x, CpuMoeMailbox* d_mb,
                          GpuCpuSync* d_sync,
                          int layer, int T, int D, cudaStream_t stream);

void moe_cpu_wait_scatter(MoeGroupPlan& plan, const CpuMoeMailbox* d_mb,
                          GpuCpuSync* d_sync,
                          int top_k, int D, cudaStream_t stream);

// T>=2 zero-spill grouped weight-reuse MoE + SharedExpert fused kernels
void moe_grouped_gu_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                          const QuantAct& act_x, const MoeGroupPlan& plan,
                          int T, int max_groups, int I, int D, cudaStream_t stream);

void moe_grouped_gu_swiglu_quant_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                       const QuantAct& act_x, const MoeGroupPlan& plan,
                                       int T, int max_groups, int I, int D, cudaStream_t stream,
                                       const Sm75Matrix* W_shexp_gu = nullptr,
                                       int8_t* sh_dn_x_dp = nullptr, float2* sh_dn_x_ds = nullptr,
                                       Sm75Format exp_fmt = Sm75Format::IQ4XS,
                                       const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr,
                                       bool fwht_dn = false);

void moe_swiglu_quant_grouped(const MoeGroupPlan& plan, int T, int max_groups, int I, cudaStream_t stream);

void moe_grouped_dn_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                        const MoeGroupPlan& plan,
                        int T, int max_groups, int I, int D, cudaStream_t stream, int top_k = 8,
                        const Sm75Matrix* W_shexp_dn = nullptr,
                        const int8_t* sh_dn_x_dp = nullptr, const float2* sh_dn_x_ds = nullptr,
                        float* d_sh_y = nullptr,
                        Sm75Format exp_fmt = Sm75Format::Q4K,
                        const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr);

// ============================================================================
// v7 Pillar 1: Large-Chunk SM75 Tensor-Core Prefill Engine (T <= 128, 0-ULP Exact!)
// ============================================================================
void sm75_prefill_matmul(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                         float* d_y, int T, cudaStream_t stream);

// v10 Pillar 1B / v15 Canto VIII: Fused Prefill HC_up (8192x256) + HC_mix (FP16 xn!) + Q8_1 Quant (215.2 TOPS IMMA.8816!)
void hc_up_mix_quant_prefill_f16xn_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                                        const half* d_xn_h, float* d_mixed, QuantAct* act_d_opt,
                                        int T, int D, int HC, cudaStream_t stream, bool fwht_d = false);

// v17 Pillar II: Carveout-Free 256-col x 24-tok (272 CTA = 4.000 exact waves!) Fused HC_up + HC_mix + Q8_SB256 (+ optional H_32 FWHT)!
// Deletes all 80 op_quant_f32_sb256 launches, 80 carveout=67 L1 flushes, and 534-601 MB pf_mixed_ DRAM R/W per 816-tok chunk!
void hc_up_mix_sb256_prefill_f16xn_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                                        const half* d_xn_h, float* d_mixed_opt, QuantAct& act_d,
                                        int T, int D, int HC, cudaStream_t stream, bool fwht_d = false);

// v15 Canto VIII: Fused Prefill HC_down_inj (260x8192) + 0.25*SiLU + Q8_1 Quant + inj write (130 CTAs = 1.91 waves, 0 pf_down_inj_ I/O!)
void hc_down_silu_quant_prefill_imma_sm75(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                          float* d_inj_opt, QuantAct& act_lr,
                                          int T, cudaStream_t stream);

void router_topk_prefill_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              MoeGroupPlan& plan, int T, int n_exp, int top_k, cudaStream_t stream,
                              float drop_w = 0.0f);

void moe_grouped_gu_swiglu_quant_prefill(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                         const QuantAct& act_x, const MoeGroupPlan& plan,
                                         int T, int max_groups, int I, int D, cudaStream_t stream,
                                         Sm75Format exp_fmt = Sm75Format::IQ4XS,
                                         const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr,
                                         bool fwht_dn = false);

// Odyssey Canto II-B: Head-to-head Zero-smW IMMA.8816.S32 Prefill benchmarks
void sm75_prefill_matmul_v2_test(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                                 float* d_y, int T, cudaStream_t stream, int mode);

void moe_grouped_gu_prefill_v2_test(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                    const QuantAct& act_x, const MoeGroupPlan& plan,
                                    int T, int max_groups, int I, int D, cudaStream_t stream,
                                    int mode, Sm75Format exp_fmt = Sm75Format::IQ4XS,
                                    const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr,
                                    bool fwht_dn = false);

void moe_grouped_dn_prefill(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                            const MoeGroupPlan& plan,
                            int T, int max_groups, int I, int D, cudaStream_t stream,
                            int top_k = 8, Sm75Format exp_fmt = Sm75Format::Q4K,
                            const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr);

void moe_grouped_dn_prefill_v2_test(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                    const MoeGroupPlan& plan,
                                    int T, int max_groups, int I, int D, cudaStream_t stream,
                                    int mode, int top_k = 8, Sm75Format exp_fmt = Sm75Format::Q4K,
                                    const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr);

} // namespace q4sm75
