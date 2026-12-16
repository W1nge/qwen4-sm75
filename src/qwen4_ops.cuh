#pragma once

#include "sm75_gemm.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace q4sm75 {

// ============================================================================
// Fused Qwen4-35B-A3B Device Operators (designed for ~220-node CUDA Graph!)
// ============================================================================

void op_set_gpu_sm_count(int sm_count);

// 1. Broadcast initial token embeddings x0[T, D] -> R[T, 4, D]
void op_embed_broadcast(const float* d_x0, float* d_R, int T, int D, cudaStream_t s);
void op_embed_broadcast_norm_quant(const float* d_x0, float* d_R, const float* d_wnorm, float* d_xn,
                                   QuantAct& act_hd, int T, int D, float eps, cudaStream_t s);
void op_embed_broadcast_norm_quant_f16xn(const float* d_x0, float* d_R, const float* d_wnorm, half* d_xn_h,
                                         QuantAct& act_hd, int T, int D, float eps, cudaStream_t s);

// 2. Hyper-Connections (HC=4, D=2048, HD=8192, LR=256)
//    (a) Group RMSNorm on R[T, 4, D] -> xn[T, HD] + quantize xn into QuantAct in ONE launch!
void op_hc_norm_quant(const float* d_R, const float* d_wnorm, float* d_xn,
                      QuantAct& act_hd, int T, int D, float eps, cudaStream_t s);
void op_hc_norm_quant_f16xn(const float* d_R, const float* d_wnorm, half* d_xn_h,
                            QuantAct& act_hd, int T, int D, float eps, cudaStream_t s);

//    (a2) 64-block/tok High-Occupancy Group RMSNorm + Quant using precomputed 128-tile d_hc_ss_part!
void op_hc_norm_quant_hiocc(const float* d_R, const float* d_hc_ss_part, const float* d_wnorm, float* d_xn,
                            QuantAct& act_hd, int T, int D, float eps, cudaStream_t s);

//    (b) Extract lo[T, 256] (and inj[T, 4] if has_inj) from concatenated [260] matmul out
//        (optionally fusing Split-K reduction when SK > 1!), compute silu(lo/4) + quantize!
void op_hc_down_silu_quant(const float* d_down_inj, float* d_inj_out, bool has_inj,
                           QuantAct& act_lr, int T, int LR, int HC, int SK, cudaStream_t s);

//    (c) Mix: mixed[t, d] = (1/HC) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]),
//        optionally quantize mixed[T, D] into QuantAct in ONE launch!
void op_hc_mix_quant(const float* d_xn, const float* d_gate, float* d_mixed,
                     QuantAct* act_d_opt, int T, int D, int HC, cudaStream_t s, bool fwht_d = false);

//    (d) Residual inject (optionally fusing Split-K reduction when SK > 1!):
//        R[t, c, d] += block_out[t, d] * (2 * sigmoid(inj[t, c] / HC))
void op_hc_inject(float* d_R, const float* d_block_out, const float* d_inj,
                  int T, int D, int HC, int SK, cudaStream_t s);
void op_hc_inject_norm_quant(float* d_R, const float* d_block_out, const float* d_inj,
                             const float* d_wnorm, float* d_xn, QuantAct& act_hd,
                             int T, int D, int HC, int SK, float eps, cudaStream_t s);
void op_hc_inject_norm_quant_f16xn(float* d_R, const float* d_block_out, const float* d_inj,
                                   const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                   int T, int D, int HC, int SK, float eps, cudaStream_t s);

// 3. Layer-1 PLE Post-Ops (replaces 32 tiny kernels with 2 fused kernels!)
//    d_kv_proj: [T, 10240] = concat(key[8192], val[2048])
//    d_history: [8192, 9] float (9-tap dilated conv history, taps at 0,3,6 + current)
//    Updates d_R[T, 8192] in place! If commit_hist=true (T=1/prefill), advances d_history in place;
//    if commit_hist=false (speculative verify), leaves d_history intact and keeps d_norm_g for commit!
void op_ple_postops(const float* d_kv_proj, float* d_R,
                    const float* d_norm_key, const float* d_norm_query, const float* d_norm_conv,
                    const half* d_conv_w, float* d_history,
                    float* d_gated_scratch, float* d_norm_g_scratch,
                    int T, int D, int HC, float eps, bool commit_hist, cudaStream_t s,
                    const int32_t* d_tree_parent = nullptr, const int32_t* d_tree_depth = nullptr);

void op_ple_hist_commit(float* d_history, const float* d_norm_g, const int32_t* d_keep,
                        int HD, cudaStream_t s, const int32_t* d_win_path = nullptr);

// 4. GDN (Gated DeltaNet, 30 layers: h_k=16, h_v=32, S=128, conv_k=4, qkv=8192, z=4096)
//    Fuses: gdn_ab FP16 GEMV (64x2048) + 4-tap conv1d + SiLU + Q/K L2-norm + softplus*ssm_a + sigmoid(beta)!
//    (Deletes 30 separate gdn_ab kernel launches completely!)
void op_gdn_preprocess(const float* d_qkvz, const half* d_w_ab, const float* d_mixed,
                       const float* d_conv_w, const float* d_dt_bias, const float* d_ssm_a,
                       float* d_conv_hist, float* d_qkv_out, float* d_gate_out, float* d_beta_out,
                       int T, int D, int h_k, int h_v, int S, float eps, bool commit_hist, cudaStream_t s,
                       const int32_t* d_tree_parent = nullptr, const float* d_ab_precomp = nullptr);

//    Fuses: DeltaNet recurrence (steps t=0..T-1 IN REGISTERS!) + RMSNorm(o, ssm_norm) * sigmoid(z)
//           + quantize y_gdn[T, 4096] directly into QuantAct!
//    If commit_state=true (T=1/prefill), writes updated S back to d_state in place.
//    If commit_root=true (zero-VRAM root-branch spec verify), commits t=0 (S_0) in place into d_state and reloads
//    S_0 from L1 whenever parent[t]==0 && t>1!
void op_gdn_step_norm_quant(void* d_state, const float* d_qkv, const float* d_qkvz,
                            const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                            float* d_y_out, QuantAct& act_4096,
                            float* d_gdn_ss, int32_t* d_bar_head,
                            int T, int h_k, int h_v, int S, float eps, bool commit_state, cudaStream_t s,
                            bool fp16_state = false, bool commit_root = false,
                            const int32_t* d_tree_parent = nullptr,
                            float* d_pivot_buf = nullptr);

// Reference dim3(32, 4) GDN step kernel for --kernel-selftest bit-exact verification
void op_gdn_step_norm_quant_ref(void* d_state, const float* d_qkv, const float* d_qkvz,
                                const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                float* d_y_out, QuantAct& act_4096,
                                float* d_gdn_ss, int32_t* d_bar_head,
                                int T, int h_k, int h_v, int S, float eps, bool commit_state, cudaStream_t s,
                                bool fp16_state = false, bool commit_root = false,
                                const int32_t* d_tree_parent = nullptr,
                                float* d_pivot_buf = nullptr);

void op_gdn_step_norm_quant_4cb_s16(void* d_state, const float* d_qkv, const float* d_qkvz,
                                    const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                    float* d_y_out, QuantAct& act_4096,
                                    float* d_gdn_ss, int32_t* d_bar_head,
                                    int T, int h_k, int h_v, int S, float eps, bool commit_state, cudaStream_t s,
                                    bool commit_root = false,
                                    const int32_t* d_tree_parent = nullptr,
                                    float* d_pivot_buf = nullptr);

void op_gdn_step_norm_quant_8cb_test(void* d_state, const float* d_qkv, const float* d_qkvz,
                                     const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                     float* d_y_out, QuantAct& act_4096,
                                     float* d_gdn_ss, int32_t* d_bar_head,
                                     int T, int h_k, int h_v, int S, float eps, bool commit_state, cudaStream_t s,
                                     bool fp16_state = false, bool commit_root = false,
                                     const int32_t* d_tree_parent = nullptr,
                                     float* d_pivot_buf = nullptr);

//    v10 Pillar 1A v2: Chunkwise Parallel WY Gated DeltaNet (C=64, 1-wave register-S HMMA.1688.F32, uint4!)
struct GdnWyScratch {
    half*  W  = nullptr; // [32, max_chunks, 64, 128]
    half*  U0 = nullptr; // [32, max_chunks, 64, 128]
    half*  L  = nullptr; // [32, max_chunks, 64, 64]
    float* sc = nullptr; // [32, max_chunks, 2, 64] ([0]=gamma[0..63], [1]=kdec[0..63])
};

void op_gdn_wy_prefill_norm_quant(void* d_state, const float* d_qkv, const float* d_qkvz,
                                  const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                  float* d_y_out, QuantAct& act_4096,
                                  const GdnWyScratch& wy, float* d_gdn_ss, int32_t* d_bar_head,
                                  int T, int h_k, int h_v, int S, float eps, cudaStream_t s,
                                  bool fp16_state = false, double* sub_ms_out = nullptr);

//    Commit ALL 30 GDN layers' conv_hist + state for `keep` accepted tokens in ONE kernel pair!
void op_gdn_commit_all(float* const* d_conv_hists, float* const* d_qkvz_saved,
                       void* const* d_states, float* const* d_qkv_saved,
                       float* const* d_gate_saved, float* const* d_beta_saved,
                       const int32_t* d_keep, int n_gdn_layers, int h_k, int h_v, int S, cudaStream_t s,
                       bool fp16_state = false, const int32_t* d_win_path = nullptr,
                       bool root_already_committed = false);

// 5. QSA (Full / Sparse Attention, 10 layers: n_head=16, n_head_kv=2, head_dim=256, n_rot=64)
//    kv_qmode: 0=FP16 (512B/head), 1=Q8_0 split-aligned (256B q + 16B s, -47%), 2=Q4_0 split-aligned (128B q + 32B half2 sm, -69%)
inline size_t qsa_kv_meta_off(int max_ctx, int n_head_kv, int head_dim, int kv_qmode) {
    if (kv_qmode == 1) return (((size_t)max_ctx * n_head_kv * head_dim) + 255) & ~size_t(255);
    if (kv_qmode == 2) return (((size_t)max_ctx * n_head_kv * (head_dim / 2)) + 255) & ~size_t(255);
    return 0;
}
inline size_t qsa_kv_total_bytes(int max_ctx, int n_head_kv, int head_dim, int kv_qmode) {
    if (kv_qmode == 1) return qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, 1) + (size_t)max_ctx * n_head_kv * (head_dim / 32) * 2;
    if (kv_qmode == 2) return qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, 2) + (size_t)max_ctx * n_head_kv * (head_dim / 32) * 4;
    return (size_t)max_ctx * n_head_kv * head_dim * 2;
}

//    d_qkv_all: [T, 9216] = concat(q_full[8192], k[512], v[512])
//    Fuses: de-interleave Q[T,16,256] + Q-RMSNorm + RoPE(64) + K-RMSNorm + RoPE(64) + append K,V to KV cache!
void op_qsa_norm_rope_kv_append(const float* d_qkv_all,
                                const float* d_q_norm, const float* d_k_norm,
                                float* d_q_rot, void* d_k_cache, void* d_v_cache,
                                const int32_t* d_pos0, int T, int max_ctx,
                                int n_head, int n_head_kv, int head_dim, int n_rot,
                                float rope_theta, float eps, cudaStream_t s,
                                const int32_t* d_tree_depth = nullptr, int kv_qmode = 0,
                                int tiered_ring = 0);

//    Fuses: GQA Causal FlashDecoding attention (FP16/Q8_0/Q4_0 KV, 16Q:2KV, d=256, 64-split 64t-burst!) + sigmoid(q_gate)
//           + quantize attn_gated[T, 4096] directly into QuantAct!
void op_qsa_attn_gate_quant(const float* d_q_rot, const float* d_qkv_all,
                            const void* d_k_cache, const void* d_v_cache,
                            const int32_t* d_pos0, int T, int max_ctx,
                            int n_head, int n_head_kv, int head_dim,
                            float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                            cudaStream_t s,
                            const int32_t* d_tree_depth = nullptr, const uint32_t* d_tree_mask = nullptr,
                            int kv_qmode = 0,
                            const int32_t* d_blk_list = nullptr, const int32_t* d_n_blks = nullptr,
                            int tiered_ring = 0);

// Odyssey Canto II-A: Benchmark QSA IMMA Q8 verify split modes (0=136 V13, 1=68_tw)
void op_qsa_attn_gate_quant_v2_test(const float* d_q_rot, const float* d_qkv_all,
                                    const void* d_k_cache, const void* d_v_cache,
                                    const int32_t* d_pos0, int T, int max_ctx,
                                    int n_head, int n_head_kv, int head_dim,
                                    float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                                    cudaStream_t s, int nsplits_mode,
                                    const int32_t* d_tree_depth = nullptr, const uint32_t* d_tree_mask = nullptr,
                                    const int32_t* d_blk_list = nullptr, const int32_t* d_n_blks = nullptr,
                                    int tiered_ring = 0, int blk_list_stride = 512);

//    v7 Pillar 1+4 + v16 Pillar IV: Large-Chunk Prefill QSA (optional GPU-native Zero-Sync Sparse d_blk_list/d_n_blks!)
void op_qsa_prefill_attn_gate_quant(const float* d_q_rot, const float* d_qkv_all,
                                    const void* d_k_cache, const void* d_v_cache,
                                    const int32_t* d_pos0, int T, int max_ctx,
                                    int n_head, int n_head_kv, int head_dim,
                                    float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                                    cudaStream_t s, int kv_qmode = 0,
                                    const int32_t* d_blk_list = nullptr,
                                    const int32_t* d_n_blks = nullptr,
                                    int tiered_ring = 0);

//    v10 Pillar 3A/3D: Tiered Host-RAM Q8_0 Streaming Exact & Block-Sparse Prefill FlashAttention!
//    pass_mode: 0 = contiguous non-causal pool slots [slot_start .. slot_start+n_blks),
//               1 = causal local-ring tail covering [(pos0 & ~63) .. pos0 + T - 1],
//               2 = non-causal local-ring blocks [slot_start .. slot_start+n_blks) (logical block IDs mapped via local ring!)
void op_qsa_prefill_tiered_pass(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache,
                                int pool_toks, int pos0_val, int T,
                                int slot_start, int n_blks, int pass_mode, bool accumulate,
                                int n_head, int n_head_kv, int head_dim,
                                float* d_attn_scratch, cudaStream_t s);

void op_qsa_prefill_tiered_merge(const float* d_attn_scratch, const float* d_qkv_all,
                                 float* d_attn_out, QuantAct& act_4096,
                                 const int32_t* d_pos0, int T,
                                 int n_head, int n_head_kv, int head_dim, cudaStream_t s);

//    Tree-branch compaction: compacts winning branch KV slots (in Commit Graph) & DFlash2 taps (at end of Verify Graph)!
void op_qsa_commit_kv_all(void* const* d_qsa_k, void* const* d_qsa_v,
                          const int32_t* d_pos0, const int32_t* d_keep, const int32_t* d_win_path,
                          int n_qsa_layers, int max_ctx, int n_head_kv, int head_dim, cudaStream_t s,
                          int kv_qmode = 0, int tiered_ring = 0);

//    v9/v10/v11 Pillar 2A: 10-Layer Dual-32t Sound-Bound INT8 Quest Block-Envelope Sparse QSA!
//    Layout per (block64, kvh): 528 B = [int8 sb0[256], int8 sb1[256], half sc[8]] in BOTH d_kmin (sc_sb0) and d_kmax (sc_sb1)!
static constexpr size_t QSA_ENV_BLK_BYTES = 528;

void op_qsa_update_k_envelope_range(void* const* d_qsa_k, half* const* d_kmin, half* const* d_kmax,
                                    int blk_start, int n_blks, int n_qsa_layers, int max_ctx,
                                    int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s,
                                    int tiered_ring = 0);

void op_qsa_update_k_envelope_single_layer(const void* d_k_cache, half* d_kmin, half* d_kmax,
                                           int blk_start, int n_blks, int kv_cap_toks,
                                           int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s,
                                           int tiered_ring = 0);

//    v16 Pillar IV: CUDA-Graph-safe GPU-native chunk K-envelope updater (reads *d_pos0 on GPU!)
void op_qsa_update_k_envelope_chunk(const void* d_k_cache, half* d_kmin, half* d_kmax,
                                    const int32_t* d_pos0, int T, int kv_cap_toks,
                                    int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s,
                                    int tiered_ring = 0);

void op_qsa_update_k_envelope_decode(void* const* d_qsa_k, half* const* d_kmin, half* const* d_kmax,
                                     const int32_t* d_pos0, const int32_t* d_keep,
                                     int n_qsa_layers, int max_ctx, int n_head_kv, int head_dim,
                                     int kv_qmode, cudaStream_t s, int tiered_ring = 0);

void op_qsa_sparse_select(const float* d_q_rot, const half* d_kmin, const half* d_kmax,
                          const int32_t* d_pos0, int32_t* d_sparse_page,
                          float* d_sparse_scores,
                          int32_t* d_blk_list, int32_t* d_n_blks,
                          int k_top, int n_head, int n_head_kv, int head_dim, cudaStream_t s,
                          int k_top_max = 0, bool adaptive = false, int max_ctx = 262144);

//    v16 Pillar IV: 3-Query Union (t=0, T/2, T-1) Tensor-Core IMMA.8816.S32 Quest Prefill Selector (1x envelope DRAM!)
void op_qsa_sparse_select_multi_q(const float* d_q_rot, int T, const half* d_kmin, const half* d_kmax,
                                  const int32_t* d_pos0, float* d_sparse_scores,
                                  int32_t* d_blk_list, int32_t* d_n_blks,
                                  int k_top, int n_head, int n_head_kv, int head_dim, cudaStream_t s,
                                  int k_top_max = 0, bool adaptive = false, int max_ctx = 262144);

//    v16 Pillar I selftest helper: mode 0 = legacy FP32 (64SM, 1M topk), 1 = DP4A (68SM, 262K topk), 2 = DP4A (136SM, 262K topk)
void op_qsa_sparse_select_test(const float* d_q_rot, const half* d_kmin, const half* d_kmax,
                               const int32_t* d_pos0, int32_t* d_sparse_page,
                               float* d_sparse_scores,
                               int32_t* d_blk_list, int32_t* d_n_blks,
                               int k_top, int n_head_kv, int mode, cudaStream_t s,
                               int k_top_max = 0, bool adaptive = false);

//    v11 Pillar 2C: GPU L2 80KB Hit Fast-Path Resolver (CUDA-Graph safe via d_pos0!)
void op_tiered_try_resolve(const int32_t* d_pos0, int max_blks,
                           const int16_t* d_slot_of_blk_qi,
                           const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                           int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                           int32_t* d_miss_cnt, cudaStream_t s, int local_ring_keep = 32);

//    v17 Pillar I: Single-Burst Coalesced GPU KV-Block Scatter (1 H2D DMA + 12us GDDR6 scatter vs 800 fragmented WDDM DMAs!)
void op_tiered_scatter_kv_blocks(const uint8_t* d_stage, const int32_t* d_vics, int n_blks,
                                 void* d_k_cache, void* d_v_cache, size_t gpu_meta_off,
                                 cudaStream_t s);

void op_taps_compact(float* d_taps_packed, const int32_t* d_keep, const int32_t* d_win_path,
                     int tap_w, cudaStream_t s);

// 6. MoE Fused Router + Top-8 + Shared Gate + Expert Grouping + Combine-Inject
//    d_rlogits_and_sg: [T, 257] = concat(router_logits[256], shared_gate_dot[1])
void op_router_topk_group(const float* d_rlogits_and_sg,
                          int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                          MoeGroupPlan& plan, int T, int n_exp, int top_k, cudaStream_t s);

//    Shared expert SwiGLU + quantize to Q8_1 (fuses Split-K reduction when SK > 1!)
void op_shexp_swiglu_quant(const float* d_gu, QuantAct& act_512, int T, int I_sh, int SK, cudaStream_t s);

//    Fuses: sh_y Split-K reduction (when SK > 1!) + moe_out = sh_gate*sh_y + sum_k w*dn_out + hc_inject!
void op_moe_combine_inject(float* d_R, const float* d_dn_out, const float* d_topk_w,
                           const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                           int T, int D, int HC, int top_k, int sh_SK, cudaStream_t s,
                           float* d_hc_ss_part = nullptr);
void op_moe_combine_inject_f16dn(float* d_R, const half* d_dn_out_h, const float* d_topk_w,
                                 const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                 int T, int D, int HC, int top_k, int sh_SK, cudaStream_t s);
void op_moe_combine_inject_norm_quant(float* d_R, const float* d_dn_out, const float* d_topk_w,
                                      const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                      const float* d_wnorm, float* d_xn, QuantAct& act_hd,
                                      int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s);
void op_moe_combine_inject_norm_quant_f16xn(float* d_R, const float* d_dn_out, const float* d_topk_w,
                                            const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                            const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                            int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s);
void op_moe_combine_inject_norm_quant_f16xn_f16dn(float* d_R, const half* d_dn_out_h, const float* d_topk_w,
                                                  const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                                  const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                                  int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s);

// 7. Greedy Argmax + Speculative Verification Accept + Exact Full-Vocab NLL Evaluator (--eval-ppl) + Top-128 Sampler
void op_argmax_rows(const float* d_logits, int32_t* d_argmax, int T, int V, cudaStream_t s);
void op_eval_nll_rows(const float* d_logits, const int32_t* d_targets, float* d_nll_out, int T, int V, cudaStream_t s);
void op_logits_top128_stats(float* d_logits, const int32_t* d_rep_ids, int n_rep,
                            const int32_t* d_draft_ids, const int32_t* d_query_ids,
                            int T, int V, float inv_temp, float rep_penalty,
                            int32_t* d_top_ids, float* d_top_vals, float* d_stats, cudaStream_t s,
                            const uint32_t* d_tree_mask = nullptr);
void op_spec_accept(const int32_t* d_argmax, const int32_t* d_draft_ids,
                    int32_t* d_keep, int32_t* d_next_tok, int T, cudaStream_t s);

//    v16 Pillar III-C: Direct FP32 -> Q8_SB256 (optional H_32 FWHT) superblock quantizer
void op_quant_f32_sb256(const float* d_x, QuantAct& out, int T, int K, bool fwht32, cudaStream_t s);

// 8. v7 Pillar 5: Self-Calibrated imatrix Hessian + Expert Weight-Mass Accumulators
void op_imat_accum_gu(const float* d_mixed, float* d_h_gu, int T, int D, cudaStream_t s);
void op_imat_accum_dn_router(const int8_t* dn_x_dp, const float2* dn_x_ds,
                             const int32_t* topk_ids, const float* topk_w,
                             float* d_h_dn, uint64_t* d_exp_freq, double* d_exp_wsum,
                             int T, int top_k, int I, cudaStream_t s);

} // namespace q4sm75
