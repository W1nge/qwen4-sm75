#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4sm75 {

// ============================================================================
// v10 Pillar 3A ("Project Singularity"): 512K-1M Tiered Host-RAM Q8_0 KV Pool
//
// Keeps 100% of Lossless model weights inside 22 GB VRAM (cold_ram = 0%!)
// while scaling Q8_0 KV context seamlessly up to 1,048,576 tokens (1M) using:
//   - Fixed 548-slot GPU Hot KV Pool (367.2 MiB total VRAM across all 10 QSA layers):
//       slots [0..1]   : Pinned Sink blocks (logical blocks 0, 1)
//       slots [2..35]  : 34-block Local Ring (32 local + append + crossing block)
//       slots [36..547]: 512-block Distant LRU Cache (decode) / 2x256 Double-Buffered
//                        Streaming Prefill Staging Pool (prefill)!
//   - Chunked on-demand 17.0 MiB/layer Host-RAM store (256 logical blocks = 16,384 tok
//     per chunk), Pinned up to safe WDDM cap with automatic pageable + 2x17 MiB Pinned
//     Bounce Buffer fallback -> full 13.24 GB/s PCIe 3.0 x16 async DMA on Stream 1!
// ============================================================================
class TieredKvManager {
public:
    static constexpr int    kNLayers      = 10;
    static constexpr int    kNKV          = 2;
    static constexpr int    kHD           = 256;
    static constexpr int    kBlockToks    = 64;
    static constexpr int    kMaxBlocks    = 16384; // 1,048,576 tokens (1M!)
    static constexpr int    kChunkBlks    = 256;   // 16,384 tokens per contiguous chunk
    static constexpr int    kMaxChunks    = kMaxBlocks / kChunkBlks; // 64 chunks/layer
    static constexpr int    kSinkBlks     = 2;
    static constexpr int    kLocalRing    = 34;    // 32 local + 1 active append + 1 crossing
    static constexpr int    kDistStart    = kSinkBlks + kLocalRing; // 36
    static constexpr size_t kQsBlkBytes   = (size_t)kBlockToks * kNKV * kHD;           // 32,768 B
    static constexpr size_t kMetaBlkBytes = (size_t)kBlockToks * kNKV * (kHD / 32) * 2;//  2,048 B
    static constexpr size_t kBlkTotalBytes = 2 * (kQsBlkBytes + kMetaBlkBytes);        // 69,632 B
    static constexpr size_t kChunkQsBytes   = kChunkBlks * kQsBlkBytes;                //  8 MiB
    static constexpr size_t kChunkMetaBytes = kChunkBlks * kMetaBlkBytes;              // 0.5 MiB
    static constexpr size_t kChunkBytes     = 2 * (kChunkQsBytes + kChunkMetaBytes);   // 17.0 MiB

    // Offsets inside each 17.0 MiB contiguous host chunk (enables 4 single 8MB/0.5MB DMAs!)
    static constexpr size_t kOffKQs   = 0;
    static constexpr size_t kOffKMeta = kChunkQsBytes;
    static constexpr size_t kOffVQs   = kChunkQsBytes + kChunkMetaBytes;
    static constexpr size_t kOffVMeta = 2 * kChunkQsBytes + kChunkMetaBytes;

    TieredKvManager() = default;
    ~TieredKvManager();
    TieredKvManager(const TieredKvManager&) = delete;
    TieredKvManager& operator=(const TieredKvManager&) = delete;

    static inline int local_slot(int b) {
        return (b < kSinkBlks) ? b : (kSinkBlks + ((b - kSinkBlks) % kLocalRing));
    }

    bool init(int max_ctx, int pool_blks, size_t max_pinned_bytes,
              void* const d_qsa_k[kNLayers], void* const d_qsa_v[kNLayers],
              size_t gpu_meta_off, std::string& err);
    void destroy();
    void reset_sequence();

    bool is_ready() const { return ready_; }
    int  pool_blks() const { return pool_blks_; }
    int  pool_toks() const { return pool_blks_ * kBlockToks; }
    int  dist_cap() const { return pool_blks_ - kDistStart; }
    int  max_ctx() const { return max_ctx_; }
    int  max_blks() const { return max_blks_; }
    const int16_t* d_slot_of_blk(int qi) const { return d_slot_of_blk_ + (size_t)qi * max_blks_; }
    int32_t* d_miss_cnt() const { return d_miss_cnt_; }
    int32_t* h_miss_cnt() const { return h_miss_cnt_; }
    cudaStream_t dma_stream() const { return s_dma_; }
    size_t host_ram_bytes() const { return host_ram_bytes_; }
    size_t pinned_ram_bytes() const { return pinned_bytes_; }
    size_t gpu_meta_off() const { return gpu_meta_off_; }
    int  n_chunks_alloc() const { return n_chunks_alloc_; }

    // V20.2 Pillar 1: Bit-exact Host-RAM Prefix Cache Snapshot Export/Import & Hot Ring Hydration
    bool export_blocks_host(int n_full_blks, uint8_t* dst) const;
    bool import_blocks_host(int n_full_blks, const uint8_t* src);
    bool hydrate_hot_ring_h2d(int n_full_blks, int tail_toks, cudaStream_t compute_stream);

    // Flush newly completed 64-token logical blocks [b_start .. b_end) from GPU Local Ring -> Host RAM.
    // All-10-layer version (used after decode commit) and single-layer version (used inside prefill QSA loop!).
    bool flush_blocks_d2h(int b_start, int b_end, cudaStream_t compute_stream);
    bool flush_layer_blocks_d2h(int qi, int b_start, int b_end, cudaStream_t compute_stream, bool sync_compute = true);

    // Stage a contiguous range of up to 256 completed past logical blocks [b_start .. b_start + n_blks)
    // for a single QSA layer `qi` from Host RAM -> GPU Pool slots [dst_slot .. dst_slot + n_blks) on s_dma_!
    // `buf_idx` in {0, 1} selects which 17 MiB pinned bounce buffer & event pair to use.
    bool stage_prefill_batch_h2d(int qi, int b_start, int n_blks, int dst_slot, int buf_idx);

    // Stage an arbitrary list of <= 256 logical blocks `blks[0..n_blks-1]` for layer `qi` into
    // contiguous GPU Pool slots [dst_slot .. dst_slot + n_blks) (used by Track II --pf-sparse prefill!).
    bool stage_sparse_list_h2d(int qi, const int32_t* blks, int n_blks, int dst_slot);

    // Dual-buffer race-free async synchronization between s_dma_ and compute_stream!
    void record_dma_event(int buf_idx);
    void wait_dma_on_compute(int buf_idx, cudaStream_t compute_stream);
    void record_comp_event(int buf_idx, cudaStream_t compute_stream);
    void wait_comp_on_dma(int buf_idx);
    void wait_compute_on_dma(cudaStream_t compute_stream);
    void record_flush_done_on_dma();
    void wait_flush_done_on_compute(cudaStream_t compute_stream);
    void record_flush_layer_on_dma(int qi);
    void wait_flush_layer_on_compute(int qi, cudaStream_t compute_stream);

    // Invalidate all (or one layer's) Distant LRU entries (called after prefill uses slots 36..547 as streaming staging buffers!).
    void invalidate_lru();
    void invalidate_lru_layer(int qi);

    // Per-layer decode page-boundary resolver (called inside eager forward pass for layer qi on 1/16 steps!):
    // Reads GPU Quest logical block list [2][512] + counts [2] for layer `qi`, resolves every requested block
    // into its GPU Pool slot (Sink / Local Ring / Distant LRU), DMA-fetches cache misses on s_dma_, and writes
    // GPU slot indices into `d_slot_list_qi[2][512]` + counts into `d_slot_n_blks_qi[2]`!
    bool resolve_decode_layer(int qi, int pos0,
                              const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                              int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                              cudaStream_t compute_stream,
                              int* out_misses = nullptr, int* out_hits = nullptr,
                              int local_ring_keep = 32,
                              void* d_gpu_stage = nullptr, size_t gpu_stage_bytes = 0,
                              bool req_already_copied = false);

    // v17 Pillar I: Enqueue D2H of req lists alongside miss_cnt BEFORE single sync for 1-sync Prefill Track II!
    void enqueue_req_d2h(int qi, const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                         cudaStream_t compute_stream);

    // v11 Pillar 2C: Finish GPU L2 Hit Fast-Path check (syncs stream, returns immediately on 0 misses,
    // else runs miss-only resolve_decode_layer & syncs updated slot_of_blk_[qi] -> GPU L2 map!).
    bool finish_gpu_try_resolve(int qi, int pos0,
                                const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                                int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                                cudaStream_t compute_stream, int local_ring_keep = 32,
                                void* d_gpu_stage = nullptr, size_t gpu_stage_bytes = 0,
                                bool req_already_copied = false);

    // Batch 10-layer resolver (for profile / diagnostics)
    bool resolve_decode_page(int pos0,
                             const int32_t* d_req_blk_list, const int32_t* d_req_n_blks,
                             int32_t* d_slot_list, int32_t* d_slot_n_blks,
                             cudaStream_t compute_stream,
                             int* out_misses = nullptr, int* out_hits = nullptr);

    // Stats
    uint64_t stat_dma_hits() const { return stat_hits_; }
    uint64_t stat_dma_misses() const { return stat_misses_; }
    uint64_t stat_dma_bytes() const { return stat_dma_bytes_; }
    void reset_perf_stats();
    void log_perf_stats(const char* tag) const;
    void touch_chunks_for_profile(int n_blks);
    void prealloc_chunk_for_block(int blk);

private:
    struct HostChunk {
        uint8_t* ptr = nullptr;
        bool     pinned = false;
    };

    HostChunk* ensure_chunk(int qi, int c_idx);
    void copy_blk_h2d_locked(int qi, int blk_id, int gpu_slot);

    bool ready_ = false;
    bool logged_pageable_fallback_ = false;
    int max_ctx_ = 0;
    int max_blks_ = 0;
    int pool_blks_ = 548;
    size_t gpu_meta_off_ = 0;
    size_t max_pinned_bytes_ = 6ULL << 30;
    size_t pinned_bytes_ = 0;
    size_t host_ram_bytes_ = 0;
    int n_chunks_alloc_ = 0;

    void* d_qsa_k_[kNLayers] = {};
    void* d_qsa_v_[kNLayers] = {};

    cudaStream_t s_dma_ = nullptr;
    cudaEvent_t  ev_dma_[2] = {};
    cudaEvent_t  ev_comp_[2] = {};
    cudaEvent_t  ev_flush_ = nullptr;
    cudaEvent_t  ev_flush_done_ = nullptr;
    cudaEvent_t  ev_flush_layer_[kNLayers] = {};
    cudaEvent_t  ev_resolve_done_ = nullptr;

    // 2 x 17.0 MiB pinned staging bounce buffers (used only when a host chunk falls back to pageable RAM)
    uint8_t* h_stage_[2] = {};

    // Pinned host staging for decode page-boundary block lists (10 * 2 * 512 * 4 = 40 KB!)
    int32_t* h_req_blks_ = nullptr;
    int32_t* h_req_n_    = nullptr;
    int32_t* h_slot_blks_= nullptr;
    int32_t* h_slot_n_   = nullptr;

    // v11 Pillar 2C: GPU L2-resident slot_of_blk_[10][max_blks_] (80 KB @ 262K!) + 4-byte miss counter
    int16_t* d_slot_of_blk_  = nullptr;
    int16_t* h_slot_map_pin_ = nullptr;
    int32_t* d_miss_cnt_     = nullptr;
    int32_t* h_miss_cnt_     = nullptr;
    bool     flush_pending_  = false;
    bool     flush_layer_armed_[kNLayers] = {};
    int      flush_layer_lo_[kNLayers]    = {};

    // Optional diagnostics (enabled only when env QWEN4_TIERED_STATS=1)
    bool     perf_stats_on_  = false;
    uint64_t stat_resolve_calls_ = 0;
    uint64_t stat_zero_miss_calls_ = 0;
    uint64_t stat_flush_syncs_ = 0;
    double   stat_sync_st_ms_  = 0.0;
    double   stat_sync_dma_ms_ = 0.0;
    double   stat_lru_ms_      = 0.0;
    double   stat_pack_h2d_ms_ = 0.0;
    double   stat_alloc_ms_    = 0.0;

    // On-demand Host-RAM chunks [10][64]
    HostChunk chunks_[kNLayers][kMaxChunks];

    // Per-layer O(1) Distant LRU cache tables (slots [kDistStart .. pool_blks_ - 1])
    std::vector<int16_t>  slot_of_blk_[kNLayers]; // [kMaxBlocks] -> -1 or [kDistStart..pool_blks_-1]
    std::vector<int32_t>  blk_of_slot_[kNLayers]; // [pool_blks_] -> -1 or logical blk
    std::vector<uint64_t> lru_tick_[kNLayers];    // [pool_blks_]
    uint64_t tick_ = 1;

    uint64_t stat_hits_ = 0;
    uint64_t stat_misses_ = 0;
    uint64_t stat_dma_bytes_ = 0;
};

} // namespace q4sm75
