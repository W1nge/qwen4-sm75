#include "tiered_kv.hpp"
#include "qwen4_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#endif

namespace q4sm75 {

namespace {

static void* alloc_aligned64(size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) return nullptr;
    return p;
#endif
}

static void free_aligned64(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

static bool host_has_pinned_headroom() {
#if defined(_WIN32)
    // V20.2.2: On Windows WDDM, calling cudaHostAlloc(17 MiB) when <4 GiB physical RAM is free
    // triggers 200ms+ OS working-set trim stalls & evicts PLE RAM. Falling back to 64B-aligned pageable
    // chunks uses our 47 GB/s DDR4 -> 13.2 GB/s PCIe pinned bounce buffers with <0.05ms alloc latency!
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return ms.ullAvailPhys >= (4ULL << 30);
    }
#endif
    return true;
}

} // namespace

TieredKvManager::~TieredKvManager() { destroy(); }

void TieredKvManager::destroy() {
    if (s_dma_) {
        cudaStreamSynchronize(s_dma_);
        cudaStreamDestroy(s_dma_);
        s_dma_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_dma_[i])  { cudaEventDestroy(ev_dma_[i]);  ev_dma_[i]  = nullptr; }
        if (ev_comp_[i]) { cudaEventDestroy(ev_comp_[i]); ev_comp_[i] = nullptr; }
        if (h_stage_[i]) { cudaFreeHost(h_stage_[i]);     h_stage_[i] = nullptr; }
    }
    if (ev_flush_) { cudaEventDestroy(ev_flush_); ev_flush_ = nullptr; }
    if (ev_flush_done_) { cudaEventDestroy(ev_flush_done_); ev_flush_done_ = nullptr; }
    if (ev_resolve_done_) { cudaEventDestroy(ev_resolve_done_); ev_resolve_done_ = nullptr; }
    for (int qi = 0; qi < kNLayers; ++qi) {
        if (ev_flush_layer_[qi]) { cudaEventDestroy(ev_flush_layer_[qi]); ev_flush_layer_[qi] = nullptr; }
        flush_layer_armed_[qi] = false;
        flush_layer_lo_[qi] = kMaxBlocks;
    }
    if (h_req_blks_)     { cudaFreeHost(h_req_blks_);     h_req_blks_ = nullptr; }
    if (h_req_n_)        { cudaFreeHost(h_req_n_);        h_req_n_ = nullptr; }
    if (h_slot_blks_)    { cudaFreeHost(h_slot_blks_);    h_slot_blks_ = nullptr; }
    if (h_slot_n_)       { cudaFreeHost(h_slot_n_);       h_slot_n_ = nullptr; }
    if (h_slot_map_pin_) { cudaFreeHost(h_slot_map_pin_); h_slot_map_pin_ = nullptr; }
    if (h_miss_cnt_)     { cudaFreeHost(h_miss_cnt_);     h_miss_cnt_ = nullptr; }
    if (d_slot_of_blk_)  { cudaFree(d_slot_of_blk_);      d_slot_of_blk_ = nullptr; }
    if (d_miss_cnt_)     { cudaFree(d_miss_cnt_);         d_miss_cnt_ = nullptr; }
    flush_pending_ = false;

    for (int qi = 0; qi < kNLayers; ++qi) {
        for (int c = 0; c < kMaxChunks; ++c) {
            if (chunks_[qi][c].ptr) {
                if (chunks_[qi][c].pinned) cudaFreeHost(chunks_[qi][c].ptr);
                else                       free_aligned64(chunks_[qi][c].ptr);
                chunks_[qi][c].ptr = nullptr;
                chunks_[qi][c].pinned = false;
            }
        }
        slot_of_blk_[qi].clear();
        blk_of_slot_[qi].clear();
        lru_tick_[qi].clear();
    }
    pinned_bytes_ = 0;
    host_ram_bytes_ = 0;
    n_chunks_alloc_ = 0;
    ready_ = false;
}

bool TieredKvManager::init(int max_ctx, int pool_blks, size_t max_pinned_bytes,
                           void* const d_qsa_k[kNLayers], void* const d_qsa_v[kNLayers],
                           size_t gpu_meta_off, std::string& err) {
    destroy();
    max_ctx_          = std::min(max_ctx, kMaxBlocks * kBlockToks);
    max_blks_         = (max_ctx_ + kBlockToks - 1) / kBlockToks;
    pool_blks_        = std::max(kDistStart + 512, pool_blks); // >= 548 (2 sink + 34 local + 512 dist/2x256 prefill!)
    gpu_meta_off_     = gpu_meta_off;
    max_pinned_bytes_ = max_pinned_bytes;

    for (int qi = 0; qi < kNLayers; ++qi) {
        d_qsa_k_[qi] = d_qsa_k[qi];
        d_qsa_v_[qi] = d_qsa_v[qi];
        slot_of_blk_[qi].assign(kMaxBlocks, -1);
        blk_of_slot_[qi].assign(pool_blks_, -1);
        lru_tick_[qi].assign(pool_blks_, 0);
    }

    cudaError_t ce = cudaStreamCreateWithFlags(&s_dma_, cudaStreamNonBlocking);
    if (ce != cudaSuccess) { err = std::string("tiered_kv stream: ") + cudaGetErrorString(ce); destroy(); return false; }
    for (int i = 0; i < 2; ++i) {
        ce = cudaEventCreateWithFlags(&ev_dma_[i], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = "tiered_kv ev_dma"; destroy(); return false; }
        ce = cudaEventCreateWithFlags(&ev_comp_[i], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = "tiered_kv ev_comp"; destroy(); return false; }
        ce = cudaHostAlloc(&h_stage_[i], kChunkBytes, cudaHostAllocDefault);
        if (ce != cudaSuccess) { err = "tiered_kv h_stage alloc"; destroy(); return false; }
    }
    ce = cudaEventCreateWithFlags(&ev_flush_, cudaEventDisableTiming);
    if (ce != cudaSuccess) { err = "tiered_kv ev_flush"; destroy(); return false; }
    ce = cudaEventCreateWithFlags(&ev_flush_done_, cudaEventDisableTiming);
    if (ce != cudaSuccess) { err = "tiered_kv ev_flush_done"; destroy(); return false; }
    ce = cudaEventCreateWithFlags(&ev_resolve_done_, cudaEventDisableTiming);
    if (ce != cudaSuccess) { err = "tiered_kv ev_resolve_done"; destroy(); return false; }
    for (int qi = 0; qi < kNLayers; ++qi) {
        ce = cudaEventCreateWithFlags(&ev_flush_layer_[qi], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = "tiered_kv ev_flush_layer"; destroy(); return false; }
        flush_layer_armed_[qi] = false;
        flush_layer_lo_[qi] = kMaxBlocks;
    }
    const char* env_st = std::getenv("QWEN4_TIERED_STATS");
    perf_stats_on_ = (env_st && env_st[0] != '\0' && env_st[0] != '0');

    constexpr size_t kListElems = (size_t)kNLayers * kNKV * 512;
    const size_t kMapBytes = (size_t)kNLayers * (size_t)max_blks_ * sizeof(int16_t);
    if (cudaHostAlloc(&h_req_blks_,     kListElems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_req_n_,        (size_t)kNLayers * kNKV * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_slot_blks_,    kListElems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_slot_n_,       (size_t)kNLayers * kNKV * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_slot_map_pin_, kMapBytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_miss_cnt_,     4 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_slot_of_blk_,     kMapBytes) != cudaSuccess ||
        cudaMalloc(&d_miss_cnt_,        4 * sizeof(int32_t)) != cudaSuccess) {
        err = "tiered_kv host/gpu map list alloc";
        destroy();
        return false;
    }
    cudaMemset(d_slot_of_blk_, 0xFF, kMapBytes);
    cudaMemset(d_miss_cnt_,    0,    4 * sizeof(int32_t));
    *h_miss_cnt_ = 0;
    flush_pending_ = false;

    tick_ = 1;
    stat_hits_ = stat_misses_ = stat_dma_bytes_ = 0;
    reset_perf_stats();
    ready_ = true;
    return true;
}

void TieredKvManager::reset_perf_stats() {
    stat_hits_ = stat_misses_ = stat_dma_bytes_ = 0;
    stat_resolve_calls_ = stat_zero_miss_calls_ = stat_flush_syncs_ = 0;
    stat_sync_st_ms_ = stat_sync_dma_ms_ = stat_lru_ms_ = stat_pack_h2d_ms_ = stat_alloc_ms_ = 0.0;
}

void TieredKvManager::log_perf_stats(const char* tag) const {
    if (!perf_stats_on_) return;
    const uint64_t tot = stat_hits_ + stat_misses_;
    const double miss_pct = (tot > 0) ? (100.0 * (double)stat_misses_ / (double)tot) : 0.0;
    std::fprintf(stderr,
                 "[tiered-stats %s] calls=%llu (0-miss=%llu) | hits=%llu misses=%llu (miss=%.2f%%) | dma=%.2f GiB | flush_syncs=%llu | sync_st=%.1fms sync_dma=%.1fms lru=%.1fms pack_h2d=%.1fms alloc=%.1fms\n",
                 tag ? tag : "",
                 (unsigned long long)stat_resolve_calls_,
                 (unsigned long long)stat_zero_miss_calls_,
                 (unsigned long long)stat_hits_,
                 (unsigned long long)stat_misses_,
                 miss_pct,
                 (double)stat_dma_bytes_ / 1073741824.0,
                 (unsigned long long)stat_flush_syncs_,
                 stat_sync_st_ms_, stat_sync_dma_ms_, stat_lru_ms_, stat_pack_h2d_ms_, stat_alloc_ms_);
}

void TieredKvManager::reset_sequence() {
    if (!ready_) return;
    cudaStreamSynchronize(s_dma_);
    invalidate_lru();
    cudaStreamSynchronize(s_dma_);
    flush_pending_ = false;
    for (int qi = 0; qi < kNLayers; ++qi) {
        flush_layer_armed_[qi] = false;
        flush_layer_lo_[qi] = kMaxBlocks;
    }
    reset_perf_stats();
}

void TieredKvManager::invalidate_lru_layer(int qi) {
    if (qi < 0 || qi >= kNLayers) return;
    std::fill(slot_of_blk_[qi].begin(), slot_of_blk_[qi].end(), (int16_t)-1);
    std::fill(blk_of_slot_[qi].begin(), blk_of_slot_[qi].end(), -1);
    std::fill(lru_tick_[qi].begin(), lru_tick_[qi].end(), 0ULL);
    if (d_slot_of_blk_ && s_dma_) {
        cudaMemsetAsync(d_slot_of_blk_ + (size_t)qi * max_blks_, 0xFF, (size_t)max_blks_ * sizeof(int16_t), s_dma_);
    }
}

void TieredKvManager::invalidate_lru() {
    for (int qi = 0; qi < kNLayers; ++qi) invalidate_lru_layer(qi);
    tick_ = 1;
}

TieredKvManager::HostChunk* TieredKvManager::ensure_chunk(int qi, int c_idx) {
    if (qi < 0 || qi >= kNLayers || c_idx < 0 || c_idx >= kMaxChunks) return nullptr;
    HostChunk& hc = chunks_[qi][c_idx];
    if (hc.ptr) return &hc;
    auto ta0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (pinned_bytes_ + kChunkBytes <= max_pinned_bytes_ && host_has_pinned_headroom()) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, kChunkBytes, cudaHostAllocDefault) == cudaSuccess && p) {
            hc.ptr = static_cast<uint8_t*>(p);
            hc.pinned = true;
            pinned_bytes_ += kChunkBytes;
            host_ram_bytes_ += kChunkBytes;
            n_chunks_alloc_++;
            if (perf_stats_on_) stat_alloc_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            return &hc;
        }
        // Clear any sticky CUDA OOM error before falling back cleanly to pageable RAM!
        cudaGetLastError();
    }
    void* p = alloc_aligned64(kChunkBytes);
    if (!p) return nullptr;
    hc.ptr = static_cast<uint8_t*>(p);
    hc.pinned = false;
    host_ram_bytes_ += kChunkBytes;
    n_chunks_alloc_++;
    if (perf_stats_on_) stat_alloc_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    if (!logged_pageable_fallback_) {
        logged_pageable_fallback_ = true;
        std::fprintf(stderr, "[tiered-kv] NOTE: chunk (%d,%d) fell back to pageable RAM (pinned=%.2f GiB / cap=%.2f GiB, chunks=%d)\n",
                     qi, c_idx, pinned_bytes_ / 1073741824.0, max_pinned_bytes_ / 1073741824.0, n_chunks_alloc_);
    }
    return &hc;
}

void TieredKvManager::touch_chunks_for_profile(int n_blks) {
    if (!ready_ || n_blks <= 0) return;
    const int n_chunks = std::min(kMaxChunks, (n_blks + kChunkBlks - 1) / kChunkBlks);
    int n_pin = 0, n_pag = 0;
    for (int qi = 0; qi < kNLayers; ++qi) {
        for (int c = 0; c < n_chunks; ++c) {
            HostChunk* hc = ensure_chunk(qi, c);
            if (hc) {
                if (hc->pinned) ++n_pin;
                else            ++n_pag;
            }
        }
    }
    std::fprintf(stderr, "[tiered-kv] Profile touched %d chunks/layer (%d pinned, %d pageable | pinned=%.2f GiB / ram=%.2f GiB)\n",
                 n_chunks, n_pin, n_pag, pinned_bytes_ / 1073741824.0, host_ram_bytes_ / 1073741824.0);
}

void TieredKvManager::prealloc_chunk_for_block(int blk) {
    if (!ready_ || blk < 0 || blk >= max_blks_) return;
    const int c_idx = blk >> 8;
    for (int qi = 0; qi < kNLayers; ++qi) ensure_chunk(qi, c_idx);
}

bool TieredKvManager::export_blocks_host(int n_full_blks, uint8_t* dst) const {
    if (!ready_ || n_full_blks < 0 || n_full_blks > max_blks_) return false;
    if (n_full_blks == 0) return true;
    if (!dst) return false;
    uint8_t* out = dst;
    for (int qi = 0; qi < kNLayers; ++qi) {
        int b = 0;
        while (b < n_full_blks) {
            const int c_idx = b >> 8;
            const int n = std::min(kChunkBlks, n_full_blks - b);
            const HostChunk& hc = chunks_[qi][c_idx];
            if (!hc.ptr) return false;
            const size_t qs_b   = (size_t)n * kQsBlkBytes;
            const size_t meta_b = (size_t)n * kMetaBlkBytes;
            std::memcpy(out, hc.ptr + kOffKQs,   qs_b);   out += qs_b;
            std::memcpy(out, hc.ptr + kOffKMeta, meta_b); out += meta_b;
            std::memcpy(out, hc.ptr + kOffVQs,   qs_b);   out += qs_b;
            std::memcpy(out, hc.ptr + kOffVMeta, meta_b); out += meta_b;
            b += n;
        }
    }
    return true;
}

bool TieredKvManager::import_blocks_host(int n_full_blks, const uint8_t* src) {
    if (!ready_ || n_full_blks < 0 || n_full_blks > max_blks_) return false;
    if (n_full_blks == 0) return true;
    if (!src) return false;
    const uint8_t* in = src;
    for (int qi = 0; qi < kNLayers; ++qi) {
        int b = 0;
        while (b < n_full_blks) {
            const int c_idx = b >> 8;
            const int n = std::min(kChunkBlks, n_full_blks - b);
            HostChunk* hc = ensure_chunk(qi, c_idx);
            if (!hc || !hc->ptr) return false;
            const size_t qs_b   = (size_t)n * kQsBlkBytes;
            const size_t meta_b = (size_t)n * kMetaBlkBytes;
            std::memcpy(hc->ptr + kOffKQs,   in, qs_b);   in += qs_b;
            std::memcpy(hc->ptr + kOffKMeta, in, meta_b); in += meta_b;
            std::memcpy(hc->ptr + kOffVQs,   in, qs_b);   in += qs_b;
            std::memcpy(hc->ptr + kOffVMeta, in, meta_b); in += meta_b;
            b += n;
        }
    }
    return true;
}

bool TieredKvManager::hydrate_hot_ring_h2d(int n_full_blks, int tail_toks, cudaStream_t compute_stream) {
    (void)compute_stream;
    if (!ready_ || n_full_blks < 0 || n_full_blks > max_blks_) return false;
    if (n_full_blks == 0) return true;

    const int sink_end  = std::min(kSinkBlks, n_full_blks);
    const int ring_keep = (tail_toks > 0) ? (kLocalRing - 1) : kLocalRing;
    const int loc_lo    = std::max(kSinkBlks, n_full_blks - ring_keep);

    int buf = 0;
    auto hydrate_range = [&](int qi, int b0, int b1) -> bool {
        int b = b0;
        while (b < b1) {
            const int gslot0 = local_slot(b);
            const int c_idx  = b >> 8;
            int n = 1;
            while (b + n < b1 &&
                   ((b + n) >> 8) == c_idx &&
                   local_slot(b + n) == gslot0 + n) {
                ++n;
            }
            if (!stage_prefill_batch_h2d(qi, b, n, gslot0, buf)) return false;
            record_dma_event(buf);
            buf ^= 1;
            b += n;
        }
        return true;
    };

    for (int qi = 0; qi < kNLayers; ++qi) {
        if (sink_end > 0 && !hydrate_range(qi, 0, sink_end)) return false;
        if (n_full_blks > loc_lo && !hydrate_range(qi, loc_lo, n_full_blks)) return false;
    }
    return (cudaStreamSynchronize(s_dma_) == cudaSuccess);
}

void TieredKvManager::record_dma_event(int buf_idx) {
    cudaEventRecord(ev_dma_[buf_idx & 1], s_dma_);
}

void TieredKvManager::wait_dma_on_compute(int buf_idx, cudaStream_t compute_stream) {
    cudaStreamWaitEvent(compute_stream, ev_dma_[buf_idx & 1], 0);
}

void TieredKvManager::record_comp_event(int buf_idx, cudaStream_t compute_stream) {
    cudaEventRecord(ev_comp_[buf_idx & 1], compute_stream);
}

void TieredKvManager::wait_comp_on_dma(int buf_idx) {
    cudaStreamWaitEvent(s_dma_, ev_comp_[buf_idx & 1], 0);
}

void TieredKvManager::wait_compute_on_dma(cudaStream_t compute_stream) {
    cudaEventRecord(ev_flush_, compute_stream);
    cudaStreamWaitEvent(s_dma_, ev_flush_, 0);
}

void TieredKvManager::record_flush_done_on_dma() {
    cudaEventRecord(ev_flush_done_, s_dma_);
}

void TieredKvManager::wait_flush_done_on_compute(cudaStream_t compute_stream) {
    cudaStreamWaitEvent(compute_stream, ev_flush_done_, 0);
}

void TieredKvManager::record_flush_layer_on_dma(int qi) {
    if (qi >= 0 && qi < kNLayers && ev_flush_layer_[qi]) {
        cudaEventRecord(ev_flush_layer_[qi], s_dma_);
        flush_layer_armed_[qi] = true;
    }
    cudaEventRecord(ev_flush_done_, s_dma_);
}

void TieredKvManager::wait_flush_layer_on_compute(int qi, cudaStream_t compute_stream) {
    if (qi >= 0 && qi < kNLayers && flush_layer_armed_[qi] && ev_flush_layer_[qi]) {
        cudaStreamWaitEvent(compute_stream, ev_flush_layer_[qi], 0);
    }
}

bool TieredKvManager::flush_layer_blocks_d2h(int qi, int b_start, int b_end, cudaStream_t compute_stream, bool sync_compute) {
    if (!ready_ || qi < 0 || qi >= kNLayers || b_end <= b_start) return true;
    b_start = std::max(0, b_start);
    b_end   = std::min(max_blks_, b_end);
    if (b_end <= b_start) return true;

    if (sync_compute && compute_stream) wait_compute_on_dma(compute_stream);
    const uint8_t* dk = static_cast<const uint8_t*>(d_qsa_k_[qi]);
    const uint8_t* dv = static_cast<const uint8_t*>(d_qsa_v_[qi]);
    // v12 Phase 2: Coalesce contiguous (chunk, local_slot) runs -> 4..8 DMAs/layer instead of 64!
    int b = b_start;
    while (b < b_end) {
        const int gslot0 = local_slot(b);
        const int c_idx  = b >> 8;
        const int c_off0 = b & 255;
        int n = 1;
        while (b + n < b_end &&
               ((b + n) >> 8) == c_idx &&
               local_slot(b + n) == gslot0 + n) {
            ++n;
        }
        HostChunk* hc = ensure_chunk(qi, c_idx);
        if (!hc) return false;
        const size_t qs_bytes     = (size_t)n * kQsBlkBytes;
        const size_t meta_bytes   = (size_t)n * kMetaBlkBytes;
        const size_t gpu_qs_off   = (size_t)gslot0 * kQsBlkBytes;
        const size_t gpu_meta_off = gpu_meta_off_ + (size_t)gslot0 * kMetaBlkBytes;
        const size_t h_qs_off     = (size_t)c_off0 * kQsBlkBytes;
        const size_t h_meta_off   = (size_t)c_off0 * kMetaBlkBytes;
        cudaMemcpyAsync(hc->ptr + kOffKQs   + h_qs_off,   dk + gpu_qs_off,   qs_bytes,   cudaMemcpyDeviceToHost, s_dma_);
        cudaMemcpyAsync(hc->ptr + kOffKMeta + h_meta_off, dk + gpu_meta_off, meta_bytes, cudaMemcpyDeviceToHost, s_dma_);
        cudaMemcpyAsync(hc->ptr + kOffVQs   + h_qs_off,   dv + gpu_qs_off,   qs_bytes,   cudaMemcpyDeviceToHost, s_dma_);
        cudaMemcpyAsync(hc->ptr + kOffVMeta + h_meta_off, dv + gpu_meta_off, meta_bytes, cudaMemcpyDeviceToHost, s_dma_);
        stat_dma_bytes_ += 2 * (qs_bytes + meta_bytes);
        b += n;
    }
    if (!flush_layer_armed_[qi] || b_start < flush_layer_lo_[qi]) {
        flush_layer_lo_[qi] = b_start;
    }
    flush_pending_ = true;
    return true;
}

bool TieredKvManager::flush_blocks_d2h(int b_start, int b_end, cudaStream_t compute_stream) {
    if (!ready_ || b_end <= b_start) return true;
    b_start = std::max(0, b_start);
    b_end   = std::min(max_blks_, b_end);
    if (b_end <= b_start) return true;

    // Ensure GPU Local Ring writes on compute_stream have finished before DMA reads them
    wait_compute_on_dma(compute_stream);
    flush_pending_ = true;

    for (int b = b_start; b < b_end; ++b) {
        const int gslot = local_slot(b);
        const int c_idx = b >> 8;
        const int c_off = b & 255;
        const size_t gpu_qs_off   = (size_t)gslot * kQsBlkBytes;
        const size_t gpu_meta_off = gpu_meta_off_ + (size_t)gslot * kMetaBlkBytes;
        const size_t h_qs_off     = (size_t)c_off * kQsBlkBytes;
        const size_t h_meta_off   = (size_t)c_off * kMetaBlkBytes;

        for (int qi = 0; qi < kNLayers; ++qi) {
            HostChunk* hc = ensure_chunk(qi, c_idx);
            if (!hc) return false;
            const uint8_t* dk = static_cast<const uint8_t*>(d_qsa_k_[qi]);
            const uint8_t* dv = static_cast<const uint8_t*>(d_qsa_v_[qi]);
            cudaMemcpyAsync(hc->ptr + kOffKQs   + h_qs_off,   dk + gpu_qs_off,   kQsBlkBytes,   cudaMemcpyDeviceToHost, s_dma_);
            cudaMemcpyAsync(hc->ptr + kOffKMeta + h_meta_off, dk + gpu_meta_off, kMetaBlkBytes, cudaMemcpyDeviceToHost, s_dma_);
            cudaMemcpyAsync(hc->ptr + kOffVQs   + h_qs_off,   dv + gpu_qs_off,   kQsBlkBytes,   cudaMemcpyDeviceToHost, s_dma_);
            cudaMemcpyAsync(hc->ptr + kOffVMeta + h_meta_off, dv + gpu_meta_off, kMetaBlkBytes, cudaMemcpyDeviceToHost, s_dma_);
            stat_dma_bytes_ += 2 * (kQsBlkBytes + kMetaBlkBytes);
        }
        // V20.2.2: Staggered 1-layer-per-block lookahead prealloc 1024 tokens BEFORE next 16K chunk boundary
        // -> eliminates 10x17MiB simultaneous chunk allocation stall when crossing 16K boundaries during decode!
        if (c_off >= 240 && c_off < 240 + kNLayers && c_idx + 1 < kMaxChunks) {
            const int pre_qi = c_off - 240;
            if (!chunks_[pre_qi][c_idx + 1].ptr) {
                ensure_chunk(pre_qi, c_idx + 1);
            }
        }
    }
    for (int qi = 0; qi < kNLayers; ++qi) {
        if (!flush_layer_armed_[qi] || b_start < flush_layer_lo_[qi]) {
            flush_layer_lo_[qi] = b_start;
        }
        record_flush_layer_on_dma(qi);
    }
    // Wait on s_dma_ only when we might overwrite these ring slots later; caller can overlap or sync before ring wrap!
    return true;
}

bool TieredKvManager::stage_prefill_batch_h2d(int qi, int b_start, int n_blks, int dst_slot, int buf_idx) {
    if (!ready_ || n_blks <= 0) return true;
    const int c_idx = b_start >> 8;
    const int c_off = b_start & 255;
    // Fast contiguous single-chunk path (always true when b_start is chunk-aligned and n_blks <= 256!)
    const int n_in_chunk = std::min(n_blks, kChunkBlks - c_off);
    HostChunk* hc = (c_idx < kMaxChunks) ? &chunks_[qi][c_idx] : nullptr;
    if (!hc || !hc->ptr) return false;

    const size_t qs_bytes   = (size_t)n_in_chunk * kQsBlkBytes;
    const size_t meta_bytes = (size_t)n_in_chunk * kMetaBlkBytes;
    uint8_t* dk = static_cast<uint8_t*>(d_qsa_k_[qi]);
    uint8_t* dv = static_cast<uint8_t*>(d_qsa_v_[qi]);
    const size_t dst_qs_off   = (size_t)dst_slot * kQsBlkBytes;
    const size_t dst_meta_off = gpu_meta_off_ + (size_t)dst_slot * kMetaBlkBytes;

    const uint8_t* src_kqs   = hc->ptr + kOffKQs   + (size_t)c_off * kQsBlkBytes;
    const uint8_t* src_kmeta = hc->ptr + kOffKMeta + (size_t)c_off * kMetaBlkBytes;
    const uint8_t* src_vqs   = hc->ptr + kOffVQs   + (size_t)c_off * kQsBlkBytes;
    const uint8_t* src_vmeta = hc->ptr + kOffVMeta + (size_t)c_off * kMetaBlkBytes;

    if (hc->pinned) {
        cudaMemcpyAsync(dk + dst_qs_off,   src_kqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dk + dst_meta_off, src_kmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dv + dst_qs_off,   src_vqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dv + dst_meta_off, src_vmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
    } else {
        // Pageable fallback: fast 47 GB/s CPU memcpy into pinned bounce buffer -> 13.2 GB/s async DMA!
        uint8_t* st = h_stage_[buf_idx & 1];
        cudaEventSynchronize(ev_flush_done_);
        cudaEventSynchronize(ev_dma_[buf_idx & 1]);
        std::memcpy(st + kOffKQs,   src_kqs,   qs_bytes);
        std::memcpy(st + kOffKMeta, src_kmeta, meta_bytes);
        std::memcpy(st + kOffVQs,   src_vqs,   qs_bytes);
        std::memcpy(st + kOffVMeta, src_vmeta, meta_bytes);
        cudaMemcpyAsync(dk + dst_qs_off,   st + kOffKQs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dk + dst_meta_off, st + kOffKMeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dv + dst_qs_off,   st + kOffVQs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
        cudaMemcpyAsync(dv + dst_meta_off, st + kOffVMeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
    }
    stat_dma_bytes_ += 2 * (qs_bytes + meta_bytes);

    if (n_in_chunk < n_blks) {
        if (!hc->pinned) record_dma_event(buf_idx);
        return stage_prefill_batch_h2d(qi, b_start + n_in_chunk, n_blks - n_in_chunk, dst_slot + n_in_chunk, buf_idx);
    }
    return true;
}

void TieredKvManager::copy_blk_h2d_locked(int qi, int blk_id, int gpu_slot) {
    const int c_idx = blk_id >> 8;
    const int c_off = blk_id & 255;
    HostChunk& hc = chunks_[qi][c_idx];
    if (!hc.ptr) return;
    uint8_t* dk = static_cast<uint8_t*>(d_qsa_k_[qi]);
    uint8_t* dv = static_cast<uint8_t*>(d_qsa_v_[qi]);
    const size_t dst_qs_off   = (size_t)gpu_slot * kQsBlkBytes;
    const size_t dst_meta_off = gpu_meta_off_ + (size_t)gpu_slot * kMetaBlkBytes;
    const uint8_t* src_kqs    = hc.ptr + kOffKQs   + (size_t)c_off * kQsBlkBytes;
    const uint8_t* src_kmeta  = hc.ptr + kOffKMeta + (size_t)c_off * kMetaBlkBytes;
    const uint8_t* src_vqs    = hc.ptr + kOffVQs   + (size_t)c_off * kQsBlkBytes;
    const uint8_t* src_vmeta  = hc.ptr + kOffVMeta + (size_t)c_off * kMetaBlkBytes;
    cudaMemcpyAsync(dk + dst_qs_off,   src_kqs,   kQsBlkBytes,   cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dk + dst_meta_off, src_kmeta, kMetaBlkBytes, cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dv + dst_qs_off,   src_vqs,   kQsBlkBytes,   cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dv + dst_meta_off, src_vmeta, kMetaBlkBytes, cudaMemcpyHostToDevice, s_dma_);
    stat_dma_bytes_ += 2 * (kQsBlkBytes + kMetaBlkBytes);
}

bool TieredKvManager::stage_sparse_list_h2d(int qi, const int32_t* blks, int n_blks, int dst_slot) {
    if (!ready_ || n_blks <= 0) return true;
    const int n = std::min(n_blks, kChunkBlks);
    // Wait for any prior s_dma_ read/write touching h_stage_[0] or host chunks, then pack tightly into pinned h_stage_[0]
    // at 47 GB/s DDR4 -> ONE contiguous 4-DMA burst at 13.24 GB/s PCIe 3.0 x16 (works identically for pinned & pageable chunks!)
    cudaStreamSynchronize(s_dma_);
    uint8_t* st = h_stage_[0];
    uint8_t* d_kqs   = st + kOffKQs;
    uint8_t* d_kmeta = st + kOffKMeta;
    uint8_t* d_vqs   = st + kOffVQs;
    uint8_t* d_vmeta = st + kOffVMeta;
    for (int i = 0; i < n; ++i) {
        const int b = blks[i];
        const int c_idx = b >> 8;
        const int c_off = b & 255;
        HostChunk* hc = (c_idx >= 0 && c_idx < kMaxChunks) ? &chunks_[qi][c_idx] : nullptr;
        if (!hc || !hc->ptr) return false;
        std::memcpy(d_kqs   + (size_t)i * kQsBlkBytes,   hc->ptr + kOffKQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
        std::memcpy(d_kmeta + (size_t)i * kMetaBlkBytes, hc->ptr + kOffKMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
        std::memcpy(d_vqs   + (size_t)i * kQsBlkBytes,   hc->ptr + kOffVQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
        std::memcpy(d_vmeta + (size_t)i * kMetaBlkBytes, hc->ptr + kOffVMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
    }
    const size_t qs_bytes     = (size_t)n * kQsBlkBytes;
    const size_t meta_bytes   = (size_t)n * kMetaBlkBytes;
    const size_t dst_qs_off   = (size_t)dst_slot * kQsBlkBytes;
    const size_t dst_meta_off = gpu_meta_off_ + (size_t)dst_slot * kMetaBlkBytes;
    uint8_t* dk = static_cast<uint8_t*>(d_qsa_k_[qi]);
    uint8_t* dv = static_cast<uint8_t*>(d_qsa_v_[qi]);
    cudaMemcpyAsync(dk + dst_qs_off,   d_kqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dk + dst_meta_off, d_kmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dv + dst_qs_off,   d_vqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(dv + dst_meta_off, d_vmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
    stat_dma_bytes_ += 2 * (qs_bytes + meta_bytes);
    return true;
}

void TieredKvManager::enqueue_req_d2h(int qi, const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                                      cudaStream_t compute_stream) {
    if (!ready_ || qi < 0 || qi >= kNLayers) return;
    const size_t l_off = (size_t)qi * kNKV * 512;
    const size_t n_off = (size_t)qi * kNKV;
    cudaMemcpyAsync(h_req_n_ + n_off,    d_req_n_blks_qi,   (size_t)kNKV * sizeof(int32_t),       cudaMemcpyDeviceToHost, compute_stream);
    cudaMemcpyAsync(h_req_blks_ + l_off, d_req_blk_list_qi, (size_t)kNKV * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
}

bool TieredKvManager::resolve_decode_layer(int qi, int pos0,
                                           const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                                           int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                                           cudaStream_t compute_stream,
                                           int* out_misses, int* out_hits,
                                           int local_ring_keep,
                                           void* d_gpu_stage, size_t gpu_stage_bytes,
                                           bool req_already_copied) {
    if (!ready_ || qi < 0 || qi >= kNLayers) return false;
    const int full_blks = std::min(pos0 >> 6, max_blks_);
    const int local_lo  = std::max(kSinkBlks, full_blks - local_ring_keep);

    const size_t l_off = (size_t)qi * kNKV * 512;
    const size_t n_off = (size_t)qi * kNKV;
    int32_t* h_rn = h_req_n_ + n_off;
    int32_t* h_rb = h_req_blks_ + l_off;
    int32_t* h_sn = h_slot_n_ + n_off;
    int32_t* h_sb = h_slot_blks_ + l_off;

    // 1. Copy THIS layer's Quest logical block lists [2][512] + counts [2] -> pinned host (skipped if already synced!)
    if (!req_already_copied) {
        auto ts0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cudaMemcpyAsync(h_rn, d_req_n_blks_qi,   (size_t)kNKV * sizeof(int32_t),       cudaMemcpyDeviceToHost, compute_stream);
        cudaMemcpyAsync(h_rb, d_req_blk_list_qi, (size_t)kNKV * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
        cudaStreamSynchronize(compute_stream);
        if (perf_stats_on_) stat_sync_st_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }

    auto tl0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint64_t page_pin_tick = ++tick_;
    int32_t* req_h[2];
    int n_h[2];
    int32_t dense_tmp[2][512];
    for (int kvh = 0; kvh < kNKV; ++kvh) {
        int n = h_rn[kvh];
        if (n < 0) {
            n = std::min(full_blks, 512);
            for (int i = 0; i < n; ++i) dense_tmp[kvh][i] = i;
            req_h[kvh] = dense_tmp[kvh];
        } else {
            n = std::min(n, 512);
            req_h[kvh] = h_rb + (size_t)kvh * 512;
        }
        n_h[kvh] = n;
        h_sn[kvh] = n;
    }

    // Pass A: Pin all distant blocks ALREADY cached in GPU LRU so Pass B NEVER evicts a block needed by this layer!
    int max_miss_blk = -1;
    for (int kvh = 0; kvh < kNKV; ++kvh) {
        const int32_t* bl = req_h[kvh];
        const int n = n_h[kvh];
        for (int i = 0; i < n; ++i) {
            const int b = bl[i];
            if (b < kSinkBlks || b >= local_lo) continue;
            const int16_t s = slot_of_blk_[qi][b];
            if (s >= kDistStart) lru_tick_[qi][s] = page_pin_tick;
            else if (b > max_miss_blk) max_miss_blk = b;
        }
    }

    // v18 Pillar III-A: O(pool_blks) single-pass unpinned victim collector (30x faster than O(misses * pool_blks)!)
    int page_hits = 0, page_misses = 0;
    struct MissPair { int vic; int blk; };
    MissPair misses[768];
    int n_miss_pairs = 0;
    struct UnpSlot { uint64_t tick; int slot; };
    UnpSlot unp[1024];
    int n_unp = 0;
    int unp_idx = 0;
    if (max_miss_blk >= 0) {
        const int cap_unp = std::min(pool_blks_ - kDistStart, 1024);
        for (int c = 0; c < cap_unp; ++c) {
            const int cand = kDistStart + c;
            const uint64_t t = lru_tick_[qi][cand];
            if (t < page_pin_tick) unp[n_unp++] = {t, cand};
        }
        // Sort unpinned slots by oldest tick (<= 640 elems -> ~2 us, exact LRU order!)
        std::sort(unp, unp + n_unp, [](const UnpSlot& a, const UnpSlot& b) {
            return (a.tick != b.tick) ? (a.tick < b.tick) : (a.slot < b.slot);
        });
    }

    // Pass B: Resolve every block to its GPU Pool slot & record misses for coalesced burst H2D DMA!
    for (int kvh = 0; kvh < kNKV; ++kvh) {
        const int32_t* bl = req_h[kvh];
        int32_t* sl_out = h_sb + (size_t)kvh * 512;
        const int n = n_h[kvh];
        for (int i = 0; i < n; ++i) {
            const int b = bl[i];
            if (b < kSinkBlks) {
                sl_out[i] = b;
                page_hits++;
                continue;
            }
            if (b >= local_lo) {
                sl_out[i] = local_slot(b);
                page_hits++;
                continue;
            }
            int16_t s = slot_of_blk_[qi][b];
            if (s >= kDistStart) {
                lru_tick_[qi][s] = page_pin_tick;
                sl_out[i] = s;
                page_hits++;
            } else {
                const int vic = (unp_idx < n_unp) ? unp[unp_idx++].slot : kDistStart;
                const int old_b = blk_of_slot_[qi][vic];
                if (old_b >= 0 && old_b < kMaxBlocks && slot_of_blk_[qi][old_b] == vic) {
                    slot_of_blk_[qi][old_b] = -1;
                }
                blk_of_slot_[qi][vic] = b;
                slot_of_blk_[qi][b]   = (int16_t)vic;
                lru_tick_[qi][vic]    = page_pin_tick;
                sl_out[i]             = vic;
                if (n_miss_pairs < 768) misses[n_miss_pairs++] = {vic, b};
                page_misses++;
            }
        }
    }
    if (perf_stats_on_) stat_lru_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

    // v18 Pillar III-A: Zero-Bubble Per-Layer D2H Sync Guard!
    // ONLY sync ev_flush_layer_[qi] if a requested missed block was in-flight in THAT layer's D2H flush!
    if (n_miss_pairs > 0 && flush_layer_armed_[qi]) {
        if (cudaEventQuery(ev_flush_layer_[qi]) == cudaSuccess) {
            flush_layer_armed_[qi] = false;
            flush_layer_lo_[qi] = kMaxBlocks;
        } else if (max_miss_blk >= flush_layer_lo_[qi]) {
            auto td0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cudaEventSynchronize(ev_flush_layer_[qi]);
            flush_layer_armed_[qi] = false;
            flush_layer_lo_[qi] = kMaxBlocks;
            stat_flush_syncs_++;
            if (perf_stats_on_) stat_sync_dma_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        }
    }

    // v18 Pillar III-B: Double-Buffered 32-Block Micro-Batch H2D + Two-Half GPU Staging!
    // Overlaps 100% of CPU memcpy (batch k+1) with PCIe 3.0 x16 H2D + GPU Scatter (batch k)!
    auto tp0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    constexpr size_t kBlkTotalBytes = 2 * (kQsBlkBytes + kMetaBlkBytes); // 69,632 B
    const size_t half_stage_bytes = (gpu_stage_bytes / 2) & ~255ULL;
    const int half_batch_cap = (d_gpu_stage && half_stage_bytes >= kBlkTotalBytes + 2048)
                                 ? std::min(kChunkBlks - 1, (int)((half_stage_bytes - 2048) / kBlkTotalBytes))
                                 : 0;
    if (n_miss_pairs > 0 && half_batch_cap >= 16) {
        const int micro_batch = std::min(32, half_batch_cap);
        int mi = 0;
        int stage_buf = 0;
        uint8_t* dst_halves[2] = {
            static_cast<uint8_t*>(d_gpu_stage),
            static_cast<uint8_t*>(d_gpu_stage) + half_stage_bytes
        };
        while (mi < n_miss_pairs) {
            const int batch = std::min(micro_batch, n_miss_pairs - mi);
            cudaEventSynchronize(ev_dma_[stage_buf]);
            uint8_t* st = h_stage_[stage_buf];
            const size_t qs_bytes   = (size_t)batch * kQsBlkBytes;
            const size_t meta_bytes = (size_t)batch * kMetaBlkBytes;
            uint8_t* d_kqs   = st;
            uint8_t* d_kmeta = d_kqs   + qs_bytes;
            uint8_t* d_vqs   = d_kmeta + meta_bytes;
            uint8_t* d_vmeta = d_vqs   + qs_bytes;
            int32_t* h_vics  = reinterpret_cast<int32_t*>(d_vmeta + meta_bytes);
            for (int r = 0; r < batch; ++r) {
                const int b = misses[mi + r].blk;
                h_vics[r]   = misses[mi + r].vic;
                const int c_idx = b >> 8;
                const int c_off = b & 255;
                HostChunk* hc = (c_idx >= 0 && c_idx < kMaxChunks) ? &chunks_[qi][c_idx] : nullptr;
                if (!hc || !hc->ptr) continue;
                std::memcpy(d_kqs   + (size_t)r * kQsBlkBytes,   hc->ptr + kOffKQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
                std::memcpy(d_kmeta + (size_t)r * kMetaBlkBytes, hc->ptr + kOffKMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
                std::memcpy(d_vqs   + (size_t)r * kQsBlkBytes,   hc->ptr + kOffVQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
                std::memcpy(d_vmeta + (size_t)r * kMetaBlkBytes, hc->ptr + kOffVMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
            }
            const size_t vic_off   = 2 * (qs_bytes + meta_bytes);
            const size_t tot_bytes = vic_off + (size_t)batch * sizeof(int32_t);
            uint8_t* dst_stage = dst_halves[stage_buf];
            cudaMemcpyAsync(dst_stage, st, tot_bytes, cudaMemcpyHostToDevice, s_dma_);
            op_tiered_scatter_kv_blocks(dst_stage, reinterpret_cast<const int32_t*>(dst_stage + vic_off),
                                        batch, d_qsa_k_[qi], d_qsa_v_[qi], gpu_meta_off_, s_dma_);
            record_dma_event(stage_buf);
            stat_dma_bytes_ += 2 * (qs_bytes + meta_bytes);
            stage_buf ^= 1;
            mi += batch;
        }
    } else if (n_miss_pairs > 0) {
        std::sort(misses, misses + n_miss_pairs, [](const MissPair& a, const MissPair& b) { return a.vic < b.vic; });
        uint8_t* dk = static_cast<uint8_t*>(d_qsa_k_[qi]);
        uint8_t* dv = static_cast<uint8_t*>(d_qsa_v_[qi]);
        int mi = 0;
        int stage_buf = 0;
        while (mi < n_miss_pairs) {
            int run = 1;
            while (mi + run < n_miss_pairs && run < kChunkBlks &&
                   misses[mi + run].vic == misses[mi].vic + run) {
                ++run;
            }
            if (run == 1) {
                const int b = misses[mi].blk;
                const int c_idx = b >> 8;
                if (c_idx >= 0 && c_idx < kMaxChunks && chunks_[qi][c_idx].ptr && chunks_[qi][c_idx].pinned) {
                    copy_blk_h2d_locked(qi, b, misses[mi].vic);
                    mi += 1;
                    continue;
                }
            }
            // Pack run [mi .. mi+run) into double-buffered pinned h_stage_[stage_buf] -> ONE 4-DMA burst!
            cudaEventSynchronize(ev_dma_[stage_buf]);
            uint8_t* st = h_stage_[stage_buf];
            uint8_t* d_kqs   = st + kOffKQs;
            uint8_t* d_kmeta = st + kOffKMeta;
            uint8_t* d_vqs   = st + kOffVQs;
            uint8_t* d_vmeta = st + kOffVMeta;
            for (int r = 0; r < run; ++r) {
                const int b = misses[mi + r].blk;
                const int c_idx = b >> 8;
                const int c_off = b & 255;
                HostChunk* hc = (c_idx >= 0 && c_idx < kMaxChunks) ? &chunks_[qi][c_idx] : nullptr;
                if (!hc || !hc->ptr) continue;
                std::memcpy(d_kqs   + (size_t)r * kQsBlkBytes,   hc->ptr + kOffKQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
                std::memcpy(d_kmeta + (size_t)r * kMetaBlkBytes, hc->ptr + kOffKMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
                std::memcpy(d_vqs   + (size_t)r * kQsBlkBytes,   hc->ptr + kOffVQs   + (size_t)c_off * kQsBlkBytes,   kQsBlkBytes);
                std::memcpy(d_vmeta + (size_t)r * kMetaBlkBytes, hc->ptr + kOffVMeta + (size_t)c_off * kMetaBlkBytes, kMetaBlkBytes);
            }
            const int dst_slot = misses[mi].vic;
            const size_t qs_bytes     = (size_t)run * kQsBlkBytes;
            const size_t meta_bytes   = (size_t)run * kMetaBlkBytes;
            const size_t dst_qs_off   = (size_t)dst_slot * kQsBlkBytes;
            const size_t dst_meta_off = gpu_meta_off_ + (size_t)dst_slot * kMetaBlkBytes;
            cudaMemcpyAsync(dk + dst_qs_off,   d_kqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
            cudaMemcpyAsync(dk + dst_meta_off, d_kmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
            cudaMemcpyAsync(dv + dst_qs_off,   d_vqs,   qs_bytes,   cudaMemcpyHostToDevice, s_dma_);
            cudaMemcpyAsync(dv + dst_meta_off, d_vmeta, meta_bytes, cudaMemcpyHostToDevice, s_dma_);
            record_dma_event(stage_buf);
            stat_dma_bytes_ += 2 * (qs_bytes + meta_bytes);
            stage_buf ^= 1;
            mi += run;
        }
    }

    // 3. Upload resolved GPU slot lists + counts + updated GPU L2 slot_of_blk_ map on s_dma_!
    if (n_miss_pairs > 0 && d_slot_of_blk_ && h_slot_map_pin_) {
        int16_t* h_map_qi = h_slot_map_pin_ + (size_t)qi * max_blks_;
        std::memcpy(h_map_qi, slot_of_blk_[qi].data(), (size_t)max_blks_ * sizeof(int16_t));
        cudaMemcpyAsync(d_slot_of_blk_ + (size_t)qi * max_blks_, h_map_qi,
                        (size_t)max_blks_ * sizeof(int16_t), cudaMemcpyHostToDevice, s_dma_);
    }
    cudaMemcpyAsync(d_slot_list_qi,   h_sb, (size_t)kNKV * 512 * sizeof(int32_t), cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(d_slot_n_blks_qi, h_sn, (size_t)kNKV * sizeof(int32_t),       cudaMemcpyHostToDevice, s_dma_);
    cudaEventRecord(ev_resolve_done_, s_dma_);
    cudaStreamWaitEvent(compute_stream, ev_resolve_done_, 0);
    if (perf_stats_on_) stat_pack_h2d_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    stat_hits_   += (uint64_t)page_hits;
    stat_misses_ += (uint64_t)page_misses;
    if (out_misses) *out_misses = page_misses;
    if (out_hits)   *out_hits   = page_hits;
    return true;
}

bool TieredKvManager::finish_gpu_try_resolve(int qi, int pos0,
                                             const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                                             int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                                             cudaStream_t compute_stream, int local_ring_keep,
                                             void* d_gpu_stage, size_t gpu_stage_bytes,
                                             bool req_already_copied) {
    auto ts0 = perf_stats_on_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    cudaStreamSynchronize(compute_stream);
    if (perf_stats_on_) {
        stat_sync_st_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        stat_resolve_calls_++;
    }
    if (*h_miss_cnt_ == 0) {
        if (perf_stats_on_) stat_zero_miss_calls_++;
        return true; // 100% GPU L2 HIT! Zero 4KB D2H, zero CPU LRU, zero DMA, zero 4KB H2D!
    }
    return resolve_decode_layer(qi, pos0, d_req_blk_list_qi, d_req_n_blks_qi,
                                d_slot_list_qi, d_slot_n_blks_qi, compute_stream,
                                nullptr, nullptr, local_ring_keep,
                                d_gpu_stage, gpu_stage_bytes, req_already_copied);
}

bool TieredKvManager::resolve_decode_page(int pos0,
                                          const int32_t* d_req_blk_list, const int32_t* d_req_n_blks,
                                          int32_t* d_slot_list, int32_t* d_slot_n_blks,
                                          cudaStream_t compute_stream,
                                          int* out_misses, int* out_hits) {
    if (!ready_) return false;
    const int full_blks = std::min(pos0 >> 6, max_blks_);
    const int local_lo  = std::max(kSinkBlks, full_blks - 32);

    // 1. Copy GPU Quest logical block lists [10][2][512] + counts [10][2] -> pinned host (~40 KB, < 4 us!)
    cudaMemcpyAsync(h_req_n_,    d_req_n_blks,   (size_t)kNLayers * kNKV * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
    cudaMemcpyAsync(h_req_blks_, d_req_blk_list, (size_t)kNLayers * kNKV * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
    cudaStreamSynchronize(compute_stream);

    // Ensure any previous D2H flush to Host RAM is complete before reading back missed blocks!
    cudaStreamSynchronize(s_dma_);

    int page_hits = 0, page_misses = 0;

    // 2. Per-layer O(1) Sink / Local-Ring / Distant-LRU resolution + miss-only async H2D DMA!
    for (int qi = 0; qi < kNLayers; ++qi) {
        const uint64_t page_pin_tick = ++tick_;

        // First expand any dense head (n_req < 0) into explicit logical blocks 0..full_blks-1
        int32_t* req_h[2];
        int n_h[2];
        int32_t dense_tmp[2][512];
        for (int kvh = 0; kvh < kNKV; ++kvh) {
            const int idx = qi * kNKV + kvh;
            int n = h_req_n_[idx];
            if (n < 0) {
                n = std::min(full_blks, 512);
                for (int i = 0; i < n; ++i) dense_tmp[kvh][i] = i;
                req_h[kvh] = dense_tmp[kvh];
            } else {
                n = std::min(n, 512);
                req_h[kvh] = h_req_blks_ + (size_t)idx * 512;
            }
            n_h[kvh] = n;
            h_slot_n_[idx] = n;
        }

        // Pass A: Pin all distant blocks ALREADY resident in GPU LRU cache so Pass B NEVER evicts them!
        for (int kvh = 0; kvh < kNKV; ++kvh) {
            const int32_t* bl = req_h[kvh];
            const int n = n_h[kvh];
            for (int i = 0; i < n; ++i) {
                const int b = bl[i];
                if (b < kSinkBlks || b >= local_lo) continue;
                const int16_t s = slot_of_blk_[qi][b];
                if (s >= kDistStart) {
                    lru_tick_[qi][s] = page_pin_tick;
                }
            }
        }

        // Pass B: Resolve every requested block to its GPU Pool slot & issue async H2D DMA on misses!
        for (int kvh = 0; kvh < kNKV; ++kvh) {
            const int idx = qi * kNKV + kvh;
            const int32_t* bl = req_h[kvh];
            int32_t* sl_out = h_slot_blks_ + (size_t)idx * 512;
            const int n = n_h[kvh];
            for (int i = 0; i < n; ++i) {
                const int b = bl[i];
                if (b < kSinkBlks) {
                    sl_out[i] = b;
                    page_hits++;
                    continue;
                }
                if (b >= local_lo) {
                    sl_out[i] = local_slot(b);
                    page_hits++;
                    continue;
                }
                int16_t s = slot_of_blk_[qi][b];
                if (s >= kDistStart) {
                    lru_tick_[qi][s] = page_pin_tick;
                    sl_out[i] = s;
                    page_hits++;
                } else {
                    // Find oldest unpinned distant slot (free slot has lru_tick == 0 -> picked first!)
                    int vic = -1;
                    uint64_t best_t = UINT64_MAX;
                    for (int cand = kDistStart; cand < pool_blks_; ++cand) {
                        const uint64_t t = lru_tick_[qi][cand];
                        if (t < page_pin_tick && t < best_t) {
                            best_t = t;
                            vic = cand;
                            if (t == 0) break;
                        }
                    }
                    if (vic < 0) vic = kDistStart; // unreachable when sum(unique_dist) <= dist_cap
                    const int old_b = blk_of_slot_[qi][vic];
                    if (old_b >= 0 && old_b < kMaxBlocks && slot_of_blk_[qi][old_b] == vic) {
                        slot_of_blk_[qi][old_b] = -1;
                    }
                    blk_of_slot_[qi][vic] = b;
                    slot_of_blk_[qi][b]   = (int16_t)vic;
                    lru_tick_[qi][vic]    = page_pin_tick;
                    sl_out[i]             = vic;
                    copy_blk_h2d_locked(qi, b, vic);
                    page_misses++;
                }
            }
        }
    }

    // 3. Upload resolved GPU slot lists + counts on s_dma_, then chain s_dma_ -> compute_stream via event!
    cudaMemcpyAsync(d_slot_list,   h_slot_blks_, (size_t)kNLayers * kNKV * 512 * sizeof(int32_t), cudaMemcpyHostToDevice, s_dma_);
    cudaMemcpyAsync(d_slot_n_blks, h_slot_n_,    (size_t)kNLayers * kNKV * sizeof(int32_t),       cudaMemcpyHostToDevice, s_dma_);
    record_dma_event(0);
    wait_dma_on_compute(0, compute_stream);

    stat_hits_   += (uint64_t)page_hits;
    stat_misses_ += (uint64_t)page_misses;
    if (out_misses) *out_misses = page_misses;
    if (out_hits)   *out_hits   = page_hits;
    return true;
}

} // namespace q4sm75
