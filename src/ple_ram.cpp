#include "ple_ram.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define Q4_PLE_PREFETCH(p) _mm_prefetch((const char*)(p), _MM_HINT_T0)
#else
#define Q4_PLE_PREFETCH(p) __builtin_prefetch((const void*)(p), 0, 3)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

namespace q4sm75 {

struct PleRamTable::WorkerPool {
    static constexpr int kWorkers = 3; // 3 workers + calling thread = 4 P-cores!
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    uint64_t gen = 0;
    int pending = 0;
    bool stop = false;

    const uint8_t* data_ptr = nullptr;
    size_t row_bytes = 72;
    int head_dim = 128;
    const uint32_t* ids = nullptr;
    float* out_f32 = nullptr;
    int total = 0;

    static void run_slice(const uint8_t* dp, size_t rb, int hd,
                          const uint32_t* ids_p, float* out_p, int i0, int i1);

    WorkerPool() {
        threads.reserve(kWorkers);
        for (int w = 0; w < kWorkers; ++w) {
            threads.emplace_back([this, w]() {
                uint64_t my_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    const uint8_t* dp = data_ptr;
                    const size_t rb = row_bytes;
                    const int hd = head_dim;
                    const uint32_t* idp = ids;
                    float* op = out_f32;
                    const int tot = total;
                    lk.unlock();

                    const int npart = kWorkers + 1;
                    const int s0 = (int)(((int64_t)tot * (w + 1)) / npart);
                    const int s1 = (int)(((int64_t)tot * (w + 2)) / npart);
                    if (s0 < s1) run_slice(dp, rb, hd, idp, op, s0, s1);

                    lk.lock();
                    if (--pending == 0) cv_done.notify_one();
                }
            });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_go.notify_all();
        for (auto& th : threads) if (th.joinable()) th.join();
    }

    void dispatch(const uint8_t* dp, size_t rb, int hd, const uint32_t* idp, float* op, int tot) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            data_ptr = dp;
            row_bytes = rb;
            head_dim = hd;
            ids = idp;
            out_f32 = op;
            total = tot;
            pending = kWorkers;
            ++gen;
        }
        cv_go.notify_all();
        const int npart = kWorkers + 1;
        const int s1 = (int)((int64_t)tot / npart);
        if (s1 > 0) run_slice(dp, rb, hd, idp, op, 0, s1);
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return pending == 0; });
    }
};

PleRamTable::~PleRamTable() {
    close();
    delete pool_;
    pool_ = nullptr;
}

void PleRamTable::close() {
#ifdef _WIN32
    if (ram_buf_) {
        VirtualFree(ram_buf_, 0, MEM_RELEASE);
        ram_buf_ = nullptr;
    }
    if (map_base_) {
        UnmapViewOfFile(map_base_);
        map_base_ = nullptr;
    }
    if (win_map_) {
        CloseHandle((HANDLE)win_map_);
        win_map_ = nullptr;
    }
    if (win_file_) {
        CloseHandle((HANDLE)win_file_);
        win_file_ = nullptr;
    }
#else
    if (ram_buf_) {
        ::munmap(ram_buf_, table_bytes_);
        ram_buf_ = nullptr;
    }
    if (map_base_) {
        ::munmap((void*)map_base_, map_size_);
        map_base_ = nullptr;
        map_size_ = 0;
    }
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    data_ptr_ = nullptr;
}

bool PleRamTable::init(const GgufFile& trunk, const std::string& ple_gguf_path, bool ram_resident, std::string& err) {
    close();

    // 1. Read PLE hash constants from trunk GGUF KV
    if (auto* kv = trunk.find_kv("qwen4exp.ple.eos_token_id")) cfg_.eos_token_id = (int32_t)kv->i64;
    if (auto* kv = trunk.find_kv("qwen4exp.embedding_length_per_layer_input")) cfg_.head_dim = (int)kv->i64;
    if (auto* kv = trunk.find_kv("qwen4exp.ple.layer_multipliers")) {
        if (kv->u64_arr.size() >= 3)
            for (int i = 0; i < 3; ++i) cfg_.mult[i] = kv->u64_arr[i];
    }
    if (auto* kv = trunk.find_kv("qwen4exp.ple.head_vocab_sizes")) {
        if (kv->u64_arr.size() >= 16)
            for (int i = 0; i < 16; ++i) cfg_.vocab[i] = kv->u64_arr[i];
    }
    if (auto* kv = trunk.find_kv("qwen4exp.ple.head_offsets")) {
        if (kv->u64_arr.size() >= 16)
            for (int i = 0; i < 16; ++i) cfg_.offset[i] = kv->u64_arr[i];
    }
    if (cfg_.vocab[0] == 0) {
        err = "Missing qwen4exp.ple.head_vocab_sizes in trunk GGUF";
        return false;
    }

    // 2. Parse PLE GGUF header to find per_layer_token_embd.weight offset & shape
    GgufFile pf;
    if (!pf.open(ple_gguf_path, err)) return false;
    const GgufTensor* pt = pf.find_tensor("per_layer_token_embd.weight");
    if (!pt) { err = "per_layer_token_embd.weight not found in " + ple_gguf_path; return false; }
    if (pt->type != GGML_IQ4_NL) { err = "Expected IQ4_NL for per_layer_token_embd.weight"; return false; }
    if ((int)pt->dims[0] != cfg_.head_dim) {
        err = "PLE head_dim mismatch: tensor=" + std::to_string(pt->dims[0]) + " kv=" + std::to_string(cfg_.head_dim);
        return false;
    }
    total_rows_ = pt->dims[1];
    row_bytes_ = (size_t)(cfg_.head_dim / 32) * 18;
    table_bytes_ = (size_t)total_rows_ * row_bytes_;
    uint64_t data_off = pf.data_offset() + pt->offset;
    pf.close();

    // Check available physical RAM
    double avail_gib = 0.0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    avail_gib = (double)ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
#else
    {
        std::ifstream mf("/proc/meminfo");
        std::string line;
        while (std::getline(mf, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                uint64_t kb = 0;
                if (iss >> kb) avail_gib = (double)kb / (1024.0 * 1024.0);
                break;
            }
        }
        if (avail_gib <= 0.0) {
            long pages = sysconf(_SC_AVPHYS_PAGES);
            long ps    = sysconf(_SC_PAGESIZE);
            if (pages > 0 && ps > 0) avail_gib = (double)pages * (double)ps / (1024.0 * 1024.0 * 1024.0);
        }
    }
#endif
    double need_gib  = (double)table_bytes_ / (1024.0 * 1024.0 * 1024.0);

    auto t0 = std::chrono::steady_clock::now();
    // Require at least 0.8 GiB safety cushion after loading into RAM
    if (ram_resident && avail_gib >= need_gib + 0.8) {
#ifdef _WIN32
        ram_buf_ = (uint8_t*)VirtualAlloc(nullptr, table_bytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (ram_buf_) {
            // Multi-threaded parallel sequential read from NVMe into RAM (saturates NVMe @ 2-3.5 GB/s!)
            HANDLE hf = CreateFileA(ple_gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (hf == INVALID_HANDLE_VALUE) {
                err = "Cannot reopen PLE file for RAM load";
                close();
                return false;
            }
            const int nthreads = 4;
            std::vector<std::thread> threads;
            std::atomic<bool> ok{true};
            size_t chunk_per_t = (table_bytes_ + nthreads - 1) / nthreads;
            for (int ti = 0; ti < nthreads; ++ti) {
                size_t start = (size_t)ti * chunk_per_t;
                size_t end = std::min(table_bytes_, start + chunk_per_t);
                if (start >= end) continue;
                threads.emplace_back([&, start, end]() {
                    size_t pos = start;
                    while (pos < end && ok.load(std::memory_order_relaxed)) {
                        DWORD req = (DWORD)std::min<size_t>(end - pos, 32ULL * 1024 * 1024);
                        OVERLAPPED ov{};
                        uint64_t foff = data_off + pos;
                        ov.Offset = (DWORD)(foff & 0xFFFFFFFFull);
                        ov.OffsetHigh = (DWORD)(foff >> 32);
                        DWORD got = 0;
                        if (!ReadFile(hf, ram_buf_ + pos, req, &got, &ov) || got != req) {
                            ok.store(false);
                            return;
                        }
                        pos += req;
                    }
                });
            }
            for (auto& th : threads) th.join();
            CloseHandle(hf);
            if (!ok.load()) {
                err = "Failed reading PLE table into RAM";
                close();
                return false;
            }
            data_ptr_ = ram_buf_;
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[qwen4-sm75] PLE 100%% RAM-resident: %.2f GiB loaded in %.2f s (%.2f GB/s) — ZERO NVMe stalls!\n",
                         need_gib, secs, (table_bytes_ / 1e9) / std::max(secs, 1e-6));
            return true;
        }
#else
        void* buf = ::mmap(nullptr, table_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            ::madvise(buf, table_bytes_, MADV_HUGEPAGE);
#endif
            ram_buf_ = (uint8_t*)buf;
            int fd = ::open(ple_gguf_path.c_str(), O_RDONLY);
            if (fd < 0) {
                err = "Cannot reopen PLE file for RAM load";
                close();
                return false;
            }
            const int nthreads = 4;
            std::vector<std::thread> threads;
            std::atomic<bool> ok{true};
            size_t chunk_per_t = (table_bytes_ + nthreads - 1) / nthreads;
            for (int ti = 0; ti < nthreads; ++ti) {
                size_t start = (size_t)ti * chunk_per_t;
                size_t end = std::min(table_bytes_, start + chunk_per_t);
                if (start >= end) continue;
                threads.emplace_back([&, start, end]() {
                    size_t pos = start;
                    while (pos < end && ok.load(std::memory_order_relaxed)) {
                        size_t req = std::min<size_t>(end - pos, 32ULL * 1024 * 1024);
                        ssize_t got = ::pread(fd, ram_buf_ + pos, req, (off_t)(data_off + pos));
                        if (got < 0) {
                            if (errno == EINTR) continue;
                            ok.store(false);
                            return;
                        }
                        if (got == 0) { ok.store(false); return; }
                        pos += (size_t)got;
                    }
                });
            }
            for (auto& th : threads) th.join();
            ::close(fd);
            if (!ok.load()) {
                err = "Failed reading PLE table into RAM";
                close();
                return false;
            }
            data_ptr_ = ram_buf_;
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[qwen4-sm75] PLE 100%% RAM-resident: %.2f GiB loaded in %.2f s (%.2f GB/s) — ZERO NVMe stalls!\n",
                         need_gib, secs, (table_bytes_ / 1e9) / std::max(secs, 1e-6));
            return true;
        }
#endif
    }

    // Fallback: memory-mapped file (works even if user has < 11.5 GiB free RAM!)
#ifdef _WIN32
    HANDLE hf = CreateFileA(ple_gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "Failed opening PLE file for mmap"; return false; }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) { CloseHandle(hf); err = "CreateFileMapping failed for PLE"; return false; }
    void* mv = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!mv) { CloseHandle(hm); CloseHandle(hf); err = "MapViewOfFile failed for PLE"; return false; }
    win_file_ = hf;
    win_map_ = hm;
    map_base_ = (const uint8_t*)mv;
#else
    int fd = ::open(ple_gguf_path.c_str(), O_RDONLY);
    if (fd < 0) { err = "Failed opening PLE file for mmap"; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed for PLE"; return false; }
    size_t fsz = (size_t)st.st_size;
    void* mv = ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
    if (mv == MAP_FAILED) { ::close(fd); err = "mmap failed for PLE"; return false; }
    ::madvise(mv, fsz, MADV_RANDOM);
    posix_fd_ = fd;
    map_size_ = fsz;
    map_base_ = (const uint8_t*)mv;
#endif
    data_ptr_ = map_base_ + data_off;
    std::fprintf(stderr, "[qwen4-sm75] PLE mmap fallback (avail RAM %.2f GiB < need %.2f GiB)\n", avail_gib, need_gib + 0.8);
    return true;
}

void PleRamTable::hash_tokens(const int32_t* tokens, int n_tokens, const int32_t prev_ctx[2], uint32_t* row_ids_out) const {
    // Exact contract from strata/kernels/ngram.cpp:
    // prev_ctx[0] = t_{-2} (older), prev_ctx[1] = t_{-1} (newer), -1 if before start.
    // EOS propagates backward across predecessors (not cutting token's own position).
    std::vector<int32_t> hist(2 + n_tokens);
    hist[0] = prev_ctx[0];
    hist[1] = prev_ctx[1];
    for (int i = 0; i < n_tokens; ++i) hist[2 + i] = tokens[i];

    for (int i = 0; i < n_tokens; ++i) {
        const int p = 2 + i;
        int64_t ctx[3];
        ctx[0] = hist[p];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int32_t t = cut ? -1 : hist[p - s];
            cut = cut || (t < 0) || (t == cfg_.eos_token_id);
            ctx[s] = cut ? (int64_t)cfg_.eos_token_id : (int64_t)t;
        }
        uint64_t m2 = ((uint64_t)ctx[0] * cfg_.mult[0]) ^ ((uint64_t)ctx[1] * cfg_.mult[1]);
        uint64_t m3 = m2 ^ ((uint64_t)ctx[2] * cfg_.mult[2]);
        uint32_t* out = row_ids_out + (size_t)i * 16;
        for (int g = 0; g < 8; ++g) {
            out[g]     = (uint32_t)(m2 % cfg_.vocab[g] + cfg_.offset[g]);
            out[8 + g] = (uint32_t)(m3 % cfg_.vocab[8 + g] + cfg_.offset[8 + g]);
        }
    }
}

void PleRamTable::hash_tokens_tree(const int32_t* tokens, const int32_t* parent, int n_tokens,
                                   const int32_t prev_ctx[2], uint32_t* row_ids_out) const {
    if (!parent) { hash_tokens(tokens, n_tokens, prev_ctx, row_ids_out); return; }
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[3];
        ctx[0] = tokens[i];
        int cur = i;
        int hist_step = 0; // 0: inside tree, 1: prev_ctx[1], 2: prev_ctx[0]
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int32_t tok_s = -1;
            if (!cut) {
                if (hist_step == 0) {
                    cur = parent[cur];
                    if (cur >= 0) {
                        tok_s = tokens[cur];
                    } else {
                        hist_step = 1;
                        tok_s = prev_ctx[1];
                    }
                } else if (hist_step == 1) {
                    hist_step = 2;
                    tok_s = prev_ctx[0];
                }
            }
            cut = cut || (tok_s < 0) || (tok_s == cfg_.eos_token_id);
            ctx[s] = cut ? (int64_t)cfg_.eos_token_id : (int64_t)tok_s;
        }
        uint64_t m2 = ((uint64_t)ctx[0] * cfg_.mult[0]) ^ ((uint64_t)ctx[1] * cfg_.mult[1]);
        uint64_t m3 = m2 ^ ((uint64_t)ctx[2] * cfg_.mult[2]);
        uint32_t* out = row_ids_out + (size_t)i * 16;
        for (int g = 0; g < 8; ++g) {
            out[g]     = (uint32_t)(m2 % cfg_.vocab[g] + cfg_.offset[g]);
            out[8 + g] = (uint32_t)(m3 % cfg_.vocab[8 + g] + cfg_.offset[8 + g]);
        }
    }
}

static inline void dequant_iq4nl_128_fast(const uint8_t* row, float* out128) {
#if defined(__AVX2__)
    const __m128i lut = _mm_loadu_si128((const __m128i*)kIQ4NL);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = row + b * 18;
        float d = fp16_to_fp32(read_u16(blk));
        __m256 vd = _mm256_set1_ps(d);
        __m128i qs = _mm_loadu_si128((const __m128i*)(blk + 2));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
        float* o = out128 + b * 32;
        _mm256_storeu_ps(o + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(o + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(o + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(o + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
#else
    for (int b = 0; b < 4; ++b) {
        dequant_iq4_nl(row + b * 18, out128 + b * 32);
    }
#endif
}

void PleRamTable::gather(const int32_t* tokens, int n_tokens, const int32_t prev_ctx[2], float* out_f32) const {
    gather_tree(tokens, nullptr, n_tokens, prev_ctx, out_f32);
}

void PleRamTable::WorkerPool::run_slice(const uint8_t* dp, size_t rb, int hd,
                                        const uint32_t* ids_p, float* out_p, int i0, int i1) {
    // v16 Pillar II: Rolling +12 lookahead prefetch keeps ~24 cache lines in flight without overflowing MSHR!
    constexpr int kPrefDist = 12;
    const int pre_end = std::min(i1, i0 + kPrefDist);
    for (int i = i0; i < pre_end; ++i) {
        const char* p = (const char*)(dp + (size_t)ids_p[i] * rb);
        Q4_PLE_PREFETCH(p);
        Q4_PLE_PREFETCH(p + 64);
    }
    for (int i = i0; i < i1; ++i) {
        const int pi = i + kPrefDist;
        if (pi < i1) {
            const char* p = (const char*)(dp + (size_t)ids_p[pi] * rb);
            Q4_PLE_PREFETCH(p);
            Q4_PLE_PREFETCH(p + 64);
        }
        const uint8_t* row = dp + (size_t)ids_p[i] * rb;
        dequant_iq4nl_128_fast(row, out_p + (size_t)i * hd);
    }
}

void PleRamTable::gather_tree(const int32_t* tokens, const int32_t* parent, int n_tokens,
                              const int32_t prev_ctx[2], float* out_f32) const {
    uint32_t row_ids[16 * 32]; // stack fast path for up to 32 tokens
    std::vector<uint32_t> heap_ids;
    uint32_t* ids = row_ids;
    if (n_tokens > 32) {
        heap_ids.resize((size_t)n_tokens * 16);
        ids = heap_ids.data();
    }
    hash_tokens_tree(tokens, parent, n_tokens, prev_ctx, ids);

    const int total = n_tokens * 16;
    if (n_tokens >= 64) {
        if (!pool_) pool_ = new WorkerPool();
        pool_->dispatch(data_ptr_, row_bytes_, cfg_.head_dim, ids, out_f32, total);
    } else {
        WorkerPool::run_slice(data_ptr_, row_bytes_, cfg_.head_dim, ids, out_f32, 0, total);
    }
}

bool TokenEmbedRam::init(const GgufFile& trunk, std::string& err) {
    const GgufTensor* t = trunk.find_tensor("token_embd.weight");
    if (!t) { err = "token_embd.weight not found"; return false; }
    hidden_ = (int)t->dims[0];
    vocab_  = (int)t->dims[1];
    type_   = t->type;
    size_t nb = (size_t)t->nbytes();
    row_bytes_ = nb / (size_t)vocab_;
    buf_.resize(nb);
    if (!trunk.read_tensor(*t, buf_.data())) {
        err = "Failed reading token_embd.weight";
        return false;
    }
    return true;
}

void TokenEmbedRam::gather(const int32_t* tokens, int n_tokens, float* out_f32) const {
    for (int i = 0; i < n_tokens; ++i) {
        int id = tokens[i];
        if (id < 0 || id >= vocab_) id = 0;
        const uint8_t* row = buf_.data() + (size_t)id * row_bytes_;
        float* dst = out_f32 + (size_t)i * hidden_;
        if (type_ == GGML_Q5_K) {
            for (int sb = 0; sb < hidden_ / 256; ++sb) dequant_q5_K(row + (size_t)sb * 176, dst + sb * 256);
        } else if (type_ == GGML_Q8_0) {
            for (int b = 0; b < hidden_ / 32; ++b) dequant_q8_0(row + (size_t)b * 34, dst + b * 32);
        } else if (type_ == GGML_Q4_K) {
            for (int sb = 0; sb < hidden_ / 256; ++sb) dequant_q4_K(row + (size_t)sb * 144, dst + sb * 256);
        } else if (type_ == GGML_Q6_K) {
            for (int sb = 0; sb < hidden_ / 256; ++sb) dequant_q6_K(row + (size_t)sb * 210, dst + sb * 256);
        } else if (type_ == GGML_BF16) {
            const uint16_t* p = (const uint16_t*)row;
            for (int k = 0; k < hidden_; ++k) dst[k] = bf16_to_fp32(p[k]);
        } else if (type_ == GGML_F16) {
            const uint16_t* p = (const uint16_t*)row;
            for (int k = 0; k < hidden_; ++k) dst[k] = fp16_to_fp32(p[k]);
        } else if (type_ == GGML_F32) {
            std::memcpy(dst, row, (size_t)hidden_ * 4);
        }
    }
}

} // namespace q4sm75
