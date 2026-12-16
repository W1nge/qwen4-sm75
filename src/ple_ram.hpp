#pragma once

#include "gguf.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace q4sm75 {

struct PleConfig {
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int n_heads = 16;
    int head_dim = 128;      // 16 * 128 = 2048
    int32_t eos_token_id = 248044;
    uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    uint64_t vocab[16] = {};
    uint64_t offset[16] = {};
};

class PleRamTable {
public:
    PleRamTable() = default;
    ~PleRamTable();
    PleRamTable(const PleRamTable&) = delete;
    PleRamTable& operator=(const PleRamTable&) = delete;

    // Loads PLE metadata from trunk GGUF and loads 10.73 GiB IQ4_NL table from ple_gguf into RAM!
    // If ram_resident=true and enough RAM is available, reads entire table into VirtualAlloc RAM
    // (0 NVMe latency ever!). Otherwise falls back to mmap + PrefetchVirtualMemory.
    bool init(const GgufFile& trunk, const std::string& ple_gguf_path, bool ram_resident, std::string& err);
    void close();

    // Compute 16 row indices per token given prev_ctx[2] = {t_{p-2}, t_{p-1}} (oldest first, -1 if before start)
    void hash_tokens(const int32_t* tokens, int n_tokens, const int32_t prev_ctx[2], uint32_t* row_ids_out) const;
    void hash_tokens_tree(const int32_t* tokens, const int32_t* parent, int n_tokens,
                          const int32_t prev_ctx[2], uint32_t* row_ids_out) const;

    // Dequantize n_tokens * 16 rows directly into float out[n_tokens * 2048] (in ~1.5 us per token!)
    void gather(const int32_t* tokens, int n_tokens, const int32_t prev_ctx[2], float* out_f32) const;
    void gather_tree(const int32_t* tokens, const int32_t* parent, int n_tokens,
                     const int32_t prev_ctx[2], float* out_f32) const;

    const PleConfig& config() const { return cfg_; }
    bool is_ram_resident() const { return ram_buf_ != nullptr; }
    size_t table_bytes() const { return table_bytes_; }

private:
    PleConfig cfg_;
    uint64_t total_rows_ = 0;
    size_t row_bytes_ = 72; // (128 / 32) * 18
    size_t table_bytes_ = 0;

    // Either full VirtualAlloc/mmap RAM buffer OR memory-mapped view
    uint8_t* ram_buf_ = nullptr;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
#else
    int posix_fd_ = -1;
    size_t map_size_ = 0;
#endif
    const uint8_t* map_base_ = nullptr;
    const uint8_t* data_ptr_ = nullptr; // points to start of tensor data in RAM or mmap

    // v16 Pillar II: Lazy persistent P-core worker pool for large-T prefill PLE gather (0% idle CPU!)
    struct WorkerPool;
    mutable WorkerPool* pool_ = nullptr;
};

class TokenEmbedRam {
public:
    bool init(const GgufFile& trunk, std::string& err);
    // Dequantize n_tokens rows [n_tokens, 2048] from Q5_K/Q8_0/BF16/F16 in RAM (< 1 us!)
    void gather(const int32_t* tokens, int n_tokens, float* out_f32) const;
    int vocab_size() const { return vocab_; }
    int hidden_size() const { return hidden_; }
    size_t bytes() const { return buf_.size(); }

private:
    int vocab_ = 0;
    int hidden_ = 0;
    uint32_t type_ = 0;
    size_t row_bytes_ = 0;
    std::vector<uint8_t> buf_;
};

} // namespace q4sm75
