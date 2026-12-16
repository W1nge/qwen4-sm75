#include "gguf.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <fstream>

namespace q4sm75 {

uint64_t GgufTensor::nbytes() const {
    uint64_t ne = num_elements();
    switch (type) {
        case GGML_F32:     return ne * 4;
        case GGML_F16:     return ne * 2;
        case GGML_BF16:    return ne * 2;
        case GGML_Q4_0:    return (ne / 32) * 18;
        case GGML_Q8_0:    return (ne / 32) * 34;
        case GGML_Q4_K:    return (ne / 256) * 144;
        case GGML_Q5_K:    return (ne / 256) * 176;
        case GGML_Q6_K:    return (ne / 256) * 210;
        case GGML_IQ3_XXS: return (ne / 256) * 98;
        case GGML_IQ4_NL:  return (ne / 32) * 18;
        case GGML_IQ4_XS:  return (ne / 256) * 136;
        default:           throw std::runtime_error("Unsupported GGML type " + std::to_string(type));
    }
}

GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
#ifdef _WIN32
    if (win_handle_) {
        CloseHandle((HANDLE)win_handle_);
        win_handle_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    tensors_.clear();
    tensor_map_.clear();
    kv_map_.clear();
}

bool GgufFile::read_at(uint64_t file_offset, void* dst, size_t nbytes) const {
    uint8_t* out = (uint8_t*)dst;
    size_t left = nbytes;
    uint64_t off = file_offset;
#ifdef _WIN32
    if (!win_handle_) return false;
    while (left > 0) {
        // Windows ReadFile max chunk ~1 GiB safely (use 64 MiB chunks)
        DWORD chunk = (DWORD)std::min<size_t>(left, 64ULL * 1024 * 1024);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!ReadFile((HANDLE)win_handle_, out, chunk, &got, &ov) || got != chunk) {
            return false;
        }
        out += chunk;
        off += chunk;
        left -= chunk;
    }
#else
    if (posix_fd_ < 0) return false;
    while (left > 0) {
        size_t chunk = std::min<size_t>(left, 64ULL * 1024 * 1024);
        ssize_t got = ::pread(posix_fd_, out, chunk, (off_t)off);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        out += (size_t)got;
        off += (uint64_t)got;
        left -= (size_t)got;
    }
#endif
    return true;
}

namespace {
struct BufReader {
    const uint8_t* p;
    size_t len;
    size_t pos = 0;
    void need(size_t n) {
        if (pos + n > len) throw std::runtime_error("GGUF header truncated");
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        need((size_t)n);
        std::string s((const char*)(p + pos), (size_t)n);
        pos += (size_t)n;
        return s;
    }
    void skip_scalar(uint32_t t, GgufKV* out = nullptr) {
        switch (t) {
            case 0: { auto v = read<uint8_t>();  if (out) { out->u64 = v; out->i64 = v; } break; }
            case 1: { auto v = read<int8_t>();   if (out) { out->i64 = v; out->u64 = (uint64_t)v; } break; }
            case 2: { auto v = read<uint16_t>(); if (out) { out->u64 = v; out->i64 = v; } break; }
            case 3: { auto v = read<int16_t>();  if (out) { out->i64 = v; out->u64 = (uint64_t)v; } break; }
            case 4: { auto v = read<uint32_t>(); if (out) { out->u64 = v; out->i64 = v; } break; }
            case 5: { auto v = read<int32_t>();  if (out) { out->i64 = v; out->u64 = (uint64_t)v; } break; }
            case 6: { auto v = read<float>();    if (out) { out->f64 = v; } break; }
            case 7: { auto v = read<uint8_t>();  if (out) { out->u64 = v; out->i64 = v; } break; }
            case 8: { auto s = read_str();       if (out) { out->str = std::move(s); } break; }
            case 10:{ auto v = read<uint64_t>(); if (out) { out->u64 = v; out->i64 = (int64_t)v; } break; }
            case 11:{ auto v = read<int64_t>();  if (out) { out->i64 = v; out->u64 = (uint64_t)v; } break; }
            case 12:{ auto v = read<double>();   if (out) { out->f64 = v; } break; }
            default: throw std::runtime_error("Unknown GGUF KV type " + std::to_string(t));
        }
    }
};
} // namespace

bool GgufFile::open(const std::string& path, std::string& err) {
    close();
    path_ = path;
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "Failed to open GGUF: " + path + " (GetLastError=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    win_handle_ = h;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) { err = "GetFileSizeEx failed"; close(); return false; }
    file_size_ = (uint64_t)sz.QuadPart;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open GGUF: " + path + " (errno=" + std::to_string(errno) + ")";
        return false;
    }
    posix_fd_ = fd;
    struct stat st{};
    if (::fstat(fd, &st) != 0) { err = "fstat failed"; close(); return false; }
    file_size_ = (uint64_t)st.st_size;
#endif

    // Read header buffer (grow if tokenizer metadata > 16 MB)
    size_t hdr_cap = (size_t)std::min<uint64_t>(file_size_, 64ULL * 1024 * 1024);
    std::vector<uint8_t> hdr(hdr_cap);
    if (!read_at(0, hdr.data(), hdr_cap)) { err = "Failed to read GGUF header"; close(); return false; }

    try {
        BufReader r{hdr.data(), hdr.size(), 0};
        char magic[4];
        for (int i = 0; i < 4; ++i) magic[i] = r.read<char>();
        if (std::memcmp(magic, "GGUF", 4) != 0) { err = "Bad GGUF magic"; close(); return false; }
        uint32_t ver = r.read<uint32_t>();
        if (ver < 2 || ver > 3) { err = "Unsupported GGUF version " + std::to_string(ver); close(); return false; }
        uint64_t n_tensors = r.read<uint64_t>();
        uint64_t n_kv = r.read<uint64_t>();
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = r.read_str();
            uint32_t vt = r.read<uint32_t>();
            bool keep = (key.rfind("tokenizer.", 0) != 0);
            GgufKV kv;
            kv.type = vt;
            if (vt == 9) {
                uint32_t at = r.read<uint32_t>();
                uint64_t alen = r.read<uint64_t>();
                for (uint64_t j = 0; j < alen; ++j) {
                    GgufKV elem;
                    r.skip_scalar(at, keep ? &elem : nullptr);
                    if (keep) {
                        if (at == 6 || at == 12) kv.f64_arr.push_back(elem.f64);
                        else if (at != 8) { kv.u64_arr.push_back(elem.u64); kv.i64_arr.push_back(elem.i64); }
                    }
                }
            } else {
                r.skip_scalar(vt, keep ? &kv : nullptr);
            }
            if (keep) {
                if (key == "general.alignment" && kv.u64 > 0) alignment = kv.u64;
                kv_map_[key] = std::move(kv);
            }
        }

        tensors_.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            t.name = r.read_str();
            t.n_dims = r.read<uint32_t>();
            for (uint32_t d = 0; d < t.n_dims && d < 4; ++d) t.dims[d] = r.read<uint64_t>();
            for (uint32_t d = 4; d < t.n_dims; ++d) (void)r.read<uint64_t>();
            t.type = r.read<uint32_t>();
            t.offset = r.read<uint64_t>();
            tensor_map_[t.name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }

        data_offset_ = ((uint64_t)r.pos + alignment - 1) & ~(alignment - 1);

        // Zero-copy virtual tensor slicing for standard published Unsloth/llama.cpp Qwen4 GGUF
        // (natively splits merged attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject along output rows!)
        auto kv_u64 = [&](const char* k, uint64_t def) -> uint64_t {
            auto it = kv_map_.find(k);
            if (it == kv_map_.end()) return def;
            return it->second.u64 ? it->second.u64 : (uint64_t)std::max<int64_t>(0, it->second.i64);
        };
        const uint64_t ssm_state = kv_u64("qwen4exp.ssm.state_size", 128);
        const uint64_t ssm_group = kv_u64("qwen4exp.ssm.group_count", 16);
        const uint64_t ssm_inner = kv_u64("qwen4exp.ssm.inner_size", 4096);
        const uint64_t hc_cnt    = kv_u64("qwen4exp.hyper_connection.count", 4);
        const uint64_t hc_lr     = kv_u64("qwen4exp.hyper_connection.low_rank", 256);
        const uint64_t qkv_w     = 2 * ssm_state * ssm_group + ssm_inner;
        const uint64_t gate_w    = ssm_inner;
        const uint64_t beta_w    = (ssm_state > 0) ? (ssm_inner / ssm_state) : 32;

        auto maybe_split_2 = [&](const std::string& src_name,
                                 const std::string& dst0, uint64_t rows0,
                                 const std::string& dst1, uint64_t rows1) {
            if (tensor_map_.count(dst0) || tensor_map_.count(dst1)) return;
            auto it = tensor_map_.find(src_name);
            if (it == tensor_map_.end()) return;
            GgufTensor src = tensors_[it->second]; // copy before push_back!
            if (src.n_dims < 2 || src.dims[1] != rows0 + rows1) return;
            const uint64_t tot_bytes = src.nbytes();
            const uint64_t row_bytes = tot_bytes / src.dims[1];
            GgufTensor t0 = src;
            t0.name = dst0; t0.dims[1] = rows0; t0.offset = src.offset;
            GgufTensor t1 = src;
            t1.name = dst1; t1.dims[1] = rows1; t1.offset = src.offset + rows0 * row_bytes;
            tensor_map_[dst0] = tensors_.size(); tensors_.push_back(std::move(t0));
            tensor_map_[dst1] = tensors_.size(); tensors_.push_back(std::move(t1));
        };
        for (int l = 0; l < 64; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            maybe_split_2(b + "attn_qkv_gate.weight",      b + "attn_qkv.weight",      qkv_w,  b + "attn_gate.weight",   gate_w);
            maybe_split_2(b + "ssm_beta_alpha.weight",     b + "ssm_beta.weight",      beta_w, b + "ssm_alpha.weight",   beta_w);
            maybe_split_2(b + "hc_attn_down_inject.weight",b + "hc_attn_down.weight",  hc_lr,  b + "hc_attn_inject.weight", hc_cnt);
            maybe_split_2(b + "hc_ffn_down_inject.weight", b + "hc_ffn_down.weight",   hc_lr,  b + "hc_ffn_inject.weight",  hc_cnt);
        }
    } catch (const std::exception& e) {
        err = std::string("GGUF parse error: ") + e.what();
        close();
        return false;
    }
    return true;
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensor_map_.find(name);
    return it == tensor_map_.end() ? nullptr : &tensors_[it->second];
}

const GgufKV* GgufFile::find_kv(const std::string& key) const {
    auto it = kv_map_.find(key);
    return it == kv_map_.end() ? nullptr : &kv_map_.at(key);
}

} // namespace q4sm75
