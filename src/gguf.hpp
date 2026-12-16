#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>

namespace q4sm75 {

// GGML tensor types present in Qwen4-35B-A3B GGUF files
enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q8_0    = 8,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ3_XXS = 18,
    GGML_IQ4_NL  = 20,
    GGML_IQ4_XS  = 23,
    GGML_BF16    = 30,
};

struct GgufTensor {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_offset

    uint64_t num_elements() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= dims[i];
        return n;
    }
    uint64_t nbytes() const;
};

struct GgufKV {
    uint32_t type = 0;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    std::string str;
    std::vector<uint64_t> u64_arr;
    std::vector<int64_t>  i64_arr;
    std::vector<double>   f64_arr;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    const GgufTensor* find_tensor(const std::string& name) const;
    const GgufKV* find_kv(const std::string& key) const;
    uint64_t data_offset() const { return data_offset_; }
    uint64_t file_size() const { return file_size_; }
    const std::string& path() const { return path_; }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }

    // Read arbitrary byte range from file (thread-safe via Windows ReadFile with OVERLAPPED)
    bool read_at(uint64_t file_offset, void* dst, size_t nbytes) const;
    bool read_tensor(const GgufTensor& t, void* dst) const {
        return read_at(data_offset_ + t.offset, dst, (size_t)t.nbytes());
    }

private:
    std::string path_;
#ifdef _WIN32
    void* win_handle_ = nullptr; // HANDLE
#else
    int posix_fd_ = -1;
#endif
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_map_;
    std::unordered_map<std::string, GgufKV> kv_map_;
};

// Exact IEEE fp16 / bf16 helpers
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp5 = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp5 == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0) {
        float mag = (float)man * (1.0f / 16777216.0f);
        return sign ? -mag : mag;
    } else {
        bits = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((man + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xFFu) == 0xFFu && man != 0) return (uint16_t)(sign | 0x7E00u | (man >> 13));
        return (uint16_t)(sign | 0x7BFFu); // saturate finite overflow
    }
    uint32_t r = man + 0x1000u;
    if (r & 0x800000u) { r = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t read_u16(const uint8_t* p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }

static constexpr int8_t kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t)((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Reference dequantizers (exact GGML formulas)
inline void dequant_q8_0(const uint8_t* b, float* out) {
    float d = fp16_to_fp32(read_u16(b));
    for (int j = 0; j < 32; ++j) out[j] = (float)(int8_t)b[2 + j] * d;
}

inline void dequant_iq4_nl(const uint8_t* b, float* out) {
    float d = fp16_to_fp32(read_u16(b));
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)kIQ4NL[b[2 + j] & 15];
        out[j + 16] = d * (float)kIQ4NL[b[2 + j] >> 4];
    }
}

inline void dequant_iq4_xs(const uint8_t* b, float* out) {
    float d = fp16_to_fp32(read_u16(b));
    uint16_t sh = read_u16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[16 * ib + j];
            out[32 * ib + j]      = dl * (float)kIQ4NL[q & 15];
            out[32 * ib + 16 + j] = dl * (float)kIQ4NL[q >> 4];
        }
    }
}

inline void dequant_q4_K(const uint8_t* b, float* out) {
    float d = fp16_to_fp32(read_u16(b));
    float dmin = fp16_to_fp32(read_u16(b + 2));
    const uint8_t* scales = b + 4;
    const uint8_t* qs = b + 16;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g, scales, sc0, m0);
        get_scale_min_k4(2 * g + 1, scales, sc1, m1);
        float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            uint8_t byte = qs[32 * g + l];
            out[64 * g + l]      = d0 * (float)(byte & 15) - n0;
            out[64 * g + 32 + l] = d1 * (float)(byte >> 4) - n1;
        }
    }
}

inline void dequant_q5_K(const uint8_t* b, float* out) {
    float d = fp16_to_fp32(read_u16(b));
    float dmin = fp16_to_fp32(read_u16(b + 2));
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g, scales, sc0, m0);
        get_scale_min_k4(2 * g + 1, scales, sc1, m1);
        float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            uint8_t byte = qs[32 * g + l];
            int q0 = (byte & 15) | (((qh[l] >> (2 * g)) & 1) << 4);
            int q1 = (byte >> 4) | (((qh[l] >> (2 * g + 1)) & 1) << 4);
            out[64 * g + l]      = d0 * (float)q0 - n0;
            out[64 * g + 32 + l] = d1 * (float)q1 - n1;
        }
    }
}

inline void dequant_q6_K(const uint8_t* b, float* out) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    float d = fp16_to_fp32(read_u16(b + 208));
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            uint8_t h = qh[32 * n + l];
            uint8_t a = ql[64 * n + l];
            uint8_t c = ql[64 * n + 32 + l];
            int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
            int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
            int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
            int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
            int s = 8 * n + (l >> 4);
            float* o = out + 128 * n + l;
            o[0]  = (d * (float)sc[s + 0]) * (float)q0;
            o[32] = (d * (float)sc[s + 2]) * (float)q1;
            o[64] = (d * (float)sc[s + 4]) * (float)q2;
            o[96] = (d * (float)sc[s + 6]) * (float)q3;
        }
    }
}

} // namespace q4sm75
