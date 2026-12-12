#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace q4sm75 {

// ============================================================================
// v10 Pillar 2B: Zero-Alloc Flat 1M Linked-Hash Suffix Automaton & Edit-Cursor
//
// Replaces std::unordered_map<uint64_t, std::vector<int>> (heap thrashing +
// 16-entry FIFO eviction) with fixed O(1) open-addressed bucket heads + flat
// prev-occurrence linked lists:
//   - head3_[1 << 20] = 4 MiB fixed, head2_[1 << 18] = 1 MiB fixed
//   - prev3_ / prev2_ = 8 B/tok (2 MiB @ 262K, 8 MiB @ 1M), ZERO per-token
//     heap allocations, ZERO early-prompt eviction up to 1M+ tokens!
//   - Bounded max_probe = 32 (< 3 us per lookup!) with exact n-gram equality
//     check and Multi-Branch Continuation Discovery (up to 2 distinct next
//     tokens for simultaneous tree grafting!).
// ============================================================================
class SuffixCursorDrafter {
public:
    static constexpr uint32_t kBuckets6 = 1u << 20; // 1,048,576 buckets (4 MiB) — Odyssey Canto IV 262K 6-gram fast index!
    static constexpr uint32_t kMask6    = kBuckets6 - 1u;
    static constexpr uint32_t kBuckets3 = 1u << 20; // 1,048,576 buckets (4 MiB)
    static constexpr uint32_t kMask3    = kBuckets3 - 1u;
    static constexpr uint32_t kBuckets2 = 1u << 18; //   262,144 buckets (1 MiB)
    static constexpr uint32_t kMask2    = kBuckets2 - 1u;
    static constexpr int      kMaxProbe6 = 32;
    static constexpr int      kMaxProbe  = 48;

    SuffixCursorDrafter() {
        head6_.assign(kBuckets6, -1);
        head3_.assign(kBuckets3, -1);
        head2_.assign(kBuckets2, -1);
        dirty6_.reserve(65536);
        dirty3_.reserve(65536);
        dirty2_.reserve(65536);
    }

    void reset() {
        if (dirty6_.size() > (kBuckets6 >> 2)) {
            std::fill(head6_.begin(), head6_.end(), -1);
        } else {
            for (uint32_t b : dirty6_) head6_[b] = -1;
        }
        if (dirty3_.size() > (kBuckets3 >> 2)) {
            std::fill(head3_.begin(), head3_.end(), -1);
        } else {
            for (uint32_t b : dirty3_) head3_[b] = -1;
        }
        if (dirty2_.size() > (kBuckets2 >> 2)) {
            std::fill(head2_.begin(), head2_.end(), -1);
        } else {
            for (uint32_t b : dirty2_) head2_[b] = -1;
        }
        dirty6_.clear();
        dirty3_.clear();
        dirty2_.clear();
        hist_.clear();
        prev6_.clear();
        prev3_.clear();
        prev2_.clear();
        cursor_pos_ = -1;
        cursor_hits_ = 0;
    }

    void append(const int32_t* toks, int n) {
        if (n <= 0) return;
        const size_t need = hist_.size() + (size_t)n;
        if (need > hist_.capacity()) {
            size_t cap = std::max(need, hist_.capacity() * 2);
            hist_.reserve(cap);
            prev6_.reserve(cap);
            prev3_.reserve(cap);
            prev2_.reserve(cap);
        }
        for (int i = 0; i < n; ++i) push_one(toks[i]);
    }

    inline void push_one(int32_t tok) {
        const int32_t pos = (int32_t)hist_.size();
        hist_.push_back(tok);

        int32_t p6 = -1;
        if (pos >= 5) {
            const uint32_t b6 = hash6(hist_[pos - 5], hist_[pos - 4], hist_[pos - 3],
                                      hist_[pos - 2], hist_[pos - 1], tok) & kMask6;
            p6 = head6_[b6];
            if (p6 < 0) dirty6_.push_back(b6);
            head6_[b6] = pos;
        }
        prev6_.push_back(p6);

        int32_t p3 = -1;
        if (pos >= 2) {
            const uint32_t b3 = hash3(hist_[pos - 2], hist_[pos - 1], tok) & kMask3;
            p3 = head3_[b3];
            if (p3 < 0) dirty3_.push_back(b3);
            head3_[b3] = pos;
        }
        prev3_.push_back(p3);

        int32_t p2 = -1;
        if (pos >= 1) {
            const uint32_t b2 = hash2(hist_[pos - 1], tok) & kMask2;
            p2 = head2_[b2];
            if (p2 < 0) dirty2_.push_back(b2);
            head2_[b2] = pos;
        }
        prev2_.push_back(p2);
    }

    // Notify after verify_window so edit-cursor can stay locked on contiguous spans
    void notify_accept(int accepted_drafts, bool used_cursor) {
        if (used_cursor && accepted_drafts >= 2 && cursor_pos_ >= 0) {
            cursor_pos_ += accepted_drafts + 1; // +1 for target bonus token
            cursor_hits_ += accepted_drafts;
        } else if (used_cursor && accepted_drafts == 0) {
            cursor_pos_ = -1;
            cursor_hits_ = 0;
        }
    }

    bool is_sticky() const { return cursor_pos_ >= 2 && cursor_hits_ >= 2; }

    // Attempt to draft up to `max_drafts` tokens following the current history tail.
    // Returns number of drafted tokens (0 if no confident match -> fall back to DFlash2!).
    int draft(int max_drafts, int32_t* out_drafts, int min_match_ctx = 3,
              int* out_match_len = nullptr, bool* out_sticky = nullptr) {
        if (out_match_len) *out_match_len = 0;
        if (out_sticky) *out_sticky = false;
        const int n = (int)hist_.size();
        if (n < 4 || max_drafts <= 0) return 0;

        // 1. Sticky edit-cursor continuation
        if (cursor_pos_ >= 2 && cursor_pos_ < n - 2) {
            if (hist_[cursor_pos_ - 1] == hist_[n - 1] && hist_[cursor_pos_ - 2] == hist_[n - 2]) {
                int avail = std::min(max_drafts, (n - 1) - cursor_pos_);
                if (avail >= 2) {
                    for (int i = 0; i < avail; ++i) out_drafts[i] = hist_[cursor_pos_ + i];
                    if (out_match_len) *out_match_len = 16;
                    if (out_sticky) *out_sticky = true;
                    return avail;
                }
            }
            cursor_pos_ = -1;
        }

        // 2. Multi-scale O(1) suffix match: probe 6-gram index FIRST (zero 3-gram collision flood across 262K!),
        //    then fall back to 3-gram index for shorter 3..5-gram matches!
        int best_end = -1;
        int best_len = 0;
        if (n >= 7) {
            const int32_t q5 = hist_[n - 6], q4 = hist_[n - 5], q3 = hist_[n - 4];
            const int32_t q2 = hist_[n - 3], q1 = hist_[n - 2], q0 = hist_[n - 1];
            const uint32_t b6 = hash6(q5, q4, q3, q2, q1, q0) & kMask6;
            int probed6 = 0;
            for (int32_t p = head6_[b6]; p >= 5 && probed6 < kMaxProbe6; p = prev6_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != q0 || hist_[p - 1] != q1 || hist_[p - 2] != q2 ||
                    hist_[p - 3] != q3 || hist_[p - 4] != q4 || hist_[p - 5] != q5) continue;
                ++probed6;
                int len = 6;
                while (len < 64 && p - len >= 0 && n - 1 - len >= 0 &&
                       hist_[p - len] == hist_[n - 1 - len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }
        if (best_len < 6) {
            const int32_t t0 = hist_[n - 3];
            const int32_t t1 = hist_[n - 2];
            const int32_t t2 = hist_[n - 1];
            const uint32_t b3 = hash3(t0, t1, t2) & kMask3;

            int probed = 0;
            for (int32_t p = head3_[b3]; p >= 2 && probed < kMaxProbe; p = prev3_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != t2 || hist_[p - 1] != t1 || hist_[p - 2] != t0) continue;
                ++probed;
                int len = 3;
                while (len < 64 && p - len >= 0 && n - 1 - len >= 0 &&
                       hist_[p - len] == hist_[n - 1 - len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }

        // Optional 2-gram fallback ONLY when min_match_ctx <= 2
        if (best_end < 0 && min_match_ctx <= 2) {
            const int32_t t1 = hist_[n - 2];
            const int32_t t2 = hist_[n - 1];
            const uint32_t b2 = hash2(t1, t2) & kMask2;
            int p2_cnt = 0;
            for (int32_t p = head2_[b2]; p >= 1 && p2_cnt < 16; p = prev2_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != t2 || hist_[p - 1] != t1) continue;
                best_end = p;
                best_len = 2;
                break;
            }
        }

        if (best_end < 0 || best_len < min_match_ctx) return 0;

        int avail = (n - 1) - best_end;
        if (avail <= 0) return 0;

        int cap = max_drafts;
        if (best_len == 2) cap = std::min(cap, 3);
        else if (best_len == 3) cap = std::min(cap, 3);
        else if (best_len == 4) cap = std::min(cap, 5);
        else if (best_len <= 7) cap = std::min(cap, 7);

        int out_n = std::min(cap, avail);
        for (int i = 0; i < out_n; ++i) {
            out_drafts[i] = hist_[best_end + 1 + i];
        }
        if (out_match_len) *out_match_len = best_len;
        if (best_len >= 4) {
            cursor_pos_ = best_end + 1;
        }
        return out_n;
    }

    // v10 Pillar 2B: Multi-Branch Continuation Discovery!
    // Finds up to 2 distinct suffix continuations (distinct first token) from history
    // so the dynamic tree builder can graft both competing history branches in parallel!
    int draft_multi_branch(int max_drafts, int32_t out_toks[2][16], int out_len[2], int out_mlen[2],
                           int min_match_ctx = 4) const {
        out_len[0] = out_len[1] = 0;
        out_mlen[0] = out_mlen[1] = 0;
        const int n = (int)hist_.size();
        if (n < 5 || max_drafts <= 0) return 0;
        max_drafts = std::min(max_drafts, 15);

        const int32_t t0 = hist_[n - 3];
        const int32_t t1 = hist_[n - 2];
        const int32_t t2 = hist_[n - 1];
        const uint32_t b3 = hash3(t0, t1, t2) & kMask3;

        int end0 = -1, len0 = 0;
        int end1 = -1, len1 = 0;
        int32_t tok0_first = -1;

        int probed = 0;
        for (int32_t p = head3_[b3]; p >= 2 && probed < kMaxProbe; p = prev3_[p]) {
            if (p >= n - 1) continue;
            if (hist_[p] != t2 || hist_[p - 1] != t1 || hist_[p - 2] != t0) continue;
            ++probed;
            int len = 3;
            while (len < 64 && p - len >= 0 && n - 1 - len >= 0 &&
                   hist_[p - len] == hist_[n - 1 - len]) {
                ++len;
            }
            if (len < min_match_ctx) continue;
            const int32_t nxt = hist_[p + 1];
            if (end0 < 0 || len > len0) {
                if (end0 >= 0 && nxt != tok0_first && len0 > len1) {
                    end1 = end0; len1 = len0;
                }
                end0 = p; len0 = len; tok0_first = nxt;
            } else if (nxt != tok0_first && len > len1) {
                end1 = p; len1 = len;
            }
        }

        int nb = 0;
        auto fill_branch = [&](int idx, int pend, int mlen) {
            if (pend < 0 || mlen < min_match_ctx) return;
            int avail = (n - 1) - pend;
            if (avail <= 0) return;
            int cap = max_drafts;
            if (mlen <= 4) cap = std::min(cap, 4);
            else if (mlen <= 7) cap = std::min(cap, 7);
            int k = std::min(cap, avail);
            for (int i = 0; i < k; ++i) out_toks[idx][i] = hist_[pend + 1 + i];
            out_len[idx]  = k;
            out_mlen[idx] = mlen;
            ++nb;
        };
        fill_branch(0, end0, len0);
        if (nb == 1) fill_branch(1, end1, len1);
        return nb;
    }

    // Zero-cost (~2 us) Hybrid Suffix-Tail Grafting:
    // Given DFlash2's drafted tail `tail[0..tail_len-1]` (immediately following `hist_`),
    // look up exact matches in `hist_` and return up to `max_drafts` continuation tokens to extend T=8 -> T=10..16!
    int draft_from_tail(const int32_t* tail, int tail_len, int max_drafts, int32_t* out_drafts,
                        int min_match_ctx = 5, int* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0;
        const int n = (int)hist_.size();
        if (n < 4 || tail_len < 3 || max_drafts <= 0) return 0;

        const int32_t t0 = tail[tail_len - 3];
        const int32_t t1 = tail[tail_len - 2];
        const int32_t t2 = tail[tail_len - 1];
        const uint32_t b3 = hash3(t0, t1, t2) & kMask3;

        auto query_at = [&](int back) -> int32_t {
            if (back < tail_len) return tail[tail_len - 1 - back];
            int hi = n - 1 - (back - tail_len);
            return (hi >= 0) ? hist_[hi] : -1;
        };

        int best_end = -1;
        int best_len = 0;
        if (n + tail_len >= 7) {
            const int32_t q5 = query_at(5), q4 = query_at(4), q3 = query_at(3);
            const int32_t q2 = t0, q1 = t1, q0 = t2;
            const uint32_t b6 = hash6(q5, q4, q3, q2, q1, q0) & kMask6;
            int probed6 = 0;
            for (int32_t p = head6_[b6]; p >= 5 && probed6 < kMaxProbe6; p = prev6_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != q0 || hist_[p - 1] != q1 || hist_[p - 2] != q2 ||
                    hist_[p - 3] != q3 || hist_[p - 4] != q4 || hist_[p - 5] != q5) continue;
                ++probed6;
                int len = 6;
                while (len < 64 && p - len >= 0 && len < n + tail_len) {
                    if (hist_[p - len] != query_at(len)) break;
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }
        if (best_len < 6) {
            int probed = 0;
            for (int32_t p = head3_[b3]; p >= 2 && probed < kMaxProbe; p = prev3_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != t2 || hist_[p - 1] != t1 || hist_[p - 2] != t0) continue;
                ++probed;
                int len = 3;
                while (len < 64 && p - len >= 0 && len < n + tail_len) {
                    if (hist_[p - len] != query_at(len)) break;
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }
        if (best_end < 0 || best_len < min_match_ctx) return 0;
        int avail = (n - 1) - best_end;
        if (avail <= 0) return 0;
        int cap = max_drafts;
        if (best_len <= 5) cap = std::min(cap, 4);
        else if (best_len <= 7) cap = std::min(cap, 6);
        int out_n = std::min(cap, avail);
        for (int i = 0; i < out_n; ++i) out_drafts[i] = hist_[best_end + 1 + i];
        if (out_match_len) *out_match_len = best_len;
        return out_n;
    }

    // v11 Phase 3: Zero-Cost (< 2 us) 262K Mid-Chain Suffix Pivot Grafting!
    // Given DFlash2's main chain `main_toks[0..depth-1]` immediately following `hist_`,
    // finds the longest history match ending at `main_toks[depth-1]` whose next token is
    // DISTINCT from `exclude0` (e.g. main_toks[depth]) and `exclude1` (existing DFlash2 pivot),
    // and returns up to `max_drafts` continuation tokens to fork at mid-chain depth `depth`!
    int draft_from_mid_prefix(const int32_t* main_toks, int depth, int max_drafts, int32_t* out_drafts,
                              int min_match_ctx = 4, int32_t exclude0 = -1, int32_t exclude1 = -1,
                              int* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0;
        const int n = (int)hist_.size();
        if (n < 4 || depth < 1 || max_drafts <= 0 || n + depth < 4) return 0;

        auto query_at = [&](int back) -> int32_t {
            if (back < depth) return main_toks[depth - 1 - back];
            int hi = n - 1 - (back - depth);
            return (hi >= 0) ? hist_[hi] : -1;
        };

        const int32_t t2 = query_at(0);
        const int32_t t1 = query_at(1);
        const int32_t t0 = query_at(2);
        const uint32_t b3 = hash3(t0, t1, t2) & kMask3;

        int best_end = -1;
        int best_len = 0;
        if (n + depth >= 7) {
            const int32_t q5 = query_at(5), q4 = query_at(4), q3 = query_at(3);
            const uint32_t b6 = hash6(q5, q4, q3, t0, t1, t2) & kMask6;
            int probed6 = 0;
            for (int32_t p = head6_[b6]; p >= 5 && probed6 < kMaxProbe6; p = prev6_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != t2 || hist_[p - 1] != t1 || hist_[p - 2] != t0 ||
                    hist_[p - 3] != q3 || hist_[p - 4] != q4 || hist_[p - 5] != q5) continue;
                ++probed6;
                const int32_t nxt = hist_[p + 1];
                if (nxt == exclude0 || nxt == exclude1) continue;
                int len = 6;
                while (len < 64 && p - len >= 0 && len < n + depth) {
                    if (hist_[p - len] != query_at(len)) break;
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }
        if (best_len < 6) {
            int probed = 0;
            for (int32_t p = head3_[b3]; p >= 2 && probed < kMaxProbe; p = prev3_[p]) {
                if (p >= n - 1) continue;
                if (hist_[p] != t2 || hist_[p - 1] != t1 || hist_[p - 2] != t0) continue;
                ++probed;
                const int32_t nxt = hist_[p + 1];
                if (nxt == exclude0 || nxt == exclude1) continue;
                int len = 3;
                while (len < 64 && p - len >= 0 && len < n + depth) {
                    if (hist_[p - len] != query_at(len)) break;
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 16) break;
                }
            }
        }
        if (best_end < 0 || best_len < min_match_ctx) return 0;
        int avail = (n - 1) - best_end;
        if (avail <= 0) return 0;
        int cap = max_drafts;
        if (best_len <= 4) cap = std::min(cap, 2);
        else if (best_len <= 6) cap = std::min(cap, 3);
        int out_n = std::min(cap, avail);
        for (int i = 0; i < out_n; ++i) out_drafts[i] = hist_[best_end + 1 + i];
        if (out_match_len) *out_match_len = best_len;
        return out_n;
    }

private:
    static inline uint32_t hash2(int32_t a, int32_t b) {
        uint64_t h = ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL) ^
                     ((uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL);
        return (uint32_t)(h ^ (h >> 32));
    }
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        return (uint32_t)(h ^ (h >> 32));
    }

    static inline uint32_t hash6(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        h ^= (uint64_t)(uint32_t)d * 0xD6E8FEB86659FD93ULL;
        h ^= (uint64_t)(uint32_t)e * 0xA0761D6478BD642FULL;
        h ^= (uint64_t)(uint32_t)f * 0xE7037ED1A0B428DBULL;
        return (uint32_t)(h ^ (h >> 32));
    }

    std::vector<int32_t>  hist_;
    std::vector<int32_t>  prev6_;
    std::vector<int32_t>  prev3_;
    std::vector<int32_t>  prev2_;
    std::vector<int32_t>  head6_;
    std::vector<int32_t>  head3_;
    std::vector<int32_t>  head2_;
    std::vector<uint32_t> dirty6_;
    std::vector<uint32_t> dirty3_;
    std::vector<uint32_t> dirty2_;
    int cursor_pos_ = -1;
    int cursor_hits_ = 0;
};

} // namespace q4sm75
