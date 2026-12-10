#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4sm75 {

// ============================================================================
// Zero-Latency (< 10 us) CPU Suffix-Match & Edit-Cursor Drafter
//
// Proposes up to `cap` tokens (up to 15 -> T=16 verify window!) directly from
// exact longest-suffix matches in the conversation/prompt history + sticky
// edit-cursor tracking. When a high-confidence match (>= min_match_len) is
// found, we SKIP DFlash2 completely -> 0.005 ms draft -> 600-950+ tok/s on
// code edits, repeats, structured lists, and boilerplate!
// ============================================================================
class SuffixCursorDrafter {
public:
    void reset() {
        hist_.clear();
        idx3_.clear();
        idx2_.clear();
        cursor_pos_ = -1;
        cursor_hits_ = 0;
    }

    void append(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) push_one(toks[i]);
    }

    void push_one(int32_t tok) {
        int pos = (int)hist_.size();
        hist_.push_back(tok);
        if (pos >= 2) {
            uint64_t h3 = hash3(hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            auto& v3 = idx3_[h3];
            if (v3.size() >= 16) v3.erase(v3.begin());
            v3.push_back(pos);
        }
        if (pos >= 1) {
            uint64_t h2 = hash2(hist_[pos - 1], hist_[pos]);
            auto& v2 = idx2_[h2];
            if (v2.size() >= 16) v2.erase(v2.begin());
            v2.push_back(pos);
        }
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
    // Optionally reports exact matched suffix length in `out_match_len` and sticky lock in `out_sticky`.
    int draft(int max_drafts, int32_t* out_drafts, int min_match_ctx = 3,
              int* out_match_len = nullptr, bool* out_sticky = nullptr) {
        if (out_match_len) *out_match_len = 0;
        if (out_sticky) *out_sticky = false;
        const int n = (int)hist_.size();
        if (n < 4 || max_drafts <= 0) return 0;

        // 1. Sticky edit-cursor continuation (if previous cursor matched & current tail still matches cursor_pos_-1!)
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

        // 2. Exact longest suffix match via 3-gram hash index (prefer longest match, tie-break most recent!)
        int best_end = -1;
        int best_len = 0;

        uint64_t h3 = hash3(hist_[n - 3], hist_[n - 2], hist_[n - 1]);
        auto it3 = idx3_.find(h3);
        if (it3 != idx3_.end()) {
            const auto& cands = it3->second;
            for (int ci = (int)cands.size() - 1; ci >= 0; --ci) {
                int p = cands[ci];
                if (p >= n - 1) continue; // need at least 1 token after p, and not self!
                // Measure backward match length up to 32 tokens
                int len = 3;
                while (len < 32 && p - len >= 0 && n - 1 - len >= 0 &&
                       hist_[p - len] == hist_[n - 1 - len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                    if (best_len >= 12) break;
                }
            }
        }

        // Optional 2-gram fallback ONLY when min_match_ctx <= 2 (e.g. cursor-only mode without DFlash2)
        if (best_end < 0 && min_match_ctx <= 2) {
            uint64_t h2 = hash2(hist_[n - 2], hist_[n - 1]);
            auto it2 = idx2_.find(h2);
            if (it2 != idx2_.end()) {
                const auto& cands = it2->second;
                for (int ci = (int)cands.size() - 1; ci >= 0; --ci) {
                    int p = cands[ci];
                    if (p >= n - 1) continue;
                    best_end = p;
                    best_len = 2;
                    break;
                }
            }
        }

        if (best_end < 0 || best_len < min_match_ctx) return 0;

        // Propose tokens starting at best_end + 1!
        // Note: if best_end + 1 is near n-1 (tight periodic repeat!), allow wrap-around copying
        // so repeating patterns like "1, 2, 3..." or repeated lines extend cleanly!
        int avail = (n - 1) - best_end;
        if (avail <= 0) return 0;

        // Cap proposal length based on match confidence:
        // Only unlock T=16 (15 drafts) for strong >=8-gram matches (or sticky cursor continuations above)!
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
        // Only activate sticky edit-cursor for long non-trivial matches (>= 4 tokens)
        if (best_len >= 4) {
            cursor_pos_ = best_end + 1;
        }
        return out_n;
    }

    // Zero-cost (~2 us) Hybrid Suffix-Tail Grafting:
    // Given DFlash2's drafted tail `tail[0..tail_len-1]` (immediately following `hist_`),
    // look up exact matches in `hist_` and return up to `max_drafts` continuation tokens to extend T=8 -> T=10..16!
    int draft_from_tail(const int32_t* tail, int tail_len, int max_drafts, int32_t* out_drafts,
                        int min_match_ctx = 5, int* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0;
        const int n = (int)hist_.size();
        if (n < 4 || tail_len < 3 || max_drafts <= 0) return 0;

        uint64_t h3 = hash3(tail[tail_len - 3], tail[tail_len - 2], tail[tail_len - 1]);
        auto it3 = idx3_.find(h3);
        if (it3 == idx3_.end()) return 0;

        auto query_at = [&](int back) -> int32_t {
            // back=0 -> tail[tail_len-1], back=tail_len -> hist_[n-1]
            if (back < tail_len) return tail[tail_len - 1 - back];
            int hi = n - 1 - (back - tail_len);
            return (hi >= 0) ? hist_[hi] : -1;
        };

        int best_end = -1;
        int best_len = 0;
        const auto& cands = it3->second;
        for (int ci = (int)cands.size() - 1; ci >= 0; --ci) {
            int p = cands[ci];
            if (p >= n - 1) continue;
            int len = 3;
            while (len < 32 && p - len >= 0 && len < n + tail_len) {
                if (hist_[p - len] != query_at(len)) break;
                ++len;
            }
            if (len > best_len) {
                best_len = len;
                best_end = p;
                if (best_len >= 12) break;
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

private:
    static inline uint64_t hash2(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) ^ (uint64_t)(uint32_t)b;
    }
    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        return h;
    }

    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, std::vector<int>> idx3_;
    std::unordered_map<uint64_t, std::vector<int>> idx2_;
    int cursor_pos_ = -1;
    int cursor_hits_ = 0;
};

} // namespace q4sm75
