#include "engine.hpp"
#include "dflash2_sm75.hpp"
#include "suffix_cursor.hpp"
#include "vram_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <poll.h>
#include <unistd.h>
#endif

using namespace q4sm75;

static bool poll_stdin_cancel() {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    if (!h || h == INVALID_HANDLE_VALUE) return false;
    DWORD avail = 0;
    if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) return false;
#else
    struct pollfd pfd{};
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    if (poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) return false;
#endif
    std::string line;
    if (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "STOP" || line == "ABORT" || line == "CANCEL") return true;
    }
    return false;
}

enum class DraftMode {
    NONE = 0,
    DFLASH2 = 1,
    CURSOR = 2,
    HYBRID = 3,
};

static DraftMode parse_draft_mode(const std::string& s) {
    if (s == "none" || s == "bare" || s == "off") return DraftMode::NONE;
    if (s == "dflash2" || s == "df2") return DraftMode::DFLASH2;
    if (s == "cursor" || s == "suffix") return DraftMode::CURSOR;
    return DraftMode::HYBRID;
}

static const char* draft_mode_str(DraftMode m) {
    switch (m) {
        case DraftMode::NONE: return "none";
        case DraftMode::DFLASH2: return "dflash2";
        case DraftMode::CURSOR: return "cursor";
        case DraftMode::HYBRID: return "hybrid";
    }
    return "hybrid";
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    if (s.empty() || s == "none" || s == "-") return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

struct GenStats {
    int n_gen = 0;
    double pp_ms = 0.0;
    double gen_ms = 0.0;
    double tok_s = 0.0;
    int rounds = 0;
    double avg_acc = 1.0;
    double draft_ms = 0.0;
    double ver_ms = 0.0;
    double ple_ms = 0.0;
    double max_gap_ms = 0.0;
    int gt20 = 0, gt50 = 0, gt100 = 0;
    int df2_rounds = 0, cur_rounds = 0, t1_rounds = 0;
    int tree_rounds = 0, alt_hits = 0, piv_hits = 0;
    int wide_rounds = 0, graft_rounds = 0, graft_hits = 0, twohop_rounds = 0;
    int prefix_hit = 0;
};

// v8 Pillar 4: Host-RAM Multi-Turn Prefix KV + GDN + PLE + DFlash2 Ring LRU Cache
struct PrefixEntry {
    std::vector<int32_t> tokens;
    EngineStateSnapshot  eng_snap;
    Df2RingSnapshot      df2_snap;
    int32_t              greedy_next_tok = -1;
    uint64_t             last_used = 0;
    size_t mem_bytes() const {
        return tokens.size() * sizeof(int32_t) + eng_snap.mem_bytes() + df2_snap.mem_bytes();
    }
};

struct PrefixCache {
    size_t max_bytes = 0;
    size_t cur_bytes = 0;
    uint64_t clock = 0;
    std::vector<PrefixEntry> entries;

    void clear() {
        entries.clear();
        cur_bytes = 0;
    }

    // Find longest exact cached prefix matching prompt_ids[0..P-1].
    // If allow_exact is true and greedy_next_tok >= 0, P == prompt_ids.size() is allowed;
    // otherwise requires 32 <= P < prompt_ids.size().
    int find_best(const std::vector<int32_t>& prompt_ids, bool need_df2, bool allow_exact, int& out_P) {
        out_P = 0;
        int best_idx = -1;
        const size_t n = prompt_ids.size();
        for (int i = 0; i < (int)entries.size(); ++i) {
            const auto& e = entries[i];
            if (need_df2 && !e.df2_snap.valid) continue;
            const size_t elen = e.tokens.size();
            if (elen < 32) continue;
            if (elen > n) continue;
            if (elen == n && (!allow_exact || e.greedy_next_tok < 0)) continue;
            if ((int)elen <= out_P) continue;
            if (std::memcmp(e.tokens.data(), prompt_ids.data(), elen * sizeof(int32_t)) == 0) {
                out_P = (int)elen;
                best_idx = i;
            }
        }
        if (best_idx >= 0) entries[best_idx].last_used = ++clock;
        return best_idx;
    }

    bool has_exact(const std::vector<int32_t>& toks, bool need_df2) const {
        for (const auto& e : entries) {
            if (e.tokens.size() == toks.size() &&
                (!need_df2 || e.df2_snap.valid) &&
                std::memcmp(e.tokens.data(), toks.data(), toks.size() * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    void erase_prefix_len(const int32_t* data, size_t len) {
        if (!data || len == 0) return;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].tokens.size() == len &&
                std::memcmp(entries[i].tokens.data(), data, len * sizeof(int32_t)) == 0) {
                cur_bytes -= entries[i].mem_bytes();
                entries.erase(entries.begin() + i);
                return;
            }
        }
    }

    void put(PrefixEntry&& ne) {
        if (max_bytes == 0) return;
        const size_t nb = ne.mem_bytes();
        if (nb > max_bytes) return;
        ne.last_used = ++clock;
        // Replace existing exact match if present
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].tokens.size() == ne.tokens.size() &&
                std::memcmp(entries[i].tokens.data(), ne.tokens.data(), ne.tokens.size() * sizeof(int32_t)) == 0) {
                cur_bytes -= entries[i].mem_bytes();
                entries[i] = std::move(ne);
                cur_bytes += entries[i].mem_bytes();
                return;
            }
        }
        // Evict LRU entries until space is available
        while (!entries.empty() && cur_bytes + nb > max_bytes) {
            size_t victim = 0;
            for (size_t i = 1; i < entries.size(); ++i) {
                if (entries[i].last_used < entries[victim].last_used) victim = i;
            }
            cur_bytes -= entries[victim].mem_bytes();
            entries.erase(entries.begin() + victim);
        }
        cur_bytes += nb;
        entries.push_back(std::move(ne));
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_uniform() {
        return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SparseDist {
    int n = 0;
    int32_t ids[128] = {};
    double  p[128]   = {};

    double prob_of(int32_t tok) const {
        for (int i = 0; i < n; ++i) if (ids[i] == tok) return p[i];
        return 0.0;
    }
    int32_t sample(SplitMix64& rng) const {
        if (n <= 1) return (n == 1) ? ids[0] : 0;
        const double u = rng.next_uniform();
        double acc = 0.0;
        for (int i = 0; i < n - 1; ++i) {
            acc += p[i];
            if (u < acc) return ids[i];
        }
        return ids[n - 1];
    }
};

static SparseDist build_dist_from_sorted_logits(const int32_t* ids, const float* vals, int max_n,
                                                double rmax, const SamplingParams& sp) {
    SparseDist out;
    if (max_n <= 0) return out;
    if (sp.temp <= 0.0f) {
        out.n = 1;
        out.ids[0] = ids[0];
        out.p[0] = 1.0;
        return out;
    }
    const double inv_t = 1.0 / std::max((double)sp.temp, 1e-4);
    const int k_lim = (sp.top_k > 0 && sp.top_k < max_n) ? sp.top_k : max_n;
    double w[128];
    int32_t uid[128];
    int m = 0;
    double w0 = 0.0, sum_w = 0.0;
    for (int i = 0; i < k_lim; ++i) {
        if (vals[i] <= -1e29f) break;
        const int32_t tid = ids[i];
        bool dup = false;
        for (int j = 0; j < m; ++j) if (uid[j] == tid) { dup = true; break; }
        if (dup) continue;
        const double wi = std::exp(((double)vals[i] - rmax) * inv_t);
        if (m == 0) w0 = wi;
        else if (sp.min_p > 0.0f && wi < (double)sp.min_p * w0) break;
        uid[m] = tid;
        w[m]   = wi;
        sum_w += wi;
        ++m;
    }
    if (m == 0 || sum_w <= 0.0) {
        out.n = 1;
        out.ids[0] = ids[0];
        out.p[0] = 1.0;
        return out;
    }
    // Apply top_p nucleus truncation (always retains at least 1 token and the boundary token crossing top_p)
    int keep_m = m;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < m; ++i) {
            cum += w[i] / sum_w;
            if (cum >= (double)sp.top_p) {
                keep_m = i + 1;
                break;
            }
        }
    }
    double z = 0.0;
    for (int i = 0; i < keep_m; ++i) z += w[i];
    out.n = keep_m;
    for (int i = 0; i < keep_m; ++i) {
        out.ids[i] = uid[i];
        out.p[i]   = w[i] / z;
    }
    return out;
}

static SparseDist build_dist_from_unsorted_top16(const int32_t* ids, const float* vals, const SamplingParams& sp) {
    int ord[16];
    for (int i = 0; i < 16; ++i) ord[i] = i;
    std::sort(ord, ord + 16, [&](int a, int b) {
        if (vals[a] != vals[b]) return vals[a] > vals[b];
        return ids[a] < ids[b];
    });
    int32_t s_ids[16];
    float   s_vals[16];
    for (int i = 0; i < 16; ++i) {
        s_ids[i]  = ids[ord[i]];
        s_vals[i] = vals[ord[i]];
    }
    return build_dist_from_sorted_logits(s_ids, s_vals, 16, (double)s_vals[0], sp);
}

static SparseDist make_point_dist(int32_t tok) {
    SparseDist d;
    d.n = 1;
    d.ids[0] = tok;
    d.p[0] = 1.0;
    return d;
}

static SparseDist remove_token_and_renorm(const SparseDist& q, int32_t rm_tok) {
    SparseDist out;
    double sum = 0.0;
    for (int i = 0; i < q.n; ++i) {
        if (q.ids[i] == rm_tok) continue;
        out.ids[out.n] = q.ids[i];
        out.p[out.n]   = q.p[i];
        sum += q.p[i];
        ++out.n;
    }
    if (out.n == 0 || sum <= 1e-12) {
        out.n = 0;
        return out;
    }
    const double inv = 1.0 / sum;
    for (int i = 0; i < out.n; ++i) out.p[i] *= inv;
    return out;
}

static bool update_residual_dist_inplace(SparseDist& p, const SparseDist& q) {
    double sum_r = 0.0;
    int m = 0;
    for (int i = 0; i < p.n; ++i) {
        const double ri = std::max(0.0, p.p[i] - q.prob_of(p.ids[i]));
        if (ri > 0.0) {
            p.ids[m] = p.ids[i];
            p.p[m]   = ri;
            sum_r += ri;
            ++m;
        }
    }
    if (m == 0 || sum_r <= 1e-15) return false;
    const double inv = 1.0 / sum_r;
    p.n = m;
    for (int i = 0; i < m; ++i) p.p[i] *= inv;
    return true;
}

static bool run_generation(
    Qwen4Sm75Engine& eng,
    Dflash2Sm75& df2,
    DraftMode mode,
    int draft_cap,
    int cursor_cap,
    float draft_conf,
    int speed_tier,
    bool use_tree,
    const std::vector<int32_t>& prompt_ids,
    int max_tokens,
    const std::unordered_set<int32_t>& eos_set,
    bool stream_stdout,
    bool debug_draft,
    std::vector<int32_t>& generated,
    GenStats& st,
    bool use_v6_p1 = true,
    bool use_pivot_tree = true,
    bool use_two_hop = false,
    PrefixCache* pcache = nullptr,
    const SamplingParams& sp = SamplingParams{})
{
    generated.clear();
    st = GenStats{};
    if (prompt_ids.empty() || max_tokens <= 0) return true;

    const bool use_df2 = (mode == DraftMode::DFLASH2 || mode == DraftMode::HYBRID) && df2.is_ready();
    const bool use_cur = (mode == DraftMode::CURSOR || mode == DraftMode::HYBRID);
    const bool greedy_fast = sp.is_greedy_fast();
    const bool use_rep = (sp.rep_penalty > 1.0f + 1e-6f);
    SplitMix64 rng(sp.seed);

    // Recent unique token list (up to 512) for repetition_penalty (zero work when rep_penalty == 1.0)
    std::vector<int32_t> rep_hist;
    std::vector<int32_t> rep_uniq;
    std::unordered_set<int32_t> rep_seen;
    auto push_rep = [&](int32_t tok) {
        if (!use_rep) return;
        rep_hist.push_back(tok);
        if (rep_seen.insert(tok).second && rep_uniq.size() < 512) {
            rep_uniq.push_back(tok);
        } else if (rep_hist.size() > 512) {
            // Rebuild from last 512 tokens lazily only when window overflows
            rep_seen.clear();
            rep_uniq.clear();
            const size_t s0 = rep_hist.size() - 512;
            for (size_t i = rep_hist.size(); i-- > s0; ) {
                if (rep_seen.insert(rep_hist[i]).second) rep_uniq.push_back(rep_hist[i]);
            }
        }
    };
    if (use_rep) {
        const size_t s0 = (prompt_ids.size() > 256) ? (prompt_ids.size() - 256) : 0;
        for (size_t i = s0; i < prompt_ids.size(); ++i) push_rep(prompt_ids[i]);
    }

    SuffixCursorDrafter cursor;
    cursor.reset();
    if (use_cur) cursor.append(prompt_ids.data(), (int)prompt_ids.size());

    // 1. Prefill prompt (with optional v8 Pillar 4 Host-RAM Prefix KV+GDN+DFlash2 Cache restore!)
    int32_t anchor_tok = 0;
    int32_t first_greedy_tok = -1;
    Top128Row first_row;
    auto on_chunk = [&](const float* d_taps, int n_ctx, int pos0) {
        if (use_df2) df2.ingest_context(d_taps, n_ctx, pos0);
    };

    int hit_P = 0;
    int hit_idx = (pcache && pcache->max_bytes > 0)
                      ? pcache->find_best(prompt_ids, use_df2, /*allow_exact=*/greedy_fast, hit_P)
                      : -1;
    bool restored_ok = false;
    double restore_ms = 0.0;
    if (hit_idx >= 0) {
        auto tr0 = std::chrono::steady_clock::now();
        const PrefixEntry& e = pcache->entries[hit_idx];
        bool ok_r = eng.restore_state_snapshot(e.eng_snap);
        if (ok_r && use_df2) ok_r = df2.restore_ring_snapshot(e.df2_snap);
        if (ok_r) {
            restored_ok = true;
            st.prefix_hit = hit_P;
            restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
    }
    if (!restored_ok) {
        hit_P = 0;
        eng.reset();
        if (use_df2) df2.reset();
    }

    auto save_cp1_at = [&](size_t cp_len, int32_t gnext) {
        if (!pcache || pcache->max_bytes == 0 || cp_len < 32) return;
        std::vector<int32_t> cp_toks(prompt_ids.begin(), prompt_ids.begin() + cp_len);
        if (pcache->has_exact(cp_toks, use_df2)) return;
        const size_t est = eng.estimate_snapshot_bytes(eng.pos()) + (use_df2 ? (11ULL * 1024ULL * 1024ULL) : 0ULL);
        if (est > pcache->max_bytes) return;
        PrefixEntry ne;
        ne.tokens = std::move(cp_toks);
        ne.greedy_next_tok = gnext;
        if (eng.save_state_snapshot(ne.eng_snap)) {
            bool ok_df = true;
            if (use_df2) ok_df = df2.save_ring_snapshot(ne.df2_snap);
            if (ok_df) pcache->put(std::move(ne));
        }
    };

    // Detect trailing Qwen4 `<think>` suffix (token 248068 within last 8 tokens) so Checkpoint #1
    // saves right BEFORE `<think>` (`...<|im_start|>assistant\n`) — guaranteeing 99.9%+ prefix cache hits
    // in BOTH official Qwen4 and legacy chat clients!
    // Also for non-greedy (temp > 0) requests without `<think>`, save Checkpoint #1 at n - 1 so an
    // identical repeat prompt hits n - 1 tokens and only recomputes 1 token to get full Top-128 logits!
    int think_split = -1;
    if (pcache && pcache->max_bytes > 0 && prompt_ids.size() >= 33) {
        const size_t scan_lo = (prompt_ids.size() > 8) ? (prompt_ids.size() - 8) : 0;
        for (size_t i = prompt_ids.size(); i-- > scan_lo; ) {
            if (prompt_ids[i] == 248068 && (int)i >= 32 && (int)i > hit_P) {
                think_split = (int)i;
                break;
            }
        }
        if (think_split < 0 && !greedy_fast && (int)prompt_ids.size() - 1 > hit_P) {
            think_split = (int)prompt_ids.size() - 1;
        }
    }

    if (restored_ok && greedy_fast && hit_P == (int)prompt_ids.size()) {
        const PrefixEntry& e = pcache->entries[hit_idx];
        anchor_tok = e.greedy_next_tok;
        first_greedy_tok = e.greedy_next_tok;
        st.pp_ms = restore_ms;
    } else {
        double pf_ms_total = 0.0;
        int cur_start = hit_P;
        if (think_split > cur_start) {
            int32_t mid_tok = 0;
            double p1_ms = 0.0;
            if (!eng.prefill(prompt_ids.data() + cur_start, think_split - cur_start, mid_tok, &p1_ms,
                             use_df2 ? std::function<void(const float*, int, int)>(on_chunk) : nullptr)) {
                return false;
            }
            pf_ms_total += p1_ms;
            save_cp1_at((size_t)think_split, mid_tok);
            cur_start = think_split;
        }
        double p2_ms = 0.0;
        if (!eng.prefill(prompt_ids.data() + cur_start, (int)prompt_ids.size() - cur_start, anchor_tok, &p2_ms,
                         use_df2 ? std::function<void(const float*, int, int)>(on_chunk) : nullptr,
                         greedy_fast ? nullptr : &first_row, sp.temp, sp.rep_penalty,
                         use_rep ? rep_uniq.data() : nullptr, use_rep ? (int)rep_uniq.size() : 0)) {
            return false;
        }
        pf_ms_total += p2_ms;
        first_greedy_tok = greedy_fast ? anchor_tok : (use_rep ? -1 : first_row.ids[0]);
        st.pp_ms = restore_ms + pf_ms_total;
        if (think_split < 0) {
            save_cp1_at(prompt_ids.size(), first_greedy_tok);
        }
    }
    if (!greedy_fast) {
        SparseDist p0 = build_dist_from_sorted_logits(first_row.ids, first_row.vals, 128, first_row.row_max, sp);
        anchor_tok = p0.sample(rng);
    }

    std::vector<int32_t> fed_tokens;
    if (pcache && pcache->max_bytes > 0) {
        fed_tokens = prompt_ids;
        fed_tokens.reserve(prompt_ids.size() + (size_t)max_tokens);
    }

    // V20.2.1: Rolling mid-think checkpoint guard for ultra-long generations (>8K thinking tokens):
    // Saves at most 1 rolling checkpoint inside <think> (at +8K, +24K, +40K, ... tokens, replacing the prior
    // mid-think checkpoint from the same turn) so even if a downstream client reformats <tool_call> or strips
    // trailing whitespace, multi-turn prefix cache STILL recovers 85-95%+ of the thinking block!
    bool seen_think_close = false;
    bool seen_tool_call   = false;
    size_t mid_cp_next_len = prompt_ids.size() + 8192;
    size_t prev_mid_cp_len = 0;

    auto emit_tok = [&](int32_t tok) -> bool {
        if (tok == 248069) seen_think_close = true; // </think>
        if (tok == 248058) seen_tool_call   = true; // <tool_call>
        generated.push_back(tok);
        push_rep(tok);
        if (use_cur) cursor.push_one(tok);
        if (stream_stdout) {
            std::printf("T %d\n", tok);
        }
        if (!eos_set.empty() && eos_set.count(tok)) return true; // hit EOS
        return (int)generated.size() >= max_tokens;
    };

    bool done = emit_tok(anchor_tok);
    if (stream_stdout) std::fflush(stdout);
    if (done) {
        st.n_gen = (int)generated.size();
        return true;
    }

    int pending_ctx_n = 0;
    int pending_ctx_pos0 = eng.pos();

    auto maybe_save_mid_cp = [&]() {
        if (!pcache || pcache->max_bytes == 0) return;
        if (seen_think_close || seen_tool_call) return;
        if (fed_tokens.size() < mid_cp_next_len || (int)fed_tokens.size() != eng.pos()) return;
        if (pcache->has_exact(fed_tokens, use_df2)) {
            mid_cp_next_len = fed_tokens.size() + 16384;
            return;
        }
        const size_t est = eng.estimate_snapshot_bytes(eng.pos()) + (use_df2 ? (11ULL * 1024ULL * 1024ULL) : 0ULL);
        // Keep mid-think CP strictly <= 45% of cache budget so final CP2 always coexists comfortably
        if (est * 2 > pcache->max_bytes) {
            mid_cp_next_len = fed_tokens.size() + 16384;
            return;
        }
        PrefixEntry ne;
        ne.tokens = fed_tokens;
        ne.greedy_next_tok = greedy_fast ? anchor_tok : -1;
        if (eng.save_state_snapshot(ne.eng_snap)) {
            bool ok_df = true;
            if (use_df2) {
                if (pending_ctx_n > 0) {
                    ok_df = df2.ingest_context(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0);
                    pending_ctx_n = 0;
                }
                if (ok_df) ok_df = df2.save_ring_snapshot(ne.df2_snap);
            }
            if (ok_df) {
                if (prev_mid_cp_len > 0) {
                    pcache->erase_prefix_len(fed_tokens.data(), prev_mid_cp_len);
                }
                prev_mid_cp_len = ne.tokens.size();
                pcache->put(std::move(ne));
            }
        }
        mid_cp_next_len = fed_tokens.size() + 16384;
    };

    // v16 Pillar II: Silicon-anchored monotonic latency model (eliminates ±10% per-bucket ema_ver[T] jitter!)
    // Exact SM75 CUDA-Graph curves scaled by a single smooth ver_scale!
    double ema_draft = 0.90;
    double base_ver[17] = {
        0.0, 6.80, 8.20, 8.75, 9.35, 9.80, 10.25, 10.70, 11.15,
        11.80, 12.20, 12.58, 12.95, 13.30, 13.62, 13.92, 14.20
    };
    if (speed_tier >= 2) {
        const double cv[17] = {
            0.0, 5.20, 6.25, 6.62, 6.95, 7.38, 7.80, 8.22, 8.60,
            9.25, 9.65, 10.05, 10.42, 10.78, 11.12, 11.45, 11.75
        };
        for (int i = 1; i <= 16; ++i) base_ver[i] = cv[i];
    } else if (speed_tier == 1) {
        const double tv[17] = {
            0.0, 5.65, 6.38, 7.06, 7.68, 8.28, 8.88, 9.48, 10.08,
            10.72, 11.30, 11.85, 12.40, 12.90, 13.40, 13.90, 14.40
        };
        for (int i = 1; i <= 16; ++i) base_ver[i] = tv[i];
    }
    if (eng.config().cold_exp_ram_pct > 0 && !eng.config().cpu_cold_moe) {
        for (int i = 1; i <= 16; ++i) base_ver[i] += 1.5 + 2.0 * (i - 1);
    } else if (eng.config().cold_exp_ram_pct > 0) {
        // v9.5 CPU AVX-VNNI co-exec hides single cold hits behind GPU hot MoE!
        for (int i = 1; i <= 16; ++i) base_ver[i] += 0.25 + 0.15 * (i - 1);
    }
    double ver_scale = 1.0;
    auto est_ver = [&](int t) -> double { return ver_scale * base_ver[t]; };
    double cal_hits = 6.5;
    double cal_pred = 7.0;
    double cal_alt_hits = 2.4;
    double cal_alt_pred = 3.2;
    double cal_cur_hits = 4.8;
    double cal_cur_pred = 6.0;
    double cal_graft_hits = 4.0;
    double cal_graft_pred = 5.0;

    auto t_gen0 = std::chrono::steady_clock::now();
    int32_t  win[16];
    int32_t  tree_parent[16];
    int32_t  tree_depth[16];
    uint32_t tree_mask[16];
    int32_t  win_path[16];
    int32_t  cand[16];
    int32_t  ext_cand[16];
    int32_t  df2_toks[Dflash2Sm75::kDrafts];
    float    df2_probs[Dflash2Sm75::kDrafts];
    Dflash2TreeCands df2_tree;

    // ========================================================================
    // v8 Pillar 5 / V20.3: Mathematically Lossless Multi-Branch Stochastic Tree Speculation!
    // Exact without-replacement multi-branch rejection sampling (SpecInfer/Sequoia):
    //   Pr(out = v) === p_target(v) at EVERY tree node (0.000 bias, 100% seed-reproducible!).
    // Completely separate from the greedy fast path below (0% overhead when temp == 0 && rep_penalty == 1)!
    // ========================================================================
    if (!greedy_fast) {
        // Static deterministic latency curve (updated for V20.3 Pinned Top16 + Fused Top128 LM Head)
        // -> same seed gives 100% reproducible tokens (0 wall-clock jitter!).
        const double st_draft_ms = 0.88;
        double st_ver_ms[9] = {0.0, 6.45, 7.95, 8.45, 8.95, 9.40, 9.85, 10.30, 10.75};
        if (speed_tier >= 2) {
            const double cv[9] = {0.0, 4.95, 6.05, 6.38, 6.65, 7.05, 7.45, 7.82, 8.15};
            for (int i = 1; i <= 8; ++i) st_ver_ms[i] = cv[i];
        } else if (speed_tier == 1) {
            const double tv[9] = {0.0, 5.75, 6.50, 7.15, 7.75, 8.35, 8.95, 9.55, 10.15};
            for (int i = 1; i <= 8; ++i) st_ver_ms[i] = tv[i];
        }
        if (eng.config().cold_exp_ram_pct > 0 && !eng.config().cpu_cold_moe) {
            for (int i = 1; i <= 8; ++i) st_ver_ms[i] += 1.5 + 2.0 * (i - 1);
        } else if (eng.config().cold_exp_ram_pct > 0) {
            for (int i = 1; i <= 8; ++i) st_ver_ms[i] += 0.25 + 0.15 * (i - 1);
        }
        struct StTreeNode {
            int32_t    tok          = 0;
            int32_t    parent       = -1;
            int32_t    depth        = 0;
            uint32_t   mask         = 1u;
            SparseDist q_prop;          // exact proposal dist from which tok was drawn
            SparseDist q_rem;           // remaining without-replacement dist for next child of this node
            double     rem_orig_m   = 0.0; // remaining probability mass of original q_u
            double     reach_p      = 1.0; // estimated prob walk reaches & accepts this node
            double     uncov_p      = 1.0; // estimated prob reaching this node wasn't accepted by earlier children
            double     step_alpha   = 1.0; // estimated conditional accept prob of this node (for Wald cal)
            bool       on_main      = false;
            bool       is_alt_slot  = false; // true for forked sibling (ci>=1) or off-main continuation
            int        alt_id       = -1;    // 0..3 if matches df2_tree.alt_tok[a] at depth 1
            int        alt_pos      = 0;     // next index into alt{a}_next[]
            int        piv_id       = -1;    // 0..3 if matches df2_tree.piv_tok[p] at piv_depth[p]
            int        piv_pos      = 0;     // next index into piv_next[p][]
            int        graft_pos    = -1;    // >=0 if expanding suffix-cursor leaf graft
            int        n_children   = 0;
            int        child_idx[8] = {};
        };
        Top128Row srows[16];
        StTreeNode nodes[16];
        Df2Top16 df2_top16;
        while (!done && (int)generated.size() < max_tokens && eng.pos() < eng.max_ctx() - 1) {
            if (stream_stdout && poll_stdin_cancel()) { done = true; break; }
            auto t_r0 = std::chrono::steady_clock::now();
            const int anchor_pos = eng.pos();
            int max_room = eng.max_ctx() - anchor_pos;
            const int sync_thresh = eng.is_tiered_kv()
                ? ((TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32)
                : ((2 + 32 + eng.config().qsa_sparse_k) * 64 - 64);
            if ((eng.is_tiered_kv() || eng.config().qsa_sparse_k > 0) && anchor_pos >= sync_thresh) {
                const int page_room = ((anchor_pos | 15) + 1) - anchor_pos;
                max_room = std::min(max_room, page_room);
            }
            const int remaining = max_tokens - (int)generated.size();
            max_room = std::min(max_room, std::max(1, remaining));
            const int32_t* rep_ptr = use_rep ? rep_uniq.data() : nullptr;
            const int rep_cnt = use_rep ? (int)rep_uniq.size() : 0;

            if ((!use_df2 && !use_cur) || remaining <= 1 || max_room < 2) {
                StepTiming tm;
                if (!eng.step_t1_stochastic(anchor_tok, sp.temp, sp.rep_penalty, rep_ptr, rep_cnt, srows[0], &tm)) return false;
                if (!fed_tokens.empty()) fed_tokens.push_back(anchor_tok);
                SparseDist pt = build_dist_from_sorted_logits(srows[0].ids, srows[0].vals, 128, srows[0].row_max, sp);
                int32_t nxt = pt.sample(rng);
                pending_ctx_n = 1;
                pending_ctx_pos0 = anchor_pos;
                double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
                st.rounds++; st.t1_rounds++;
                st.ver_ms += tm.gpu_ms; st.ple_ms += tm.ple_cpu_ms;
                if (gap > st.max_gap_ms) st.max_gap_ms = gap;
                if (gap > 20.0) st.gt20++;
                if (gap > 50.0) st.gt50++;
                if (gap > 100.0) st.gt100++;
                done = emit_tok(nxt);
                if (stream_stdout) std::fflush(stdout);
                anchor_tok = nxt;
                continue;
            }

            bool used_cursor = false;
            bool is_forked_st = false;
            int T = 1;
            double d_ms = 0.0;
            const int max_lin = std::min({draft_cap, 8, max_room});
            const bool pb_st = eng.needs_tiered_resolve();
            auto allowed_st_T = [pb_st](int t) -> bool {
                if (pb_st) return (t == 4 || t == 8);
                return (t == 2 || t == 4 || t == 6 || t == 8);
            };

            // Reset root node 0
            nodes[0] = StTreeNode{};
            nodes[0].tok = anchor_tok;
            nodes[0].parent = -1;
            nodes[0].depth = 0;
            nodes[0].mask = 1u;
            nodes[0].reach_p = 1.0;
            nodes[0].uncov_p = 1.0;
            nodes[0].on_main = true;

            if (use_cur && max_lin >= 4) {
                int c_mlen = 0; bool c_sticky = false;
                int c_n = cursor.draft(max_lin - 1, cand, use_df2 ? 6 : 2, &c_mlen, &c_sticky);
                const bool take_cur = (!use_df2 && c_n >= 3) || (use_df2 && (c_sticky || c_mlen >= 8) && c_n >= 3);
                if (take_cur) {
                    T = (c_n >= 7 && max_lin >= 8) ? 8 : 4;
                    used_cursor = true;
                    for (int i = 1; i < T; ++i) {
                        nodes[i] = StTreeNode{};
                        nodes[i].tok = cand[i - 1];
                        nodes[i].parent = i - 1;
                        nodes[i].depth = i;
                        nodes[i].mask = (1u << (i + 1)) - 1u;
                        nodes[i].q_prop = make_point_dist(cand[i - 1]);
                        nodes[i - 1].child_idx[0] = i;
                        nodes[i - 1].n_children = 1;
                        if (!eos_set.empty() && eos_set.count(cand[i - 1])) {
                            T = i + 1;
                            while (T >= 2 && !allowed_st_T(T)) --T;
                            break;
                        }
                    }
                    // Fixup parent child count if truncated
                    for (int i = 0; i < T; ++i) {
                        if (nodes[i].n_children > 0 && nodes[i].child_idx[0] >= T) nodes[i].n_children = 0;
                    }
                    if (T >= 2) {
                        if (use_df2 && pending_ctx_n > 0) {
                            auto tc0 = std::chrono::steady_clock::now();
                            df2.ingest_context(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0);
                            d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                            pending_ctx_n = 0;
                        }
                        st.cur_rounds++;
                    } else {
                        used_cursor = false;
                    }
                }
            }

            if (!used_cursor && use_df2) {
                if (!df2.draft_round(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0,
                                     anchor_tok, anchor_pos, df2_toks, df2_probs, &d_ms, &df2_tree, &df2_top16)) {
                    return false;
                }
                pending_ctx_n = 0;

                const int max_m = std::min(7, max_lin - 1);
                const double cal_main = std::clamp(cal_hits / std::max(cal_pred, 0.5), 0.35, 1.05);
                const double cal_alt  = std::clamp(cal_alt_hits / std::max(cal_alt_pred, 0.5), 0.25, std::min(0.95, cal_main));

                // Prepare root's without-replacement sampling distribution from DFlash2's selector logits
                if (sp.temp > 0.0f) {
                    nodes[0].q_rem = build_dist_from_unsorted_top16(df2_top16.tok[0], df2_top16.sel_sc[0], sp);
                } else {
                    nodes[0].q_rem = make_point_dist(df2_toks[0]);
                }
                nodes[0].rem_orig_m = (nodes[0].q_rem.n > 0) ? 1.0 : 0.0;

                // Optional leaf suffix-cursor graft candidates after DFlash2's 7-token main chain
                int ext_n = 0, ext_mlen = 0;
                if (use_cur && use_tree && max_m == 7 && max_lin > 8) {
                    ext_n = cursor.draft_from_tail(df2_toks, max_m, max_lin - 1 - max_m, ext_cand, 4, &ext_mlen);
                }

                // Helper to look up deterministic conditioned continuation for an Alt or Pivot node
                auto get_det_cont = [&](const StTreeNode& u, int32_t& ntok, double& raw_p) -> bool {
                    if (u.n_children > 0 || u.depth >= max_lin - 1) return false;
                    if (u.alt_id == 0 && u.alt_pos < 3) {
                        ntok = df2_tree.alt0_next[u.alt_pos]; raw_p = df2_tree.alt0_prob[u.alt_pos];
                        return (raw_p >= 0.14);
                    }
                    if (u.alt_id == 1 && u.alt_pos < 2) {
                        ntok = df2_tree.alt1_next[u.alt_pos]; raw_p = df2_tree.alt1_prob[u.alt_pos];
                        return (raw_p >= 0.16);
                    }
                    if (u.alt_id == 2 && u.alt_pos < 2) {
                        ntok = df2_tree.alt2_next[u.alt_pos]; raw_p = df2_tree.alt2_prob[u.alt_pos];
                        return (raw_p >= 0.18);
                    }
                    if (u.alt_id == 3 && u.alt_pos < 1) {
                        ntok = df2_tree.alt3_next; raw_p = df2_tree.alt3_prob;
                        return (raw_p >= 0.18);
                    }
                    if (u.piv_id >= 0 && u.piv_pos < 2) {
                        ntok = df2_tree.piv_next[u.piv_id][u.piv_pos]; raw_p = df2_tree.piv_next_prob[u.piv_id][u.piv_pos];
                        return (raw_p >= 0.16);
                    }
                    if (u.graft_pos >= 0 && u.graft_pos < ext_n) {
                        ntok = ext_cand[u.graft_pos];
                        raw_p = (ext_mlen >= 8) ? 0.90 : (ext_mlen >= 6 ? 0.82 : 0.72);
                        return true;
                    }
                    return false;
                };

                // Best-First Stochastic Tree Expansion (up to max_lin <= 8 nodes)
                // Every node i only depends on parent < i and earlier siblings < i, so ANY prefix 0..T-1
                // is a 100% valid, topologically sorted, mathematically exact stochastic speculation tree!
                int n_nodes = 1;
                double cum_e[17];
                cum_e[1] = 1.0;
                const int max_root_fan = use_tree ? 4 : 1;
                const int max_mid_fan  = use_tree ? 2 : 1;

                while (n_nodes < max_lin) {
                    int best_u = -1;
                    int best_act = 0; // 1 = sample from q_rem[u], 2 = deterministic continuation
                    double best_gain = 0.0;
                    double best_alpha = 0.0;
                    int32_t best_det_tok = 0;

                    for (int u = 0; u < n_nodes; ++u) {
                        if (nodes[u].depth >= max_lin - 1) continue;
                        if (nodes[u].n_children >= 8) continue;

                        // Action 1: Sample next without-replacement child from q_rem[u]
                        const int fan_lim = (u == 0) ? max_root_fan : max_mid_fan;
                        if (nodes[u].q_rem.n > 0 && nodes[u].n_children < fan_lim) {
                            const int ci = nodes[u].n_children;
                            if (ci == 0 || nodes[u].rem_orig_m >= 0.04) {
                                const int d = nodes[u].depth;
                                double alpha = 0.0;
                                if (ci == 0) {
                                    const double base_a = (sp.temp > 0.0f)
                                        ? std::clamp(0.42 + 0.55 * (double)df2_probs[d], 0.45, 0.96)
                                        : std::clamp((double)df2_probs[d], 0.15, 0.99);
                                    alpha = std::clamp(cal_main * base_a, 0.25, 0.96);
                                } else {
                                    // Without-replacement sibling covers residual target mass!
                                    const double rem_top = nodes[u].q_rem.p[0];
                                    const double base_s  = std::clamp(0.40 + 0.48 * rem_top, 0.30, 0.86);
                                    alpha = std::clamp(cal_alt * base_s, 0.20, 0.86);
                                }
                                // Slightly penalize extra forked branches for MoE token fanout cost
                                const double eff_gain = nodes[u].reach_p * nodes[u].uncov_p * alpha * (ci == 0 ? 1.0 : 0.94);
                                if (eff_gain > best_gain) {
                                    best_gain  = eff_gain;
                                    best_alpha = alpha;
                                    best_u     = u;
                                    best_act   = 1;
                                }
                            }
                        }

                        // Action 2: Deterministic DFlash2 conditioned continuation (alt0..3_next / piv_next / leaf graft)
                        if (use_tree) {
                            int32_t dtok = 0;
                            double  rp   = 0.0;
                            if (get_det_cont(nodes[u], dtok, rp)) {
                                // Under point-mass proposal delta(dtok), accept prob == p_target(dtok)
                                const double alpha = std::clamp(cal_alt * 0.72 * rp, 0.10, 0.85);
                                const double eff_gain = nodes[u].reach_p * alpha * 0.92;
                                if (eff_gain > best_gain) {
                                    best_gain    = eff_gain;
                                    best_alpha   = alpha;
                                    best_u       = u;
                                    best_act     = 2;
                                    best_det_tok = dtok;
                                }
                            }
                        }
                    }

                    if (best_u < 0 || best_gain < 0.025) break;

                    const int c = n_nodes++;
                    nodes[c] = StTreeNode{};
                    nodes[c].parent     = best_u;
                    nodes[c].depth      = nodes[best_u].depth + 1;
                    nodes[c].mask       = nodes[best_u].mask | (1u << c);
                    nodes[c].step_alpha = best_alpha;
                    nodes[c].uncov_p    = 1.0;

                    if (best_act == 1) {
                        const int ci = nodes[best_u].n_children;
                        nodes[c].q_prop      = nodes[best_u].q_rem;
                        nodes[c].tok         = nodes[c].q_prop.sample(rng);
                        nodes[c].reach_p     = nodes[best_u].reach_p * nodes[best_u].uncov_p * best_alpha;
                        nodes[c].is_alt_slot = (ci >= 1);
                        const double chosen_p = nodes[best_u].q_rem.prob_of(nodes[c].tok);
                        nodes[best_u].rem_orig_m *= std::max(0.0, 1.0 - chosen_p);
                        nodes[best_u].q_rem       = remove_token_and_renorm(nodes[best_u].q_rem, nodes[c].tok);
                        nodes[best_u].uncov_p    *= std::max(0.0, 1.0 - best_alpha);
                    } else {
                        nodes[c].q_prop      = make_point_dist(best_det_tok);
                        nodes[c].tok         = best_det_tok;
                        nodes[c].reach_p     = nodes[best_u].reach_p * best_alpha;
                        nodes[c].is_alt_slot = true;
                        nodes[best_u].uncov_p *= std::max(0.0, 1.0 - best_alpha);
                    }
                    nodes[best_u].child_idx[nodes[best_u].n_children++] = c;
                    cum_e[n_nodes] = cum_e[n_nodes - 1] + nodes[c].reach_p;

                    // Do NOT expand children past an EOS token (preserves V20.2.1 zero post-EOS invariant!)
                    const bool is_eos_tok = (!eos_set.empty() && eos_set.count(nodes[c].tok) > 0);
                    if (!is_eos_tok) {
                        const int d_prev = nodes[best_u].depth; // 0..6
                        if (best_act == 2) {
                            if (nodes[best_u].alt_id >= 0) {
                                nodes[c].alt_id  = nodes[best_u].alt_id;
                                nodes[c].alt_pos = nodes[best_u].alt_pos + 1;
                            } else if (nodes[best_u].piv_id >= 0) {
                                nodes[c].piv_id  = nodes[best_u].piv_id;
                                nodes[c].piv_pos = nodes[best_u].piv_pos + 1;
                            } else if (nodes[best_u].graft_pos >= 0) {
                                nodes[c].graft_pos = nodes[best_u].graft_pos + 1;
                            }
                        } else if (nodes[best_u].on_main && d_prev < max_m && nodes[c].tok == df2_toks[d_prev]) {
                            nodes[c].on_main = true;
                            const int d_next = nodes[c].depth;
                            if (d_next < max_m) {
                                if (sp.temp > 0.0f) {
                                    nodes[c].q_rem = build_dist_from_unsorted_top16(df2_top16.tok[d_next], df2_top16.sel_sc[d_next], sp);
                                } else {
                                    nodes[c].q_rem = make_point_dist(df2_toks[d_next]);
                                }
                                nodes[c].rem_orig_m = (nodes[c].q_rem.n > 0) ? 1.0 : 0.0;
                            } else if (d_next == max_m && ext_n > 0) {
                                nodes[c].graft_pos = 0;
                            }
                        } else if (best_u == 0 && use_tree) {
                            for (int a = 0; a < 4; ++a) {
                                if (nodes[c].tok == df2_tree.alt_tok[a]) {
                                    nodes[c].alt_id  = a;
                                    nodes[c].alt_pos = 0;
                                    break;
                                }
                            }
                        } else if (nodes[best_u].on_main && best_u > 0 && use_tree) {
                            for (int p = 0; p < 4; ++p) {
                                if (df2_tree.piv_depth[p] == d_prev && nodes[c].tok == df2_tree.piv_tok[p]) {
                                    nodes[c].piv_id  = p;
                                    nodes[c].piv_pos = 0;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Choose optimal tree size T* from warmed allowed widths {2, 4, 6, 8} ({4, 8} on page boundaries)
                double best_rate = 1.0 / (st_draft_ms + st_ver_ms[1]);
                int best_T = 1;
                for (int cand_T = 2; cand_T <= n_nodes; ++cand_T) {
                    if (!allowed_st_T(cand_T)) continue;
                    const double rate = cum_e[cand_T] / (st_draft_ms + st_ver_ms[cand_T]);
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_T = cand_T;
                    }
                }
                if (draft_conf > 0.0f) {
                    T = best_T;
                } else {
                    int ft = n_nodes;
                    while (ft >= 2 && !allowed_st_T(ft)) --ft;
                    T = (ft >= 2) ? ft : 1;
                }
                // Trim child_idx lists of remaining nodes[0..T-1] to drop any nodes >= T
                for (int u = 0; u < T; ++u) {
                    int nc = 0;
                    for (int ci = 0; ci < nodes[u].n_children; ++ci) {
                        if (nodes[u].child_idx[ci] < T) nodes[u].child_idx[nc++] = nodes[u].child_idx[ci];
                    }
                    nodes[u].n_children = nc;
                    if (nc >= 2) is_forked_st = true;
                }
                if (is_forked_st) st.tree_rounds++;
                st.df2_rounds++;
            }

            if (T < 2) {
                StepTiming tm;
                if (!eng.step_t1_stochastic(anchor_tok, sp.temp, sp.rep_penalty, rep_ptr, rep_cnt, srows[0], &tm)) return false;
                if (!fed_tokens.empty()) fed_tokens.push_back(anchor_tok);
                SparseDist pt = build_dist_from_sorted_logits(srows[0].ids, srows[0].vals, 128, srows[0].row_max, sp);
                int32_t nxt = pt.sample(rng);
                pending_ctx_n = 1;
                pending_ctx_pos0 = anchor_pos;
                double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
                st.rounds++; st.t1_rounds++;
                st.draft_ms += d_ms; st.ver_ms += tm.gpu_ms; st.ple_ms += tm.ple_cpu_ms;
                if (gap > st.max_gap_ms) st.max_gap_ms = gap;
                if (gap > 20.0) st.gt20++;
                if (gap > 50.0) st.gt50++;
                if (gap > 100.0) st.gt100++;
                done = emit_tok(nxt);
                if (stream_stdout) std::fflush(stdout);
                anchor_tok = nxt;
                continue;
            }

            for (int i = 0; i < T; ++i) {
                win[i]         = nodes[i].tok;
                tree_parent[i] = nodes[i].parent;
                tree_depth[i]  = nodes[i].depth;
                tree_mask[i]   = nodes[i].mask;
            }

            StepTiming tm;
            if (!eng.verify_tree_stochastic(win, tree_parent, tree_depth, tree_mask, T,
                                            sp.temp, sp.rep_penalty, rep_ptr, rep_cnt, srows, &tm)) return false;

            // V20.3: Exact Mathematically Lossless Multi-Branch Stochastic Tree Verification!
            int cur = 0;
            int keep = 1;
            win_path[0] = 0;
            int32_t next_tok = 0;
            double m_obs_hits = 0.0, m_obs_pred = 0.0;
            double a_obs_hits = 0.0, a_obs_pred = 0.0;
            while (true) {
                SparseDist p_cur = build_dist_from_sorted_logits(
                    srows[cur].ids, srows[cur].vals, 128, srows[cur].row_max, sp);
                bool accepted_child = false;
                for (int ci = 0; ci < nodes[cur].n_children; ++ci) {
                    const int c = nodes[cur].child_idx[ci];
                    const int32_t x = nodes[c].tok;
                    const SparseDist& q_c = nodes[c].q_prop;
                    const double px = p_cur.prob_of(x);
                    const double qx = q_c.prob_of(x);
                    const double u  = rng.next_uniform();
                    const bool acc  = (px > 0.0 && qx > 0.0 && (px >= qx || u * qx < px));
                    if (!used_cursor && use_df2) {
                        if (!nodes[c].is_alt_slot) {
                            m_obs_pred += nodes[c].step_alpha;
                            if (acc) m_obs_hits += 1.0;
                        } else {
                            a_obs_pred += nodes[c].step_alpha;
                            if (acc) a_obs_hits += 1.0;
                        }
                    }
                    if (acc) {
                        cur = c;
                        win_path[keep++] = c;
                        accepted_child = true;
                        break;
                    }
                    if (!update_residual_dist_inplace(p_cur, q_c)) {
                        break;
                    }
                }
                if (!accepted_child) {
                    next_tok = p_cur.sample(rng);
                    break;
                }
            }

            if (keep >= 2 && win_path[1] != 1) st.alt_hits++;

            // V20.2.1: NEVER commit post-EOS tokens into GPU KV/GDN or PrefixCache fed_tokens!
            if (!eos_set.empty()) {
                for (int i = 1; i < keep; ++i) {
                    if (eos_set.count(win[win_path[i]])) {
                        keep = i + 1;
                        break;
                    }
                }
            }
            if (!eng.commit_stochastic(win, T, keep, win_path)) return false;
            if (!fed_tokens.empty()) {
                for (int i = 0; i < keep; ++i) fed_tokens.push_back(win[win_path[i]]);
            }
            if (!used_cursor && use_df2) {
                if (m_obs_pred > 0.0) {
                    cal_hits = 0.94 * cal_hits + m_obs_hits;
                    cal_pred = 0.94 * cal_pred + m_obs_pred;
                }
                if (a_obs_pred > 0.0) {
                    cal_alt_hits = 0.92 * cal_alt_hits + a_obs_hits;
                    cal_alt_pred = 0.92 * cal_alt_pred + a_obs_pred;
                }
            }
            if (use_cur) cursor.notify_accept(keep - 1, used_cursor);

            pending_ctx_n = keep;
            pending_ctx_pos0 = anchor_pos;

            double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
            st.rounds++;
            st.draft_ms += d_ms; st.ver_ms += tm.gpu_ms; st.ple_ms += tm.ple_cpu_ms;
            if (gap > st.max_gap_ms) st.max_gap_ms = gap;
            if (gap > 20.0) st.gt20++;
            if (gap > 50.0) st.gt50++;
            if (gap > 100.0) st.gt100++;

            for (int i = 1; i < keep && !done; ++i) done = emit_tok(win[win_path[i]]);
            if (!done) done = emit_tok(next_tok);
            if (stream_stdout) std::fflush(stdout);
            anchor_tok = next_tok;
            if (!done) maybe_save_mid_cp();
        }
    } else
    while (!done && (int)generated.size() < max_tokens && eng.pos() < eng.max_ctx() - 1) {
        if (stream_stdout && poll_stdin_cancel()) { done = true; break; }
        auto t_r0 = std::chrono::steady_clock::now();
        const int anchor_pos = eng.pos();
        int max_room = eng.max_ctx() - anchor_pos;
        const int sync_thresh = eng.is_tiered_kv()
            ? ((TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32)
            : ((2 + 32 + eng.config().qsa_sparse_k) * 64 - 64);
        if ((eng.is_tiered_kv() || eng.config().qsa_sparse_k > 0) && anchor_pos >= sync_thresh) {
            // Synchronize T=1 and T=2..16 at every 16-token Quest/Tiered page boundary -> 100% diffs=0!
            const int page_room = ((anchor_pos | 15) + 1) - anchor_pos;
            max_room = std::min(max_room, page_room);
        }
        const int remaining = max_tokens - (int)generated.size();
        max_room = std::min(max_room, std::max(1, remaining));

        if ((!use_df2 && !use_cur) || remaining <= 1 || max_room < 2) {
            StepTiming tm;
            int32_t nxt = 0;
            if (!eng.step_t1(anchor_tok, nxt, &tm)) return false;
            if (!fed_tokens.empty()) fed_tokens.push_back(anchor_tok);
            pending_ctx_n = 1;
            pending_ctx_pos0 = anchor_pos;
            double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
            st.rounds++;
            st.t1_rounds++;
            st.ver_ms += tm.gpu_ms;
            st.ple_ms += tm.ple_cpu_ms;
            if (gap > st.max_gap_ms) st.max_gap_ms = gap;
            if (gap > 20.0) st.gt20++;
            if (gap > 50.0) st.gt50++;
            if (gap > 100.0) st.gt100++;
            done = emit_tok(nxt);
            if (stream_stdout) std::fflush(stdout);
            anchor_tok = nxt;
            continue;
        }

        static constexpr int kMaxBr = 12; // b=0 main, b=1..5 DFlash2 alt0..4, b=6..7 Suffix Multi-Branch Grafts, b=8..11 4x Mid-Chain Pivot Forks!
        bool used_cursor = false;
        bool is_forked_tree = false;
        bool used_graft = false;
        bool used_twohop = false;
        int  round_df2_main_max = 0;
        double graft_step_p = 0.80;
        int  round_blen[kMaxBr] = {};
        double round_alt_p[kMaxBr][4] = {};
        int  round_piv_parent[4] = {};
        int  round_piv_start[4]  = {-1, -1, -1, -1};
        int  cur_graft_n[2]      = {};
        int  cur_graft_mlen[2]   = {};
        int32_t cur_graft_tok[2][16] = {};
        int T = 1;
        double d_ms = 0.0;
        auto fill_linear_tree = [&](int n) {
            for (int i = 0; i < n; ++i) {
                tree_parent[i] = i - 1;
                tree_depth[i]  = i;
                tree_mask[i]   = (1u << (i + 1)) - 1u;
            }
        };

        // 2a. Zero-latency CPU Suffix/Edit Cursor check (calibrated in v6 so false n-gram hits never hurt DFlash2!)
        if (use_cur) {
            const int cur_lim = (eng.config().cold_exp_ram_pct > 0)
                                    ? std::min(cursor_cap, eng.config().cpu_cold_moe ? 8 : 6)
                                    : cursor_cap;
            int max_c = std::min(cur_lim - 1, max_room - 1);
            int c_mlen = 0;
            bool c_sticky = false;
            if (!use_df2) {
                int c_n = cursor.draft(max_c, cand, 2, &c_mlen, &c_sticky);
                const bool pb_tiered = eng.needs_tiered_resolve();
                const bool cur_allow16 = !pb_tiered || eng.has_tiered_seg_graph(16);
                if (c_n >= 15 && max_room >= 16 && cur_allow16) T = 16;
                else if (c_n >= 7 && max_room >= 8) T = 8;
                else if (c_n >= 3 && max_room >= 4) T = 4;
                if (T >= 4) {
                    used_cursor = true;
                    win[0] = anchor_tok;
                    for (int i = 1; i < T; ++i) win[i] = cand[i - 1];
                    fill_linear_tree(T);
                    st.cur_rounds++;
                }
            } else if (!use_v6_p1) {
                // Legacy v5 exclusive cursor behavior (kept for zero-drift A/B!)
                int min_m = (anchor_pos >= 1536 ? 6 : 5);
                int c_n = cursor.draft(max_c, cand, min_m, &c_mlen, &c_sticky);
                const bool pb_tiered = eng.needs_tiered_resolve();
                const bool cur_allow16 = !pb_tiered || eng.has_tiered_seg_graph(16);
                if (c_n >= 15 && max_room >= 16 && cur_allow16) T = 16;
                else if (c_n >= 7 && max_room >= 8) T = 8;
                else if (c_n >= 3 && max_room >= 4) T = 4;
                if (T >= 4) {
                    used_cursor = true;
                    win[0] = anchor_tok;
                    for (int i = 1; i < T; ++i) win[i] = cand[i - 1];
                    fill_linear_tree(T);
                    if (pending_ctx_n > 0) {
                        auto tc0 = std::chrono::steady_clock::now();
                        df2.ingest_context(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0);
                        d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                        pending_ctx_n = 0;
                    }
                    st.cur_rounds++;
                }
            } else {
                // v6 Pillar 1: Calibrated Cursor-First + Moderate-Match Root Tree Grafting!
                int c_n = cursor.draft(max_c, cand, 4, &c_mlen, &c_sticky);
                const double cal_cur = std::clamp(cal_cur_hits / std::max(cal_cur_pred, 0.5), 0.15, 0.98);
                const int strong_m = (anchor_pos >= 1536 ? 8 : 6);
                const bool take_cursor_first =
                    (c_sticky && cal_cur >= 0.35) ||
                    (c_mlen >= strong_m && c_n >= 7 && cal_cur >= 0.45) ||
                    (c_mlen >= strong_m + 2 && c_n >= 4 && cal_cur >= 0.40);
                if (take_cursor_first) {
                    const bool pb_tiered = eng.needs_tiered_resolve();
                    const bool cur_allow16 = !pb_tiered || eng.has_tiered_seg_graph(16);
                    if (c_n >= 15 && (c_sticky || c_mlen >= 8) && max_room >= 16 && cal_cur >= 0.55 && cur_allow16) T = 16;
                    else if (c_n >= 7 && max_room >= 8) T = 8;
                    else if (c_n >= 3 && max_room >= 4) T = 4;
                    if (T >= 4) {
                        used_cursor = true;
                        win[0] = anchor_tok;
                        for (int i = 1; i < T; ++i) win[i] = cand[i - 1];
                        fill_linear_tree(T);
                        if (pending_ctx_n > 0) {
                            auto tc0 = std::chrono::steady_clock::now();
                            df2.ingest_context(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0);
                            d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                            pending_ctx_n = 0;
                        }
                        st.cur_rounds++;
                    }
                } else if (c_n >= 1 && c_mlen >= 5 && cal_cur >= 0.42) {
                    // v11 Phase 3: Save up to 2 distinct suffix branches (min_match=5) for zero-cost root tree grafting!
                    int mb_n = cursor.draft_multi_branch(4, cur_graft_tok, cur_graft_n, cur_graft_mlen, 5);
                    if (mb_n <= 0) {
                        cur_graft_n[0] = std::min(c_n, 4);
                        cur_graft_mlen[0] = c_mlen;
                        for (int k = 0; k < cur_graft_n[0]; ++k) cur_graft_tok[0][k] = cand[k];
                    }
                }
            }
        }

        // 2b. SM75 INT8 Tensor Core DFlash2 (+ v6 Wide Zero-VRAM Root-Fanout Tree T<=16 & Suffix-Tail Grafting!)
        if (!used_cursor && use_df2) {
            if (!df2.draft_round(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0,
                                 anchor_tok, anchor_pos, df2_toks, df2_probs, &d_ms, &df2_tree)) {
                return false;
            }
            pending_ctx_n = 0;
            if (d_ms > 0.2 && d_ms < 10.0) ema_draft = 0.85 * ema_draft + 0.15 * d_ms;
            // In long-ctx dense mode (>=32K, no Quest sparse) or CPU cold-exp mode stay in T<=8 (saves graph VRAM & peak hybrid speed);
            // in legacy GPU-UVA cold-exp mode stay in T<=6 (gt50=0).
            const bool cap_dense_long = (anchor_pos >= 32768 && eng.config().qsa_sparse_k == 0);
            const bool cap_cold_uva   = (eng.config().cold_exp_ram_pct > 0 && !eng.config().cpu_cold_moe);
            const bool cap_cold_cpu   = (eng.config().cold_exp_ram_pct > 0 && eng.config().cpu_cold_moe);
            const bool pb_tiered      = eng.needs_tiered_resolve();
            const bool pb_has_16      = pb_tiered && eng.has_tiered_seg_graph(16);
            const bool pb_has_12      = pb_tiered && eng.has_tiered_seg_graph(12);
            const bool has_ver_12     = eng.has_ver_graph(12);
            const int lin_lim  = std::min({draft_cap, cap_cold_uva ? 6 : 8, max_room});
            const bool allow_wide = use_v6_p1 && !cap_dense_long && !cap_cold_uva && !cap_cold_cpu && (!pb_tiered || pb_has_16 || pb_has_12);
            const int tree_lim = allow_wide ? std::min(pb_tiered ? (pb_has_16 ? 16 : 12) : 16, max_room) : lin_lim;
            if (draft_conf > 0.0f && use_tree && lin_lim >= 2) {
                const double cal_main = std::clamp(cal_hits / std::max(cal_pred, 0.5), 0.45, 1.05);
                const double cal_alt  = std::clamp(cal_alt_hits / std::max(cal_alt_pred, 0.5), 0.30, std::min(0.95, cal_main));
                // v12 Phase 4: MoE-fanout-aware branch cost (empirically calibrated across 4 domains on SM75!)
                const double branch_cost_ms = 0.15;
                struct TreeNode { int b; int d; int32_t tok; double g; };
                TreeNode cands[64];
                int nc = 0;

                const bool lean_graphs = eng.is_tiered_kv();
                // V19 Pillar IV: T=3 is strictly Pareto-dominated by T=4 on SM75 (7.27>7.24ms CR, 10.20>10.11ms LL)
                // -> prune T=3 from allowed_T & warm_ts (+3.5..+7.3 t/s non-lean & saves 1 full 603-node CUDA Graph)!
                auto allowed_T = [lean_graphs, pb_tiered, pb_has_12, pb_has_16, has_ver_12](int t) -> bool {
                    if (pb_tiered) return (t == 4 || t == 8 || (t == 12 && pb_has_12) || (t == 16 && pb_has_16));
                    if (lean_graphs) return (t == 2 || t == 4 || t == 6 || t == 8 || (t == 12 && has_ver_12) || t == 16);
                    return (t == 2 || (t >= 4 && t <= 8) || t == 10 || t == 12 || t == 14 || t == 16);
                };

                // 1. Evaluate best pure linear chain first (zero branch overhead!)
                double best_rate = 1.0 / (ema_draft + est_ver(1));
                int best_T = 1;
                int best_blen[kMaxBr] = {};
                int32_t btok_all[kMaxBr][15] = {};

                double surv = 1.0;
                double lin_e = 1.0;
                double main_surv_at[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                const int max_m = std::min(7, lin_lim - 1);
                round_df2_main_max = max_m;
                for (int k = 0; k < max_m; ++k) {
                    double rp = std::clamp((double)df2_probs[k], 0.0, 0.995);
                    double cp = std::clamp(cal_main * rp, 0.0, 0.995);
                    surv *= cp;
                    main_surv_at[k + 1] = surv;
                    lin_e += surv;
                    btok_all[0][k] = df2_toks[k];
                    cands[nc++] = {0, k, df2_toks[k], surv};
                    int cand_T = k + 2;
                    if (allowed_T(cand_T)) {
                        double rate = lin_e / (ema_draft + est_ver(cand_T));
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_T = cand_T;
                            for (int b = 0; b < kMaxBr; ++b) best_blen[b] = 0;
                            best_blen[0] = k + 1;
                        }
                    }
                }
                const double surv_end = surv;

                // 1b. v16 Pillar II: Unified Leaf-Node 4..6-Gram Suffix Grafting directly inside b=0 candidate pool!
                //     Extends DFlash2's main chain beyond depth 7 (up to depth 15) for BOTH linear AND forked trees!
                //     Automatically competes with root/mid forks by exact expected gain & obeys b64_room/max_room (0 diffs)!
                if (use_v6_p1 && use_cur && max_m >= 4 && surv_end >= 0.18 && tree_lim > max_m + 1 && remaining > max_m + 1) {
                    const int max_ext = std::min(15 - max_m, tree_lim - 1 - max_m);
                    int ext_mlen = 0;
                    int ext_n = cursor.draft_from_tail(df2_toks, max_m, max_ext, ext_cand, 4, &ext_mlen);
                    if (ext_n >= 1) {
                        const double cal_g = std::clamp(cal_graft_hits / std::max(cal_graft_pred, 0.5), 0.30, 0.98);
                        const double base_p = (ext_mlen >= 8) ? 0.92 : (ext_mlen >= 6 ? 0.84 : 0.76);
                        const double step_p = std::clamp(cal_g * base_p, 0.30, 0.96);
                        graft_step_p = base_p;
                        double g_surv = surv_end;
                        double g_e = lin_e;
                        for (int k = 0; k < ext_n; ++k) {
                            g_surv *= step_p;
                            if (g_surv < 0.03) break;
                            g_e += g_surv;
                            const int d_ext = max_m + k;
                            btok_all[0][d_ext] = ext_cand[k];
                            cands[nc++] = {0, d_ext, ext_cand[k], g_surv};
                            int cand_T = d_ext + 2;
                            if (allowed_T(cand_T)) {
                                double rate = g_e / (ema_draft + est_ver(cand_T));
                                if (rate > best_rate) {
                                    best_rate = rate;
                                    best_T = cand_T;
                                    for (int b = 0; b < kMaxBr; ++b) best_blen[b] = 0;
                                    best_blen[0] = d_ext + 1;
                                }
                            }
                        }
                    }
                }

                // 2. Add distinct secondary root branches (v5: 3 alts; v6: up to 5 DFlash2 alts w/ depth 2..4 + Cursor Root Graft!)
                int32_t seen_root[kMaxBr] = {df2_toks[0], -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                int n_seen = 1;
                constexpr double kAltContDisc = 0.65;
                const int max_a = use_v6_p1 ? 5 : 3;
                for (int a = 0; a < max_a; ++a) {
                    int32_t atok = df2_tree.alt_tok[a];
                    double  ap   = std::clamp((double)df2_tree.alt_prob[a], 0.0, 0.90);
                    bool dup = (ap < 0.05);
                    for (int s = 0; s < n_seen; ++s) if (atok == seen_root[s]) dup = true;
                    if (dup) continue;
                    seen_root[n_seen++] = atok;
                    int br = a + 1;
                    round_alt_p[br][0] = ap;
                    double cg = std::clamp(cal_alt * ap, 0.0, 0.90);
                    btok_all[br][0] = atok;
                    cands[nc++] = {br, 0, atok, cg};

                    auto push_cont = [&](int d_idx, int32_t ntok, float raw_p, double min_prev_g) {
                        if (cg < min_prev_g) return;
                        double rp = std::clamp((double)raw_p, 0.0, 0.95);
                        double dp = kAltContDisc * rp;
                        round_alt_p[br][d_idx] = dp;
                        cg *= std::clamp(cal_alt * dp, 0.0, 0.90);
                        btok_all[br][d_idx] = ntok;
                        cands[nc++] = {br, d_idx, ntok, cg};
                    };
                    if (a == 0 && ap >= 0.10) {
                        push_cont(1, df2_tree.alt0_next[0], df2_tree.alt0_prob[0], 0.04);
                        if (use_v6_p1) {
                            push_cont(2, df2_tree.alt0_next[1], df2_tree.alt0_prob[1], 0.04);
                            push_cont(3, df2_tree.alt0_next[2], df2_tree.alt0_prob[2], 0.045);
                        }
                    } else if (a == 1 && ap >= 0.12) {
                        push_cont(1, df2_tree.alt1_next[0], df2_tree.alt1_prob[0], 0.04);
                        if (use_v6_p1) {
                            push_cont(2, df2_tree.alt1_next[1], df2_tree.alt1_prob[1], 0.045);
                        }
                    } else if (use_v6_p1 && a == 2 && ap >= 0.14) {
                        push_cont(1, df2_tree.alt2_next[0], df2_tree.alt2_prob[0], 0.05);
                        push_cont(2, df2_tree.alt2_next[1], df2_tree.alt2_prob[1], 0.05);
                    } else if (use_v6_p1 && a == 3 && ap >= 0.15) {
                        push_cont(1, df2_tree.alt3_next, df2_tree.alt3_prob, 0.05);
                    }
                }

                // 2b. v11 Phase 3: Relaxed Multi-Branch Suffix Root Grafts (branches 6..7, df2_probs[0] < 0.80, mlen >= 5)
                if (use_v6_p1 && df2_probs[0] < 0.80f) {
                    const double cal_cur = std::clamp(cal_cur_hits / std::max(cal_cur_pred, 0.5), 0.15, 0.95);
                    for (int gb = 0; gb < 2; ++gb) {
                        if (cur_graft_n[gb] < 1) continue;
                        int32_t ctok = cur_graft_tok[gb][0];
                        bool dup = false;
                        for (int s = 0; s < n_seen; ++s) if (ctok == seen_root[s]) dup = true;
                        if (dup) continue;
                        seen_root[n_seen++] = ctok;
                        const int br = 6 + gb;
                        double ap = std::clamp(0.18 + 0.05 * (cur_graft_mlen[gb] - 5), 0.18, 0.40);
                        round_alt_p[br][0] = ap;
                        double cg = std::clamp(cal_cur * ap, 0.0, 0.48);
                        btok_all[br][0] = ctok;
                        cands[nc++] = {br, 0, ctok, cg};
                        const int max_gd = std::min(cur_graft_n[gb], std::min(4, max_room - 1));
                        for (int d = 1; d < max_gd; ++d) {
                            double dp = 0.72 * cal_cur;
                            round_alt_p[br][d] = dp;
                            cg *= std::clamp(dp, 0.0, 0.86);
                            if (cg < 0.03) break;
                            btok_all[br][d] = cur_graft_tok[gb][d];
                            cands[nc++] = {br, d, cur_graft_tok[gb][d], cg};
                        }
                    }
                }

                // 2c. v11 Phase 3: Unified 4-Slot Mid-Chain Pivot Competition (DFlash2 + 262K Suffix Mid-Chain Grafting!)
                //     Competes DFlash2's mid-chain forks against zero-cost (<2 us) 262K suffix matches at uncertain depths!
                //     Enforces tree_depth < max_room so 16-tok page boundaries stay 100% exact (diffs = 0!).
                if (use_v6_p1 && use_pivot_tree && max_room >= 3) {
                    struct MidPivCand {
                        int piv_d;
                        int len;
                        int32_t tok[4];
                        double raw_p[4];
                        double g[4];
                        double total_g;
                    };
                    MidPivCand pcands[10];
                    int n_pc = 0;
                    int32_t df2_piv_at[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                    const int max_piv_d = std::min(max_m, max_room - 2);

                    for (int p = 0; p < 4; ++p) {
                        const int piv_d = df2_tree.piv_depth[p];
                        if (piv_d < 1 || piv_d > max_piv_d || df2_tree.piv_prob[p] < 0.07f) continue;
                        const double pp = std::clamp((double)df2_tree.piv_prob[p], 0.0, 0.90);
                        double cg = main_surv_at[piv_d] * std::clamp(cal_alt * pp, 0.0, 0.90);
                        if (cg < 0.035) continue;
                        if (piv_d < 8 && df2_piv_at[piv_d] < 0) df2_piv_at[piv_d] = df2_tree.piv_tok[p];
                        MidPivCand& mc = pcands[n_pc++];
                        mc.piv_d = piv_d;
                        mc.len = 1;
                        mc.tok[0] = df2_tree.piv_tok[p];
                        mc.raw_p[0] = pp;
                        mc.g[0] = cg;
                        mc.total_g = cg;
                        const int max_ck = (p < 2) ? 2 : 1;
                        for (int k = 0; k < max_ck; ++k) {
                            if (piv_d + 1 + k >= 7 || piv_d + 2 + k >= max_room || cg < 0.035) break;
                            double rp = std::clamp((double)df2_tree.piv_next_prob[p][k], 0.0, 0.95);
                            double dp = kAltContDisc * rp;
                            cg *= std::clamp(cal_alt * dp, 0.0, 0.90);
                            if (cg < 0.03) break;
                            mc.tok[mc.len] = df2_tree.piv_next[p][k];
                            mc.raw_p[mc.len] = dp;
                            mc.g[mc.len] = cg;
                            mc.total_g += cg;
                            mc.len++;
                        }
                    }

                    // v11 Phase 3: Zero-Cost 262K Mid-Chain Suffix Pivot Injection (min_match=5, preserves strong DFlash2 pivots!)
                    if (use_cur) {
                        const double cal_cur = std::clamp(cal_cur_hits / std::max(cal_cur_pred, 0.5), 0.15, 0.95);
                        const int d_lim = std::min({5, max_m - 1, max_piv_d});
                        for (int d = 1; d <= d_lim && n_pc < 10; ++d) {
                            if (df2_probs[d] >= 0.72f || main_surv_at[d] < 0.25) continue;
                            int max_s = std::min({3, 7 - d, max_room - 1 - d});
                            if (max_s < 1) continue;
                            int32_t sp_toks[4];
                            int sp_mlen = 0;
                            int sp_n = cursor.draft_from_mid_prefix(
                                df2_toks, d, max_s, sp_toks, 5, df2_toks[d], df2_piv_at[d], &sp_mlen);
                            if (sp_n < 1) continue;
                            bool dup_piv = false;
                            for (int e = 0; e < n_pc; ++e) {
                                if (pcands[e].piv_d == d && pcands[e].tok[0] == sp_toks[0]) { dup_piv = true; break; }
                            }
                            if (dup_piv) continue;
                            const double ap = std::clamp(0.18 + 0.06 * (sp_mlen - 5), 0.18, 0.48);
                            double cg = main_surv_at[d] * std::clamp(cal_cur * ap, 0.0, 0.50);
                            if (cg < 0.04) continue;
                            MidPivCand& mc = pcands[n_pc++];
                            mc.piv_d = d;
                            mc.len = 1;
                            mc.tok[0] = sp_toks[0];
                            mc.raw_p[0] = ap;
                            mc.g[0] = cg;
                            // Give DFlash2 neural pivots natural priority unless suffix match is long (>= 6 tokens)
                            mc.total_g = (sp_mlen >= 6) ? cg : (0.65 * cg);
                            for (int k = 1; k < sp_n; ++k) {
                                double dp = 0.74 * cal_cur;
                                cg *= std::clamp(dp, 0.0, 0.88);
                                if (cg < 0.03) break;
                                mc.tok[mc.len] = sp_toks[k];
                                mc.raw_p[mc.len] = dp;
                                mc.g[mc.len] = cg;
                                mc.total_g += (sp_mlen >= 6) ? cg : (0.65 * cg);
                                mc.len++;
                            }
                        }
                    }

                    // Rank all DFlash2 + Suffix mid-chain pivots by expected gain and assign top 4 to GPU slots 8..11!
                    if (n_pc > 1) {
                        std::stable_sort(pcands, pcands + n_pc, [](const MidPivCand& a, const MidPivCand& b) {
                            return a.total_g > b.total_g;
                        });
                    }
                    const int use_np = std::min(n_pc, 4);
                    for (int p = 0; p < use_np; ++p) {
                        const MidPivCand& mc = pcands[p];
                        const int br = 8 + p;
                        round_piv_parent[p] = mc.piv_d;
                        for (int j = 0; j < mc.len && nc < 64; ++j) {
                            round_alt_p[br][j] = mc.raw_p[j];
                            btok_all[br][j]    = mc.tok[j];
                            cands[nc++]        = {br, j, mc.tok[j], mc.g[j]};
                        }
                    }
                }

                // Odyssey Canto I: 100% 0-ULP QSA IMMA.8816 parity across 64-tok block boundaries!
                // Primary chain (b=0) crosses 64-tok boundaries bit-exact via is_prim_cross();
                // secondary/pivot branches diverging BEFORE a 64-tok boundary must not cross it
                // (otherwise they use FP32 tail on the prior 64-tok block vs T=1's IMMA.8816!).
                const int b64_room = 64 - (anchor_pos & 63);
                if (b64_room <= 15) {
                    int nc2 = 0;
                    for (int k = 0; k < nc; ++k) {
                        const TreeNode& nd = cands[k];
                        if (nd.b == 0) {
                            cands[nc2++] = nd;
                        } else if (nd.b < 8) {
                            if (nd.d + 1 < b64_room) cands[nc2++] = nd;
                        } else {
                            const int piv_d = round_piv_parent[nd.b - 8];
                            if (piv_d >= b64_room || (piv_d + 1 + nd.d) < b64_room) cands[nc2++] = nd;
                        }
                    }
                    nc = nc2;
                }

                // 3. Greedy-optimal Zero-VRAM Multi-Fork Dynamic Probability Tree across ALL widths {2..8, 10, 12, 14, 16}!
                std::stable_sort(cands, cands + nc, [](const TreeNode& x, const TreeNode& y) {
                    if (x.g != y.g) return x.g > y.g;
                    if (x.b != y.b) return x.b < y.b;
                    return x.d < y.d;
                });

                double e_acc = 1.0;
                int cur_blen[kMaxBr] = {};
                int max_pick = std::min(nc, tree_lim - 1);
                for (int k = 0; k < max_pick; ++k) {
                    const TreeNode& nd = cands[k];
                    e_acc += nd.g;
                    if (nd.d + 1 > cur_blen[nd.b]) cur_blen[nd.b] = nd.d + 1;
                    int n_extra_br = 0;
                    for (int b = 1; b < kMaxBr; ++b) n_extra_br += (cur_blen[b] > 0);
                    int cand_T = k + 2;
                    bool valid_T = allowed_T(cand_T);
                    bool piv_ok  = true;
                    for (int p = 0; p < 4; ++p) {
                        if (cur_blen[8 + p] > 0 && !(round_piv_parent[p] >= 1 && cur_blen[0] >= round_piv_parent[p])) {
                            piv_ok = false;
                            break;
                        }
                    }
                    if (valid_T && piv_ok && cur_blen[0] >= 1 && n_extra_br > 0) {
                        double rate = e_acc / (ema_draft + est_ver(cand_T) + n_extra_br * branch_cost_ms);
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_T = cand_T;
                            for (int b = 0; b < kMaxBr; ++b) best_blen[b] = cur_blen[b];
                        }
                    }
                }

                T = best_T;
                for (int b = 0; b < kMaxBr; ++b) round_blen[b] = best_blen[b];
                if (round_blen[0] > max_m) {
                    used_graft = true;
                    st.graft_rounds++;
                }

                if (T >= 2) {
                    win[0] = anchor_tok;
                    tree_parent[0] = -1;
                    tree_depth[0]  = 0;
                    tree_mask[0]   = 1u;
                    int cur = 1;
                    for (int b = 0; b < kMaxBr; ++b) {
                        if (best_blen[b] <= 0) continue;
                        const bool is_piv = (b >= 8);
                        int p = is_piv ? round_piv_parent[b - 8] : 0;
                        int base_d = is_piv ? round_piv_parent[b - 8] : 0;
                        if (is_piv) round_piv_start[b - 8] = cur;
                        for (int d = 0; d < best_blen[b]; ++d) {
                            win[cur]         = btok_all[b][d];
                            tree_parent[cur] = p;
                            tree_depth[cur]  = base_d + d + 1;
                            tree_mask[cur]   = tree_mask[p] | (1u << cur);
                            p = cur;
                            ++cur;
                        }
                    }
                    int extra_tot = 0;
                    for (int b = 1; b < kMaxBr; ++b) extra_tot += best_blen[b];
                    is_forked_tree = (extra_tot > 0);
                    if (is_forked_tree) {
                        st.tree_rounds++;
                        if (T > 8) st.wide_rounds++;
                    }
                }

                // 5. v7 Pillar 3d: Empirical 2-Hop DFlash2 Rollout Probe (opt-in via --two-hop)
                if (use_two_hop && !used_graft && !is_forked_tree && T == 8 && max_m == 7 &&
                    surv_end >= 0.55 && max_room >= 15 && remaining >= 14) {
                    int32_t hop2_toks[Dflash2Sm75::kDrafts];
                    float   hop2_probs[Dflash2Sm75::kDrafts];
                    double  hop2_ms = 0.0;
                    if (df2.draft_round(eng.d_taps_packed(), 0, 0,
                                        df2_toks[6], anchor_pos + 7,
                                        hop2_toks, hop2_probs, &hop2_ms, nullptr)) {
                        d_ms += hop2_ms;
                        double h_surv = surv_end;
                        double h_e    = lin_e;
                        int best_h_T  = 8;
                        double best_h_rate = lin_e / (ema_draft + hop2_ms + est_ver(8));
                        for (int k = 0; k < 7; ++k) {
                            double cp = std::clamp(cal_main * 0.90 * (double)hop2_probs[k], 0.0, 0.98);
                            h_surv *= cp;
                            h_e += h_surv;
                            int cand_T = 9 + k;
                            if (allowed_T(cand_T)) {
                                double rate = h_e / (ema_draft + hop2_ms + est_ver(cand_T));
                                if (rate > best_h_rate) { best_h_rate = rate; best_h_T = cand_T; }
                            }
                        }
                        if (best_h_T > 8) {
                            T = best_h_T;
                            for (int i = 8; i < T; ++i) win[i] = hop2_toks[i - 8];
                            fill_linear_tree(T);
                            used_twohop = true;
                            st.twohop_rounds++;
                        }
                    }
                }
            } else if (draft_conf > 0.0f) {
                // Linear-only adaptive T* fallback (--no-tree)
                const double cal = std::clamp(cal_hits / std::max(cal_pred, 0.5), 0.45, 1.05);
                double best_rate = 1.0 / (ema_draft + est_ver(1));
                int best_T = 1;
                double surv = 1.0;
                double e_acc = 1.0;
                for (int k = 1; k < lin_lim; ++k) {
                    double rp = std::clamp((double)df2_probs[k - 1], 0.0, 0.995);
                    double pk = std::clamp(cal * rp, 0.0, 0.995);
                    surv *= pk;
                    e_acc += surv;
                    int cand_T = k + 1;
                    if (eng.is_tiered_kv() && (pb_tiered ? !(cand_T == 4 || cand_T == 8) : !(cand_T == 2 || cand_T == 4 || cand_T == 6 || cand_T == 8 || cand_T == 16))) continue;
                    double rate = e_acc / (ema_draft + est_ver(cand_T));
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_T = cand_T;
                    }
                }
                T = best_T;
                round_blen[0] = std::max(0, T - 1);
                win[0] = anchor_tok;
                for (int i = 1; i < T; ++i) win[i] = df2_toks[i - 1];
                fill_linear_tree(T);
            } else {
                T = std::max(2, lin_lim);
                win[0] = anchor_tok;
                for (int i = 1; i < T; ++i) win[i] = df2_toks[i - 1];
                fill_linear_tree(T);
            }
            st.df2_rounds++;
        }

        // V20.2.1: Prune any speculative draft nodes strictly AFTER an EOS token so verify_tree NEVER
        // commits hallucinated post-EOS tokens (e.g. \n<|im_start|>user vs tool) into KV/GDN & PrefixCache!
        // Costs <20 ns on normal rounds (0 EOS in win[1..T-1]) and preserves 100% bit-exact parity!
        if (T >= 2 && !eos_set.empty()) {
            bool has_post_eos = false;
            bool is_eos_or_after[16] = {};
            for (int i = 1; i < T; ++i) {
                const int p = tree_parent[i];
                if (p >= 1 && is_eos_or_after[p]) {
                    has_post_eos = true;
                    is_eos_or_after[i] = true;
                } else if (eos_set.count(win[i])) {
                    is_eos_or_after[i] = true;
                }
            }
            if (has_post_eos) {
                int32_t  n_win[16];
                int32_t  n_par[16];
                int32_t  n_dep[16];
                uint32_t n_msk[16];
                int      remap[16];
                for (int i = 0; i < 16; ++i) remap[i] = -1;
                n_win[0] = win[0]; n_par[0] = -1; n_dep[0] = 0; n_msk[0] = 1u; remap[0] = 0;
                int nT = 1;
                for (int i = 1; i < T; ++i) {
                    const int p = tree_parent[i];
                    if (p < 0 || remap[p] < 0 || (p >= 1 && eos_set.count(win[p]))) continue;
                    const int np = remap[p];
                    remap[i]    = nT;
                    n_win[nT]   = win[i];
                    n_par[nT]   = np;
                    n_dep[nT]   = n_dep[np] + 1;
                    n_msk[nT]   = n_msk[np] | (1u << nT);
                    ++nT;
                }
                const bool pb_t = eng.needs_tiered_resolve();
                auto is_warm_T = [&](int wt) -> bool {
                    if (wt < 2) return false;
                    if (!eng.config().use_graphs) return true;
                    return pb_t ? eng.has_tiered_seg_graph(wt) : eng.has_ver_graph(wt);
                };
                while (nT >= 2 && !is_warm_T(nT)) --nT;
                T = nT;
                for (int i = 0; i < T; ++i) {
                    win[i]         = n_win[i];
                    tree_parent[i] = n_par[i];
                    tree_depth[i]  = n_dep[i];
                    tree_mask[i]   = n_msk[i];
                }
                is_forked_tree = false;
                used_graft = false;
                for (int b = 0; b < kMaxBr; ++b) round_blen[b] = 0;
                for (int p = 0; p < 4; ++p) round_piv_start[p] = -1;
            }
        }

        // 2c. Fallback to ultra-fast T=1 if cursor-only found no match OR adaptive T* chose T=1!
        if (T < 2) {
            StepTiming tm;
            int32_t nxt = 0;
            if (!eng.step_t1(anchor_tok, nxt, &tm)) return false;
            if (!fed_tokens.empty()) fed_tokens.push_back(anchor_tok);
            if (st.rounds > 0 && tm.gpu_ms > 2.5 && tm.gpu_ms < 25.0) {
                const double obs_r = std::clamp(tm.gpu_ms / base_ver[1], 0.72, 1.65);
                const double a = (st.rounds < 10) ? 0.15 : 0.08;
                ver_scale = (1.0 - a) * ver_scale + a * obs_r;
            }
            pending_ctx_n = 1;
            pending_ctx_pos0 = anchor_pos;
            double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
            st.rounds++;
            st.t1_rounds++;
            st.draft_ms += d_ms;
            st.ver_ms += tm.gpu_ms;
            st.ple_ms += tm.ple_cpu_ms;
            if (gap > st.max_gap_ms) st.max_gap_ms = gap;
            if (gap > 20.0) st.gt20++;
            if (gap > 50.0) st.gt50++;
            if (gap > 100.0) st.gt100++;
            done = emit_tok(nxt);
            if (stream_stdout) std::fflush(stdout);
            anchor_tok = nxt;
            continue;
        }

        // 3. Target SM75 Speculative Verify (Linear OR Zero-VRAM Root-Branch Tree) + Async GPU Commit!
        int keep = 0;
        int32_t next_tok = 0;
        StepTiming tm;
        if (!eng.verify_tree(win, tree_parent, tree_depth, tree_mask, T, keep, next_tok, win_path, &tm)) return false;
        if (!fed_tokens.empty()) {
            for (int i = 0; i < keep; ++i) fed_tokens.push_back(win[win_path[i]]);
        }

        const bool alt_won = (keep >= 2 && win_path[1] != 1);
        int win_piv = -1;
        if (!alt_won) {
            for (int p = 0; p < 4; ++p) {
                if (round_piv_start[p] > 0 && round_piv_parent[p] >= 1 &&
                    keep > round_piv_parent[p] + 1 && win_path[round_piv_parent[p] + 1] == round_piv_start[p]) {
                    win_piv = p;
                    break;
                }
            }
        }
        const bool piv_won = (win_piv >= 0);
        if (alt_won) st.alt_hits++;
        if (piv_won) st.piv_hits++;

        // Update single anchored silicon scale & Wald-unbiased primary/alt/pivot/cursor/graft calibration!
        if (st.rounds > 0 && T >= 2 && T <= 16 && tm.gpu_ms > 2.5 && tm.gpu_ms < 35.0) {
            const double obs_r = std::clamp(tm.gpu_ms / base_ver[T], 0.72, 1.65);
            const double a = (st.rounds < 10) ? 0.15 : 0.08;
            ver_scale = (1.0 - a) * ver_scale + a * obs_r;
        }
        if (used_cursor && T >= 2) {
            int c_obs = std::min(keep, T - 1);
            cal_cur_hits = 0.88 * cal_cur_hits + (double)(keep - 1);
            cal_cur_pred = 0.88 * cal_cur_pred + (double)c_obs;
        }
        if (!used_cursor && use_df2 && T >= 2 && round_blen[0] > 0) {
            // Wald optional-stopping unbiased estimator on observed primary DFlash2 prefix trials (strictly <= df2_main_max)!
            const int df2_m = (round_df2_main_max > 0) ? std::min(round_blen[0], round_df2_main_max) : std::min(round_blen[0], 7);
            const int wp_par = piv_won ? round_piv_parent[win_piv] : 0;
            int m_obs  = alt_won ? 1 : (piv_won ? std::min(wp_par + 1, df2_m) : std::min(keep, df2_m));
            double m_sum_p = 0.0;
            for (int i = 0; i < m_obs; ++i) m_sum_p += (double)df2_probs[i];
            double m_hits = alt_won ? 0.0 : (piv_won ? (double)std::min(wp_par, df2_m) : (double)std::min(keep - 1, df2_m));
            cal_hits = 0.94 * cal_hits + m_hits;
            cal_pred = 0.94 * cal_pred + m_sum_p;

            if (is_forked_tree) {
                double a_sum_p = 0.0;
                int win_b = -1;
                int off = 1 + round_blen[0];
                for (int b = 1; b < 8; ++b) {
                    if (round_blen[b] > 0) {
                        a_sum_p += round_alt_p[b][0];
                        if (alt_won && win_path[1] == off) win_b = b;
                        off += round_blen[b];
                    }
                }
                for (int p = 0; p < 4; ++p) {
                    const int br = 8 + p;
                    if (round_blen[br] > 0 && !alt_won && keep >= round_piv_parent[p] + 1) {
                        a_sum_p += round_alt_p[br][0];
                        if (win_piv == p) win_b = br;
                    }
                }
                if (win_b >= 1 && win_b < 8) {
                    int c_obs = std::min(keep, round_blen[win_b]);
                    for (int d = 1; d < c_obs; ++d) a_sum_p += round_alt_p[win_b][d];
                } else if (win_b >= 8) {
                    int piv_keep = keep - wp_par;
                    int c_obs = std::min(piv_keep, round_blen[win_b]);
                    for (int d = 1; d < c_obs; ++d) a_sum_p += round_alt_p[win_b][d];
                }
                double a_hits = alt_won ? (double)(keep - 1) : (piv_won ? (double)(keep - 1 - wp_par) : 0.0);
                cal_alt_hits = 0.92 * cal_alt_hits + a_hits;
                cal_alt_pred = 0.92 * cal_alt_pred + a_sum_p;
            }
            const int g_len = round_blen[0] - df2_m;
            if (used_graft && g_len > 0 && !alt_won && !piv_won && keep >= df2_m + 1) {
                int g_obs  = std::min(keep - df2_m, g_len);
                int g_hits = std::min(std::max(0, keep - 1 - df2_m), g_len);
                st.graft_hits += g_hits;
                cal_graft_hits = 0.90 * cal_graft_hits + (double)g_hits;
                cal_graft_pred = 0.90 * cal_graft_pred + (double)g_obs * graft_step_p;
            }
        }

        if (debug_draft && st.rounds < 40) {
            std::fprintf(stderr, "  [rnd %2d pos=%3d %s%s T=%d] anc=%d drafts=[",
                         st.rounds, anchor_pos, used_cursor ? "CUR" : "DF2", is_forked_tree ? "+T" : "", T, anchor_tok);
            for (int i = 1; i < T; ++i) std::fprintf(stderr, "%s%d(p%d)", i > 1 ? "," : "", win[i], tree_parent[i]);
            std::fprintf(stderr, "] -> keep=%d path=[", keep);
            for (int i = 0; i < keep; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", win_path[i]);
            std::fprintf(stderr, "] nxt=%d\n", next_tok);
        }

        pending_ctx_n = keep;
        pending_ctx_pos0 = anchor_pos;

        if (use_cur) cursor.notify_accept(keep - 1, used_cursor);

        double gap = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
        st.rounds++;
        st.draft_ms += d_ms;
        st.ver_ms += tm.gpu_ms;
        st.ple_ms += tm.ple_cpu_ms;
        if (gap > st.max_gap_ms) st.max_gap_ms = gap;
        if (gap > 20.0) st.gt20++;
        if (gap > 50.0) st.gt50++;
        if (gap > 100.0) st.gt100++;

        // Emit keep-1 accepted drafts along winning tree path + 1 target bonus token
        for (int i = 1; i < keep && !done; ++i) {
            done = emit_tok(win[win_path[i]]);
        }
        if (!done) {
            done = emit_tok(next_tok);
        }
        if (stream_stdout) std::fflush(stdout);
        anchor_tok = next_tok;
        if (!done) maybe_save_mid_cp();
    }

    st.gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
    st.n_gen = (int)generated.size();
    int dec_toks = std::max(0, st.n_gen - 1);
    st.tok_s = (st.gen_ms > 0.0 && dec_toks > 0) ? (dec_toks * 1000.0 / st.gen_ms) : 0.0;
    st.avg_acc = (st.rounds > 0) ? ((double)dec_toks / st.rounds) : 1.0;

    // Prefix Cache Checkpoint #2: save post-decode state (prompt + emitted assistant response!)
    // Timed AFTER st.gen_ms so decode tok/s measurement is completely unpolluted!
    if (pcache && pcache->max_bytes > 0 && fed_tokens.size() > prompt_ids.size() &&
        (int)fed_tokens.size() == eng.pos() && fed_tokens.size() >= 32 &&
        !pcache->has_exact(fed_tokens, use_df2)) {
        const size_t est = eng.estimate_snapshot_bytes(eng.pos()) + (use_df2 ? (11ULL * 1024ULL * 1024ULL) : 0ULL);
        if (est <= pcache->max_bytes) {
            PrefixEntry ne;
            ne.tokens = std::move(fed_tokens);
            ne.greedy_next_tok = greedy_fast ? anchor_tok : -1;
            if (eng.save_state_snapshot(ne.eng_snap)) {
                bool ok_df = true;
                if (use_df2) {
                    if (pending_ctx_n > 0) {
                        ok_df = df2.ingest_context(eng.d_taps_packed(), pending_ctx_n, pending_ctx_pos0);
                        pending_ctx_n = 0;
                    }
                    if (ok_df) ok_df = df2.save_ring_snapshot(ne.df2_snap);
                }
                if (ok_df) pcache->put(std::move(ne));
            }
        }
    }
    return true;
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage: qwen4-sm75 [options]\n"
        "  --gguf <path>         standard Unsloth/llama.cpp Qwen4 GGUF (auto-detects -00002-of-00002.gguf PLE shard!)\n"
        "  --trunk <path>        trunk40.gguf or standard shard-1 GGUF path\n"
        "  --ple <path>          PLE IQ4_NL gguf path ('none' to disable)\n"
        "  --draft-pack <path>   DFlash2 DF2P pack path\n"
        "  --no-dflash2          disable DFlash2 draft model\n"
        "  --draft <mode>        none | dflash2 | cursor | hybrid (default: hybrid)\n"
        "  --draft-cap <4|8>     DFlash2 verify width cap (default: 8)\n"
        "  --cursor-cap <8|16>   Suffix/Edit cursor verify width cap (default: 16)\n"
        "  --draft-conf <float>  >0 enables MoE-cost-aware adaptive T* in [1..8] (default: 0.35, 0=fixed T=cap)\n"
        "  --no-tree             disable zero-VRAM root-branch tree speculation (linear chain only)\n"
        "  --draft-q2            use 2.625bpw Core-152k Q2K Draft LM Head (-75 MiB VRAM, slightly lower acc)\n"
        "  --draft-q4            use Core-152k Q4K Draft LM Head (default, full acceptance)\n"
        "  --full-draft-head     use full 248k Q6_K LM Head in DFlash2 instead of Core-152k Q4K\n"
        "  --max-ctx <int>       max context (default 4096)\n"
        "  --cache <dir>         v6 persistent .sm75cache directory (28s -> ~4s warm load!)\n"
        "  --turbo               curated high-speed preset (gdn-fp16 + core-lm-head + smart-w4 + w4-hc + w4-lm + moe-topk 7)\n"
        "  --extreme             maximum-speed v5 preset (gdn-fp16 + core-lm-head + iq4-dense + w4-hc + w4-lm + moe-topk 6)\n"
        "  --crazy               v8 Zenith preset (H_32 FWHT + Hot/Cold imatrix Top-15%% IQ3_S / 85%% IQ2_S mid-32, Top-6, 10.70 GiB MoE!)\n"
        "  --crazy-v7            legacy v7 Crazy preset (unrotated Hot/Cold 50%% IQ3_S / 50%% IQ2_S mid-32, Top-6)\n"
        "  --crazy-v6            legacy v6 Crazy preset (unweighted IQ3_S mid-36, Top-6)\n"
        "  --moe-fwht            v8 online H_32 Walsh-Hadamard rotation on MoE GU+DN\n"
        "  --moe-edge <int>      v8 protected 4-bit edge layers at each end (default 4)\n"
        "  --eval-ppl <csv>      v8 exact full-248,320-vocab autoregressive perplexity evaluation\n"
        "  --prefix-cache-mb <N> v8 host-RAM multi-turn prefix KV+GDN+DFlash2 LRU cache in MiB (default 2048 in --serve, 0 in CLI)\n"
        "  --temp <float>        v8 stochastic sampling temperature (0 = exact greedy fast path, default 0)\n"
        "  --top-p <float>       v8 nucleus sampling top_p (default 1.0)\n"
        "  --top-k <int>         v8 top_k sampling cap (0 = off, up to 128)\n"
        "  --min-p <float>       v8 min_p relative threshold (default 0.0)\n"
        "  --rep-penalty <float> v8 repetition penalty >= 1.0 (default 1.0)\n"
        "  --seed <uint64>       v8 deterministic SplitMix64 sampling seed (default 42)\n"
        "  --moe-iq3             v6 SM75-Native IQ3_S (3.31bpw) on middle 36 MoE layers (L0,1,38,39 protected)\n"
        "  --moe-iq3-q2          v6 Q2_K GU + IQ3_S DN on middle 32 MoE layers (L0..3,36..39 protected, +5.5 GiB VRAM!)\n"
        "  --moe-q2              v6 Q2_K GU + Q2_K DN on middle 32 MoE layers (L0..3,36..39 protected, +6.4 GiB VRAM!)\n"
        "  --moe-iq2-mixed       v7 Hot/Cold Mixed IQ3_S/IQ2_S on mid-32 MoE layers (ranked by imatrix!)\n"
        "  --moe-iq2-gu          v7 Symmetric IQ2_S GU + IQ3_S DN on mid-32 MoE layers (1-insn PRMT!)\n"
        "  --moe-iq2-mixed-gu    v7 Hot/Cold Mixed IQ3_S/IQ2_S GU + IQ3_S DN on mid-32 MoE layers\n"
        "  --moe-imatrix <path>  v7 Hessian importance matrix (.imat) for IQ3_S / IQ2_S & Hot/Cold ranking\n"
        "  --hot-frac <0..1>     v7 fraction of hot experts kept at IQ3_S in mixed MoE (default 0.30)\n"
        "  --calibrate-imatrix <out.imat> --cal-file <csv_lines.txt>  collect self-calibrated imatrix\n"
        "  --kv-q8 / --kv-q4     v7 Pillar 4 quantized QSA KV cache (Q8_0: 256K ctx; Q4_0: 512K ctx on 22GB!)\n"
        "  --layer-topk <e,m>    v6 per-layer adaptive Top-K (edge L0..5,34..39 = e, middle L6..33 = m, e.g. 7,5)\n"
        "  --moe-topk-mid <int>  middle-layer (L6..33) MoE Top-K override\n"
        "  --gdn-fp16            scaled FP16 (x16) GDN recurrent state (halves 125.8 MB state traffic)\n"
        "  --core-lm-head        zero-copy Core-152k Target LM Head (exact Q6_K/Q4K, -39%% LM Head bandwidth)\n"
        "  --smart-w4            selective Q4K on insensitive dense projections (protects HC & LM Head!)\n"
        "  --iq4-dense           selective IQ4XS (4.25bpw) on insensitive dense projections (protects HC & LM!)\n"
        "  --w4-hc               quantize Hyper-Connections down/up to Q4K\n"
        "  --w4-lm               quantize Target LM Head to Q4K\n"
        "  --moe-topk <4..8>     active MoE experts per token (default 8)\n"
        "  --moe-drop-w <float>  per-token min normalized weight cutoff for ranks 4..top_k-1 (default 0=off)\n"
        "  --w4a8                legacy extreme W4A8 dense quantization\n"
        "  --no-graphs           disable CUDA graphs\n"
        "  --no-pf128            disable v7 Pillar 1 T=128 TC prefill (use T=16 fallback)\n"
        "  --prefill-chunk <int> prefill chunk size (0=auto: 816 on 68-SM, 1296 on 108-SM A100, 1536 on 128-SM)\n"
        "  --no-ple-ram          use mmap instead of full RAM for PLE\n"
        "  --no-auto-vram        V20 disable Auto-VRAM Planner (keep explicit flags only)\n"
        "  --vram-cap-gb <float> V20 simulate a smaller VRAM card in GiB (e.g. 12 or 16) for planner testing\n"
        "  --prefer-lossless     V20 on 12 GB GPUs, force UD-IQ4_XS Lossless + CPU cold offload (auto-enabled on AVX-VNNI >=24 GB RAM hosts)\n"
        "  --cold-exp-ram <0..75> offload coldest pct%% of MoE experts to RAM (CPU AVX-VNNI for Lossless)\n"
        "  --prompt-ids <csv>    comma-separated prompt token IDs\n"
        "  --eos-ids <csv>       comma-separated EOS token IDs (optional)\n"
        "  --max-tokens <int>    tokens to generate (default 128)\n"
        "  --parity-check        verify 100%% bit-exact greedy parity vs bare T=1\n"
        "  --verify-bench <T>    oracle verify benchmark at width T\n"
        "  --profile             CUDA-Graph differential stage timing for T=1, 4, 8\n"
        "  --serve               persistent stdin/stdout worker mode for server.py / bench\n");
}

static std::string find_auto_imat(const std::string& exe_dir) {
    const std::string cands[] = {
        exe_dir + "qwen4_v10.imat",
        exe_dir + "models/qwen4_v10.imat",
        std::string("qwen4_v10.imat"),
        std::string("models/qwen4_v10.imat"),
        exe_dir + "qwen4_v7.imat",
        exe_dir + "models/qwen4_v7.imat",
        std::string("qwen4_v7.imat"),
        std::string("models/qwen4_v7.imat"),
    };
    for (const auto& c : cands) {
        std::ifstream ff(c, std::ios::binary);
        if (ff.good()) return c;
    }
    return std::string();
}

static bool ends_with_icase(const std::string& s, const std::string& suf) {
    if (s.size() < suf.size()) return false;
    const size_t off = s.size() - suf.size();
    for (size_t i = 0; i < suf.size(); ++i) {
        char a = s[off + i], b = suf[i];
        if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

static std::string find_auto_gguf(const std::string& exe_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    if (!exe_dir.empty()) {
        dirs.push_back(fs::path(exe_dir) / "models");
        dirs.push_back(fs::path(exe_dir));
    }
    dirs.push_back(fs::path("models"));
    dirs.push_back(fs::path("."));

    std::string fallback_gguf;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::exists(d, ec) || !fs::is_directory(d, ec)) continue;
        std::vector<std::string> files;
        for (const auto& ent : fs::directory_iterator(d, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string p = ent.path().string();
            if (ends_with_icase(p, ".gguf")) files.push_back(p);
        }
        std::sort(files.begin(), files.end());
        for (const auto& p : files) {
            if (ends_with_icase(p, "-00001-of-00002.gguf")) return p;
        }
        if (fallback_gguf.empty()) {
            for (const auto& p : files) {
                if (!ends_with_icase(p, "-00002-of-00002.gguf")) {
                    fallback_gguf = p;
                    break;
                }
            }
        }
    }
    if (!fallback_gguf.empty()) return fallback_gguf;
    if (const char* env_p = std::getenv("QWEN4_GGUF")) {
        if (*env_p) {
            std::ifstream f(env_p, std::ios::binary);
            if (f.good()) return std::string(env_p);
        }
    }
    return std::string();
}

static std::string find_auto_draft_pack(const std::string& exe_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    if (!exe_dir.empty()) {
        dirs.push_back(fs::path(exe_dir) / "models");
        dirs.push_back(fs::path(exe_dir));
    }
    dirs.push_back(fs::path("models"));
    dirs.push_back(fs::path("."));

    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::exists(d, ec) || !fs::is_directory(d, ec)) continue;
        std::vector<std::string> files;
        for (const auto& ent : fs::directory_iterator(d, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string p = ent.path().string();
            if (ends_with_icase(p, ".pack")) files.push_back(p);
        }
        std::sort(files.begin(), files.end());
        if (!files.empty()) return files.front();
    }
    if (const char* env_p = std::getenv("QWEN4_DRAFT_PACK")) {
        if (*env_p) {
            std::ifstream f(env_p, std::ios::binary);
            if (f.good()) return std::string(env_p);
        }
    }
    return std::string();
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    {
        std::string exe_p = (argc > 0 && argv[0]) ? std::string(argv[0]) : std::string();
        size_t sl = exe_p.find_last_of("/\\");
        cfg.exe_dir = (sl != std::string::npos) ? exe_p.substr(0, sl + 1) : std::string();
    }
    std::string draft_pack;
    bool user_set_ple = false;
    bool user_disabled_dflash2 = false;

    DraftMode draft_mode = DraftMode::HYBRID;
    int draft_cap = 8;
    int cursor_cap = 16;
    float draft_conf = 0.35f;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> eos_ids;
    int max_tokens = 128;
    bool do_profile = false;
    bool do_selftest = false;
    int  profile_pf_pos = -1;
    bool do_parity = false;
    bool debug_draft = false;
    bool serve_mode = false;
    int draft_head_bits = 4; // 1=IQ2S (77 MiB@152k), 2=Q2K (97 MiB), 3=IQ3S (123 MiB), 4=Q4K (172 MiB), 6=Full 248k-Q6K
    int draft_vocab_mode = 152; // 152 (99.92% EN+ZH), 96 (65.5k EN + 30.6k ZH), 64 (45k EN + 20.4k ZH), 248 (full shared)
    bool user_set_draft_head = false;
    bool user_set_ple_ram = false;
    bool use_tree = true;
    bool use_pivot_tree = true;
    bool use_two_hop = false;
    int verify_bench_T = 0;
    std::string cal_imat_out;
    std::string cal_file;
    std::string eval_ppl_file;
    int prefix_cache_mb = -1; // -1 => auto (2048 in --serve, 0 in CLI)
    SamplingParams default_sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--trunk" || a == "--gguf" || a == "--model") && i + 1 < argc) cfg.trunk_gguf = argv[++i];
        else if (a == "--ple" && i + 1 < argc) {
            std::string v = argv[++i];
            cfg.ple_gguf = (v == "none" || v == "off" || v == "-") ? std::string() : v;
            user_set_ple = true;
        }
        else if (a == "--draft-pack" && i + 1 < argc) { draft_pack = argv[++i]; user_disabled_dflash2 = false; }
        else if (a == "--no-dflash2") { draft_pack.clear(); user_disabled_dflash2 = true; }
        else if (a == "--draft" && i + 1 < argc) draft_mode = parse_draft_mode(argv[++i]);
        else if (a == "--draft-cap" && i + 1 < argc) draft_cap = std::atoi(argv[++i]);
        else if (a == "--cursor-cap" && i + 1 < argc) cursor_cap = std::atoi(argv[++i]);
        else if (a == "--draft-conf" && i + 1 < argc) draft_conf = (float)std::atof(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            if (v <= 0) { cfg.max_ctx = 0; cfg.user_set_ctx = false; }
            else { cfg.max_ctx = v; cfg.user_set_ctx = true; }
        }
        else if ((a == "--cache" || a == "--cache-dir") && i + 1 < argc) cfg.cache_dir = argv[++i];
        else if (a == "--turbo") { cfg.user_set_mode = true; cfg.gdn_fp16 = true; cfg.core_lm_head = true; cfg.dense_qmode = 1; cfg.w4_hc = true; cfg.w4_lm = true; cfg.moe_topk = 7; }
        else if (a == "--extreme") { cfg.user_set_mode = true; cfg.gdn_fp16 = true; cfg.core_lm_head = true; cfg.dense_qmode = 2; cfg.w4_hc = true; cfg.w4_lm = true; cfg.moe_topk = 6; }
        else if (a == "--crazy") {
            cfg.user_set_mode = true;
            cfg.gdn_fp16 = true; cfg.core_lm_head = true; cfg.dense_qmode = 2; cfg.w4_hc = true; cfg.w4_lm = true;
            cfg.moe_topk = 6; cfg.moe_topk_mid = 0; cfg.moe_drop_w = 0.0f; cfg.moe_fwht = true;
            std::string im_cand = !cfg.moe_imatrix.empty() ? cfg.moe_imatrix : find_auto_imat(cfg.exe_dir);
            if (!im_cand.empty()) {
                cfg.moe_imatrix = im_cand;
                cfg.moe_qmode   = 4; // Odyssey Canto V champion: H_32 FWHT + L0..3,36..39 4-bit + mid-32 Top-40% IQ3S / 60% IQ2S!
                cfg.hot_frac    = 0.40f;
            } else {
                cfg.moe_qmode   = 1;
                std::fprintf(stderr, "[qwen4-sm75] NOTE: qwen4_v7.imat not found; falling back to FWHT IQ3_S MoE (run bench/calibrate_v7.py to unlock v8 Hot/Cold FWHT-IQ2_S MoE!)\n");
            }
        }
        else if (a == "--crazy-v7") {
            cfg.user_set_mode = true;
            cfg.gdn_fp16 = true; cfg.core_lm_head = true; cfg.dense_qmode = 2; cfg.w4_hc = true; cfg.w4_lm = true;
            cfg.moe_topk = 6; cfg.moe_topk_mid = 0; cfg.moe_drop_w = 0.0f; cfg.moe_fwht = false;
            std::string im_cand = cfg.moe_imatrix;
            if (im_cand.empty()) {
                std::string exe_p = argv[0] ? std::string(argv[0]) : std::string();
                size_t sl = exe_p.find_last_of("/\\");
                std::string exe_dir = (sl != std::string::npos) ? exe_p.substr(0, sl + 1) : std::string();
                std::string c1 = exe_dir + "qwen4_v7.imat", c2 = "qwen4_v7.imat";
                std::ifstream f1(c1, std::ios::binary), f2(c2, std::ios::binary);
                if (f1.good()) im_cand = c1; else if (f2.good()) im_cand = c2;
            }
            if (!im_cand.empty()) { cfg.moe_imatrix = im_cand; cfg.moe_qmode = 4; cfg.hot_frac = 0.50f; }
            else { cfg.moe_qmode = 1; }
        }
        else if (a == "--crazy-v6") { cfg.user_set_mode = true; cfg.gdn_fp16 = true; cfg.core_lm_head = true; cfg.dense_qmode = 2; cfg.w4_hc = true; cfg.w4_lm = true; cfg.moe_qmode = 1; cfg.moe_topk = 6; cfg.moe_topk_mid = 0; cfg.moe_drop_w = 0.0f; }
        else if (a == "--moe-fwht") cfg.moe_fwht = true;
        else if (a == "--no-moe-fwht") cfg.moe_fwht = false;
        else if (a == "--moe-edge" && i + 1 < argc) cfg.moe_edge_n = std::atoi(argv[++i]);
        else if (a == "--eval-ppl" && i + 1 < argc) eval_ppl_file = argv[++i];
        else if (a == "--prefix-cache-mb" && i + 1 < argc) prefix_cache_mb = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) default_sp.temp = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) default_sp.top_p = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) default_sp.top_k = std::atoi(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc) default_sp.min_p = (float)std::atof(argv[++i]);
        else if (a == "--rep-penalty" && i + 1 < argc) default_sp.rep_penalty = (float)std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) default_sp.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--moe-iq3") { cfg.moe_qmode = 1; cfg.user_set_mode = true; }
        else if (a == "--moe-iq3-q2") { cfg.moe_qmode = 2; cfg.user_set_mode = true; }
        else if (a == "--moe-q2") { cfg.moe_qmode = 3; cfg.user_set_mode = true; }
        else if (a == "--moe-iq2-mixed") { cfg.moe_qmode = 4; cfg.user_set_mode = true; }
        else if (a == "--moe-iq2-gu") { cfg.moe_qmode = 5; cfg.user_set_mode = true; }
        else if (a == "--moe-iq2-mixed-gu") { cfg.moe_qmode = 6; cfg.user_set_mode = true; }
        else if (a == "--moe-imatrix" && i + 1 < argc) cfg.moe_imatrix = argv[++i];
        else if (a == "--hot-frac" && i + 1 < argc) cfg.hot_frac = (float)std::atof(argv[++i]);
        else if (a == "--calibrate-imatrix" && i + 1 < argc) cal_imat_out = argv[++i];
        else if (a == "--cal-file" && i + 1 < argc) cal_file = argv[++i];
        else if (a == "--moe-topk-mid" && i + 1 < argc) cfg.moe_topk_mid = std::atoi(argv[++i]);
        else if (a == "--layer-topk" && i + 1 < argc) {
            auto v = parse_csv_ids(argv[++i]);
            if (v.size() >= 2) { cfg.moe_topk = v[0]; cfg.moe_topk_mid = v[1]; }
        }
        else if (a == "--gdn-fp16") cfg.gdn_fp16 = true;
        else if (a == "--kv-q8") { cfg.kv_qmode = 1; cfg.user_set_kv = true; }
        else if (a == "--kv-q4") { cfg.kv_qmode = 2; cfg.user_set_kv = true; }
        else if (a == "--qsa-sparse" && i + 1 < argc) {
            cfg.qsa_sparse_k = std::atoi(argv[++i]);
            if (cfg.qsa_sparse_k > 0 && cfg.kv_qmode == 0) { cfg.kv_qmode = 1; cfg.user_set_kv = true; } // Quest sparse uses Q8_0 IMMA verify!
        }
        else if (a == "--qsa-sparse-adapt" && i + 1 < argc) {
            cfg.qsa_sparse_adapt = (std::atoi(argv[++i]) != 0);
        }
        else if (a == "--qsa-sparse-max" && i + 1 < argc) {
            cfg.qsa_sparse_max = std::clamp(std::atoi(argv[++i]), 64, 478);
        }
        else if (a == "--tiered-kv" && i + 1 < argc) {
            cfg.tiered_kv = (std::atoi(argv[++i]) != 0) ? 1 : 0;
            if (cfg.tiered_kv == 1 && cfg.kv_qmode == 0) cfg.kv_qmode = 1;
        }
        else if (a == "--tiered-kv-slots" && i + 1 < argc) {
            cfg.tiered_kv_slots = std::clamp(std::atoi(argv[++i]), 548, 2048);
        }
        else if (a == "--pf-sparse" && i + 1 < argc) {
            cfg.pf_sparse_k = std::clamp(std::atoi(argv[++i]), 0, 240);
        }
        else if (a == "--ram-budget-gb" && i + 1 < argc) {
            cfg.ram_budget_gb = std::clamp(std::atoi(argv[++i]), 16, 128);
        }
        else if (a == "--cold-exp-ram" && i + 1 < argc) {
            cfg.cold_exp_ram_pct = std::clamp(std::atoi(argv[++i]), 0, 75);
            cfg.user_set_cold = true;
            if (cfg.cold_exp_ram_pct > 0 && cfg.moe_imatrix.empty()) {
                cfg.moe_imatrix = find_auto_imat(cfg.exe_dir);
            }
        }
        else if (a == "--no-auto-vram") cfg.auto_vram = false;
        else if (a == "--vram-cap-gb" && i + 1 < argc) cfg.vram_cap_gb = std::max(0.0f, (float)std::atof(argv[++i]));
        else if (a == "--prefer-lossless") cfg.prefer_lossless = true;
        else if (a == "--no-cpu-moe") cfg.cpu_cold_moe = false;
        else if (a == "--no-global-cold") cfg.global_cold_exp = false;
        else if (a == "--no-wy-gdn") cfg.wy_gdn = false;
        else if (a == "--no-gdn-fp16") cfg.gdn_fp16 = false;
        else if (a == "--core-lm-head") cfg.core_lm_head = true;
        else if (a == "--smart-w4") cfg.dense_qmode = 1;
        else if (a == "--iq4-dense") cfg.dense_qmode = 2;
        else if (a == "--w4-hc") cfg.w4_hc = true;
        else if (a == "--w4-lm") cfg.w4_lm = true;
        else if (a == "--moe-topk" && i + 1 < argc) cfg.moe_topk = std::atoi(argv[++i]);
        else if (a == "--moe-drop-w" && i + 1 < argc) cfg.moe_drop_w = (float)std::atof(argv[++i]);
        else if (a == "--w4a8") cfg.w4a8_dense = true;
        else if (a == "--draft-iq2") { draft_head_bits = 1; user_set_draft_head = true; }
        else if (a == "--draft-q2")  { draft_head_bits = 2; user_set_draft_head = true; }
        else if (a == "--draft-iq3") { draft_head_bits = 3; user_set_draft_head = true; }
        else if (a == "--draft-q4")  { draft_head_bits = 4; user_set_draft_head = true; }
        else if (a == "--draft-vocab" && i + 1 < argc) {
            std::string v = argv[++i];
            user_set_draft_head = true;
            if (v == "64k" || v == "64") draft_vocab_mode = 64;
            else if (v == "96k" || v == "96") draft_vocab_mode = 96;
            else if (v == "248k" || v == "248") { draft_vocab_mode = 248; draft_head_bits = 6; }
            else draft_vocab_mode = 152;
        }
        else if (a == "--full-draft-head") { draft_head_bits = 6; draft_vocab_mode = 248; cfg.lm_bp = false; user_set_draft_head = true; }
        else if (a == "--no-lm-bp") cfg.lm_bp = false;
        else if (a == "--no-tree") use_tree = false;
        else if (a == "--no-pivot-tree") use_pivot_tree = false;
        else if (a == "--two-hop") use_two_hop = true;
        else if (a == "--commit-mode" && i + 1 < argc) cfg.commit_mode = std::atoi(argv[++i]);
        else if (a == "--no-graphs") cfg.use_graphs = false;
        else if (a == "--no-pf128") cfg.prefill_chunk = 16;
        else if (a == "--prefill-chunk" && i + 1 < argc) cfg.prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--no-coop-hc") cfg.coop_hc_mode = 0;
        else if (a == "--coop-hc-mode" && i + 1 < argc) cfg.coop_hc_mode = std::atoi(argv[++i]);
        else if (a == "--no-ple-ram") { cfg.ple_in_ram = false; user_set_ple_ram = true; cfg.user_set_ple_ram = true; }
        else if (a == "--ple-ram") { cfg.ple_in_ram = true; user_set_ple_ram = true; cfg.user_set_ple_ram = true; }
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--kernel-selftest") do_selftest = true;
        else if (a == "--profile-prefill" && i + 1 < argc) profile_pf_pos = std::atoi(argv[++i]);
        else if (a == "--parity-check") do_parity = true;
        else if (a == "--debug-draft") debug_draft = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--verify-bench" && i + 1 < argc) verify_bench_T = std::atoi(argv[++i]);
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids = parse_csv_ids(argv[++i]);
        else if (a == "--eos-ids" && i + 1 < argc) eos_ids = parse_csv_ids(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
    }

    if (cfg.trunk_gguf.empty()) {
        cfg.trunk_gguf = find_auto_gguf(cfg.exe_dir);
        if (!cfg.trunk_gguf.empty()) {
            std::fprintf(stderr, "[qwen4-sm75] Auto-detected GGUF model: %s\n", cfg.trunk_gguf.c_str());
        }
    }
    if (cfg.trunk_gguf.empty()) {
        std::fprintf(stderr,
            "ERROR: No Qwen4-35B-A3B GGUF model found.\n"
            "  1) Place both GGUF shards (*-00001-of-00002.gguf & *-00002-of-00002.gguf) in ./models/\n"
            "  2) Or set environment variable QWEN4_GGUF=<path-to-00001-of-00002.gguf>\n"
            "  3) Or pass --gguf <path-to-00001-of-00002.gguf>\n"
            "  Tip: Launch Start-Qwen4.cmd (Windows) or ./start.sh (Linux) to download models via the Web Setup Wizard.\n\n");
        print_usage();
        return 1;
    }
    if (!user_disabled_dflash2 && draft_pack.empty()) {
        draft_pack = find_auto_draft_pack(cfg.exe_dir);
        if (!draft_pack.empty()) {
            std::fprintf(stderr, "[qwen4-sm75] Auto-detected DFlash2 pack: %s\n", draft_pack.c_str());
        }
    }
    if (!user_set_ple) {
        const std::string s1 = "-00001-of-00002.gguf";
        const size_t pos1 = cfg.trunk_gguf.rfind(s1);
        if (pos1 != std::string::npos && pos1 + s1.size() == cfg.trunk_gguf.size()) {
            std::string cand_ple = cfg.trunk_gguf.substr(0, pos1) + "-00002-of-00002.gguf";
            std::ifstream fple(cand_ple, std::ios::binary);
            if (fple.good()) {
                cfg.ple_gguf = cand_ple;
                std::fprintf(stderr, "[qwen4-sm75] Auto-detected PLE shard: %s\n", cfg.ple_gguf.c_str());
            }
        }
    }

    // v11 Pillar 0: Unified 32 GiB Host-RAM + 22 GiB VRAM Coordinator
    // Only apply >512K 1M-mode RAM/cold adjustments pre-init; 262K Tiered KV & Draft Head are chosen dynamically using exact post-weight VRAM!
    if (cfg.max_ctx > 524288 && (cfg.tiered_kv != 0)) {
        if (!user_set_ple_ram && cfg.ram_budget_gb <= 32) {
            cfg.ple_in_ram = false;
        }
        if (cfg.moe_qmode == 0 && cfg.dense_qmode == 0 && cfg.cold_exp_ram_pct == 0) {
            cfg.cold_exp_ram_pct = 4;
            if (cfg.moe_imatrix.empty()) {
                std::string exe_p = argv[0] ? std::string(argv[0]) : std::string();
                size_t sl = exe_p.find_last_of("/\\");
                std::string exe_dir = (sl != std::string::npos) ? exe_p.substr(0, sl + 1) : std::string();
                for (const std::string& cand : {exe_dir + "qwen4_v10.imat", std::string("qwen4_v10.imat"),
                                                exe_dir + "qwen4_v7.imat",  std::string("qwen4_v7.imat")}) {
                    std::ifstream ff(cand, std::ios::binary);
                    if (ff.good()) { cfg.moe_imatrix = cand; break; }
                }
            }
        }
    }

    Qwen4Sm75Engine eng;
    std::string err;
    if (!eng.init(cfg, err)) {
        std::fprintf(stderr, "INIT ERROR: %s\n", err.c_str());
        return 1;
    }

    // Post-init VRAM-aware Draft Head selection (zero guesswork!):
    // - Crazy 262K (100% GPU KV, ~4 GiB free): keeps fastest Core-152K Q4_K (172 MiB)!
    // - Lossless 262K (Tiered KV, cold_ram=0%, ~1.4-1.5 GiB free pre-DF2): picks Core-152K IQ3_S (123 MiB, +10-15% HYB vs shared Q6K)!
    // - 512K/1M tight VRAM: cleanly falls back to shared Target LM Head (--full-draft-head, 0 extra VRAM)!
    // Note (V20.2): Tiered KV now natively supports bit-exact Host-RAM Prefix Cache!
    if (!user_set_draft_head) {
        const size_t vfree_df = eng.effective_vram_free();
        if (eng.recommend_shared_df2_head()) {
            // 12 GB tier: share Target 248K Q6_K LM Head (0 extra VRAM, avoids 600 MiB temp repack spike, 1.2s faster load!)
            draft_head_bits = 6;
            draft_vocab_mode = 248;
        } else if (eng.is_tiered_kv()) {
            if (eng.max_ctx() <= 262144 && vfree_df >= (850ULL << 20)) {
                draft_head_bits = 3;  // Core-152K IQ3_S (123 MiB VRAM, fast ~0.23ms draft head!)
                draft_vocab_mode = 152;
            } else {
                draft_head_bits = 6;  // Shared 248K Q6_K (0 extra VRAM)
                draft_vocab_mode = 248;
            }
        }
    }

    // v8 Pillar 3: Exact full-248,320-vocab autoregressive Perplexity evaluation mode!
    if (!eval_ppl_file.empty()) {
        std::ifstream pf(eval_ppl_file);
        if (!pf.good()) {
            std::fprintf(stderr, "PPL ERROR: cannot open --eval-ppl %s\n", eval_ppl_file.c_str());
            return 1;
        }
        std::vector<int32_t> toks;
        std::string line;
        while (std::getline(pf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto v = parse_csv_ids(line);
            toks.insert(toks.end(), v.begin(), v.end());
        }
        if (toks.size() < 2) {
            std::fprintf(stderr, "PPL ERROR: need >= 2 token IDs in %s\n", eval_ppl_file.c_str());
            return 1;
        }
        double ppl = 0.0, mean_nll = 0.0, ms = 0.0;
        if (!eng.eval_ppl(toks.data(), (int)toks.size(), ppl, mean_nll, &ms)) {
            std::fprintf(stderr, "PPL ERROR: eval_ppl failed (n_tokens=%zu, max_ctx=%d)\n", toks.size(), cfg.max_ctx);
            return 1;
        }
        std::printf("PPL=%.6f MEAN_NLL=%.6f TOKENS=%zu MS=%.1f TOK_S=%.1f\n",
                    ppl, mean_nll, toks.size() - 1, ms, (toks.size() - 1) / std::max(ms / 1000.0, 1e-6));
        return 0;
    }

    // v7 Pillar 5: Self-Calibrated imatrix collection mode!
    if (!cal_imat_out.empty()) {
        if (!eng.imat_cal_begin(err)) {
            std::fprintf(stderr, "IMAT BEGIN ERROR: %s\n", err.c_str());
            return 1;
        }
        auto t_cal0 = std::chrono::steady_clock::now();
        int n_samples = 0;
        size_t n_toks = 0;
        if (!cal_file.empty()) {
            std::ifstream cf(cal_file);
            if (!cf.good()) {
                std::fprintf(stderr, "IMAT ERROR: cannot open --cal-file %s\n", cal_file.c_str());
                return 1;
            }
            std::string ln;
            while (std::getline(cf, ln)) {
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                auto ids = parse_csv_ids(ln);
                if (ids.empty()) continue;
                eng.reset();
                int32_t nxt = 0;
                double pms = 0.0;
                if (!eng.prefill(ids.data(), (int)ids.size(), nxt, &pms)) {
                    std::fprintf(stderr, "IMAT PREFILL ERROR on sample %d\n", n_samples);
                    return 1;
                }
                ++n_samples;
                n_toks += ids.size();
                std::fprintf(stderr, "[imat-cal] sample %d (%zu toks) prefilled in %.2f s (%.1f tok/s)\n",
                             n_samples, ids.size(), pms / 1000.0, ids.size() / std::max(pms / 1000.0, 1e-6));
            }
        } else if (!prompt_ids.empty()) {
            eng.reset();
            int32_t nxt = 0;
            if (!eng.prefill(prompt_ids.data(), (int)prompt_ids.size(), nxt)) return 1;
            n_samples = 1;
            n_toks = prompt_ids.size();
        } else {
            std::fprintf(stderr, "IMAT ERROR: provide --cal-file <csv_lines.txt> or --prompt-ids <csv>\n");
            return 1;
        }
        if (!eng.imat_cal_save(cal_imat_out, err)) {
            std::fprintf(stderr, "IMAT SAVE ERROR: %s\n", err.c_str());
            return 1;
        }
        double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
        std::fprintf(stderr, "[imat-cal] Done: %d samples, %zu tokens calibrated in %.2f s!\n", n_samples, n_toks, tot_s);
        return 0;
    }

    Dflash2Sm75 df2;
    const bool want_df2 = serve_mode || (draft_mode == DraftMode::DFLASH2) || (draft_mode == DraftMode::HYBRID);
    if (want_df2 && !draft_pack.empty()) {
        std::ifstream fchk(draft_pack, std::ios::binary);
        if (fchk.good()) {
            fchk.close();
            if (!df2.init(draft_pack, eng.lm_head_matrix(), eng.embed_ram(), eng.stream(), err,
                          cfg.trunk_gguf, draft_head_bits, draft_vocab_mode)) {
                std::fprintf(stderr, "[qwen4-sm75] WARNING: DFlash2 init failed (%s), continuing without DFlash2\n", err.c_str());
            }
        } else {
            std::fprintf(stderr, "[qwen4-sm75] WARNING: DFlash2 pack not found (%s)\n", draft_pack.c_str());
        }
    }

    const EngineConfig& ecfg = eng.config();
    const int speed_tier = (ecfg.moe_qmode > 0 || ecfg.moe_topk_mid > 0) ? 2 : ((ecfg.dense_qmode > 0 || ecfg.w4a8_dense) ? 1 : 0);

    // Persistent worker mode (--serve) for OpenAI HTTP server & multi-workload benchmarks
    if (serve_mode) {
        // Pre-warm CUDA graphs (T=1, T=4, T=8, T=16 + DFlash2) once so first request has ZERO capture stutter!
        {
            size_t vf_pre = 0, vt_pre = 0;
            cudaMemGetInfo(&vf_pre, &vt_pre);
            std::vector<int32_t> warm_p = {151644, 872, 198, 16, 151645, 198, 151644, 77091, 198};
            std::vector<int32_t> wg;
            GenStats wst;
            std::unordered_set<int32_t> no_eos;
            run_generation(eng, df2, DraftMode::NONE, 8, 16, 0.0f, speed_tier, use_tree, warm_p, 4, no_eos, false, false, wg, wst);
            if (df2.is_ready()) {
                run_generation(eng, df2, DraftMode::DFLASH2, 8, 16, 0.0f, speed_tier, use_tree, warm_p, 16, no_eos, false, false, wg, wst);
            }
            // Pre-capture verify + DFlash2 graphs (lean set on tight-VRAM lossless to avoid WDDM paging!)
            eng.reset();
            int32_t nt = 0; int kp = 0;
            eng.prefill(warm_p.data(), (int)warm_p.size(), nt);
            int32_t dummy[16]; for (int i = 0; i < 16; ++i) dummy[i] = nt;
            const size_t vf_w = eng.effective_vram_free();
            const bool tight_vram = (vf_w < 2048ULL * 1024ULL * 1024ULL);
            std::vector<int> warm_ts;
            if (ecfg.cold_exp_ram_pct > 0) {
                // Cold-expert mode caps speculative verify at T<=8 -> skip unused T=12/16 graphs (-165 MiB VRAM!)
                warm_ts = {2, 4, 6, 8};
            } else if (tight_vram) {
                warm_ts = (vf_w >= 850ULL * 1024ULL * 1024ULL) ? std::vector<int>{2, 4, 6, 8, 12, 16}
                                                               : std::vector<int>{2, 4, 6, 8, 16};
            } else {
                warm_ts = {2, 4, 5, 6, 7, 8, 10, 12, 14, 16};
            }
            for (int wt : warm_ts) {
                eng.verify_window(dummy, wt, kp, nt);
            }
            if (eng.is_tiered_kv()) {
                eng.warmup_tiered_seg_graphs();
            }
            if (df2.is_ready()) {
                int32_t wtoks[Dflash2Sm75::kDrafts];
                float   wprobs[Dflash2Sm75::kDrafts];
                for (int nc = 0; nc <= 16; ++nc) {
                    df2.draft_round(eng.d_taps_packed(), nc, 0, nt, 0, wtoks, wprobs);
                }
                if (!tight_vram) df2.warmup_ctx_graphs(eng.d_taps_packed());
            }
            eng.reset();
            if (df2.is_ready()) df2.reset();
            size_t vf_post = 0, vt_post = 0;
            cudaMemGetInfo(&vf_post, &vt_post);
            std::fprintf(stderr, "[qwen4-sm75] Serve warmup complete (%s graphs ready! VRAM free: %.0f -> %.0f MiB)\n",
                         tight_vram ? "lean-VRAM" : "T=1,2,4..8,10,12,14,16 + DFlash2 n_ctx=0..16",
                         vf_pre / 1048576.0, vf_post / 1048576.0);
        }

        PrefixCache pcache;
        int eff_pc_mb = prefix_cache_mb;
        if (eff_pc_mb < 0) {
            double ram_tot_gb = 0.0, ram_avail_gb = 0.0;
            q4sm75::detail::probe_host_ram_gb(ram_tot_gb, ram_avail_gb);
            if (ram_avail_gb >= 18.0) eff_pc_mb = 4096;
            else if (ram_avail_gb >= 10.0) eff_pc_mb = 3072;
            else if (ram_avail_gb >= 7.0) eff_pc_mb = 2560;
            else if (ram_avail_gb >= 5.0) eff_pc_mb = 2048;
            else if (ram_avail_gb >= 3.0) eff_pc_mb = 1024;
            else eff_pc_mb = 512;
            std::fprintf(stderr, "[qwen4-sm75] Auto Host-RAM Prefix Cache: %d MiB (host RAM %.1f/%.1f GiB avail/total | tiered_kv=%d)\n",
                         eff_pc_mb, ram_avail_gb, ram_tot_gb, eng.is_tiered_kv() ? 1 : 0);
        } else {
            std::fprintf(stderr, "[qwen4-sm75] Host-RAM Prefix Cache: %d MiB (tiered_kv=%d)\n",
                         std::max(0, eff_pc_mb), eng.is_tiered_kv() ? 1 : 0);
        }
        pcache.max_bytes = (size_t)std::max(0, eff_pc_mb) * 1024ULL * 1024ULL;

        const bool is_lossless = (!ecfg.w4a8_dense && ecfg.dense_qmode == 0 && !ecfg.w4_hc && !ecfg.w4_lm &&
                                  !ecfg.gdn_fp16 && !ecfg.core_lm_head && ecfg.kv_qmode == 0 && ecfg.moe_qmode == 0 &&
                                  ecfg.moe_topk == 8 && ecfg.moe_topk_mid == 0 && ecfg.moe_drop_w <= 0.0f);
        const char* mode_tag = is_lossless ? "lossless" : ((ecfg.moe_qmode > 0 || ecfg.moe_topk_mid > 0) ? "crazy" : "turbo");
        std::printf("READY mode=%s df2=%d prefix_cache_mb=%d\n", mode_tag, df2.is_ready() ? 1 : 0, std::max(0, eff_pc_mb));
        std::fflush(stdout);

        std::string line;
        SamplingParams next_sp = default_sp;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT" || line == "EXIT") break;
            if (line == "STOP" || line == "ABORT" || line == "CANCEL") continue;
            if (line == "PING") {
                std::printf("PONG\n");
                std::fflush(stdout);
                continue;
            }
            if (line == "CLEAR_CACHE") {
                pcache.clear();
                std::printf("OK\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("SAMPLE ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd;
                SamplingParams sp_in = default_sp;
                iss >> cmd >> sp_in.temp >> sp_in.top_p >> sp_in.top_k >> sp_in.min_p >> sp_in.rep_penalty >> sp_in.seed;
                next_sp = sp_in;
                std::printf("OK\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("GEN ", 0) == 0) {
                std::istringstream iss(line);
                std::string cmd, mode_s, eos_s, pids_s;
                int req_max = 128;
                iss >> cmd >> req_max >> mode_s >> eos_s >> pids_s;
                bool req_tree = use_tree;
                bool req_v6_p1 = true;
                DraftMode rm;
                if (mode_s == "dflash2_lin") { rm = DraftMode::DFLASH2; req_tree = false; req_v6_p1 = false; }
                else if (mode_s == "hybrid_lin") { rm = DraftMode::HYBRID; req_tree = false; req_v6_p1 = false; }
                else if (mode_s == "dflash2_v5") { rm = DraftMode::DFLASH2; req_tree = true; req_v6_p1 = false; }
                else if (mode_s == "hybrid_v5") { rm = DraftMode::HYBRID; req_tree = true; req_v6_p1 = false; }
                else rm = (mode_s == "default") ? draft_mode : parse_draft_mode(mode_s);
                auto req_eos_v = parse_csv_ids(eos_s);
                std::unordered_set<int32_t> req_eos(req_eos_v.begin(), req_eos_v.end());
                auto req_pids = parse_csv_ids(pids_s);

                std::vector<int32_t> gen;
                GenStats gst;
                SamplingParams cur_sp = next_sp;
                next_sp = default_sp;
                bool ok = run_generation(eng, df2, rm, draft_cap, cursor_cap, draft_conf, speed_tier, req_tree,
                                         req_pids, req_max, req_eos, true, false, gen, gst, req_v6_p1,
                                         use_pivot_tree, use_two_hop, pcache.max_bytes > 0 ? &pcache : nullptr, cur_sp);
                if (!ok) {
                    std::printf("ERR generation_failed\n");
                } else {
                    std::printf("DONE n_gen=%d pp_ms=%.3f gen_ms=%.3f tok_s=%.2f rounds=%d avg_acc=%.3f draft_ms=%.3f ver_ms=%.3f ple_ms=%.4f max_gap_ms=%.3f gt20=%d gt50=%d gt100=%d df2_rounds=%d cur_rounds=%d t1_rounds=%d tree_rounds=%d alt_hits=%d piv_hits=%d wide_rounds=%d graft_rounds=%d graft_hits=%d twohop_rounds=%d prefix_hit=%d\n",
                                gst.n_gen, gst.pp_ms, gst.gen_ms, gst.tok_s, gst.rounds, gst.avg_acc,
                                gst.draft_ms, gst.ver_ms, gst.ple_ms, gst.max_gap_ms,
                                gst.gt20, gst.gt50, gst.gt100, gst.df2_rounds, gst.cur_rounds, gst.t1_rounds,
                                gst.tree_rounds, gst.alt_hits, gst.piv_hits, gst.wide_rounds,
                                gst.graft_rounds, gst.graft_hits, gst.twohop_rounds, gst.prefix_hit);
                }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Standard single-shot CLI mode
    if (prompt_ids.empty()) {
        prompt_ids = {151644, 872, 198, 25008, 504, 220, 16, 311, 220, 17, 15, 13, 151645, 198, 151644, 77091, 198};
    }
    std::unordered_set<int32_t> eos_set(eos_ids.begin(), eos_ids.end());

    if (do_selftest) {
        return eng.run_kernel_selftest() ? 0 : 1;
    }

    if (profile_pf_pos >= 0) {
        eng.profile_prefill(eng.config().prefill_chunk, profile_pf_pos);
        return 0;
    }

    if (do_profile) {
        int32_t next_tok = 0;
        eng.prefill(prompt_ids.data(), (int)prompt_ids.size(), next_tok);
        for (int i = 0; i < 64; ++i) eng.step_t1(next_tok, next_tok);
        std::vector<int32_t> div_toks = {next_tok, 1156, 6587, 220, 16, 310, 20, 15, 18101, 539, 73982, 13, 2844, 579, 264, 1248};
        eng.diag_gdn_moe_stats(div_toks.data(), 8);
        if (df2.is_ready()) {
            df2.profile_stages(eng.d_taps_packed(), 4, eng.pos());
            df2.profile_stages(eng.d_taps_packed(), 8, 2000);
        }
        eng.profile_forward(div_toks.data(), 1);
        eng.profile_forward(div_toks.data(), 4);
        eng.profile_forward(div_toks.data(), 8);
    }

    std::vector<int32_t> ref_gen;
    if (do_parity || verify_bench_T >= 2) {
        GenStats ref_st;
        run_generation(eng, df2, DraftMode::NONE, draft_cap, cursor_cap, draft_conf, speed_tier, use_tree,
                       prompt_ids, max_tokens, eos_set, false, false, ref_gen, ref_st);
        std::fprintf(stderr, "[qwen4-sm75] Bare T=1 ref: %d toks | pp=%.2f ms | %.2f tok/s | max_gap=%.3f ms\n",
                     ref_st.n_gen, ref_st.pp_ms, ref_st.tok_s, ref_st.max_gap_ms);
    }

    // Optional oracle verify benchmark (proves verify_window 0 mismatches!)
    if (verify_bench_T >= 2 && verify_bench_T <= 16 && (int)ref_gen.size() >= verify_bench_T * 2) {
        eng.reset();
        int32_t t0_tok = 0;
        eng.prefill(prompt_ids.data(), (int)prompt_ids.size(), t0_tok);
        int idx = 0, rounds = 0, mismatches = 0;
        double ver_sum_ms = 0;
        while (idx + verify_bench_T < (int)ref_gen.size()) {
            int keep = 0; int32_t nxt = 0; StepTiming tm;
            eng.verify_window(ref_gen.data() + idx, verify_bench_T, keep, nxt, &tm);
            if (keep != verify_bench_T || nxt != ref_gen[idx + verify_bench_T]) {
                ++mismatches;
                if (mismatches <= 5) {
                    std::fprintf(stderr, "[verify-bench] Mismatch at idx=%d: keep=%d (exp %d), nxt=%d (exp %d)\n",
                                 idx, keep, verify_bench_T, nxt, ref_gen[idx + verify_bench_T]);
                }
            }
            if (rounds >= 2) ver_sum_ms += tm.total_ms;
            idx += keep;
            ++rounds;
        }
        int measured = std::max(1, rounds - 2);
        double avg_ver = ver_sum_ms / measured;
        std::fprintf(stderr, "[qwen4-sm75] Oracle Verify T=%d: %d rounds, mismatches=%d | avg=%.3f ms/window (%.1f tok/s at 100%% acc)\n",
                     verify_bench_T, rounds, mismatches, avg_ver, (verify_bench_T * 1000.0) / std::max(avg_ver, 1e-3));
    }

    // Run primary requested mode (with warmup if speculative so graph capture is excluded from steady run? Actually run once + print exact metrics!)
    std::vector<int32_t> generated;
    GenStats st;
    if (!run_generation(eng, df2, draft_mode, draft_cap, cursor_cap, draft_conf, speed_tier, use_tree,
                        prompt_ids, max_tokens, eos_set, false, debug_draft, generated, st, true,
                        use_pivot_tree, use_two_hop, nullptr, default_sp)) {
        std::fprintf(stderr, "GENERATION FAILED\n");
        return 1;
    }

    std::fprintf(stderr,
        "[qwen4-sm75] Mode=%s%s | %d toks | pp=%.2f ms | gen=%.2f ms (%.1f tok/s) | rounds=%d (df2=%d cur=%d t1=%d tree=%d alt=%d piv=%d 2hop=%d) | avg_acc=%.2f | draft=%.2f ms/rnd | ver=%.2f ms/rnd | ple=%.4f ms/rnd | max_gap=%.2f ms\n",
        draft_mode_str(draft_mode), use_tree ? "+tree" : "", st.n_gen, st.pp_ms, st.gen_ms, st.tok_s,
        st.rounds, st.df2_rounds, st.cur_rounds, st.t1_rounds, st.tree_rounds, st.alt_hits, st.piv_hits, st.twohop_rounds, st.avg_acc,
        st.df2_rounds > 0 ? st.draft_ms / st.df2_rounds : 0.0,
        st.rounds > 0 ? st.ver_ms / st.rounds : 0.0,
        st.rounds > 0 ? st.ple_ms / st.rounds : 0.0,
        st.max_gap_ms);

    if (do_parity) {
        int diff = 0;
        size_t nmin = std::min(ref_gen.size(), generated.size());
        for (size_t i = 0; i < nmin; ++i) {
            if (ref_gen[i] != generated[i]) {
                if (diff < 5) {
                    std::fprintf(stderr, "[parity] DIFF at token %zu: ref=%d vs draft=%d\n", i, ref_gen[i], generated[i]);
                }
                ++diff;
            }
        }
        std::fprintf(stderr, "[parity] %s (%zu/%zu exact tokens matched, diffs=%d)\n",
                     (diff == 0 && ref_gen.size() == generated.size()) ? "PASS 100% BIT-EXACT!" : "MISMATCH!",
                     nmin - diff, nmin, diff);
    }

    std::printf("IDS:");
    for (size_t i = 0; i < generated.size(); ++i) std::printf("%s%d", i ? "," : "", generated[i]);
    std::printf("\n");
    return 0;
}
