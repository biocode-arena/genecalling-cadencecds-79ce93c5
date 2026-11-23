#pragma once
#include "coding_model.hpp"
#include "common.hpp"
#include <array>
#include <cmath>
#include <vector>

namespace cadence {

struct ContinuityStats {
    uint64_t cont[3]{}; // 0=TAA, 1=TAG, 2=TGA
    uint64_t tot[3]{};

    double frac(int s) const noexcept {
        return tot[s] > 0 ? static_cast<double>(cont[s]) / static_cast<double>(tot[s]) : 0.0;
    }

    double z_vs(int s, int ctrl) const noexcept {
        if (tot[s] == 0) return 0.0;
        double p1 = frac(s);
        double p0 = (tot[ctrl] >= 10) ? frac(ctrl) : 0.08;
        p0 = std::max(p0, 0.04);
        double se = std::sqrt(p0 * (1.0 - p0) / static_cast<double>(tot[s]));
        return (se > 1e-9) ? (p1 - p0) / se : 0.0;
    }
};

inline int stop_idx_of(int cod) noexcept {
    if (cod == COD_TAA) return 0;
    if (cod == COD_TAG) return 1;
    if (cod == COD_TGA) return 2;
    return -1;
}

// Fast, low-RAM O(N) 6-frame Coding-Cliff Continuity Test across a subset of contigs
inline ContinuityStats compute_stop_continuity(const std::vector<Contig>& contigs,
                                               const std::vector<int>& indices,
                                               const CodingModel& model,
                                               int threads,
                                               int W_bp = 90) {
    W_bp = (W_bp / 3) * 3;
    const int n_items = static_cast<int>(indices.size());
    uint64_t tot_bp = 0;
    int max_len = 0;
    for (int ci : indices) { tot_bp += contigs[ci].len; max_len = std::max(max_len, contigs[ci].len); }
    bool dominant_chr = (n_items <= 32 && max_len >= 150000 && static_cast<uint64_t>(max_len) * 2 >= tot_bp);
    int outer_t = dominant_chr ? 1 : std::max(1, std::min(threads, n_items));
    int inner_t = dominant_chr ? threads : std::max(1, threads / outer_t);
    std::vector<ContinuityStats> t_stats(outer_t);

    parallel_for(n_items, outer_t, [&](int idx, int tid) {
        const Contig& ctg = contigs[indices[idx]];
        const int L = ctg.len;
        if (L < 2 * W_bp + 12) return;

        ContigPrefixScores pref;
        pref.compute(ctg, model, inner_t);

        // Compact 1-byte-per-position stop tags on fwd & rev: 0=none, 1=TAA, 2=TAG, 3=TGA (only 2*L bytes!)
        std::vector<uint8_t> tag_fwd(L, 0);
        std::vector<uint8_t> tag_rev(L, 0);
        auto fill_tags = [&](int strand, int lo, int hi) {
            const uint8_t* s = (strand == 0) ? ctg.seq.data() : ctg.rc.data();
            uint8_t* dst = (strand == 0) ? tag_fwd.data() : tag_rev.data();
            int end = std::min(hi, L - 2);
            for (int pos = lo; pos < end; ++pos) {
                int st = stop_idx_of(read_codon(s, pos));
                if (st >= 0) dst[pos] = static_cast<uint8_t>(st + 1);
            }
        };
        if (inner_t > 1 && L >= 150000) {
            int n_ch = std::min(inner_t, 8);
            int ch_sz = (L + n_ch - 1) / n_ch;
            parallel_for(2 * n_ch, inner_t, [&](int task, int) {
                int strand = task / n_ch;
                int c = task % n_ch;
                fill_tags(strand, c * ch_sz, std::min(L, (c + 1) * ch_sz));
            });
        } else {
            fill_tags(0, 0, L);
            fill_tags(1, 0, L);
        }

        // Count non-ignored stops in [a, b) on frame f using 30-codon direct stride over L1-cached uint8 tags
        auto count_stops = [&](const uint8_t* tags, int a, int b, int f, int ignore_st) noexcept -> int {
            uint8_t ign_tag = static_cast<uint8_t>(ignore_st + 1);
            int rem = (f - (a % 3) + 3) % 3;
            int cnt = 0;
            for (int pos = a + rem; pos + 3 <= b; pos += 3) {
                uint8_t t = tags[pos];
                if (t != 0 && t != ign_tag) ++cnt;
            }
            return cnt;
        };

        auto eval_window = [&](bool is_fwd_anchor, int a, int b, int own_f, int ignore_st,
                               float& own_sc, float& best_other_sc) noexcept -> bool {
            const uint8_t* own_tags = is_fwd_anchor ? tag_fwd.data() : tag_rev.data();
            if (count_stops(own_tags, a, b, own_f, ignore_st) > 0) return false;

            own_sc = is_fwd_anchor ? pref.score_fwd(a, b, own_f) : pref.score_rev(a, b, own_f);
            if (own_sc < 2.2f) return false;

            best_other_sc = -1e9f;
            for (int df = 1; df <= 2; ++df) {
                int f2 = (own_f + df) % 3;
                int nst = count_stops(own_tags, a, b, f2, ignore_st);
                float sc = (is_fwd_anchor ? pref.score_fwd(a, b, f2) : pref.score_rev(a, b, f2)) - 6.0f * nst;
                if (sc > best_other_sc) best_other_sc = sc;
            }
            int oa = L - b;
            int ob = L - a;
            const uint8_t* opp_tags = is_fwd_anchor ? tag_rev.data() : tag_fwd.data();
            for (int f2 = 0; f2 < 3; ++f2) {
                int nst = count_stops(opp_tags, oa, ob, f2, ignore_st);
                float sc = (is_fwd_anchor ? pref.score_rev(oa, ob, f2) : pref.score_fwd(oa, ob, f2)) - 6.0f * nst;
                if (sc > best_other_sc) best_other_sc = sc;
            }
            return true;
        };

        auto scan_range = [&](int lo, int hi) -> ContinuityStats {
            ContinuityStats local;
            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* tags = (strand == 0) ? tag_fwd.data() : tag_rev.data();
                bool is_fwd = (strand == 0);
                for (int pos = lo; pos < hi; ++pos) {
                    uint8_t tg = tags[pos];
                    if (tg == 0) continue;
                    int sidx = static_cast<int>(tg) - 1;
                    int own_f = pos % 3;

                    float l_own = 0.0f, l_oth = 0.0f;
                    if (!eval_window(is_fwd, pos - W_bp, pos, own_f, sidx, l_own, l_oth)) continue;
                    if (l_own <= l_oth + 1.5f) continue;

                    local.tot[sidx]++;

                    float r_own = 0.0f, r_oth = 0.0f;
                    if (eval_window(is_fwd, pos + 3, pos + 3 + W_bp, own_f, sidx, r_own, r_oth)) {
                        if (r_own > r_oth + 1.5f) local.cont[sidx]++;
                    }
                }
            }
            return local;
        };

        ContinuityStats& st_out = t_stats[tid];
        if (inner_t > 1 && L >= 150000) {
            int n_tasks = std::min(inner_t * 2, 16);
            int span = L - 2 * W_bp - 3;
            int chunk = (span + n_tasks - 1) / n_tasks;
            std::vector<ContinuityStats> sub_stats(n_tasks);
            parallel_for(n_tasks, inner_t, [&](int task, int) {
                int lo = W_bp + task * chunk;
                int hi = std::min(L - W_bp - 3, lo + chunk);
                if (lo < hi) sub_stats[task] = scan_range(lo, hi);
            });
            for (const auto& ss : sub_stats) {
                for (int s = 0; s < 3; ++s) { st_out.cont[s] += ss.cont[s]; st_out.tot[s] += ss.tot[s]; }
            }
        } else {
            ContinuityStats ss = scan_range(W_bp, L - W_bp - 3);
            for (int s = 0; s < 3; ++s) { st_out.cont[s] += ss.cont[s]; st_out.tot[s] += ss.tot[s]; }
        }
    });

    ContinuityStats agg;
    for (const auto& ts : t_stats) {
        for (int s = 0; s < 3; ++s) {
            agg.cont[s] += ts.cont[s];
            agg.tot[s] += ts.tot[s];
        }
    }
    return agg;
}

inline std::vector<GeneticCode> screen_candidate_codes(const std::vector<Contig>& contigs,
                                                       const std::vector<int>& indices,
                                                       double group_gc,
                                                       int threads) {
    CodingModel bm;
    bm.init_boltzmann(group_gc, GeneticCode::CODE_11);
    for (int h = 0; h < 4096; ++h) {
        int cod = h & 63;
        if (cod == COD_TAA || cod == COD_TAG || cod == COD_TGA) bm.llr[2][h] = 0.0f;
    }
    for (int c = 0; c < 64; ++c) {
        if (c == COD_TAA || c == COD_TAG || c == COD_TGA) bm.llr_short[2][c] = 0.0f;
    }
    bm.sync_quantized();
    ContinuityStats cs = compute_stop_continuity(contigs, indices, bm, threads, 90);

    std::vector<GeneticCode> cands;
    double f_taa = cs.frac(0);
    double f_tag = cs.frac(1);
    double f_tga = cs.frac(2);

    if (cs.cont[2] >= 6 && f_tga >= 0.20 && f_tga >= std::max(f_taa, f_tag) + 0.12 && cs.z_vs(2, 0) >= 3.2) {
        cands.push_back(GeneticCode::CODE_TGA);
    }
    if (cs.cont[1] >= 6 && f_tag >= 0.20 && f_tag >= std::max(f_taa, f_tga) + 0.12 && cs.z_vs(1, 0) >= 3.2) {
        cands.push_back(GeneticCode::CODE_TAG);
    }
    return cands;
}

} // namespace cadence
