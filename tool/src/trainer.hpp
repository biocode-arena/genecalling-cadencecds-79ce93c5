#pragma once
#include "code_detect.hpp"
#include "coding_model.hpp"
#include "common.hpp"
#include "dp.hpp"
#include "start_model.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace cadence {

struct TrainedGroup {
    CodingModel cmodel;
    StartModel smodel;
    DPParams params;
    double group_gc = 0.5;
    double coding_density = 0.0;
    double total_dp_score = 0.0;
    std::vector<std::vector<GeneCall>> calls_per_idx;
};

inline TrainedGroup train_group_for_code(const std::vector<Contig>& contigs,
                                         const std::vector<int>& indices,
                                         double group_gc,
                                         uint64_t total_bp,
                                         double mean_ctg_len,
                                         GeneticCode code,
                                         int threads,
                                         int n_em_rounds = 2,
                                         bool do_final_decode = true) {
    TrainedGroup tg;
    tg.group_gc = group_gc;
    const int N = static_cast<int>(indices.size());
    int max_len = 0;
    for (int ci : indices) max_len = std::max(max_len, contigs[ci].len);
    // Avoid load imbalance when 1 dominant chromosome is paired with plasmids!
    bool dominant_chr = (N <= 32 && max_len >= 150000 && static_cast<uint64_t>(max_len) * 2 >= total_bp);
    const int n_t = dominant_chr ? 1 : std::max(1, std::min(threads, N));
    const int inner_t = dominant_chr ? threads : std::max(1, threads / n_t);

    tg.cmodel.init_boltzmann(group_gc, code);
    tg.smodel.init_default();

    // Accumulate homogeneous order-1 (2-mer) background counts in parallel
    struct BgBuf {
        uint64_t hom2[16]{};
        uint64_t base[4]{};
    };
    std::vector<BgBuf> bg_bufs(n_t);
    parallel_for(N, n_t, [&](int idx, int tid) {
        const Contig& ctg = contigs[indices[idx]];
        auto add_s = [&](const std::vector<uint8_t>& s) {
            int len = static_cast<int>(s.size());
            int k2 = 0, run = 0;
            for (int i = 0; i < len; ++i) {
                uint8_t b = s[i];
                if (b < 4) {
                    bg_bufs[tid].base[b]++;
                    k2 = ((k2 << 2) | b) & 15;
                    if (++run >= 2) bg_bufs[tid].hom2[k2]++;
                } else {
                    k2 = 0; run = 0;
                }
            }
        };
        add_s(ctg.seq);
        add_s(ctg.rc);
    });
    for (const auto& bb : bg_bufs) {
        for (int k = 0; k < 16; ++k) tg.cmodel.hom_cnt2[k] += bb.hom2[k];
        for (int b = 0; b < 4; ++b) tg.cmodel.base_cnt[b] += bb.base[b];
    }

    bool is_phage_scale = (total_bp < 250000);
    bool is_short_contigs = (mean_ctg_len < 1800.0);
    tg.params.min_complete_len = 60;
    tg.params.min_partial_len = 90;
    tg.params.max_ov_same = is_phage_scale ? 120 : 60;
    tg.params.max_ov_conv = 90;
    tg.params.max_ov_div = 45;
    // Calibrate initiation penalty to model signal scale (D_KL is ~2.5x lower near 50% GC than at 25%/70% GC!)
    double gc_dist = std::abs(group_gc - 0.50);
    float gc_pen_adj = static_cast<float>(std::pow(std::clamp(gc_dist * 4.0, 0.0, 1.0), 0.75));
    tg.params.init_pen = is_phage_scale ? (3.1f + 1.0f * gc_pen_adj) : (3.6f + 2.0f * gc_pen_adj);
    tg.params.short_pen_max = is_phage_scale ? 1.0f : (is_short_contigs ? 1.3f : 2.5f);
    tg.params.short_len_cut = is_phage_scale ? 144 : 180;
    tg.params.atyp_log_eps = is_phage_scale ? -1.6f : (is_short_contigs ? -3.0f : -3.8f);
    tg.params.w_start = 1.35f;
    tg.params.w_prom = 1.15f;
    tg.params.switch_pen = is_phage_scale ? 1.6f : 1.0f;
    tg.params.allow_partials = true;
    tg.params.use_atypical_rescue = true;

    tg.calls_per_idx.resize(N);

    // Reuse one ContigPrefixScores buffer per outer thread across EM rounds to avoid repeated large page-fault storms!
    std::vector<ContigPrefixScores> reusable_prefs(n_t);

    for (int round = 0; round <= n_em_rounds; ++round) {
        if (round == n_em_rounds && !do_final_decode) break;

        std::vector<double> dp_scores(N, 0.0);
        parallel_for(N, n_t, [&](int idx, int tid) {
            int cidx = indices[idx];
            auto& pref = reusable_prefs[tid];
            pref.compute(contigs[cidx], tg.cmodel, inner_t);
            DPResult dr = solve_contig_dp(contigs[cidx], cidx, tg.cmodel, tg.smodel, tg.params, inner_t, &pref);
            tg.calls_per_idx[idx] = std::move(dr.calls);
            dp_scores[idx] = dr.total_dp_score;
        });

        tg.total_dp_score = 0.0;
        uint64_t cov_bp = 0;
        for (int idx = 0; idx < N; ++idx) {
            tg.total_dp_score += dp_scores[idx];
            int prev_r = 0;
            for (const auto& g : tg.calls_per_idx[idx]) {
                int l = std::max(g.left, prev_r + 1);
                if (g.right >= l) cov_bp += static_cast<uint64_t>(g.right - l + 1);
                prev_r = std::max(prev_r, g.right);
            }
        }
        tg.coding_density = total_bp > 0 ? static_cast<double>(cov_bp) / static_cast<double>(total_bp) : 0.0;

        if (round == n_em_rounds) break;

        // M-step: re-estimate CodingModel, StartModel, and strand-switch penalty
        tg.cmodel.reset_training_counts();
        std::vector<StartModel::StartExample> pos_ex;
        std::vector<StartModel::StartExample> orf_neg_ex;
        std::vector<StartModel::StartExample> ig_neg_ex;
        uint64_t n_sw = 0, n_adj = 0;

        struct TrainBuf {
            uint64_t cnt5[3][4096]{};
            uint64_t ig2[16]{};
            uint64_t tbases = 0;
            uint64_t n_sw = 0, n_adj = 0;
            std::vector<StartModel::StartExample> pos_ex;
            std::vector<StartModel::StartExample> orf_neg_ex;
            std::vector<StartModel::StartExample> ig_neg_ex;
        };
        std::vector<TrainBuf> tbufs(n_t);

        const int min_train_len = (round == 0) ? (is_short_contigs ? 120 : (is_phage_scale ? 120 : 180))
                                               : (is_short_contigs ? 90 : 120);
        const float min_train_cod = (round == 0) ? (is_short_contigs ? 3.5f : 5.0f) : 4.0f;

        parallel_for(N, n_t, [&](int idx, int tid) {
            const Contig& ctg = contigs[indices[idx]];
            const auto& calls = tg.calls_per_idx[idx];
            TrainBuf& tb = tbufs[tid];
            const int L = ctg.len;

            auto add_coding = [&](const uint8_t* s, int body_s, int body_e) {
                if (body_e - body_s < 12) return;
                int start = std::max(body_s, 5);
                int rem = (start - body_s) % 3;
                if (rem != 0) start += (3 - rem);
                if (start >= body_e) return;
                int h = 0, run = 0;
                for (int i = start - 5; i < start; ++i) {
                    uint8_t b = s[i];
                    if (b < 4) { h = ((h << 2) | b) & 4095; ++run; }
                    else { h = 0; run = 0; }
                }
                int ph = 0;
                for (int i = start; i < body_e; ++i) {
                    uint8_t b = s[i];
                    if (b < 4) {
                        h = ((h << 2) | b) & 4095;
                        if (++run >= 6) { tb.cnt5[ph][h]++; tb.tbases++; }
                    } else { h = 0; run = 0; }
                    if (++ph == 3) ph = 0;
                }
            };

            auto add_ig = [&](int l, int r) {
                if (r - l < 12) return;
                auto add_s = [&](const uint8_t* s, int a, int b_end) {
                    int k2 = 0, run = 0;
                    for (int i = a; i < b_end; ++i) {
                        uint8_t b = s[i];
                        if (b < 4) {
                            k2 = ((k2 << 2) | b) & 15;
                            if (++run >= 2) tb.ig2[k2]++;
                        } else { k2 = 0; run = 0; }
                        // Collect intergenic ATG/GTG/TTG decoy starts (cap to avoid blowing up memory)
                        if (tb.ig_neg_ex.size() < 6000 && i >= 36 && i + 15 <= L && i + 3 <= b_end) {
                            int c2 = read_codon(s, i);
                            int st2 = start_codon_type(c2);
                            if (st2 >= 0) {
                                tb.ig_neg_ex.push_back({s, L, i, st2, false});
                                i += 2; // step slightly to avoid adjacent overlapping picks
                            }
                        }
                    }
                };
                add_s(ctg.seq.data(), l, r);
                add_s(ctg.rc.data(), L - r, L - l);
            };

            int last_r0 = 0;
            for (size_t gi = 0; gi < calls.size(); ++gi) {
                const auto& g = calls[gi];
                int l0 = g.left - 1;
                int r0 = g.right;
                if (l0 > last_r0 + 12) {
                    add_ig(last_r0 + 3, l0 - 3);
                }
                last_r0 = std::max(last_r0, r0);
                if (gi > 0) {
                    tb.n_adj++;
                    if (calls[gi - 1].strand != g.strand) tb.n_sw++;
                }

                int glen = r0 - l0;
                if (glen < min_train_len || g.coding_score < min_train_cod) continue;

                const uint8_t* s = (g.strand == '+') ? ctg.seq.data() : ctg.rc.data();
                int sl0 = (g.strand == '+') ? l0 : (L - r0);
                int sr0 = (g.strand == '+') ? r0 : (L - l0);
                int body_s = g.partial_5p ? sl0 : sl0 + 3;
                int body_e = g.partial_3p ? sr0 : sr0 - 3;
                add_coding(s, body_s, body_e);

                if (!g.partial_5p && glen >= (is_short_contigs ? 120 : 150)) {
                    int cod = read_codon(s, sl0);
                    int st_type = start_codon_type(cod);
                    if (st_type >= 0) {
                        bool is_leader = true;
                        if (g.strand == '+' && gi > 0) {
                            const auto& prev = calls[gi - 1];
                            if (prev.strand == '+' && (g.left - prev.right - 1) < 20) is_leader = false;
                        } else if (g.strand == '-' && gi + 1 < calls.size()) {
                            const auto& next = calls[gi + 1];
                            if (next.strand == '-' && (next.left - g.right - 1) < 20) is_leader = false;
                        }
                        // Check if start is unambiguous (no competing in-frame start within [-45, +45] bp!)
                        bool unambig = true;
                        for (int p = sl0 - 3; p >= std::max(0, sl0 - 240); p -= 3) {
                            int c2 = read_codon(s, p);
                            if (c2 < 0) continue;
                            if (is_stop_codon(c2, code)) break;
                            int st2 = start_codon_type(c2);
                            if (st2 >= 0) {
                                if (sl0 - p <= 45) unambig = false;
                                tb.orf_neg_ex.push_back({s, L, p, st2, false, 1.0f});
                            }
                        }
                        int d_lim = std::min(sr0 - 30, sl0 + 360);
                        for (int p = sl0 + 9; p <= d_lim; p += 3) {
                            int c2 = read_codon(s, p);
                            if (c2 < 0) continue;
                            int st2 = start_codon_type(c2);
                            if (st2 >= 0) {
                                if (p - sl0 <= 45) unambig = false;
                                tb.orf_neg_ex.push_back({s, L, p, st2, false, 1.0f});
                            }
                        }
                        float ex_w = unambig ? 2.5f : 1.0f;
                        tb.pos_ex.push_back({s, L, sl0, st_type, is_leader, ex_w});
                    }
                }
            }
            if (L > last_r0 + 15) {
                add_ig(last_r0 + 3, L - 3);
            }
        });

        for (auto& tb : tbufs) {
            for (int p = 0; p < 3; ++p)
                for (int h = 0; h < 4096; ++h)
                    tg.cmodel.cnt5[p][h] += tb.cnt5[p][h];
            for (int k = 0; k < 16; ++k) tg.cmodel.ig_cnt2[k] += tb.ig2[k];
            tg.cmodel.trained_bases += tb.tbases;
            n_sw += tb.n_sw;
            n_adj += tb.n_adj;
            pos_ex.insert(pos_ex.end(), tb.pos_ex.begin(), tb.pos_ex.end());
            orf_neg_ex.insert(orf_neg_ex.end(), tb.orf_neg_ex.begin(), tb.orf_neg_ex.end());
            ig_neg_ex.insert(ig_neg_ex.end(), tb.ig_neg_ex.begin(), tb.ig_neg_ex.end());
        }

        tg.cmodel.finalize_trained(0.50);
        tg.smodel.train(pos_ex, orf_neg_ex, ig_neg_ex);

        double prior_sw = is_phage_scale ? 0.08 : 0.25;
        double p_sw = (static_cast<double>(n_sw) + 8.0 * prior_sw) / (static_cast<double>(n_adj) + 8.0);
        p_sw = std::clamp(p_sw, 0.03, 0.45);
        tg.params.switch_pen = static_cast<float>(std::clamp(std::log((1.0 - p_sw) / p_sw), 0.45, 3.1));
    }

    return tg;
}

inline TrainedGroup train_group_auto_code(const std::vector<Contig>& contigs,
                                          const std::vector<int>& indices,
                                          double group_gc,
                                          uint64_t total_bp,
                                          double mean_ctg_len,
                                          int threads,
                                          bool check_alt_codes = true) {
    std::vector<GeneticCode> alt_cands;
    if (check_alt_codes && total_bp >= 25000 && mean_ctg_len >= 1200.0) {
        alt_cands = screen_candidate_codes(contigs, indices, group_gc, threads);
    }

    TrainedGroup best = train_group_for_code(contigs, indices, group_gc, total_bp, mean_ctg_len,
                                             GeneticCode::CODE_11, threads, 2, true);
    if (alt_cands.empty()) return best;

    double best_score = best.total_dp_score;
    double base_density = best.coding_density;
    double base_dp = best.total_dp_score;

    for (GeneticCode alt_code : alt_cands) {
        TrainedGroup cand = train_group_for_code(contigs, indices, group_gc, total_bp, mean_ctg_len,
                                                 alt_code, threads, 2, true);
        ContinuityStats cs = compute_stop_continuity(contigs, indices, cand.cmodel, threads, 75);
        int st = (alt_code == GeneticCode::CODE_TGA) ? 2 : 1;
        int other_st = (alt_code == GeneticCode::CODE_TGA) ? 1 : 2;
        double f_st = cs.frac(st);
        double f_ctrl = std::max(cs.frac(0), cs.frac(other_st));

        bool continuity_ok = (cs.cont[st] >= 8 && f_st >= 0.28 &&
                              f_st >= f_ctrl + 0.16 && cs.z_vs(st, 0) >= 4.0);
        bool gain_ok = (cand.total_dp_score > base_dp + 15.0) &&
                       ((cand.total_dp_score > base_dp * 1.003) ||
                        (cand.coding_density - base_density >= 0.02) ||
                        (f_st >= 0.45 && cs.z_vs(st, 0) >= 5.0));

        if (continuity_ok && gain_ok && cand.total_dp_score > best_score) {
            best_score = cand.total_dp_score;
            best = std::move(cand);
        }
    }
    return best;
}

} // namespace cadence
