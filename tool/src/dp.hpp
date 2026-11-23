#pragma once
#include "coding_model.hpp"
#include "start_model.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cadence {

struct DPParams {
    float init_pen = 5.2f;        // base log-odds penalty to call a complete gene (with ATG centered at 0.0)
    float short_pen_max = 2.6f;   // extra Bayesian length-prior penalty for complete ORFs at min_complete_len
    int short_len_cut = 180;      // length above which short_pen decays to 0
    float atyp_log_eps = -3.8f;   // log mixture weight for atypical/Boltzmann component (-1.9 in small phages)
    float w_start = 1.80f;        // weight on StartModel intrinsic score (nats)
    float w_prom = 1.15f;         // weight on upstream promoter/TATA score
    float switch_pen = 1.0f;      // strand switch penalty = log((1-p_sw)/p_sw)
    int min_complete_len = 60;    // min bp for complete CDS (multiple of 3)
    int min_partial_len = 90;     // min bp for 5'-partial / 3'-partial / span-through
    int max_ov_same = 60;         // max same-strand overlap (increased for small phages)
    int max_ov_conv = 90;         // max convergent (+ then -) overlap
    int max_ov_div = 45;          // max divergent (- then +) overlap
    bool allow_partials = true;
    bool use_atypical_rescue = true;
};

struct DPCandidate {
    int l0 = 0;           // forward 0-based inclusive start
    int r0 = 0;           // forward 0-based exclusive end
    uint8_t strand = 0;   // 0='+', 1='-'
    uint8_t frame = 0;    // coding frame on its own strand (l0%3 for '+', (L-r0)%3 for '-')
    uint8_t flags = 0;    // bit0: partial_5p, bit1: partial_3p
    float coding_sc = 0.0f;
    float start_sc = 0.0f;
    float sd_sc = 0.0f;
    float prom_sc = 0.0f;
    float init_pen = 0.0f;

    inline bool partial_5p() const noexcept { return (flags & 1) != 0; }
    inline bool partial_3p() const noexcept { return (flags & 2) != 0; }
};

struct DPResult {
    std::vector<GeneCall> calls;
    double total_dp_score = 0.0;
};

inline float overlap_coding_score(const ContigPrefixScores& pref, int ctg_len,
                                  const DPCandidate& g, int ov_l0, int ov_r0) noexcept {
    if (ov_r0 <= ov_l0) return 0.0f;
    if (g.strand == 0) {
        int a = std::max(ov_l0, g.partial_5p() ? g.l0 : g.l0 + 3);
        int b = std::min(ov_r0, g.partial_3p() ? g.r0 : g.r0 - 3);
        if (b <= a) return 0.0f;
        return pref.score_fwd(a, b, g.frame);
    } else {
        int rl0 = ctg_len - g.r0;
        int rr0 = ctg_len - g.l0;
        int ra = std::max(ctg_len - ov_r0, g.partial_5p() ? rl0 : rl0 + 3);
        int rb = std::min(ctg_len - ov_l0, g.partial_3p() ? rr0 : rr0 - 3);
        if (rb <= ra) return 0.0f;
        return pref.score_rev(ra, rb, g.frame);
    }
}

inline DPResult solve_contig_dp(const Contig& ctg, int contig_idx,
                                const CodingModel& cmodel,
                                const StartModel& smodel,
                                const DPParams& params,
                                int inner_threads = 1,
                                const ContigPrefixScores* ext_pref = nullptr) {
    DPResult result;
    const int L = ctg.len;
    if (L < 60) return result;

    ContigPrefixScores local_pref;
    if (!ext_pref) local_pref.compute(ctg, cmodel, inner_threads);
    const ContigPrefixScores& pref = ext_pref ? *ext_pref : local_pref;

    // Lightweight O(1) GC & valid-base prefix sums on forward contig (4 bytes/bp each; shared by both strands!)
    std::vector<int> gc_pref(L + 1, 0);
    std::vector<int> val_pref(L + 1, 0);
    {
        int g = 0, v = 0;
        const uint8_t* s = ctg.seq.data();
        for (int i = 0; i < L; ++i) {
            uint8_t b = s[i];
            if (b < 4) { ++v; if (b == 1 || b == 2) ++g; }
            gc_pref[i + 1] = g;
            val_pref[i + 1] = v;
        }
    }

    const float init_complete = params.init_pen;
    // Scale base 5'-partial initiation cost by contig length AND ramp up with partial length
    // so short 90-180bp cds5p on short contigs are recalled cleanly, while long complete genes near
    // a contig edge are NEVER falsely extended to base 1 over a true ATG+SD start!
    float p5_base_frac = 0.38f;
    if (L >= 20000) p5_base_frac = 0.92f;
    else if (L > 2000) {
        float t = static_cast<float>((std::log(static_cast<double>(L)) - std::log(2000.0)) /
                                     (std::log(20000.0) - std::log(2000.0)));
        p5_base_frac = 0.38f + 0.54f * t;
    }
    const float init_5p_short = params.init_pen * p5_base_frac;
    const float init_5p_long  = std::max(init_5p_short, params.init_pen - 0.55f);
    const float init_3p = params.init_pen * 0.65f;
    const float init_span = params.init_pen * 0.25f;

    auto calc_init_5p = [&](int len) noexcept -> float {
        if (len <= 150) return init_5p_short;
        if (len >= 270) return init_5p_long;
        float t = static_cast<float>(len - 150) / 120.0f;
        return init_5p_short + t * (init_5p_long - init_5p_short);
    };

    // Generate candidate genes across all 6 (strand x frame) reading frames (parallel on large contigs!)
    std::vector<DPCandidate> frame_cands[6];

    auto gen_one_frame = [&](int sf) {
        uint8_t strand = static_cast<uint8_t>(sf / 3);
        int frame = sf % 3;
        const uint8_t* seq = (strand == 0) ? ctg.seq.data() : ctg.rc.data();
        auto& out_cands = frame_cands[sf];
        out_cands.reserve(static_cast<size_t>(L / 150) + 16);

        struct StartInfo { int pos; int st_type; };
        std::vector<StartInfo> starts;
        starts.reserve(64);

        struct RawCand {
            int s0, e0;
            bool p5, p3;
            float cod, st, sd, prom, ipen, rank;
        };
        std::vector<RawCand> buf;
        buf.reserve(64);

        auto flush_stop = [&](int e0, bool open_5p, bool is_3p) {
            buf.clear();
            auto eval_one = [&](int s0, int st_type, bool p5, bool p3) {
                int len = e0 - s0;
                if (!p5 && !p3 && len < params.min_complete_len) return;
                if ((p5 || p3) && len < params.min_partial_len) return;

                int body_s = p5 ? s0 : s0 + 3;
                int body_e = p3 ? e0 : e0 - 3;
                int body_len = body_e - body_s;
                if (body_len <= 0) return;

                // O(1) valid-base & local-GC query from forward prefix sums (strand-symmetric!)
                int fl0 = (strand == 0) ? body_s : (L - body_e);
                int fr0 = (strand == 0) ? body_e : (L - body_s);
                int val_c = val_pref[fr0] - val_pref[fl0];
                if (val_c * 100 < body_len * 85) return; // skip candidates with >15% ambiguous/N bases!

                float cod = (strand == 0) ? pref.score_fwd(body_s, body_e, frame)
                                          : pref.score_rev(body_s, body_e, frame);
                // 2-component atypical/HGT/early-phage smooth mixture with local-GC Boltzmann model
                // Fast gate via O(1) local GC avoids scanning clearly-negative native-GC shadow ORFs!
                if (params.use_atypical_rescue && cmodel.is_trained && body_len >= 90) {
                    if (cod < 0.08f * body_len) {
                        double local_gc = static_cast<double>(gc_pref[fr0] - gc_pref[fl0]) / static_cast<double>(val_c);
                        bool gc_shifted = (std::abs(local_gc - cmodel.gc) >= 0.06);
                        bool phage_like = (params.atyp_log_eps > -2.5f);
                        bool borderline = (cod > -0.025f * body_len && body_len >= 180);
                        if (gc_shifted || phage_like || borderline) {
                            float boltz = cmodel.score_atypical_boltz(seq, body_s, body_e);
                            if (boltz > 2.5f) {
                                float a = cod;
                                float b = boltz + params.atyp_log_eps;
                                float m = std::max(a, b);
                                cod = m + std::log(std::exp(a - m) + std::exp(b - m));
                            }
                        }
                    }
                }

                float st_sc = 0.0f, sd_sc = 0.0f, prom_sc = 0.0f;
                if (!p5) {
                    st_sc = smodel.score_intrinsic(seq, L, s0, st_type, &sd_sc);
                    if (smodel.use_promoter && smodel.prom_leader_only) {
                        prom_sc = smodel.score_promoter(seq, s0);
                    }
                }
                float ipen = init_complete;
                if (!p5 && !p3) {
                    if (len < params.short_len_cut) {
                        float frac = static_cast<float>(params.short_len_cut - len) /
                                     static_cast<float>(std::max(1, params.short_len_cut - params.min_complete_len));
                        ipen += params.short_pen_max * frac * frac;
                    }
                } else if (p5 && !p3) {
                    ipen = calc_init_5p(len);
                } else if (!p5 && p3) {
                    ipen = init_3p;
                } else {
                    ipen = init_span;
                }
                float rk = cod + params.w_start * st_sc + params.w_prom * std::max(0.0f, prom_sc) - ipen;
                buf.push_back({s0, e0, p5, p3, cod, st_sc, sd_sc, prom_sc, ipen, rk});
            };

            for (const auto& si : starts) {
                eval_one(si.pos, si.st_type, false, is_3p);
            }
            if (open_5p && params.allow_partials) {
                eval_one(frame, -1, true, is_3p);
            }
            if (buf.empty()) return;

            float best_rk = -1e9f;
            for (const auto& r : buf) {
                if (r.rank > best_rk) best_rk = r.rank;
            }
            if (best_rk < -6.5f) return;

            std::sort(buf.begin(), buf.end(), [](const RawCand& a, const RawCand& b) {
                return a.rank > b.rank;
            });

            int kept = 0;
            for (const auto& r : buf) {
                if (kept >= 12 && !r.p5) break;
                if (r.rank < best_rk - 14.0f && !r.p5) break;
                if (r.rank < -8.0f) continue;

                DPCandidate dc;
                if (strand == 0) {
                    dc.l0 = r.s0;
                    dc.r0 = r.e0;
                } else {
                    dc.l0 = L - r.e0;
                    dc.r0 = L - r.s0;
                }
                dc.strand = strand;
                dc.frame = static_cast<uint8_t>(frame);
                dc.flags = (r.p5 ? 1 : 0) | (r.p3 ? 2 : 0);
                dc.coding_sc = r.cod;
                dc.start_sc = r.st;
                dc.sd_sc = r.sd;
                dc.prom_sc = r.prom;
                dc.init_pen = r.ipen;
                out_cands.push_back(dc);
                ++kept;
            }
        };

        bool open_5p = true;
        int last_pos = frame;
        int bad_codons = 0;
        for (int pos = frame; pos + 3 <= L; pos += 3) {
            last_pos = pos + 3;
            int cod = read_codon(seq, pos);
            if (cod < 0) {
                // Break ORFs across scaffold assembly gaps (>= 4 consecutive invalid codons = >= 12bp N-gap),
                // while tolerating 1-3 isolated ambiguous bases inside a real CDS!
                if (++bad_codons >= 4) {
                    starts.clear();
                    open_5p = false;
                }
                continue;
            }
            bad_codons = 0;
            if (is_stop_codon(cod, cmodel.code)) {
                flush_stop(pos + 3, open_5p, false);
                starts.clear();
                open_5p = false;
            } else {
                int st = start_codon_type(cod);
                if (st >= 0) starts.push_back({pos, st});
            }
        }
        if (params.allow_partials && last_pos - frame >= params.min_partial_len) {
            flush_stop(last_pos, open_5p, true);
        }
    };

    if (inner_threads > 1 && L >= 120000) {
        parallel_for(6, std::min(inner_threads, 6), [&](int sf, int /*tid*/) {
            gen_one_frame(sf);
        });
    } else {
        for (int sf = 0; sf < 6; ++sf) gen_one_frame(sf);
    }

    size_t tot_c = 0;
    for (int sf = 0; sf < 6; ++sf) tot_c += frame_cands[sf].size();
    std::vector<DPCandidate> cands;
    cands.reserve(tot_c);
    for (int sf = 0; sf < 6; ++sf) {
        cands.insert(cands.end(), frame_cands[sf].begin(), frame_cands[sf].end());
    }
    if (cands.empty()) return result;

    // Sort candidates by right coordinate r0 ascending (then l0 ascending)
    std::sort(cands.begin(), cands.end(), [](const DPCandidate& a, const DPCandidate& b) {
        if (a.r0 != b.r0) return a.r0 < b.r0;
        return a.l0 < b.l0;
    });

    const int M = static_cast<int>(cands.size());
    // Use double for DP values to avoid precision loss at large cumulative scores (~500,000 on 6 Mb genomes!)
    std::vector<double> dp(M, -1e30);
    std::vector<int> parent(M, -1);

    std::vector<int> r_vals;
    std::vector<int> r_start_idx;
    std::vector<int> r_end_idx;
    r_vals.reserve(M);
    r_start_idx.reserve(M);
    r_end_idx.reserve(M);

    for (int i = 0; i < M; ) {
        int r = cands[i].r0;
        int j = i + 1;
        while (j < M && cands[j].r0 == r) ++j;
        r_vals.push_back(r);
        r_start_idx.push_back(i);
        r_end_idx.push_back(j);
        i = j;
    }
    const int NR = static_cast<int>(r_vals.size());
    std::vector<double> pref_best0(NR, -1e30);
    std::vector<double> pref_best1(NR, -1e30);
    std::vector<int> pref_arg0(NR, -1);
    std::vector<int> pref_arg1(NR, -1);

    const int max_ov_any = std::max({params.max_ov_same, params.max_ov_conv, params.max_ov_div});
    static constexpr int CLOSE_GAP = 25;

    double best_final = 0.0;
    int best_final_idx = -1;

    for (int ri = 0; ri < NR; ++ri) {
        int i_lo = r_start_idx[ri];
        int i_hi = r_end_idx[ri];

        for (int i = i_lo; i < i_hi; ++i) {
            const DPCandidate& c = cands[i];
            const double gene_base = static_cast<double>(c.coding_sc) + params.w_start * c.start_sc - c.init_pen;
            const double c_prom_bonus = (c.strand == 0 && !c.partial_5p()) ? (params.w_prom * c.prom_sc) : 0.0;

            double best_val = gene_base + c_prom_bonus;
            int best_prev = -1;

            int far_limit = c.l0 - CLOSE_GAP - 1;
            if (ri > 0 && far_limit >= r_vals[0]) {
                auto it = std::upper_bound(r_vals.begin(), r_vals.begin() + ri, far_limit);
                if (it != r_vals.begin()) {
                    int k = static_cast<int>((it - r_vals.begin()) - 1);
                    if (pref_arg0[k] >= 0) {
                        double trans = (c.strand == 0) ? 0.0 : -params.switch_pen;
                        double val = pref_best0[k] + trans + gene_base + c_prom_bonus;
                        if (val > best_val) { best_val = val; best_prev = pref_arg0[k]; }
                    }
                    if (pref_arg1[k] >= 0) {
                        double trans = (c.strand == 1) ? 0.0 : -params.switch_pen;
                        double val = pref_best1[k] + trans + gene_base + c_prom_bonus;
                        if (val > best_val) { best_val = val; best_prev = pref_arg1[k]; }
                    }
                }
            }

            int win_lo = c.l0 - CLOSE_GAP;
            int win_hi = std::min(c.r0 - 1, c.l0 + max_ov_any);
            if (ri > 0 && win_hi >= r_vals[0]) {
                auto it_lo = std::lower_bound(r_vals.begin(), r_vals.begin() + ri, win_lo);
                auto it_hi = std::upper_bound(it_lo, r_vals.begin() + ri, win_hi);
                for (auto it = it_lo; it != it_hi; ++it) {
                    int rk = static_cast<int>(it - r_vals.begin());
                    int p_lo = r_start_idx[rk];
                    int p_hi = r_end_idx[rk];
                    for (int pi = p_lo; pi < p_hi; ++pi) {
                        const DPCandidate& p = cands[pi];
                        if (p.l0 >= c.l0) continue;

                        int d = c.l0 - p.r0;
                        int ov = -d;
                        bool same_strand = (p.strand == c.strand);

                        if (ov > 0) {
                            if (same_strand) {
                                if (ov > params.max_ov_same) continue;
                                if (p.frame == c.frame) continue;
                            } else if (p.strand == 0 && c.strand == 1) {
                                if (ov > params.max_ov_conv) continue;
                            } else {
                                if (ov > params.max_ov_div) continue;
                            }
                        }

                        double trans = same_strand ? 0.0 : -params.switch_pen;

                        if (c.strand == 0 && !c.partial_5p() && (!same_strand || d >= 20)) {
                            trans += params.w_prom * c.prom_sc;
                        }
                        if (p.strand == 1 && !p.partial_5p() && (!same_strand || d >= 20)) {
                            trans += params.w_prom * p.prom_sc;
                        }

                        if (same_strand) {
                            if (d == -4) {
                                trans += 2.2;
                                float ds_sd = (c.strand == 0) ? c.sd_sc : p.sd_sc;
                                if (ds_sd < 0.0f) trans += params.w_start * (-ds_sd) * 0.75;
                            } else if (d == -1) {
                                trans += 1.8;
                                float ds_sd = (c.strand == 0) ? c.sd_sc : p.sd_sc;
                                if (ds_sd < 0.0f) trans += params.w_start * (-ds_sd) * 0.75;
                            } else if (d >= 0 && d <= 6) {
                                trans += 1.0;
                                float ds_sd = (c.strand == 0) ? c.sd_sc : p.sd_sc;
                                if (ds_sd < 0.0f) trans += params.w_start * (-ds_sd) * 0.40;
                            } else if (d >= 7 && d <= 15) {
                                trans += 0.5;
                                float ds_sd = (c.strand == 0) ? c.sd_sc : p.sd_sc;
                                if (ds_sd < 0.0f) trans += params.w_start * (-ds_sd) * 0.25;
                            } else if (d == -8 || d == -11 || d == -14) {
                                trans += 0.4;
                            }
                        }

                        if (ov > 0) {
                            float cp = overlap_coding_score(pref, L, p, c.l0, p.r0);
                            float cc = overlap_coding_score(pref, L, c, c.l0, p.r0);
                            double dup = std::max(0.0f, std::min(cp, cc));
                            trans -= dup;

                            if (same_strand) {
                                if (ov == 1 || ov == 4) {
                                } else if (ov <= 28) {
                                    trans -= 0.04 * ov + 0.25;
                                } else {
                                    trans -= 1.37 + 0.14 * (ov - 28);
                                }
                            } else if (p.strand == 0 && c.strand == 1) {
                                if (ov <= 20) trans -= 0.06 * ov + 0.30;
                                else trans -= 1.50 + 0.16 * (ov - 20);
                            } else {
                                trans -= 0.28 * ov + 3.0;
                            }
                        }

                        double val = dp[pi] + trans + gene_base;
                        if (val > best_val) {
                            best_val = val;
                            best_prev = pi;
                        }
                    }
                }
            }

            dp[i] = best_val;
            parent[i] = best_prev;

            double end_val = best_val + ((c.strand == 1 && !c.partial_5p()) ? (params.w_prom * c.prom_sc) : 0.0);
            if (end_val > best_final) {
                best_final = end_val;
                best_final_idx = i;
            }
        }

        double b0 = (ri > 0) ? pref_best0[ri - 1] : -1e30;
        double b1 = (ri > 0) ? pref_best1[ri - 1] : -1e30;
        int a0 = (ri > 0) ? pref_arg0[ri - 1] : -1;
        int a1 = (ri > 0) ? pref_arg1[ri - 1] : -1;
        for (int i = i_lo; i < i_hi; ++i) {
            if (cands[i].strand == 0) {
                if (dp[i] > b0) { b0 = dp[i]; a0 = i; }
            } else {
                double v1 = dp[i] + (!cands[i].partial_5p() ? (params.w_prom * cands[i].prom_sc) : 0.0);
                if (v1 > b1) { b1 = v1; a1 = i; }
            }
        }
        pref_best0[ri] = b0; pref_arg0[ri] = a0;
        pref_best1[ri] = b1; pref_arg1[ri] = a1;
    }

    // Backtrack optimal gene path
    result.total_dp_score = best_final;
    int cur = best_final_idx;
    while (cur >= 0) {
        const DPCandidate& c = cands[cur];
        GeneCall gc;
        gc.contig_idx = contig_idx;
        gc.left = c.l0 + 1;   // 1-based inclusive
        gc.right = c.r0;      // 1-based inclusive
        gc.strand = (c.strand == 0) ? '+' : '-';
        gc.total_score = c.coding_sc + params.w_start * c.start_sc - c.init_pen;
        gc.coding_score = c.coding_sc;
        gc.start_score = c.start_sc;
        gc.partial_5p = c.partial_5p();
        gc.partial_3p = c.partial_3p();
        result.calls.push_back(gc);
        cur = parent[cur];
    }
    std::reverse(result.calls.begin(), result.calls.end());
    return result;
}

} // namespace cadence
