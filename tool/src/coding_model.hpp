#pragma once
#include "common.hpp"
#include <array>
#include <cmath>
#include <vector>

namespace cadence {

// Amino acid indices 0..19:
// 0:A, 1:C, 2:D, 3:E, 4:F, 5:G, 6:H, 7:I, 8:K, 9:L,
// 10:M, 11:N, 12:P, 13:Q, 14:R, 15:S, 16:T, 17:V, 18:W, 19:Y
// -1 = stop
static constexpr int CODON_TO_AA_11[64] = {
    8,11,8,11, 16,16,16,16, 14,15,14,15, 7,7,10,7,
    13,6,13,6, 12,12,12,12, 14,14,14,14, 9,9,9,9,
    3,2,3,2,   0,0,0,0,     5,5,5,5,     17,17,17,17,
    -1,19,-1,19, 15,15,15,15, -1,1,18,1,  9,4,9,4
};

// GC-debiased universal 20-AA equilibrium prior at GC=0.50 (fitted on dev/mini + 15% uniform smoothing)
static constexpr double AA_PRIOR_50[20] = {
    0.074, // A
    0.016, // C
    0.055, // D
    0.060, // E
    0.041, // F
    0.074, // G
    0.022, // H
    0.063, // I
    0.064, // K
    0.085, // L
    0.022, // M
    0.052, // N
    0.046, // P
    0.041, // Q
    0.050, // R
    0.069, // S
    0.054, // T
    0.058, // V
    0.017, // W
    0.035  // Y
};

struct BoltzmannPrior {
    double gc = 0.5;
    double cod_prob[64]{};
    double p0[4]{};
    double p1[4][4]{};
    double p2[16][4]{};
    float cod_llr[64]{};

    static int codon_gc(int c) noexcept {
        int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
        return ((b0 == 1 || b0 == 2) ? 1 : 0) + ((b1 == 1 || b1 == 2) ? 1 : 0) + ((b2 == 1 || b2 == 2) ? 1 : 0);
    }

    static BoltzmannPrior build(double target_gc, GeneticCode code, double alpha_aa = 0.28) {
        BoltzmannPrior bp;
        target_gc = std::clamp(target_gc, 0.18, 0.82);
        bp.gc = target_gc;

        int aa_map[64];
        for (int c = 0; c < 64; ++c) aa_map[c] = CODON_TO_AA_11[c];
        if (code == GeneticCode::CODE_TGA) aa_map[COD_TGA] = 18; // Trp (or Gly in code 25; EM adapts immediately)
        if (code == GeneticCode::CODE_TAG) aa_map[COD_TAG] = 13; // Gln

        int aa_deg[20]{};
        for (int c = 0; c < 64; ++c) {
            if (aa_map[c] >= 0) aa_deg[aa_map[c]]++;
        }

        auto eval_dist = [&](double q, double probs[64]) -> double {
            double za[20]{};
            double raw[64]{};
            double p_gc = 0.5 * q;
            double p_at = 0.5 * (1.0 - q);
            for (int c = 0; c < 64; ++c) {
                int a = aa_map[c];
                if (a < 0) { raw[c] = 0.0; continue; }
                int g = codon_gc(c);
                double w = 1.0;
                for (int k = 0; k < g; ++k) w *= p_gc;
                for (int k = 0; k < 3 - g; ++k) w *= p_at;
                raw[c] = w;
                za[a] += w;
            }
            double tot = 0.0;
            for (int c = 0; c < 64; ++c) {
                int a = aa_map[c];
                if (a < 0) { probs[c] = 0.0; continue; }
                double za50 = aa_deg[a] * (1.0 / 64.0);
                double scale = AA_PRIOR_50[a] * std::pow(za[a] / za50, alpha_aa) / za[a];
                probs[c] = scale * raw[c];
                tot += probs[c];
            }
            double mean_gc = 0.0;
            for (int c = 0; c < 64; ++c) {
                probs[c] /= tot;
                mean_gc += probs[c] * (codon_gc(c) / 3.0);
            }
            return mean_gc;
        };

        double lo = 0.005, hi = 0.995;
        for (int iter = 0; iter < 45; ++iter) {
            double mid = 0.5 * (lo + hi);
            double mgc = eval_dist(mid, bp.cod_prob);
            if (mgc < target_gc) lo = mid;
            else hi = mid;
        }
        eval_dist(0.5 * (lo + hi), bp.cod_prob);

        for (int b = 0; b < 4; ++b) bp.p0[b] = 0.0;
        double sum1[4]{};
        double sum2[16]{};
        for (int c = 0; c < 64; ++c) {
            double p = bp.cod_prob[c];
            int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
            bp.p0[b0] += p;
            bp.p1[b0][b1] += p;
            sum1[b0] += p;
            bp.p2[b0 * 4 + b1][b2] += p;
            sum2[b0 * 4 + b1] += p;
        }
        for (int b0 = 0; b0 < 4; ++b0) {
            for (int b1 = 0; b1 < 4; ++b1) {
                bp.p1[b0][b1] = sum1[b0] > 0 ? bp.p1[b0][b1] / sum1[b0] : 0.25;
                int ctx = b0 * 4 + b1;
                for (int b2 = 0; b2 < 4; ++b2) {
                    bp.p2[ctx][b2] = sum2[ctx] > 0 ? bp.p2[ctx][b2] / sum2[ctx] : 0.25;
                }
            }
        }

        double bg_gc = 0.5 * target_gc, bg_at = 0.5 * (1.0 - target_gc);
        for (int c = 0; c < 64; ++c) {
            if (bp.cod_prob[c] <= 0.0) {
                bp.cod_llr[c] = -6.0f;
            } else {
                int g = codon_gc(c);
                double bg = 1.0;
                for (int k = 0; k < g; ++k) bg *= bg_gc;
                for (int k = 0; k < 3 - g; ++k) bg *= bg_at;
                bp.cod_llr[c] = static_cast<float>(std::log(bp.cod_prob[c] / bg));
            }
        }
        return bp;
    }
};

struct CodingModel {
    GeneticCode code = GeneticCode::CODE_11;
    double gc = 0.5;
    uint64_t trained_bases = 0;
    bool is_trained = false;

    BoltzmannPrior prior;
    // Precomputed L2-cache-friendly scoring tables (float + exact fixed-point int32 for associative prefix sums!)
    static constexpr float FP_SCALE = 256.0f;
    static constexpr float FP_INV_SCALE = 1.0f / 256.0f;
    float llr[3][4096]{};
    float llr_short[3][64]{};
    int32_t llr_q[3][4096]{};
    int32_t llr_short_q[3][64]{};
    static constexpr int N_BOLTZ_BINS = 12;
    BoltzmannPrior boltz_bank[N_BOLTZ_BINS];

    uint64_t cnt5[3][4096]{};
    uint64_t hom_cnt2[16]{}; // order-1 (2-mer) homogeneous strand-symmetric counts (never steals 3-base stops/codons!)
    uint64_t ig_cnt2[16]{};  // order-1 (2-mer) intergenic strand-symmetric counts
    uint64_t base_cnt[4]{};

    void init_boltzmann(double genome_gc, GeneticCode gcode) {
        code = gcode;
        gc = std::clamp(genome_gc, 0.18, 0.82);
        trained_bases = 0;
        is_trained = false;
        std::memset(cnt5, 0, sizeof(cnt5));
        std::memset(hom_cnt2, 0, sizeof(hom_cnt2));
        std::memset(ig_cnt2, 0, sizeof(ig_cnt2));
        std::memset(base_cnt, 0, sizeof(base_cnt));

        prior = BoltzmannPrior::build(gc, code);
        for (int i = 0; i < N_BOLTZ_BINS; ++i) {
            boltz_bank[i] = BoltzmannPrior::build(0.20 + 0.05 * i, code);
        }
        build_tables_round0();
    }

    void reset_training_counts() {
        std::memset(cnt5, 0, sizeof(cnt5));
        std::memset(ig_cnt2, 0, sizeof(ig_cnt2));
        trained_bases = 0;
    }

    void sync_quantized() noexcept {
        for (int p = 0; p < 3; ++p) {
            for (int h = 0; h < 4096; ++h) {
                llr_q[p][h] = static_cast<int32_t>(std::lrintf(llr[p][h] * FP_SCALE));
            }
            for (int c = 0; c < 64; ++c) {
                llr_short_q[p][c] = static_cast<int32_t>(std::lrintf(llr_short[p][c] * FP_SCALE));
            }
        }
    }

    void build_tables_round0() {
        double bg0[4] = {0.5 * (1.0 - gc), 0.5 * gc, 0.5 * gc, 0.5 * (1.0 - gc)};
        for (int h = 0; h < 4096; ++h) {
            int b0 = (h >> 4) & 3, b1 = (h >> 2) & 3, b2 = h & 3;
            double p0 = std::max(prior.p0[b2], 1e-6);
            double p1 = std::max(prior.p1[b1][b2], 1e-6);
            double p2 = prior.p2[b0 * 4 + b1][b2];
            llr[0][h] = static_cast<float>(std::log(p0 / bg0[b2]));
            llr[1][h] = static_cast<float>(std::log(p1 / bg0[b2]));
            llr[2][h] = (p2 > 0.0) ? static_cast<float>(std::log(p2 / bg0[b2])) : -6.0f;
        }
        for (int c = 0; c < 64; ++c) {
            int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
            llr_short[0][c] = static_cast<float>(std::log(std::max(prior.p0[b2], 1e-6) / bg0[b2]));
            llr_short[1][c] = static_cast<float>(std::log(std::max(prior.p1[b1][b2], 1e-6) / bg0[b2]));
            double p2 = prior.p2[b0 * 4 + b1][b2];
            llr_short[2][c] = (p2 > 0.0) ? static_cast<float>(std::log(p2 / bg0[b2])) : -6.0f;
        }
        sync_quantized();
    }

    void finalize_trained(double bg1_weight = 0.50) {
        if (trained_bases < 600) {
            build_tables_round0();
            return;
        }
        is_trained = true;

        // 1. Marginalize cnt5 -> cnt4 -> cnt3 -> cnt2 -> cnt1 -> cnt0
        double c4[3][1024]{}, c3[3][256]{}, c2[3][64]{}, c1[3][16]{}, c0[3][4]{};
        for (int p = 0; p < 3; ++p) {
            for (int h = 0; h < 4096; ++h) {
                double v = static_cast<double>(cnt5[p][h]);
                if (v == 0.0) continue;
                c4[p][h & 1023] += v;
                c3[p][h & 255]  += v;
                c2[p][h & 63]   += v;
                c1[p][h & 15]   += v;
                c0[p][h & 3]    += v;
            }
        }

        double cod_gc_num = c0[0][1]+c0[0][2] + c0[1][1]+c0[1][2] + c0[2][1]+c0[2][2];
        double cod_gc_den = 0.0;
        for (int p = 0; p < 3; ++p) for (int b = 0; b < 4; ++b) cod_gc_den += c0[p][b];
        if (cod_gc_den > 3000.0) {
            double cod_gc = std::clamp(cod_gc_num / cod_gc_den, 0.18, 0.82);
            prior = BoltzmannPrior::build(cod_gc, code);
        }

        // Sample-size-adaptive maximum Markov order: prevents small-phage (5kb-120kb) memorization!
        double b_per_phase = static_cast<double>(trained_bases) / 3.0;
        int max_order = 2;
        if (b_per_phase >= 140000.0) max_order = 5;      // >= 420 kb coding (bacteria, archaea, CPR, Mollicutes, metagenomes)
        else if (b_per_phase >= 55000.0) max_order = 4;  // 165-420 kb
        else if (b_per_phase >= 22000.0) max_order = 3;  // 66-165 kb (Crassvirales, larger phages)
        else max_order = 2;                              // < 66 kb (small phages like 40kb, 5kb)

        static constexpr double A0 = 12.0;
        static constexpr double A1 = 16.0;
        static constexpr double A2 = 24.0;
        static constexpr double A3 = 32.0;
        static constexpr double A4 = 48.0;
        static constexpr double A5 = 64.0;

        std::vector<double> p5_tab(3 * 4096, 0.25);
        double p2_tab[3][64]{};

        for (int p = 0; p < 3; ++p) {
            double p0[4]{}, p1[16]{}, p2[64]{}, p3[256]{}, p4[1024]{};

            double t0 = c0[p][0] + c0[p][1] + c0[p][2] + c0[p][3];
            for (int b = 0; b < 4; ++b) {
                double pr = (p == 0) ? prior.p0[b] : 0.25;
                p0[b] = (c0[p][b] + A0 * pr) / (t0 + A0);
            }

            for (int ctx = 0; ctx < 4; ++ctx) {
                double tot = 0.0;
                for (int b = 0; b < 4; ++b) tot += c1[p][ctx * 4 + b];
                for (int b = 0; b < 4; ++b) {
                    double pr = (p == 1) ? prior.p1[ctx][b] : p0[b];
                    p1[ctx * 4 + b] = (c1[p][ctx * 4 + b] + A1 * pr) / (tot + A1);
                }
            }

            for (int ctx = 0; ctx < 16; ++ctx) {
                double tot = 0.0, pr_sum = 0.0;
                for (int b = 0; b < 4; ++b) {
                    int cod = ctx * 4 + b;
                    if (p == 2 && is_stop_codon(cod, code)) continue;
                    tot += c2[p][cod];
                    pr_sum += (p == 2) ? prior.p2[ctx][b] : p1[(ctx & 3) * 4 + b];
                }
                for (int b = 0; b < 4; ++b) {
                    int cod = ctx * 4 + b;
                    if (p == 2 && is_stop_codon(cod, code)) {
                        p2[cod] = 0.0;
                    } else {
                        double pr = (p == 2) ? prior.p2[ctx][b] : p1[(ctx & 3) * 4 + b];
                        if (pr_sum > 0.0) pr /= pr_sum;
                        p2[cod] = (c2[p][cod] + A2 * pr) / (tot + A2);
                    }
                    p2_tab[p][cod] = p2[cod];
                }
            }

            for (int ctx = 0; ctx < 64; ++ctx) {
                int ctx2 = ctx & 15;
                if (max_order < 3) {
                    for (int b = 0; b < 4; ++b) p3[ctx * 4 + b] = p2[ctx2 * 4 + b];
                    continue;
                }
                double tot = 0.0;
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) continue;
                    tot += c3[p][ctx * 4 + b];
                }
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) p3[ctx * 4 + b] = 0.0;
                    else p3[ctx * 4 + b] = (c3[p][ctx * 4 + b] + A3 * p2[ctx2 * 4 + b]) / (tot + A3);
                }
            }

            for (int ctx = 0; ctx < 256; ++ctx) {
                int ctx3 = ctx & 63;
                int ctx2 = ctx & 15;
                if (max_order < 4) {
                    for (int b = 0; b < 4; ++b) p4[ctx * 4 + b] = p3[ctx3 * 4 + b];
                    continue;
                }
                double tot = 0.0;
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) continue;
                    tot += c4[p][ctx * 4 + b];
                }
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) p4[ctx * 4 + b] = 0.0;
                    else p4[ctx * 4 + b] = (c4[p][ctx * 4 + b] + A4 * p3[ctx3 * 4 + b]) / (tot + A4);
                }
            }

            for (int ctx = 0; ctx < 1024; ++ctx) {
                int ctx4 = ctx & 255;
                int ctx2 = ctx & 15;
                if (max_order < 5) {
                    for (int b = 0; b < 4; ++b) p5_tab[p * 4096 + ctx * 4 + b] = p4[ctx4 * 4 + b];
                    continue;
                }
                double tot = 0.0;
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) continue;
                    tot += static_cast<double>(cnt5[p][ctx * 4 + b]);
                }
                for (int b = 0; b < 4; ++b) {
                    if (p == 2 && is_stop_codon(ctx2 * 4 + b, code)) {
                        p5_tab[p * 4096 + ctx * 4 + b] = 0.0;
                    } else {
                        p5_tab[p * 4096 + ctx * 4 + b] =
                            (static_cast<double>(cnt5[p][ctx * 4 + b]) + A5 * p4[ctx4 * 4 + b]) / (tot + A5);
                    }
                }
            }
        }

        // 2. Build Order-0 / Order-1 Strand-Symmetric Background (NEVER uses coding-contaminated 3-mers!)
        double bg0[4];
        double tot_b = static_cast<double>(base_cnt[0] + base_cnt[1] + base_cnt[2] + base_cnt[3]);
        if (tot_b > 100.0) {
            double p_at = 0.5 * (base_cnt[0] + base_cnt[3]) / tot_b;
            double p_gc = 0.5 * (base_cnt[1] + base_cnt[2]) / tot_b;
            bg0[0] = bg0[3] = std::max(p_at, 0.05);
            bg0[1] = bg0[2] = std::max(p_gc, 0.05);
            double s = bg0[0] + bg0[1] + bg0[2] + bg0[3];
            for (int b = 0; b < 4; ++b) bg0[b] /= s;
        } else {
            bg0[0] = bg0[3] = 0.5 * (1.0 - gc);
            bg0[1] = bg0[2] = 0.5 * gc;
        }

        // Blend order-0 (bg0) with order-1 dinucleotide (hom_cnt2 + gentle ig_cnt2)
        double bg1[16]{};
        double tot_ig2 = 0.0;
        for (int k = 0; k < 16; ++k) tot_ig2 += static_cast<double>(ig_cnt2[k]);
        double ig_w = (tot_ig2 > 4000.0) ? 0.25 : (0.25 * tot_ig2 / 4000.0);

        for (int prev = 0; prev < 4; ++prev) {
            double h_tot = 0.0, i_tot = 0.0;
            for (int b = 0; b < 4; ++b) {
                h_tot += static_cast<double>(hom_cnt2[prev * 4 + b]);
                i_tot += static_cast<double>(ig_cnt2[prev * 4 + b]);
            }
            for (int b = 0; b < 4; ++b) {
                double p_hom1 = (static_cast<double>(hom_cnt2[prev * 4 + b]) + 16.0 * bg0[b]) / (h_tot + 16.0);
                double p_ig1  = (static_cast<double>(ig_cnt2[prev * 4 + b]) + 80.0 * p_hom1) / (i_tot + 80.0);
                double p_di   = (1.0 - ig_w) * p_hom1 + ig_w * p_ig1;
                // Blend bg0 and p_di so dinucleotide bias (homopolymers/CpG) is controlled while preserving full stop-survival!
                bg1[prev * 4 + b] = std::max((1.0 - bg1_weight) * bg0[b] + bg1_weight * p_di, 1e-6);
            }
        }

        // 3. Fill flat L2 scoring tables
        for (int p = 0; p < 3; ++p) {
            for (int h = 0; h < 4096; ++h) {
                double pc = p5_tab[p * 4096 + h];
                double pb = bg1[h & 15];
                llr[p][h] = (pc > 0.0) ? static_cast<float>(std::log(pc / pb)) : -6.0f;
            }
            for (int c = 0; c < 64; ++c) {
                double pc = p2_tab[p][c];
                double pb = bg1[c & 15];
                llr_short[p][c] = (pc > 0.0) ? static_cast<float>(std::log(pc / pb)) : -6.0f;
            }
        }
        sync_quantized();
    }

    // Score a sequence span [body_start, body_end) under the local-GC Boltzmann prior (HGT & non-structural phage rescue)
    float score_atypical_boltz(const uint8_t* s, int body_start, int body_end) const noexcept {
        int n = body_end - body_start;
        if (n < 84) return -1e9f;
        int gc_c = 0, val_c = 0;
        for (int i = body_start; i < body_end; ++i) {
            uint8_t b = s[i];
            if (b < 4) { ++val_c; if (b == 1 || b == 2) ++gc_c; }
        }
        if (val_c < 72) return -1e9f;
        double local_gc = static_cast<double>(gc_c) / val_c;
        int bin = static_cast<int>(std::round((local_gc - 0.20) / 0.05));
        bin = std::clamp(bin, 0, N_BOLTZ_BINS - 1);
        const auto& bp = boltz_bank[bin];
        float sc = 0.0f;
        for (int i = body_start; i + 2 < body_end; i += 3) {
            int cod = read_codon(s, i);
            if (cod >= 0) sc += bp.cod_llr[cod];
        }
        return sc;
    }
};

struct ContigPrefixScores {
    int len = 0;
    // Fixed-point int32 prefix sums (scale=256): half the RAM of double, ZERO catastrophic cancellation
    // on multi-Mb chromosomes, and 100% associative across chunked parallel threads!
    std::vector<int32_t> fwd[3];
    std::vector<int32_t> rev[3];

    void compute(const Contig& ctg, const CodingModel& model, int threads = 1) {
        len = ctg.len;
        for (int f = 0; f < 3; ++f) {
            fwd[f].resize(len + 1);
            rev[f].resize(len + 1);
            fwd[f][0] = 0;
            rev[f][0] = 0;
        }
        static constexpr int PH[3][3] = {{0,2,1},{1,0,2},{2,1,0}};
        auto fill_range = [&](const uint8_t* s, std::vector<int32_t> pref[3], int lo, int hi, int32_t out_tot[3]) {
            int h = 0, run = 0;
            int ctx_start = std::max(0, lo - 5);
            for (int i = ctx_start; i < lo; ++i) {
                uint8_t b = s[i];
                if (b < 4) { h = ((h << 2) | b) & 4095; ++run; }
                else { h = 0; run = 0; }
            }
            int32_t acc0 = 0, acc1 = 0, acc2 = 0;
            int32_t* p0 = pref[0].data();
            int32_t* p1 = pref[1].data();
            int32_t* p2 = pref[2].data();
            for (int i = lo; i < hi; ++i) {
                uint8_t b = s[i];
                if (b < 4) {
                    h = ((h << 2) | b) & 4095;
                    ++run;
                    int m = i % 3;
                    if (run >= 6) {
                        acc0 += model.llr_q[PH[m][0]][h];
                        acc1 += model.llr_q[PH[m][1]][h];
                        acc2 += model.llr_q[PH[m][2]][h];
                    } else if (run >= 3) {
                        int k3 = h & 63;
                        acc0 += model.llr_short_q[PH[m][0]][k3];
                        acc1 += model.llr_short_q[PH[m][1]][k3];
                        acc2 += model.llr_short_q[PH[m][2]][k3];
                    }
                } else {
                    h = 0;
                    run = 0;
                }
                p0[i + 1] = acc0;
                p1[i + 1] = acc1;
                p2[i + 1] = acc2;
            }
            out_tot[0] = acc0; out_tot[1] = acc1; out_tot[2] = acc2;
        };

        if (threads <= 1 || len < 160000) {
            int32_t dummy[3];
            fill_range(ctg.seq.data(), fwd, 0, len, dummy);
            fill_range(ctg.rc.data(), rev, 0, len, dummy);
            return;
        }

        int C = std::max(1, std::min(threads, 8));
        int chunks_per_strand = std::max(1, (C + 1) / 2);
        int chunk_sz = (len + chunks_per_strand - 1) / chunks_per_strand;
        std::vector<std::array<int32_t, 3>> tot_f(chunks_per_strand), tot_r(chunks_per_strand);

        parallel_for(2 * chunks_per_strand, threads, [&](int task, int /*tid*/) {
            bool is_rev = (task >= chunks_per_strand);
            int c = is_rev ? (task - chunks_per_strand) : task;
            int lo = c * chunk_sz;
            int hi = std::min(len, lo + chunk_sz);
            if (lo >= hi) {
                if (is_rev) tot_r[c] = {0, 0, 0};
                else tot_f[c] = {0, 0, 0};
                return;
            }
            if (!is_rev) fill_range(ctg.seq.data(), fwd, lo, hi, tot_f[c].data());
            else         fill_range(ctg.rc.data(),  rev, lo, hi, tot_r[c].data());
        });

        if (chunks_per_strand > 1) {
            std::vector<std::array<int32_t, 3>> off_f(chunks_per_strand), off_r(chunks_per_strand);
            off_f[0] = {0,0,0}; off_r[0] = {0,0,0};
            for (int c = 1; c < chunks_per_strand; ++c) {
                for (int f = 0; f < 3; ++f) {
                    off_f[c][f] = off_f[c-1][f] + tot_f[c-1][f];
                    off_r[c][f] = off_r[c-1][f] + tot_r[c-1][f];
                }
            }
            parallel_for(2 * (chunks_per_strand - 1), threads, [&](int task, int /*tid*/) {
                int nsub = chunks_per_strand - 1;
                bool is_rev = (task >= nsub);
                int c = (is_rev ? (task - nsub) : task) + 1;
                int lo = c * chunk_sz;
                int hi = std::min(len, lo + chunk_sz);
                auto& pref = is_rev ? rev : fwd;
                const auto& off = is_rev ? off_r[c] : off_f[c];
                for (int f = 0; f < 3; ++f) {
                    int32_t o = off[f];
                    int32_t* p = pref[f].data();
                    for (int i = lo + 1; i <= hi; ++i) p[i] += o;
                }
            });
        }
    }

    inline float score_fwd(int a, int b, int f) const noexcept {
        return static_cast<float>(fwd[f][b] - fwd[f][a]) * CodingModel::FP_INV_SCALE;
    }
    inline float score_rev(int a, int b, int f) const noexcept {
        return static_cast<float>(rev[f][b] - rev[f][a]) * CodingModel::FP_INV_SCALE;
    }
};

} // namespace cadence
