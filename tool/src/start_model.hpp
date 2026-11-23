#pragma once
#include "common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace cadence {

struct StartModel {
    bool is_trained = false;
    // Start codon log-odds CENTERED at ATG = 0.0
    float start_llr[3] = {0.0f, -1.0f, -1.4f}; // ATG, GTG, TTG

    // 79-bin Factorized Shine-Dalgarno model: 0 = none, 1..78 = (tier 1..6) x (exact spacer 3..15)
    static constexpr int N_SD_SP = 13; // sp = 3..15 -> idx = sp - 3
    static constexpr int N_SD_BINS = 1 + 6 * N_SD_SP; // 79
    float sd_llr[N_SD_BINS]{};
    float sd_ic = 0.0f;

    // Context PWM: idx 0..19 -> rel -20..-1; idx 20..31 -> rel +3..+14
    static constexpr int N_CTX_POS = 32;
    float ctx_llr[N_CTX_POS][4]{};
    float ctx_weight[N_CTX_POS]{};

    // Unsupervised ZOOPS-EM upstream regulatory motif (6-mer)
    // Stage 1 searches [-36..-18] (archaeal TATA box, prom_leader_only=true)
    // Stage 2 (if no TATA and sd_ic < 0.25) searches [-22..-6] (non-SD RBS / bacterial -10, prom_leader_only=false)
    bool use_promoter = false;
    bool prom_leader_only = true;
    int prom_win_start = -36;
    static constexpr int PROM_LEN = 6;
    static constexpr int PROM_MAX_OFF = 16;
    int prom_n_off = 14;
    float prom_pwm[PROM_LEN][4]{};
    float prom_pos_logp[PROM_MAX_OFF]{};
    float prom_bg_logp[4]{};
    float prom_pi = 0.0f;
    float prom_null_offset = 0.0f;

    void init_default() {
        is_trained = false;
        start_llr[0] = 0.0f;
        start_llr[1] = -1.00f;
        start_llr[2] = -1.35f;

        sd_llr[0] = -0.15f;
        static constexpr float tier_prior[6] = {0.05f, 0.25f, 0.45f, 0.70f, 0.90f, 1.10f};
        static constexpr float sp_prior[N_SD_SP] = {
            0.55f, 0.72f, 0.95f, 1.00f, 1.00f, 0.95f, 0.88f, 0.78f, 0.65f, 0.55f, 0.48f, 0.42f, 0.36f
        };
        for (int t = 0; t < 6; ++t) {
            for (int sp = 0; sp < N_SD_SP; ++sp) {
                sd_llr[1 + t * N_SD_SP + sp] = tier_prior[t] * sp_prior[sp];
            }
        }
        sd_ic = 0.2f;
        std::memset(ctx_llr, 0, sizeof(ctx_llr));
        for (int i = 0; i < N_CTX_POS; ++i) ctx_weight[i] = 0.0f;
        use_promoter = false;
        prom_leader_only = true;
    }

    template <typename AcceptFn>
    static inline void scan_sd_matches(const uint8_t* seq, int pos, AcceptFn&& accept) noexcept {
        if (pos < 6) return;
        int win_l = std::max(0, pos - 21);
        int win_r = pos - 3;
        if (win_r - win_l < 3) return;

        for (int i = win_l; i + 3 <= win_r; ++i) {
            uint8_t b0 = seq[i], b1 = seq[i+1], b2 = seq[i+2];
            if ((b0 | b1 | b2) >= 4) continue;
            int k3 = (b0 << 4) | (b1 << 2) | b2;
            int sp3 = pos - (i + 3);
            if (k3 == 10 || k3 == 34 || k3 == 40) accept(2, sp3);
            else if (k3 == 2 || k3 == 43) accept(1, sp3);

            if (i + 4 <= win_r && seq[i+3] < 4) {
                int k4 = (k3 << 2) | seq[i+3];
                int sp4 = pos - (i + 4);
                if (k4 == 40 || k4 == 162 || k4 == 138) accept(4, sp4);
                else if (k4 == 10 || k4 == 43 || k4 == 139) accept(3, sp4);

                if (i + 5 <= win_r && seq[i+4] < 4) {
                    int k5 = (k4 << 2) | seq[i+4];
                    int sp5 = pos - (i + 5);
                    if (k5 == 162 || k5 == 650 || k5 == 40 || k5 == 555) {
                        accept(5, sp5);
                    } else if ((b0 == 0 && b1 == 2 && seq[i+3] == 0 && seq[i+4] == 2) ||
                               (b0 == 2 && b1 == 2 && seq[i+3] == 2 && seq[i+4] == 2)) {
                        accept(3, sp5);
                    }

                    if (i + 6 <= win_r && seq[i+5] < 4) {
                        int k6 = (k5 << 2) | seq[i+5];
                        int sp6 = pos - (i + 6);
                        if (k6 == 650 || k6 == 162 || k6 == 2603) accept(6, sp6);
                    }
                }
            }
        }
    }

    // Priority-based SD classifier for training: peaks at spacer 5..9
    static int classify_sd_bin(const uint8_t* seq, int pos) noexcept {
        int best_bin = 0;
        int best_rank = 0;
        static constexpr int SP_BONUS[N_SD_SP] = {0, 1, 5, 6, 6, 5, 4, 2, 1, 0, 0, 0, 0};
        scan_sd_matches(seq, pos, [&](int tier, int sp) noexcept {
            if (sp < 3 || sp > 15) return;
            int sb = sp - 3;
            int rank = tier * 4 + SP_BONUS[sb];
            if (rank > best_rank) {
                best_rank = rank;
                best_bin = 1 + (tier - 1) * N_SD_SP + sb;
            }
        });
        return best_bin;
    }

    inline float score_sd(const uint8_t* seq, int pos) const noexcept {
        if (is_trained && sd_ic <= 0.0f) return 0.0f;
        if (!is_trained) return sd_llr[classify_sd_bin(seq, pos)];
        float best_sc = sd_llr[0];
        bool any = false;
        scan_sd_matches(seq, pos, [&](int tier, int sp) noexcept {
            if (sp < 3 || sp > 15) return;
            int bin = 1 + (tier - 1) * N_SD_SP + (sp - 3);
            float sc = sd_llr[bin];
            if (!any || sc > best_sc) {
                best_sc = sc;
                any = true;
            }
        });
        return best_sc;
    }

    inline float score_promoter(const uint8_t* seq, int pos) const noexcept {
        if (!use_promoter || pos < -prom_win_start) return 0.0f;
        int base = pos + prom_win_start;
        float max_v = -1e9f;
        float vals[PROM_MAX_OFF];
        for (int o = 0; o < prom_n_off; ++o) {
            float llr = prom_pos_logp[o];
            bool ok = true;
            for (int j = 0; j < PROM_LEN; ++j) {
                uint8_t b = seq[base + o + j];
                if (b >= 4) { ok = false; break; }
                llr += prom_pwm[j][b] - prom_bg_logp[b];
            }
            vals[o] = ok ? llr : -30.0f;
            if (vals[o] > max_v) max_v = vals[o];
        }
        float sum_exp = 0.0f;
        for (int o = 0; o < prom_n_off; ++o) sum_exp += std::exp(vals[o] - max_v);
        float log_motif = max_v + std::log(std::max(sum_exp, 1e-12f));
        float a = std::log(std::max(1.0f - prom_pi, 1e-4f));
        float b = std::log(std::max(prom_pi, 1e-4f)) + log_motif;
        float m = std::max(a, b);
        float raw = m + std::log(std::exp(a - m) + std::exp(b - m));
        return std::clamp(raw - prom_null_offset, -1.2f, 3.2f);
    }

    inline float score_intrinsic(const uint8_t* seq, int len, int pos, int st_type, float* out_sd = nullptr) const noexcept {
        float sc = start_llr[st_type];
        float sd_sc = score_sd(seq, pos);
        if (out_sd) *out_sd = sd_sc;
        sc += sd_sc;
        if (is_trained) {
            float ctx_sum = 0.0f;
            int lo = std::max(0, pos - 20);
            for (int p = lo; p < pos; ++p) {
                uint8_t b = seq[p];
                if (b < 4) {
                    int idx = p - (pos - 20);
                    if (ctx_weight[idx] > 0.0f) ctx_sum += ctx_weight[idx] * ctx_llr[idx][b];
                }
            }
            int hi = std::min(len, pos + 15);
            for (int p = pos + 3; p < hi; ++p) {
                uint8_t b = seq[p];
                if (b < 4) {
                    int idx = 20 + (p - (pos + 3));
                    if (ctx_weight[idx] > 0.0f) ctx_sum += ctx_weight[idx] * ctx_llr[idx][b];
                }
            }
            sc += std::clamp(ctx_sum, -2.2f, 2.2f);
            // If a proximal non-SD RBS motif was discovered (not a distant TATA promoter), include it intrinsically!
            if (use_promoter && !prom_leader_only) {
                sc += score_promoter(seq, pos);
            }
        }
        return sc;
    }

    struct StartExample {
        const uint8_t* seq;
        int len;
        int pos;
        int st_type;
        bool is_leader;
        float weight = 1.0f;
    };

    void train(const std::vector<StartExample>& pos_ex,
               const std::vector<StartExample>& orf_neg_ex,
               const std::vector<StartExample>& ig_neg_ex) {
        if (pos_ex.size() < 20 || orf_neg_ex.size() < 40) return;
        is_trained = true;

        // 1. Start codon type log-odds, CENTERED at ATG = 0.0
        double pos_st[3] = {12.0, 2.5, 1.8};
        double neg_st[3] = {5.0, 5.0, 5.0};
        for (const auto& e : pos_ex) pos_st[e.st_type] += e.weight;
        for (const auto& e : orf_neg_ex) neg_st[e.st_type] += 1.0;
        double ps = pos_st[0] + pos_st[1] + pos_st[2];
        double ns = neg_st[0] + neg_st[1] + neg_st[2];
        double raw_st[3];
        for (int k = 0; k < 3; ++k) raw_st[k] = std::log((pos_st[k] / ps) / (neg_st[k] / ns));
        start_llr[0] = 0.0f;
        start_llr[1] = static_cast<float>(std::clamp(raw_st[1] - raw_st[0], -2.2, 0.8));
        start_llr[2] = static_cast<float>(std::clamp(raw_st[2] - raw_st[0], -2.5, 0.8));

        // 2. Hierarchical 79-bin Exact-Spacer Shine-Dalgarno Model
        double pos_sd[N_SD_BINS]{}, orf_sd[N_SD_BINS]{}, ig_sd[N_SD_BINS]{};
        double tot_p = 0.0;
        for (const auto& e : pos_ex) {
            pos_sd[classify_sd_bin(e.seq, e.pos)] += e.weight;
            tot_p += e.weight;
        }
        for (const auto& e : orf_neg_ex) orf_sd[classify_sd_bin(e.seq, e.pos)] += 1.0;
        for (const auto& e : ig_neg_ex) ig_sd[classify_sd_bin(e.seq, e.pos)] += 1.0;

        double tot_o = static_cast<double>(orf_neg_ex.size());
        double tot_i = static_cast<double>(ig_neg_ex.size());
        bool use_ig = (tot_i >= 40.0);

        double pos_has_sd = (tot_p - pos_sd[0]) / tot_p;
        double neg_has_sd = use_ig
            ? 0.5 * ((tot_o - orf_sd[0]) / tot_o + (tot_i - ig_sd[0]) / tot_i)
            : ((tot_o - orf_sd[0]) / tot_o);

        if (pos_has_sd <= neg_has_sd + 0.02) {
            for (int b = 0; b < N_SD_BINS; ++b) sd_llr[b] = 0.0f;
            sd_ic = 0.0f;
        } else {
            // Factorized background pn[0..78] (avoids noisy 0-count neg bins on exact spacers!)
            double neg_tier[7]{}, neg_sp[N_SD_SP]{};
            double neg_tot_eff = 0.0, neg_sd_tot = 0.0;
            auto add_neg_dist = [&](const double arr[N_SD_BINS], double tot_arr, double wt) {
                neg_tier[0] += wt * arr[0] / tot_arr;
                neg_tot_eff += wt;
                for (int t = 1; t <= 6; ++t) {
                    for (int sp = 0; sp < N_SD_SP; ++sp) {
                        double f = wt * arr[1 + (t - 1) * N_SD_SP + sp] / tot_arr;
                        neg_tier[t] += f;
                        neg_sp[sp] += f;
                        neg_sd_tot += f;
                    }
                }
            };
            if (use_ig) { add_neg_dist(orf_sd, tot_o, 0.5); add_neg_dist(ig_sd, tot_i, 0.5); }
            else        { add_neg_dist(orf_sd, tot_o, 1.0); }

            double pn_tier[7], pn_sp[N_SD_SP];
            for (int t = 0; t <= 6; ++t) pn_tier[t] = (neg_tier[t] + 0.005) / (neg_tot_eff + 0.035);
            for (int sp = 0; sp < N_SD_SP; ++sp) pn_sp[sp] = (neg_sp[sp] + 0.005) / (neg_sd_tot + 0.005 * N_SD_SP);

            // Positive marginals (with gentle 3-point kernel smoothing across adjacent spacers!)
            double pos_tier[7]{}, pos_sp_raw[N_SD_SP]{};
            pos_tier[0] = pos_sd[0];
            double pos_sd_tot = 0.0;
            for (int t = 1; t <= 6; ++t) {
                for (int sp = 0; sp < N_SD_SP; ++sp) {
                    double v = pos_sd[1 + (t - 1) * N_SD_SP + sp];
                    pos_tier[t] += v;
                    pos_sp_raw[sp] += v;
                    pos_sd_tot += v;
                }
            }
            double p_tier[7], p_sp[N_SD_SP];
            constexpr double A_TIER = 6.0;
            for (int t = 0; t <= 6; ++t) {
                p_tier[t] = (pos_tier[t] + A_TIER * pn_tier[t]) / (tot_p + A_TIER);
            }
            double sp_smooth[N_SD_SP]{}, sp_sum = 0.0;
            for (int sp = 0; sp < N_SD_SP; ++sp) {
                double v = 0.70 * pos_sp_raw[sp]
                         + 0.15 * pos_sp_raw[std::max(0, sp - 1)]
                         + 0.15 * pos_sp_raw[std::min(N_SD_SP - 1, sp + 1)];
                sp_smooth[sp] = v;
                sp_sum += v;
            }
            constexpr double A_SP = 6.0;
            for (int sp = 0; sp < N_SD_SP; ++sp) {
                p_sp[sp] = (sp_smooth[sp] + A_SP * pn_sp[sp]) / (sp_sum + A_SP);
            }

            // Exact conditional Dirichlet factorization: P(t, sp) = P(t) * P(sp | t)
            // where P(sp | t) = (N(t, sp) + A_COND * P(sp)) / (N(t) + A_COND) sums to 1.0 exactly!
            constexpr double A_COND = 14.0;
            double ic = 0.0;
            double pp0 = p_tier[0];
            sd_llr[0] = static_cast<float>(std::clamp(std::log(pp0 / pn_tier[0]), -1.8, 0.0));
            ic += pp0 * std::log(pp0 / pn_tier[0]);
            for (int t = 1; t <= 6; ++t) {
                for (int sp = 0; sp < N_SD_SP; ++sp) {
                    int b = 1 + (t - 1) * N_SD_SP + sp;
                    double pn_b = pn_tier[t] * pn_sp[sp];
                    double p_sp_given_t = (pos_sd[b] + A_COND * p_sp[sp]) / (pos_tier[t] + A_COND);
                    double pp = p_tier[t] * p_sp_given_t;
                    double lr = std::clamp(std::log(pp / pn_b), -1.6, 3.2);
                    sd_llr[b] = static_cast<float>(lr);
                    ic += pp * std::log(pp / pn_b);
                }
            }
            sd_ic = static_cast<float>(ic);
        }

        // 3. Sharp Context PWM [-20..-1] and [+3..+14]
        double pos_ctx[N_CTX_POS][4]{}, pos_ctot[N_CTX_POS]{};
        double orf_ctx[N_CTX_POS][4]{}, orf_ctot[N_CTX_POS]{};
        double ig_ctx[N_CTX_POS][4]{},  ig_ctot[N_CTX_POS]{};

        auto accum_ctx = [](const std::vector<StartExample>& exs,
                            double cnt[N_CTX_POS][4], double tot[N_CTX_POS], bool use_w) {
            for (const auto& e : exs) {
                double w = use_w ? e.weight : 1.0;
                int lo = std::max(0, e.pos - 20);
                for (int p = lo; p < e.pos; ++p) {
                    uint8_t b = e.seq[p];
                    if (b < 4) { int idx = p - (e.pos - 20); cnt[idx][b] += w; tot[idx] += w; }
                }
                int hi = std::min(e.len, e.pos + 15);
                for (int p = e.pos + 3; p < hi; ++p) {
                    uint8_t b = e.seq[p];
                    if (b < 4) { int idx = 20 + (p - (e.pos + 3)); cnt[idx][b] += w; tot[idx] += w; }
                }
            }
        };
        accum_ctx(pos_ex, pos_ctx, pos_ctot, true);
        accum_ctx(orf_neg_ex, orf_ctx, orf_ctot, false);
        if (use_ig) accum_ctx(ig_neg_ex, ig_ctx, ig_ctot, false);

        constexpr double ALPHA_CTX = 35.0;
        for (int idx = 0; idx < N_CTX_POS; ++idx) {
            bool is_upstream = (idx < 20);
            double kl = 0.0;
            for (int b = 0; b < 4; ++b) {
                double po = (orf_ctx[idx][b] + 2.0) / (orf_ctot[idx] + 8.0);
                double pn = (is_upstream && use_ig && ig_ctot[idx] >= 30.0)
                    ? (0.35 * po + 0.65 * ((ig_ctx[idx][b] + 2.0) / (ig_ctot[idx] + 8.0)))
                    : po;
                double pp = (pos_ctx[idx][b] + ALPHA_CTX * pn) / (pos_ctot[idx] + ALPHA_CTX);
                ctx_llr[idx][b] = static_cast<float>(std::clamp(std::log(pp / pn), -1.2, 1.2));
                kl += pp * std::log(pp / pn);
            }
            float w = 0.0f;
            if (kl > 0.014) {
                if (idx >= 17 && idx <= 22) w = 0.80f;
                else if (idx >= 14 && idx <= 25) w = 0.40f;
                else if (idx >= 4 && idx <= 13 && sd_ic < 0.15f) w = 0.20f;
            }
            ctx_weight[idx] = w;
        }

        // 4. Two-stage sharp ZOOPS-EM Upstream Motif Discovery:
        //    Stage 1: [-36..-18] (14 offsets) for archaeal TATA-box promoter (leaders only!)
        //    Stage 2: if no TATA found and sd_ic < 0.25, search [-22..-6] (12 offsets) for non-SD RBS / -10 box!
        const auto& prom_neg = (ig_neg_ex.size() >= 60) ? ig_neg_ex : orf_neg_ex;
        train_promoter_em(pos_ex, prom_neg, -36, 14, true);
        if (!use_promoter && sd_ic < 0.25f) {
            train_promoter_em(pos_ex, prom_neg, -22, 12, false);
        }
    }

    void train_promoter_em(const std::vector<StartExample>& pos_ex,
                           const std::vector<StartExample>& neg_ex,
                           int win_start,
                           int n_off,
                           bool leaders_only) {
        use_promoter = false;
        prom_win_start = win_start;
        prom_n_off = std::clamp(n_off, 6, PROM_MAX_OFF);
        prom_leader_only = leaders_only;
        const int wlen = prom_n_off + PROM_LEN - 1;
        std::vector<std::array<uint8_t, PROM_MAX_OFF + PROM_LEN - 1>> leaders;
        leaders.reserve(pos_ex.size());
        for (const auto& e : pos_ex) {
            if (leaders_only && !e.is_leader) continue;
            if (e.pos < -prom_win_start) continue;
            std::array<uint8_t, PROM_MAX_OFF + PROM_LEN - 1> w{};
            bool ok = true;
            for (int i = 0; i < wlen; ++i) {
                uint8_t b = e.seq[e.pos + prom_win_start + i];
                if (b >= 4) { ok = false; break; }
                w[i] = b;
            }
            if (ok) leaders.push_back(w);
        }
        if (leaders.size() < 45) return;

        double bg_b[4] = {1.0, 1.0, 1.0, 1.0};
        uint32_t neg_k6[4096]{};
        uint32_t pos_k6[4096]{};
        int neg_win_cnt = 0;
        size_t neg_step = std::max<size_t>(1, neg_ex.size() / 4000);
        std::vector<std::array<uint8_t, PROM_MAX_OFF + PROM_LEN - 1>> neg_wins;
        for (size_t i = 0; i < neg_ex.size(); i += neg_step) {
            const auto& e = neg_ex[i];
            if (e.pos < -prom_win_start) continue;
            std::array<uint8_t, PROM_MAX_OFF + PROM_LEN - 1> w{};
            bool ok = true;
            for (int j = 0; j < wlen; ++j) {
                uint8_t b = e.seq[e.pos + prom_win_start + j];
                if (b >= 4) { ok = false; break; }
                w[j] = b;
                bg_b[b] += 1.0;
            }
            if (!ok) continue;
            neg_wins.push_back(w);
            ++neg_win_cnt;
            for (int o = 0; o < prom_n_off; ++o) {
                int k = 0;
                for (int j = 0; j < PROM_LEN; ++j) k = (k << 2) | w[o + j];
                neg_k6[k]++;
            }
        }
        if (neg_win_cnt < 50) return;

        double bg_sum = bg_b[0] + bg_b[1] + bg_b[2] + bg_b[3];
        for (int b = 0; b < 4; ++b) prom_bg_logp[b] = static_cast<float>(std::log(bg_b[b] / bg_sum));

        for (const auto& w : leaders) {
            for (int o = 0; o < prom_n_off; ++o) {
                int k = 0;
                for (int j = 0; j < PROM_LEN; ++j) k = (k << 2) | w[o + j];
                pos_k6[k]++;
            }
        }

        double ratio = static_cast<double>(leaders.size()) / static_cast<double>(neg_win_cnt);
        int best_k = -1;
        double best_sc = 0.0;
        for (int k = 0; k < 4096; ++k) {
            if (pos_k6[k] < 10) continue;
            if (k == 0 || k == 1365 || k == 2730 || k == 4095) continue;
            double obs = pos_k6[k];
            double exp_c = (neg_k6[k] + 0.5) * ratio;
            if (obs <= exp_c * 1.6) continue;
            double sc = obs * std::log(obs / exp_c) - (obs - exp_c);
            if (sc > best_sc) { best_sc = sc; best_k = k; }
        }
        if (best_k < 0 || best_sc < 14.0) return;

        double pwm[PROM_LEN][4];
        for (int j = 0; j < PROM_LEN; ++j) {
            int tb = (best_k >> (2 * (PROM_LEN - 1 - j))) & 3;
            for (int b = 0; b < 4; ++b) pwm[j][b] = (b == tb) ? 0.70 : 0.10;
        }
        double pos_p[PROM_MAX_OFF]{};
        for (int o = 0; o < prom_n_off; ++o) pos_p[o] = 1.0 / prom_n_off;
        double pi = 0.35;

        double log_pwm[PROM_LEN][4];
        double log_pos[PROM_MAX_OFF];
        for (int iter = 0; iter < 8; ++iter) {
            for (int j = 0; j < PROM_LEN; ++j)
                for (int b = 0; b < 4; ++b) log_pwm[j][b] = std::log(std::max(pwm[j][b], 1e-6));
            for (int o = 0; o < prom_n_off; ++o) log_pos[o] = std::log(std::max(pos_p[o], 1e-6));

            double new_pwm[PROM_LEN][4]{};
            double new_pos[PROM_MAX_OFF]{};
            double sum_r_motif = 0.0;

            double log_pi = std::log(std::clamp(pi, 0.02, 0.90));
            double log_1mpi = std::log(std::clamp(1.0 - pi, 0.10, 0.98));

            for (const auto& w : leaders) {
                double lvals[PROM_MAX_OFF];
                double max_v = log_1mpi;
                for (int o = 0; o < prom_n_off; ++o) {
                    double llr = log_pi + log_pos[o];
                    for (int j = 0; j < PROM_LEN; ++j) {
                        uint8_t b = w[o + j];
                        llr += log_pwm[j][b] - prom_bg_logp[b];
                    }
                    lvals[o] = llr;
                    if (llr > max_v) max_v = llr;
                }
                double denom = std::exp(log_1mpi - max_v);
                double exps[PROM_MAX_OFF];
                for (int o = 0; o < prom_n_off; ++o) {
                    exps[o] = std::exp(lvals[o] - max_v);
                    denom += exps[o];
                }
                for (int o = 0; o < prom_n_off; ++o) {
                    double r = exps[o] / denom;
                    sum_r_motif += r;
                    new_pos[o] += r;
                    for (int j = 0; j < PROM_LEN; ++j) new_pwm[j][w[o + j]] += r;
                }
            }

            pi = std::clamp(sum_r_motif / static_cast<double>(leaders.size()), 0.02, 0.85);
            double pos_tot = 0.0;
            for (int o = 0; o < prom_n_off; ++o) pos_tot += new_pos[o] + 1.0;
            for (int o = 0; o < prom_n_off; ++o) pos_p[o] = (new_pos[o] + 1.0) / pos_tot;
            for (int j = 0; j < PROM_LEN; ++j) {
                double pt = 0.0;
                for (int b = 0; b < 4; ++b) pt += new_pwm[j][b] + 2.0 * (bg_b[b] / bg_sum);
                for (int b = 0; b < 4; ++b) pwm[j][b] = (new_pwm[j][b] + 2.0 * (bg_b[b] / bg_sum)) / pt;
            }
        }

        if (pi < 0.14) return;

        for (int j = 0; j < PROM_LEN; ++j)
            for (int b = 0; b < 4; ++b) prom_pwm[j][b] = static_cast<float>(std::log(std::max(pwm[j][b], 1e-6)));
        for (int o = 0; o < prom_n_off; ++o)
            prom_pos_logp[o] = static_cast<float>(std::log(std::max(pos_p[o], 1e-6)));
        prom_pi = static_cast<float>(pi);
        prom_null_offset = 0.0f;
        use_promoter = true;

        auto eval_raw = [&](const std::array<uint8_t, PROM_MAX_OFF + PROM_LEN - 1>& w) -> float {
            float max_v = -1e9f;
            float vals[PROM_MAX_OFF];
            for (int o = 0; o < prom_n_off; ++o) {
                float llr = prom_pos_logp[o];
                for (int j = 0; j < PROM_LEN; ++j) llr += prom_pwm[j][w[o + j]] - prom_bg_logp[w[o + j]];
                vals[o] = llr;
                if (llr > max_v) max_v = llr;
            }
            float s = 0.0f;
            for (int o = 0; o < prom_n_off; ++o) s += std::exp(vals[o] - max_v);
            float lm = max_v + std::log(std::max(s, 1e-12f));
            float a = std::log(std::max(1.0f - prom_pi, 1e-4f));
            float b = std::log(std::max(prom_pi, 1e-4f)) + lm;
            float m = std::max(a, b);
            return m + std::log(std::exp(a - m) + std::exp(b - m));
        };

        double sum_pos = 0.0, sum_neg = 0.0;
        for (const auto& w : leaders) sum_pos += eval_raw(w);
        for (const auto& w : neg_wins) sum_neg += eval_raw(w);
        double mean_pos = sum_pos / leaders.size();
        double mean_neg = sum_neg / neg_wins.size();
        if (mean_pos - mean_neg < 0.25) {
            use_promoter = false;
            return;
        }
        prom_null_offset = static_cast<float>(mean_neg + 0.15);
    }
};

} // namespace cadence
