#pragma once
#include "common.hpp"
#include "trainer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace cadence {

// Canonical 32-dim strand-symmetric 3-mer mapping (64 -> 32)
inline const std::array<int, 64>& canonical_3mer_map() {
    static const std::array<int, 64> lut = []() {
        std::array<int, 64> m{};
        int next_id = 0;
        m.fill(-1);
        for (int c = 0; c < 64; ++c) {
            if (m[c] >= 0) continue;
            int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
            int rc = ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0);
            m[c] = next_id;
            m[rc] = next_id;
            ++next_id;
        }
        return m;
    }();
    return lut;
}

struct ContigFeat {
    static constexpr int DIM = 33; // dim 0 = 3.5*GC, dims 1..32 = scaled canonical 3-mer freqs
    float v[DIM]{};
};

inline std::vector<ContigFeat> compute_contig_features(const std::vector<Contig>& contigs, int threads) {
    const int M = static_cast<int>(contigs.size());
    std::vector<ContigFeat> feats(M);
    const auto& cmap = canonical_3mer_map();

    parallel_for(M, threads, [&](int i, int /*tid*/) {
        const Contig& ctg = contigs[i];
        uint32_t cnt[32]{};
        uint32_t tot = 0;
        int k3 = 0, run = 0;
        for (int p = 0; p < ctg.len; ++p) {
            uint8_t b = ctg.seq[p];
            if (b < 4) {
                k3 = ((k3 << 2) | b) & 63;
                if (++run >= 3) {
                    cnt[cmap[k3]]++;
                    ++tot;
                }
            } else {
                k3 = 0; run = 0;
            }
        }
        feats[i].v[0] = static_cast<float>(3.5 * ctg.gc);
        float inv = (tot > 0) ? (4.0f / static_cast<float>(tot)) : 0.0f;
        for (int d = 0; d < 32; ++d) {
            feats[i].v[1 + d] = static_cast<float>(cnt[d]) * inv;
        }
    });
    return feats;
}

inline double sq_dist_feat(const ContigFeat& a, const ContigFeat& b) noexcept {
    double s = 0.0;
    for (int d = 0; d < ContigFeat::DIM; ++d) {
        double diff = a.v[d] - b.v[d];
        s += diff * diff;
    }
    return s;
}

struct KMeansOut {
    std::vector<int> assign;
    std::vector<uint64_t> cl_bp;
    double inertia = 0.0;
};

// Deterministic length-weighted K-means++ (seeded by furthest-point selection for 100% determinism!)
inline KMeansOut run_weighted_kmeans(const std::vector<Contig>& contigs,
                                     const std::vector<ContigFeat>& feats,
                                     int K) {
    const int M = static_cast<int>(contigs.size());
    KMeansOut out;
    out.assign.assign(M, 0);
    out.cl_bp.assign(K, 0);
    if (K <= 1 || M <= K) {
        for (int i = 0; i < M; ++i) {
            out.assign[i] = i % std::max(1, K);
            out.cl_bp[out.assign[i]] += contigs[i].len;
        }
        return out;
    }

    // Deterministic farthest-point weighted initialization:
    // Center 0 = longest contig with GC closest to median
    int c0 = 0;
    for (int i = 1; i < M; ++i) {
        if (contigs[i].len > contigs[c0].len) c0 = i;
    }
    std::vector<ContigFeat> centers;
    centers.reserve(K);
    centers.push_back(feats[c0]);

    std::vector<double> min_d(M, 1e30);
    for (int k = 1; k < K; ++k) {
        int best_i = 0;
        double best_score = -1.0;
        for (int i = 0; i < M; ++i) {
            double d = sq_dist_feat(feats[i], centers.back());
            if (d < min_d[i]) min_d[i] = d;
            // Weight by min(len, 15000) so tiny noisy contigs aren't picked as seeds
            double sc = min_d[i] * std::min<double>(contigs[i].len, 15000.0);
            if (sc > best_score) {
                best_score = sc;
                best_i = i;
            }
        }
        centers.push_back(feats[best_i]);
    }

    // Lloyd's iterations (20 iterations max)
    for (int iter = 0; iter < 20; ++iter) {
        bool changed = false;
        std::vector<std::array<double, ContigFeat::DIM>> sums(K);
        for (auto& a : sums) a.fill(0.0);
        std::vector<double> wsum(K, 0.0);
        out.inertia = 0.0;

        for (int i = 0; i < M; ++i) {
            int best_k = 0;
            double best_d = sq_dist_feat(feats[i], centers[0]);
            for (int k = 1; k < K; ++k) {
                double d = sq_dist_feat(feats[i], centers[k]);
                if (d < best_d) { best_d = d; best_k = k; }
            }
            if (out.assign[i] != best_k) {
                out.assign[i] = best_k;
                changed = true;
            }
            double w = static_cast<double>(contigs[i].len);
            wsum[best_k] += w;
            out.inertia += w * best_d;
            for (int d = 0; d < ContigFeat::DIM; ++d) {
                sums[best_k][d] += w * feats[i].v[d];
            }
        }
        for (int k = 0; k < K; ++k) {
            if (wsum[k] > 0.0) {
                for (int d = 0; d < ContigFeat::DIM; ++d) {
                    centers[k].v[d] = static_cast<float>(sums[k][d] / wsum[k]);
                }
            }
        }
        if (!changed) break;
    }

    out.cl_bp.assign(K, 0);
    for (int i = 0; i < M; ++i) out.cl_bp[out.assign[i]] += contigs[i].len;
    return out;
}

inline std::vector<std::vector<GeneCall>> run_pipeline(const std::vector<Contig>& contigs, int threads) {
    const int M = static_cast<int>(contigs.size());
    std::vector<std::vector<GeneCall>> final_calls(M);
    if (M == 0) return final_calls;

    // 1. Compute global summary statistics
    uint64_t total_bp = 0;
    uint64_t total_gc = 0;
    uint64_t total_val = 0;
    std::vector<int> lens;
    lens.reserve(M);
    for (const auto& c : contigs) {
        total_bp += c.len;
        total_gc += c.gc_cnt;
        total_val += c.valid_cnt;
        lens.push_back(c.len);
    }
    double mean_gc = total_val > 0 ? static_cast<double>(total_gc) / static_cast<double>(total_val) : 0.5;
    double mean_len = static_cast<double>(total_bp) / static_cast<double>(M);

    // Length-weighted GC standard deviation across contigs
    double var_gc = 0.0;
    for (const auto& c : contigs) {
        double diff = c.gc - mean_gc;
        var_gc += static_cast<double>(c.len) * diff * diff;
    }
    double sd_gc = total_bp > 0 ? std::sqrt(var_gc / static_cast<double>(total_bp)) : 0.0;

    // Compute N50
    std::sort(lens.begin(), lens.end(), std::greater<int>());
    uint64_t acc = 0;
    int n50 = lens.back();
    for (int l : lens) {
        acc += l;
        if (acc * 2 >= total_bp) { n50 = l; break; }
    }

    // 2. Regime Classification
    // Distinguish genuine multi-genome mixed metagenomes from fragmented single/draft genomes (e.g. CPR in 3-102 contigs)
    bool is_mixed_any   = (M >= 30) && ((sd_gc >= 0.048 && total_bp >= 700000) || (sd_gc >= 0.040 && total_bp >= 2500000));
    bool is_mixed_short = is_mixed_any && (M >= 80) && (n50 < 2200);
    bool is_mixed_med   = is_mixed_any && !is_mixed_short;

    if (is_mixed_short) {
        // =========================================================================
        // REGIME A: VERY SHORT MIXED-GC CONTIGS (300 - 1,500 bp, many genomes)
        // Overlapping GC-stratified EM bins + purification + nearest-bin ML model selection!
        // =========================================================================
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return contigs[a].gc < contigs[b].gc; });

        // Find length-weighted 2nd and 98th GC percentiles
        auto gc_quantile = [&](double q) -> double {
            uint64_t target = static_cast<uint64_t>(q * total_bp);
            uint64_t s = 0;
            for (int idx : order) {
                s += contigs[idx].len;
                if (s >= target) return contigs[idx].gc;
            }
            return contigs[order.back()].gc;
        };
        double gc_lo = std::clamp(gc_quantile(0.02), 0.20, 0.78);
        double gc_hi = std::clamp(gc_quantile(0.98), gc_lo + 0.05, 0.80);

        double step_gc = (total_bp >= 6000000) ? 0.032 : 0.040;
        int max_B = (total_bp >= 6000000) ? 16 : 13;
        int B = std::clamp(static_cast<int>(std::round((gc_hi - gc_lo) / step_gc)) + 1, 5, max_B);
        std::vector<double> bin_centers(B);
        for (int b = 0; b < B; ++b) {
            bin_centers[b] = (B > 1) ? (gc_lo + (gc_hi - gc_lo) * b / (B - 1)) : mean_gc;
        }

        // Build overlapping training subsets per GC bin (each >= 500kb when available)
        uint64_t target_bin_bp = std::max<uint64_t>(500000, static_cast<uint64_t>((total_bp / B) * 1.5));
        std::vector<std::vector<int>> bin_indices(B);
        std::vector<uint64_t> bin_bp(B, 0);
        std::vector<double> bin_actual_gc(B, 0.5);

        for (int b = 0; b < B; ++b) {
            double cb = bin_centers[b];
            // Sort all contigs by |gc - cb| (fast: just expand left/right from lower_bound in `order`!)
            auto it = std::lower_bound(order.begin(), order.end(), cb,
                                       [&](int idx, double val) { return contigs[idx].gc < val; });
            int r = static_cast<int>(it - order.begin());
            int l = r - 1;
            uint64_t b_gc = 0, b_val = 0;
            while (bin_bp[b] < target_bin_bp && (l >= 0 || r < M)) {
                double dl = (l >= 0) ? std::abs(contigs[order[l]].gc - cb) : 1e9;
                double dr = (r < M)  ? std::abs(contigs[order[r]].gc - cb) : 1e9;
                int pick = (dl <= dr) ? order[l--] : order[r++];
                double dist = std::min(dl, dr);
                if (dist > 0.065 && bin_bp[b] >= 250000) break;
                bin_indices[b].push_back(pick);
                bin_bp[b] += contigs[pick].len;
                b_gc += contigs[pick].gc_cnt;
                b_val += contigs[pick].valid_cnt;
            }
            bin_actual_gc[b] = b_val > 0 ? static_cast<double>(b_gc) / static_cast<double>(b_val) : cb;
        }

        // Train initial B overlapping GC-bin models in parallel (1 fast EM round)
        std::vector<TrainedGroup> models(B);
        parallel_for(B, threads, [&](int b, int /*tid*/) {
            double b_mlen = bin_indices[b].empty() ? mean_len :
                            static_cast<double>(bin_bp[b]) / static_cast<double>(bin_indices[b].size());
            models[b] = train_group_for_code(contigs, bin_indices[b], bin_actual_gc[b], bin_bp[b],
                                             b_mlen, GeneticCode::CODE_11, 1, 1, false);
        });

        // EM bin purification: assign every contig to its highest-scoring model among 5 nearest GC bins!
        std::vector<int> best_bin_of(M, 0);
        parallel_for(M, threads, [&](int ci, int /*tid*/) {
            const Contig& ctg = contigs[ci];
            int center_b = 0;
            double best_d = std::abs(ctg.gc - bin_actual_gc[0]);
            for (int b = 1; b < B; ++b) {
                double d = std::abs(ctg.gc - bin_actual_gc[b]);
                if (d < best_d) { best_d = d; center_b = b; }
            }
            int b_lo = std::max(0, center_b - 2);
            int b_hi = std::min(B - 1, center_b + 2);

            double best_obj = -1e30;
            int pick_b = center_b;
            for (int b = b_lo; b <= b_hi; ++b) {
                DPResult dr = solve_contig_dp(ctg, ci, models[b].cmodel, models[b].smodel, models[b].params);
                double gb = bin_actual_gc[b];
                double sig2 = gb * (1.0 - gb) / std::max<double>(ctg.len, 100.0) + 0.025 * 0.025;
                double diff = ctg.gc - gb;
                double gc_prior = std::max(-8.0, -0.5 * (diff * diff) / sig2);
                double obj = dr.total_dp_score + gc_prior;
                if (obj > best_obj) {
                    best_obj = obj;
                    pick_b = b;
                }
            }
            best_bin_of[ci] = pick_b;
        });

        // Re-build purified training sets per bin (if a bin got <250kb, fall back to original overlapping bin!)
        std::vector<std::vector<int>> pure_idx(B);
        std::vector<uint64_t> pure_bp(B, 0);
        std::vector<uint64_t> pure_gc(B, 0), pure_val(B, 0);
        for (int ci = 0; ci < M; ++ci) {
            int b = best_bin_of[ci];
            pure_idx[b].push_back(ci);
            pure_bp[b] += contigs[ci].len;
            pure_gc[b] += contigs[ci].gc_cnt;
            pure_val[b] += contigs[ci].valid_cnt;
        }
        for (int b = 0; b < B; ++b) {
            if (pure_bp[b] >= 250000) {
                bin_indices[b] = std::move(pure_idx[b]);
                bin_bp[b] = pure_bp[b];
                bin_actual_gc[b] = pure_val[b] > 0 ? static_cast<double>(pure_gc[b]) / static_cast<double>(pure_val[b]) : bin_centers[b];
            }
        }

        // Re-train purified B models cleanly (2 EM rounds)
        parallel_for(B, threads, [&](int b, int /*tid*/) {
            double b_mlen = bin_indices[b].empty() ? mean_len :
                            static_cast<double>(bin_bp[b]) / static_cast<double>(bin_indices[b].size());
            models[b] = train_group_for_code(contigs, bin_indices[b], bin_actual_gc[b], bin_bp[b],
                                             b_mlen, GeneticCode::CODE_11, 1, 2, false);
        });

        // Final decode: evaluate 5 nearest purified GC-bin models and select highest-scoring + binomial GC prior!
        parallel_for(M, threads, [&](int ci, int /*tid*/) {
            const Contig& ctg = contigs[ci];
            int center_b = 0;
            double best_d = std::abs(ctg.gc - bin_actual_gc[0]);
            for (int b = 1; b < B; ++b) {
                double d = std::abs(ctg.gc - bin_actual_gc[b]);
                if (d < best_d) { best_d = d; center_b = b; }
            }
            int b_lo = std::max(0, center_b - 2);
            int b_hi = std::min(B - 1, center_b + 2);

            double best_obj = -1e30;
            std::vector<GeneCall> best_calls;
            for (int b = b_lo; b <= b_hi; ++b) {
                DPResult dr = solve_contig_dp(ctg, ci, models[b].cmodel, models[b].smodel, models[b].params);
                double gb = bin_actual_gc[b];
                double sig2 = gb * (1.0 - gb) / std::max<double>(ctg.len, 100.0) + 0.025 * 0.025;
                double diff = ctg.gc - gb;
                double gc_prior = std::max(-8.0, -0.5 * (diff * diff) / sig2);
                double obj = dr.total_dp_score + gc_prior;
                if (obj > best_obj) {
                    best_obj = obj;
                    best_calls = std::move(dr.calls);
                }
            }
            final_calls[ci] = std::move(best_calls);
        });
        return final_calls;
    }

    if (is_mixed_med) {
        // =========================================================================
        // REGIME B: MEDIUM/LONG MIXED CONTIGS (1 - 30 kb metagenome, ~2-8 genomes)
        // K-means++ on [GC, canonical 3-mers] -> train -> ML contig reassignment -> re-train!
        // =========================================================================
        auto feats = compute_contig_features(contigs, threads);

        // Choose K automatically in [2, 8]
        KMeansOut prev_km = run_weighted_kmeans(contigs, feats, 1);
        KMeansOut best_km = run_weighted_kmeans(contigs, feats, 2);
        int best_K = 2;
        double prev_inertia = best_km.inertia;

        for (int K = 3; K <= 8; ++K) {
            KMeansOut km = run_weighted_kmeans(contigs, feats, K);
            uint64_t min_bp = *std::min_element(km.cl_bp.begin(), km.cl_bp.end());
            if (min_bp < 250000) break;
            double rel_drop = (prev_inertia > 1e-9) ? (prev_inertia - km.inertia) / prev_inertia : 0.0;
            if (rel_drop < 0.065) break;
            best_km = std::move(km);
            best_K = K;
            prev_inertia = best_km.inertia;
        }

        // Gather initial cluster index lists
        auto build_clusters = [&](const std::vector<int>& assign, int K,
                                  std::vector<std::vector<int>>& cl_idx,
                                  std::vector<uint64_t>& cl_bp,
                                  std::vector<double>& cl_gc) {
            cl_idx.assign(K, {});
            cl_bp.assign(K, 0);
            cl_gc.assign(K, 0.5);
            std::vector<uint64_t> gc_n(K, 0), val_n(K, 0);
            for (int i = 0; i < M; ++i) {
                int k = assign[i];
                cl_idx[k].push_back(i);
                cl_bp[k] += contigs[i].len;
                gc_n[k] += contigs[i].gc_cnt;
                val_n[k] += contigs[i].valid_cnt;
            }
            for (int k = 0; k < K; ++k) {
                cl_gc[k] = val_n[k] > 0 ? static_cast<double>(gc_n[k]) / static_cast<double>(val_n[k]) : mean_gc;
            }
        };

        std::vector<std::vector<int>> cl_idx;
        std::vector<uint64_t> cl_bp;
        std::vector<double> cl_gc;
        build_clusters(best_km.assign, best_K, cl_idx, cl_bp, cl_gc);

        // Step A: Fast 1-round training per cluster
        std::vector<TrainedGroup> init_models(best_K);
        parallel_for(best_K, threads, [&](int k, int /*tid*/) {
            if (cl_idx[k].empty()) return;
            double ml = static_cast<double>(cl_bp[k]) / static_cast<double>(cl_idx[k].size());
            init_models[k] = train_group_for_code(contigs, cl_idx[k], cl_gc[k], cl_bp[k], ml,
                                                  GeneticCode::CODE_11, 1, 1, false);
        });

        // Step B: Maximum-Likelihood per-contig reassignment across all K models!
        std::vector<int> new_assign(M, 0);
        parallel_for(M, threads, [&](int ci, int /*tid*/) {
            const Contig& ctg = contigs[ci];
            int best_k = best_km.assign[ci];
            double best_sc = -1e30;
            for (int k = 0; k < best_K; ++k) {
                if (cl_bp[k] < 100000) continue;
                DPResult dr = solve_contig_dp(ctg, ci, init_models[k].cmodel, init_models[k].smodel, init_models[k].params);
                if (dr.total_dp_score > best_sc) {
                    best_sc = dr.total_dp_score;
                    best_k = k;
                }
            }
            new_assign[ci] = best_k;
        });

        // Compact non-empty clusters (merge tiny clusters < 150kb into nearest-GC cluster)
        build_clusters(new_assign, best_K, cl_idx, cl_bp, cl_gc);
        for (int k = 0; k < best_K; ++k) {
            if (!cl_idx[k].empty() && cl_bp[k] < 150000) {
                int target_k = -1;
                double bd = 1e9;
                for (int k2 = 0; k2 < best_K; ++k2) {
                    if (k2 == k || cl_bp[k2] < 150000) continue;
                    double d = std::abs(cl_gc[k] - cl_gc[k2]);
                    if (d < bd) { bd = d; target_k = k2; }
                }
                if (target_k >= 0) {
                    for (int ci : cl_idx[k]) new_assign[ci] = target_k;
                }
            }
        }
        build_clusters(new_assign, best_K, cl_idx, cl_bp, cl_gc);

        // Step C: Full 2-round EM training & decoding per refined cluster (with auto code check!)
        int active_k = 0;
        for (int k = 0; k < best_K; ++k) if (!cl_idx[k].empty()) ++active_k;
        int sub_t = std::max(1, threads / std::max(1, active_k));

        std::vector<TrainedGroup> final_models(best_K);
        parallel_for(best_K, std::min(threads, best_K), [&](int k, int /*tid*/) {
            if (cl_idx[k].empty()) return;
            double ml = static_cast<double>(cl_bp[k]) / static_cast<double>(cl_idx[k].size());
            final_models[k] = train_group_auto_code(contigs, cl_idx[k], cl_gc[k], cl_bp[k], ml, sub_t, true);
        });

        for (int k = 0; k < best_K; ++k) {
            for (size_t j = 0; j < cl_idx[k].size(); ++j) {
                final_calls[cl_idx[k][j]] = std::move(final_models[k].calls_per_idx[j]);
            }
        }
        return final_calls;
    }

    // =========================================================================
    // REGIME C: HOMOGENEOUS SINGLE GENOME / DRAFT GENOME / PHAGE
    // =========================================================================
    std::vector<int> all_idx(M);
    std::iota(all_idx.begin(), all_idx.end(), 0);
    TrainedGroup main_tg = train_group_auto_code(contigs, all_idx, mean_gc, total_bp, mean_len, threads, true);

    for (int i = 0; i < M; ++i) {
        final_calls[i] = std::move(main_tg.calls_per_idx[i]);
    }

    // Optional plasmid adaptation: if a large secondary contig (>= 40kb) differs in GC by >= 7% from main genome,
    // check whether a plasmid-adapted model beats the main model cleanly on that contig!
    if (M >= 2 && total_bp >= 500000) {
        for (int i = 0; i < M; ++i) {
            if (contigs[i].len >= 40000 && std::abs(contigs[i].gc - mean_gc) >= 0.07) {
                std::vector<int> p_idx = {i};
                TrainedGroup p_tg = train_group_for_code(contigs, p_idx, contigs[i].gc, contigs[i].len,
                                                         contigs[i].len, main_tg.cmodel.code, 1, 2, true);
                DPResult main_dr = solve_contig_dp(contigs[i], i, main_tg.cmodel, main_tg.smodel, main_tg.params);
                if (p_tg.total_dp_score > main_dr.total_dp_score + 20.0) {
                    final_calls[i] = std::move(p_tg.calls_per_idx[0]);
                }
            }
        }
    }

    return final_calls;
}

} // namespace cadence
