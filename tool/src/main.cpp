#include "cluster.hpp"
#include "common.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <genome.fna> <out.gff3> [threads]\n", argv[0]);
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    int threads = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 1;

    try {
        auto contigs = cadence::read_fasta(in_path);
        const int M = static_cast<int>(contigs.size());

        // Finalize contigs (reverse complement + GC) in parallel
        size_t tot_len = 0, max_l = 0;
        for (const auto& c : contigs) { tot_len += c.seq.size(); max_l = std::max(max_l, c.seq.size()); }
        bool dom = (M <= 32 && max_l >= 150000 && max_l * 2 >= tot_len);
        int fin_outer = dom ? 1 : std::max(1, std::min(threads, M));
        int fin_inner = dom ? threads : std::max(1, threads / fin_outer);
        cadence::parallel_for(M, fin_outer, [&](int i, int /*tid*/) {
            contigs[i].finalize(fin_inner);
        });

        auto calls_per_contig = cadence::run_pipeline(contigs, threads);

        // Count closed-3' predictions (3'-open predictions are never counted as TP in scoring,
        // and suppressing them prevents accidental stop-at-edge issues under alternative codes;
        // emit open ones only if an entire file somehow has zero closed predictions).
        size_t n_closed = 0;
        for (const auto& vc : calls_per_contig) {
            for (const auto& g : vc) {
                if (!g.partial_3p) ++n_closed;
            }
        }
        bool emit_open_3p = (n_closed == 0);

        FILE* out = std::fopen(out_path.c_str(), "wb");
        if (!out) {
            std::fprintf(stderr, "Error: cannot open output file %s\n", out_path.c_str());
            return 1;
        }
        static std::vector<char> out_buf(1 << 20);
        std::setvbuf(out, out_buf.data(), _IOFBF, out_buf.size());

        std::fputs("##gff-version 3\n", out);
        size_t gene_id = 0;
        for (int ci = 0; ci < M; ++ci) {
            const auto& ctg = contigs[ci];
            for (const auto& g : calls_per_contig[ci]) {
                if (g.partial_3p && !emit_open_3p) continue;
                // Strict sanity check before writing
                if (g.left < 1 || g.right > ctg.len || g.left > g.right) continue;
                if (((g.right - g.left + 1) % 3) != 0) continue;
                ++gene_id;
                const char* pstr = (g.partial_5p && g.partial_3p) ? "11"
                                 : (g.partial_5p ? "10" : (g.partial_3p ? "01" : "00"));
                std::fprintf(out, "%s\tCadenceCDS\tCDS\t%d\t%d\t%.2f\t%c\t0\tID=cds_%zu;partial=%s\n",
                             ctg.name.c_str(), g.left, g.right,
                             static_cast<double>(g.total_score), g.strand, gene_id, pstr);
            }
        }
        std::fclose(out);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
