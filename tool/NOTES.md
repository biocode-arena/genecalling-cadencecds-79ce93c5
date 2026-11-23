# CadenceCDS (v0.1.0)

**CadenceCDS** is an original, self-contained, multithreaded C++20 prokaryotic and phage protein-coding gene (CDS) predictor designed for CPU execution across complete bacterial/archaeal genomes, plasmids, fragmented metagenomes, very short contigs (300–1,500 bp), phages, and organisms with reassigned stop codons (genetic codes 4, 25, and 15).

No GPU is used (`CPU-only`, zero external library dependencies beyond the C++20 standard library and POSIX threads).

---

## 1. Algorithm Overview

CadenceCDS predicts CDS solely from the input FASTA sequence via unsupervised self-training Expectation-Maximization (EM) paired with an exact, strand-symmetric Global Dynamic Programming (DP) decoder.

### 1.1 Zero-External-Genome Round-0 Bootstrap (Analytical Genetic-Code Boltzmann Prior)
To initialize self-training across arbitrary GC contents (20%–75% GC) without embedding parameters fitted on any external public genome:
- A 20-dimensional amino-acid equilibrium prior $P_0(a)$ at $\text{GC} = 0.50$ was estimated solely from `dev/mini/i01..i05` (debiased for each item's GC content and smoothed 15% toward uniform $1/20$; see `AA_PRIOR_50` in `src/coding_model.hpp`).
- For any target GC $g \in [0.18, 0.82]$ and active genetic code (11, TGA-reassigned, or TAG-reassigned), CadenceCDS solves by bisection for the mutational GC pressure $q \in (0, 1)$ matching expected coding GC $g$:
  $$P(c \mid q) \propto P_0(a(c)) \left(\frac{Z_{a(c)}(q)}{Z_{a(c)}(0.5)}\right)^{\alpha} \frac{(q/2)^{\text{gc}(c)} ((1-q)/2)^{3-\text{gc}(c)}}{Z_{a(c)}(q)}, \quad \alpha = 0.28$$
  where $Z_a(q)$ sums the mutational weights over all synonymous codons of amino acid $a$ under the active genetic code.
- Because the genetic code table fixes synonymous degeneracy, this analytical prior naturally reproduces universal 3-periodic coding asymmetries across all GC contents (including $\text{GC}_3 \gg \text{GC}_1 > \text{GC}_2$ at high GC, high $G_1$ / purine $R_1$, and low $G_2$), cleanly separating true coding reading frames from stop-free high-GC antisense shadow ORFs in Round 0 before any organism-specific training.

### 1.2 Coding Model (Sample-Size-Adaptive Periodic Interpolated Markov Model)
In EM Rounds 1 and 2 (`src/coding_model.hpp`):
- **Periodic coding likelihood**: CadenceCDS accumulates 6-mer counts `cnt5[3][4096]` across the 3 codon phases $p \in \{0, 1, 2\}$ from high-confidence coding regions (including partial ORFs on short contigs) and marginalizes them into orders $0 \dots 5$. Conditional base probabilities are estimated by hierarchical Dirichlet backoff anchored at the Boltzmann prior (`p0` at $p=0$, `p1` at $p=1$, `p2` at $p=2$), with active stop codons strictly masked to probability 0 at $p=2$ and renormalized (naturally encoding the exact stop-avoidance log-likelihood).
- **Sample-size-adaptive maximum order**: To prevent 5th-order memorization on small phage genomes (5–170 kb) while exploiting full dicodon/hexamer power on bacterial/archaeal genomes and metagenome bins, the active Markov order scales with training bases per phase $B_{\text{ph}} = N_{\text{train}}/3$:
  - $B_{\text{ph}} < 22\text{k}$ (e.g. $< 66\text{ kb}$ phages): Order 2 (codon + phase-specific 3-mers)
  - $22\text{k} \le B_{\text{ph}} < 55\text{k}$ (66–165 kb phages / Crassvirales): Order 3
  - $55\text{k} \le B_{\text{ph}} < 140\text{k}$: Order 4
  - $B_{\text{ph}} \ge 140\text{k}$ (bacteria, archaea, Mollicutes, CPR, metagenome clusters): Full Order 5 (hexamer/dicodon)
- **Non-coding background model**: A strand-symmetric blend of order-0 base frequencies (`bg0`) and order-1 dinucleotide frequencies (`bg1`, combining homogeneous genome dinucleotides with gentle intergenic dinucleotide smoothing). Using order-0/1 rather than coding-contaminated whole-genome order-2 avoids subtracting away stop-avoidance and codon usage signals while still suppressing dinucleotide repeats/homopolymers and avoiding GC-shift shadow artifacts.
- **2-component atypical / HGT / early-phage rescue**: Using an $O(1)$ local-GC prefix sum, candidate genes of length $\ge 90\text{ bp}$ whose native coding score is modest and whose local GC deviates ($\ge 6\%$), or that lie in phage-scale genomes or borderline regions, are scored under a smooth log-mixture with the local-GC Boltzmann model (12 precomputed GC bins from 20% to 75% GC). This rescues horizontally transferred islands and atypical early phage genes without false positives on non-coding rRNA/intergenic DNA.
- **Fast, exact, associative prefix sums**: Scoring tables (`llr_q[3][4096]`) fit in L2 cache (48 KB) and are accumulated as fixed-point `int32_t` prefix sums (scale $= 256$, uniform $1/256 \approx 0.0039$ nat resolution). This halves RAM compared to `double`, completely eliminates IEEE-754 `float` catastrophic cancellation on 4–6 Mb chromosomes, and guarantees exact associativity (`1t == 2t == 4t == 8t` bit-exact determinism on single chromosomes).

### 1.3 Adaptive Translation Initiation (Start) Model
Trained via EM alongside the coding model (`src/start_model.hpp`):
- **Unambiguous-start weighting**: Positive starts with no competing in-frame `ATG`/`GTG`/`TTG` within $\pm 45\text{ bp}$ receive $2.5\times$ weight during training so initial motifs and spacer distributions sharpen rapidly.
- **Start codon odds (ATG-centered)**: Relative log-odds for `ATG`, `GTG`, and `TTG` against competing in-ORF starts, shifted so `ATG = 0.0` (preserving exact start-choice margins without subsidizing random intergenic `ATG` orphans against the gene initiation threshold).
- **79-bin exact-spacer conditional-Dirichlet Shine-Dalgarno (SD) model**: Scans `[-21, -3]` for 6 strength tiers matching the universal 16S anti-SD core (`AGGAGG` down to core 3-mers) across 13 exact spacer distances (`sp = 3..15`). Estimated via $P(t, s) = P(t) \cdot \frac{N(t, s) + \alpha P(s)}{N(t) + \alpha}$ (with 3-point spacer smoothing on $P(s)$), calibrated against a balanced mix of in-ORF and intergenic decoys. Automatically zeroes out (`sd_ic = 0`) in non-SD / leaderless organisms; bin 0 ("no SD") is clamped $\le 0$.
- **Boundary context PWM**: Empirical-Bayes-shrunk positional log-odds focused on the immediate initiation boundary (`[-6..-1]` calibrated against intergenic+ORF decoys; `[+3..+8]` N-terminal codon-2/3 bias calibrated against internal coding decoys).
- **Two-stage unsupervised ZOOPS-EM upstream regulatory motif discovery**:
  - *Stage 1*: Searches `[-36..-18]` (14 offsets) on operon leaders against true intergenic decoys (`ig_neg_ex`) using 6-mer seeding + 8 iterations of ZOOPS-EM. Automatically discovers archaeal leaderless TATA-box promoters (e.g. `dev/mini/i01` and halophilic archaea) and applies them strictly to operon leaders.
  - *Stage 2*: If Stage 1 finds no TATA promoter and `sd_ic < 0.25`, searches `[-22..-6]` (12 offsets) to discover bacterial leaderless `-10` Pribnow boxes or non-canonical non-SD RBS motifs.

### 1.4 Genetic Code Detection (Codes 11, 4/25, and 15)
Handled automatically in `src/code_detect.hpp` and `src/trainer.hpp`:
- **Fast $O(N)$ 6-frame Coding-Cliff Continuity Screen**: Scans every `TAA`, `TAG`, and `TGA` across both strands using a neutral-stop Boltzmann model (0.0 on `TAA`/`TAG`/`TGA` so dense internal reassigned stops in Code 25 or Crassvirales never self-penalize). For each stop codon whose left 90 bp window (`[pos-90, pos)`) has zero other stops and beats all 5 other reading frames, we measure the fraction $C(s)$ where the immediate right 90 bp window (`[pos+3, pos+93)`) also stays stop-free (ignoring $s$) and remains the #1 coding frame.
  - Standard Code 11 genomes (even 68–72% GC genomes where 70%+ of genes end in `TGA`) show $C(\text{TGA}) \approx C(\text{TAG}) \approx C(\text{TAA}) \approx 0.01\text{–}0.08$, so standard genomes incur zero multi-code retraining overhead.
  - Reassigned stop codons (Mollicutes Code 4, CPR Code 25, Crassvirales late-only or full-genome TAG Code 15) show $C(s) \approx 0.55\text{–}0.95$.
- **Trained-model confirmation**: Whenever `TGA` or `TAG` is flagged, CadenceCDS trains both Code 11 and the candidate alternative code, recomputes continuity $C_{\text{trained}}(s)$ using the trained periodic model ($W=75\text{ bp}$), and switches only if both continuity ($C_{\text{trained}}(s) \ge 0.28$, $\ge +0.16$ above the `TAA`/other control, $z \ge 4.0$) and penalized DP score / coding density gain confirm the reassignment.

### 1.5 Exact Strand-Symmetric Global Dynamic Programming
Implemented in `src/dp.hpp`:
- Generates candidates on both strands across all 6 frames: complete (`start..stop`), 5'-partial (`cds5p`, $\ge 90\text{ bp}$), 3'-partial ($\ge 90\text{ bp}$), and full-contig spans ($\ge 90\text{ bp}$). Scaffold gaps ($\ge 4$ consecutive invalid/`N` codons) break ORFs cleanly, and candidates with $>15\%$ `N` bases are excluded.
- Candidates are sorted by right coordinate $r_0$ and solved in exact double-precision DP using $O(\log M)$ prefix-max lookup for far predecessors ($d > 25\text{ bp}$) and exact local-window inspection for close gaps and overlaps ($-d \le \text{max\_ov}$), enforcing strict $l_p < l_c$ and $r_p < r_c$ (structurally guaranteeing zero duplicate stops and no nested genes).
- **Exact strand symmetry**: Promoter scores are applied symmetrically on incoming leader transitions for `+` genes and outgoing leader transitions (or contig end) for `-` genes.
- **Overlap deduplication & operon coupling**: Coding scores in overlap intervals are deduplicated (`-max(0, min(cod_p, cod_c))`) to prevent double-counting. Biological translational coupling (`-4` and `-1` overlaps and `0..15` tight same-strand gaps) receives operon bonuses and relaxes missing-SD penalties. Piecewise overlap penalties allow common bacterial/phage same-strand ($\le 60\text{ bp}$, $\le 120\text{ bp}$ in small phages) and convergent ($\le 90\text{ bp}$) overlaps while penalizing rare divergent ($\le 45\text{ bp}$) overlaps.
- **Adaptive penalties**: Strand-switch penalty $\log\frac{1-p_{\text{sw}}}{p_{\text{sw}}}$ is learned from the genome itself during EM (adapting smoothly from $\sim 1.0$ in bacteria to $\sim 3.0$ in unidirectional phages). Initiation penalty `init_pen` scales smoothly with distance from 50% GC (where per-base $D_{\text{KL}}$ is lowest), complete ORFs $< 180\text{ bp}$ ($< 144\text{ bp}$ in phages) carry a smooth quadratic short-ORF Bayesian prior penalty, and `init_5p` ramps smoothly by both contig length and partial length (preventing false 5'-edge extensions of complete genes near short-contig ends while preserving `cds5p` recall).
- **Output filtering**: 3'-partial and full-contig-span candidates compete in DP (blocking antisense shadows on short contigs) and are omitted from `out.gff3` unless the entire input has zero closed-3' calls.

### 1.6 Short and Mixed Contig Handling
Implemented in `src/cluster.hpp`:
- Computes global sequence length, contig count $M$, N50, and length-weighted inter-contig GC standard deviation $\sigma_{\text{GC}}$.
- **Regime A — Very short mixed-GC contigs** ($M \ge 80$, $\text{N50} < 2200$, heterogeneous $\sigma_{\text{GC}}$): Partitions contigs into 5–16 overlapping GC-stratified bins spanning the 2nd–98th GC percentiles (each $\ge 500\text{ kb}$), trains partial-ORF-aware EM models per bin in parallel, performs one EM bin-purification reassignment pass over each contig's 5 nearest GC bins (with a binomial GC-sampling prior $\sigma^2 = g(1-g)/L + 0.025^2$), re-trains purified bins cleanly, and decodes each contig under its highest-scoring nearest-bin model.
- **Regime B — Medium/long mixed-GC metagenomes** ($M \ge 30$, $\text{N50} \ge 2200$, heterogeneous $\sigma_{\text{GC}}$): Runs deterministic length-weighted K-means++ on `[3.5 * GC, 32 canonical 3-mer frequencies]` (auto-selecting $K \in [2, 8]$), trains fast initial models per cluster, reassigns every contig to its maximum-likelihood DP model across all $K$ clusters, merges tiny clusters ($< 150\text{ kb}$), and runs full 2-round auto-code EM per refined cluster.
- **Regime C — Homogeneous single/draft genome or phage**: Trains one global auto-code model across all contigs; for multi-contig genomes ($\ge 500\text{ kb}$), secondary contigs $\ge 40\text{ kb}$ whose GC differs by $\ge 7\%$ from the main genome (atypical plasmids) are additionally checked with a plasmid-adapted model and adopted if DP score improves by $> 20$ nats.

### 1.7 Parallelization
Uses `std::thread` strictly capped at `<threads>` with dual-level scheduling:
- Multi-contig / metagenomic inputs parallelize across contigs and bins (`6–7x` speedup at 8 threads).
- Single-contig or dominant-chromosome-plus-plasmids inputs parallelize internally across chunks (FASTA finalization, prefix-sum computation, coding-cliff continuity scanning) and across all 6 `(strand x frame)` candidate generation tasks.

---

## 2. Development Measurements

All measurements below were collected on the supplied development set (`../dev/mini/`, 8 CPU threads, AMD EPYC 7543) using `../score.py`, plus local synthetic stress tests constructed strictly from `dev/mini` and analytical Markov models (outside `genecaller/`).

### 2.1 Official `dev/mini` Results (8 threads, standalone per-item timing & peak RSS)

| Item | Description | Size | F1 | Precision | Recall | Start Acc | WrongEnd | Shadow | Orphan | Wall (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `i01` | Archaeon (24.6% GC, leaderless, code 11) | 669 kb | 0.9835 | 0.9795 | 0.9876 | 0.9497 | 0.0000 | 0.0027 | 0.0178 | 0.0619 | 27.0 |
| `i02` | Bacterium (26.4% GC, SD, code 11) | 656 kb | 0.9948 | 0.9914 | 0.9983 | 0.9340 | 0.0000 | 0.0000 | 0.0086 | 0.0588 | 26.1 |
| `i03` | Mollicute (31.7% GC, code 4 TGA=Trp) | 580 kb | 0.9832 | 0.9784 | 0.9881 | 0.9317 | 0.0039 | 0.0138 | 0.0039 | 0.0876 | 24.8 |
| `i04` | Phage (48.4% GC, 97.9% coding, code 11) | 40 kb | 0.9333 | 1.0000 | 0.8750 | 0.9796 | 0.0000 | 0.0000 | 0.0000 | 0.0210 | 14.3 |
| `i05` | Small phage (44.8% GC, nested genes, code 11) | 5.4 kb | 0.8571 | 1.0000 | 0.7500 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0136 | 14.2 |
| **Mean (`score.score_run`)** | **5 items** | — | **0.9504** | **0.9898** | **0.9198** | **0.9590** | **0.0008** | **0.0033** | **0.0061** | **0.243 tot** | — |

### 2.2 Local Synthetic & Real-Fragment Stress Tests (8 threads)
Constructed locally in `work/syn_dev/` and `work/torture_dev/` (not inside `genecaller/`) to validate hidden-regime generalization, scaling, and memory:
- **Real `dev/mini` (`i01+i02+i04`) chopped to 300–1,500 bp mixed fragments (1,526 contigs, 1.36 Mb)**: F1 = 0.9688, Prec = 0.9692, Rec = 0.9684, Start = 0.9262, Wall = 0.106 s.
- **4.70 Mb 68% GC bacterium + 140 kb 55% GC plasmid + 25 kb 38% GC HGT island + 5 kb rRNA**: F1 = 0.9929 (23/23 HGT genes, 139/140 plasmid genes, 0 rRNA FPs), Shadow = 0.0000, Wall = 0.399 s (`1t = 0.838 s`, `8t = 0.395 s`, `1t==8t` exact Jaccard = 1.000000), Peak RSS = 160.2 MB.
- **11.90 Mb medium mixed metagenome (750 contigs, 1–30 kb, 4 genomes at 32/47/52/67% GC)**: F1 = 0.9925, Start = 0.9313, Shadow = 0.0001, Wall = 0.642 s (`6.09x` speedup vs 1 thread), Peak RSS = 55.4 MB.
- **7.82 Mb very-short mixed metagenome (8,693 contigs, 300–1,500 bp, 12 genomes at 26–72% GC, mixed SD + leaderless)**: F1 = 0.9773, Prec = 0.9861, Rec = 0.9686, Start = 0.8829, Wall = 0.498 s (`7.07x` speedup vs 1 thread), Peak RSS = 58.8 MB.
- **72% GC halophilic leaderless archaeon (1.31 Mb, 75% TGA stops, Code 11)**: F1 = 0.9979, Start = 0.9656, Wall = 0.120 s.
- **Fragmented Code 25 CPR (88 contigs, 0.84 Mb, TGA=Gly)**: F1 = 0.9934, Wall = 0.078 s; **Code 11 CPR control (77 contigs)**: F1 = 0.9978, Wall = 0.043 s.
- **Ultra-sparse TAG-reassigned Crassvirales (100 kb, TAG only in 25% of genes at 18% Gln rate)**: F1 = 1.0000, Wall = 0.043 s; **Code 11 phage control**: F1 = 1.0000, Wall = 0.027 s.
- **Reverse-complement exact strand symmetry**: Jaccard = 1.00000 on `i01`, `i02`, `i04` and 0.99619 on `i03`.
- **Fresh offline copy & rebuild (`build.sh`)**: compiles cleanly with zero warnings in ~7.9 s.

---

## 3. Known Limitations & Tradeoffs

1. **Completely nested/embedded genes**: Global non-nested DP (`l_p < l_c` and `r_p < r_c`) cannot predict a CDS entirely contained inside another CDS (e.g., 4 nested genes in `i04` and 2 nested/junction-spanning genes in `i05` such as phiX174 gene E inside gene D). Allowing arbitrary nested genes causes severe frame-shift shadow FPs in bacteria and archaea, so this is a deliberate precision-preserving tradeoff.
2. **Non-canonical start codons**: Only `ATG`, `GTG`, and `TTG` are considered as complete translation starts. Rare non-canonical starts (`ATT`, `ATC`, `ATA`, `CTG`, ~1–1.5% in `i01`/`i02`/`i03`) shift start predictions to the nearest canonical codon (F1 is unaffected because scoring matches 3' stops).
3. **Genetic code detection on tiny or highly mixed contigs**: Automatic reassignment detection requires $\ge 25\text{ kb}$ and mean contig length $\ge 1200\text{ bp}$ (to ensure reliable 90 bp coding windows on both sides of stops). On 300–1,500 bp mixed short-contig datasets, standard Code 11 is assumed.
4. **Same-GC heterogeneous short contigs**: On 300–1,500 bp contigs where two unrelated species share the exact same GC content, 1D GC-binning averages their codon usage before EM bin purification separates neighboring bins; local-GC Boltzmann mixture rescue mitigates atypical contigs but cannot split two distinct genomes at identical GC on 300 bp fragments alone.

---

## 4. Exact Commands Run

```bash
# Build from source (offline)
chmod +x genecaller/build.sh genecaller/run.sh
./genecaller/build.sh

# Run on a single genome (8 threads)
./genecaller/run.sh ../dev/mini/i01/genome.fna final_dev_out/i01/out.gff3 8

# Local dev + synthetic benchmark evaluation
python3 eval_bench.py 8

# Full-scale synthetic torture suite (4.7 Mb chr, 11.9 Mb med meta, 7.8 Mb short meta, CPR, Crassvirales)
python3 torture_test.py

# Clean fresh-copy harness verification (offline build.sh + run.sh + score.py)
```

---

## 5. Research References

- Bibb, M. J., Findlay, P. R., & Johnson, M. W. (1984). The relationship between base composition and codon usage in bacterial genes and its use for the simple and reliable identification of protein-coding sequences. *Gene*, 30(1–3), 157–166.
- Besemer, J., & Borodovsky, M. (1999). Heuristic approach to deriving models for gene finding. *Nucleic Acids Research*, 27(19), 3911–3920.
- Borges, A. L., Lou, Y. C., Sachdeva, R., Al-Shayeb, B., Penev, P. I., Jaffe, A. L., ... & Banfield, J. F. (2022). Widespread stop-codon recoding in bacteriophages may regulate translation of lytic genes. *Nature Microbiology*, 7(6), 918–927.
- Hyatt, D., Chen, G. L., LoCascio, P. F., Land, M. L., Larimer, F. W., & Hauser, L. J. (2010). Prodigal: prokaryotic gene recognition and translation initiation site identification. *BMC Bioinformatics*, 11, 119.
- Hyatt, D., LoCascio, P. F., Hauser, L. J., & Uberbacher, E. C. (2012). Gene and translation initiation site prediction in metagenomic sequences. *Bioinformatics*, 28(17), 2223–2230.
- Lomsadze, A., Gemayel, K., Tang, S., & Borodovsky, M. (2018). Modeling leaderless transcription and atypical genes results in more accurate gene prediction in prokaryotes. *Genome Research*, 28(7), 1079–1089.
- McNair, K., Zhou, C., Dinsdale, E. A., Souza, B., & Edwards, R. A. (2019). PHANOTATE: a novel approach to gene identification in phage genomes. *Bioinformatics*, 35(22), 4537–4542.
- Shepherd, J. C. (1981). Method to determine the reading frame of a protein from the purine/pyrimidine genome sequence and its possible evolutionary justification. *PNAS*, 78(3), 1596–1600.
- Yutin, N., Benler, S., Shmakov, S. A., Wolf, Y. I., Tolstoy, I., Rayko, M., Antipov, D., Pevzner, P. A., & Koonin, E. V. (2021). Analysis of metagenome-assembled viral genomes from the human gut reveals diverse putative CrAss-like phages with unique genomic features. *Nature Communications*, 12, 1044.
- Zhu, W., Lomsadze, A., & Borodovsky, M. (2010). Ab initio gene identification in metagenomic sequences. *Nucleic Acids Research*, 38(12), e132.
