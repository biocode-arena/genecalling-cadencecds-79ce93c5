#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cadence {

// Genetic codes supported:
// CODE_11  : Standard bacterial/archaeal/phage (stops: TAA, TAG, TGA)
// CODE_TGA : TGA reassigned to sense codon (Code 4 Trp / Code 25 Gly; stops: TAA, TAG)
// CODE_TAG : TAG reassigned to sense codon (Code 15 Gln / Crassvirales; stops: TAA, TGA)
enum class GeneticCode : uint8_t {
    CODE_11 = 11,
    CODE_TGA = 4,
    CODE_TAG = 15
};

// 2-bit DNA encoding: A=0, C=1, G=2, T=3, invalid/N=4
static constexpr uint8_t BASE_N = 4;

inline uint8_t char_to_base(unsigned char c) noexcept {
    static constexpr uint8_t LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4, // A=0,C=1,G=2,T=3,U=3
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4, // a=0,c=1,g=2,t=3,u=3
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4
    };
    return LUT[c];
}

inline uint8_t comp_base(uint8_t b) noexcept {
    return (b < 4) ? static_cast<uint8_t>(3 - b) : BASE_N;
}

// Codon index: (b0 << 4) | (b1 << 2) | b2
// TAA = (3<<4)|(0<<2)|0 = 48
// TAG = (3<<4)|(0<<2)|2 = 50
// TGA = (3<<4)|(2<<2)|0 = 56
// ATG = (0<<4)|(3<<2)|2 = 14
// GTG = (2<<4)|(3<<2)|2 = 46
// TTG = (3<<4)|(3<<2)|2 = 62
static constexpr int COD_TAA = 48;
static constexpr int COD_TAG = 50;
static constexpr int COD_TGA = 56;
static constexpr int COD_ATG = 14;
static constexpr int COD_GTG = 46;
static constexpr int COD_TTG = 62;

inline bool is_stop_codon(int cod, GeneticCode code) noexcept {
    if (cod == COD_TAA) return true;
    if (cod == COD_TAG) return code != GeneticCode::CODE_TAG;
    if (cod == COD_TGA) return code != GeneticCode::CODE_TGA;
    return false;
}

inline int start_codon_type(int cod) noexcept {
    if (cod == COD_ATG) return 0;
    if (cod == COD_GTG) return 1;
    if (cod == COD_TTG) return 2;
    return -1;
}

inline int read_codon(const uint8_t* seq, int pos) noexcept {
    uint8_t b0 = seq[pos], b1 = seq[pos + 1], b2 = seq[pos + 2];
    if ((b0 | b1 | b2) >= 4) return -1;
    return (b0 << 4) | (b1 << 2) | b2;
}

struct Contig {
    std::string name;
    std::vector<uint8_t> seq; // forward 2-bit
    std::vector<uint8_t> rc;  // reverse complement 2-bit
    int len = 0;
    uint64_t gc_cnt = 0;
    uint64_t valid_cnt = 0;
    double gc = 0.5;

    void finalize(int threads = 1) {
        len = static_cast<int>(seq.size());
        rc.resize(len);
        if (threads <= 1 || len < 250000) {
            gc_cnt = 0;
            valid_cnt = 0;
            for (int i = 0; i < len; ++i) {
                uint8_t b = seq[i];
                rc[len - 1 - i] = comp_base(b);
                if (b < 4) {
                    ++valid_cnt;
                    if (b == 1 || b == 2) ++gc_cnt;
                }
            }
        } else {
            int T = std::min(threads, 8);
            std::vector<uint64_t> gcs(T, 0), vals(T, 0);
            int chunk = (len + T - 1) / T;
            std::vector<std::thread> ws;
            auto work = [&](int tid) {
                int lo = tid * chunk;
                int hi = std::min(len, lo + chunk);
                uint64_t g = 0, v = 0;
                for (int i = lo; i < hi; ++i) {
                    uint8_t b = seq[i];
                    rc[len - 1 - i] = comp_base(b);
                    if (b < 4) {
                        ++v;
                        if (b == 1 || b == 2) ++g;
                    }
                }
                gcs[tid] = g;
                vals[tid] = v;
            };
            for (int t = 1; t < T; ++t) ws.emplace_back(work, t);
            work(0);
            for (auto& w : ws) w.join();
            gc_cnt = 0; valid_cnt = 0;
            for (int t = 0; t < T; ++t) { gc_cnt += gcs[t]; valid_cnt += vals[t]; }
        }
        gc = valid_cnt > 0 ? static_cast<double>(gc_cnt) / static_cast<double>(valid_cnt) : 0.5;
    }
};

struct GeneCall {
    int contig_idx = 0;
    int left = 1;       // 1-based inclusive on forward contig
    int right = 1;      // 1-based inclusive on forward contig
    char strand = '+';  // '+' or '-'
    float total_score = 0.0f;
    float coding_score = 0.0f;
    float start_score = 0.0f;
    bool partial_5p = false;
    bool partial_3p = false;
};

inline std::vector<Contig> read_fasta(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open FASTA file: " + path);

    std::vector<Contig> contigs;
    static constexpr size_t BUF_SZ = 1 << 20;
    std::vector<char> buf(BUF_SZ);

    bool in_header = false;
    bool header_got_name = false;
    std::string cur_name;
    Contig* cur = nullptr;

    while (true) {
        size_t nread = std::fread(buf.data(), 1, BUF_SZ, fp);
        if (nread == 0) break;
        for (size_t i = 0; i < nread; ++i) {
            unsigned char c = static_cast<unsigned char>(buf[i]);
            if (in_header) {
                if (c == '\n') {
                    in_header = false;
                    contigs.emplace_back();
                    cur = &contigs.back();
                    cur->name = std::move(cur_name);
                    cur_name.clear();
                } else if (!header_got_name) {
                    if (c == ' ' || c == '\t' || c == '\r') {
                        if (!cur_name.empty()) header_got_name = true;
                    } else {
                        cur_name.push_back(static_cast<char>(c));
                    }
                }
            } else {
                if (c == '>') {
                    in_header = true;
                    header_got_name = false;
                    cur_name.clear();
                } else if (cur && c > ' ') {
                    cur->seq.push_back(char_to_base(c));
                }
            }
        }
    }
    if (in_header && !cur_name.empty()) {
        contigs.emplace_back();
        contigs.back().name = std::move(cur_name);
    }
    std::fclose(fp);
    return contigs;
}

template <typename Fn>
inline void parallel_for(int n, int threads, Fn&& fn) {
    if (n <= 0) return;
    int t = std::max(1, std::min(threads, n));
    if (t == 1) {
        for (int i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::atomic<int> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(t - 1);
    auto worker_fn = [&](int tid) {
        while (true) {
            int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            fn(idx, tid);
        }
    };
    for (int tid = 1; tid < t; ++tid) {
        workers.emplace_back(worker_fn, tid);
    }
    worker_fn(0);
    for (auto& w : workers) w.join();
}

} // namespace cadence
