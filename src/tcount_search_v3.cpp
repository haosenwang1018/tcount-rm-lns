// Exact Full-Signature TODD + Reed-Muller LNS Solver (v3)
// Scales to m <= 256 variables (Col256 = 4 x uint64_t) and r <= 1024 columns (16 x uint64_t).
// Preserves the FULL symmetric 3-tensor over GF(2) (S1 linear + S2 quadratic + S3 cubic).
// Features:
// - GL(m, GF(2)) pivot-basis compression -> (m-1) + C(m-1, 2) rows.
// - Complete coset basis reduction & uniform coset sampling.
// - Without-replacement linearly-independent anchored 4-cube (RM(m-4, m)) injections.
// - Zero data-race UB (std::atomic fast-path + mutex), optional anytime CSV trace output.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using u64 = uint64_t;

struct Col256 {
    u64 w[4] = {0, 0, 0, 0};
    inline bool get(int b) const { return (w[b >> 6] >> (b & 63)) & 1ULL; }
    inline void set(int b) { w[b >> 6] |= (1ULL << (b & 63)); }
    inline void flip(int b) { w[b >> 6] ^= (1ULL << (b & 63)); }
    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    inline int first_set() const {
        for (int i = 0; i < 4; ++i) if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
        return -1;
    }
    inline Col256 operator^(const Col256 &o) const {
        return {{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }
    inline Col256 &operator^=(const Col256 &o) {
        w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; w[3] ^= o.w[3];
        return *this;
    }
    inline bool operator==(const Col256 &o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    inline bool operator!=(const Col256 &o) const { return !(*this == o); }
    inline bool operator<(const Col256 &o) const {
        for (int i = 3; i >= 0; --i) {
            if (w[i] != o.w[i]) return w[i] < o.w[i];
        }
        return false;
    }
};

static Col256 parse_col_hex_or_dec(const std::string &s, int m) {
    Col256 c;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        // Hex string (supports arbitrary up to 256 bits)
        int bit = 0;
        for (int i = (int)s.size() - 1; i >= 2 && bit < m; --i) {
            char ch = s[i];
            int val = 0;
            if (ch >= '0' && ch <= '9') val = ch - '0';
            else if (ch >= 'a' && ch <= 'f') val = 10 + (ch - 'a');
            else if (ch >= 'A' && ch <= 'F') val = 10 + (ch - 'A');
            for (int k = 0; k < 4 && bit < m; ++k, ++bit) {
                if ((val >> k) & 1) c.set(bit);
            }
        }
    } else if (s.size() == (size_t)m && s.find_first_not_of("01") == std::string::npos) {
        // Binary string of length m (LSB at index 0)
        for (int i = 0; i < m; ++i) if (s[i] == '1') c.set(i);
    } else {
        // Decimal uint64_t (for m <= 64 backward compatibility)
        u64 v = std::strtoull(s.c_str(), nullptr, 10);
        if (m < 64) v &= ((1ULL << m) - 1ULL);
        c.w[0] = v;
    }
    return c;
}

static std::string col_to_hex(const Col256 &c, int m) {
    static const char HEX[] = "0123456789abcdef";
    int nibbles = (m + 3) / 4;
    std::string out = "0x";
    bool started = false;
    for (int nib = nibbles - 1; nib >= 0; --nib) {
        int val = 0;
        for (int k = 0; k < 4; ++k) {
            int b = nib * 4 + k;
            if (b < m && c.get(b)) val |= (1 << k);
        }
        if (val || started || nib == 0) {
            out.push_back(HEX[val]);
            started = true;
        }
    }
    return out;
}

// Fast full-signature verifier using BitRow per variable (O(m^3 * r / 64) bit-parallel!)
struct BitRow {
    u64 w[16] = {0};
    inline bool get(int b) const { return (w[b >> 6] >> (b & 63)) & 1ULL; }
    inline void set(int b) { w[b >> 6] |= (1ULL << (b & 63)); }
    inline void xor_with(const BitRow &o, int nw) {
        for (int i = 0; i < nw; ++i) w[i] ^= o.w[i];
    }
    inline int popcount(int nw) const {
        int s = 0;
        for (int i = 0; i < nw; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline int first_set(int nw) const {
        for (int i = 0; i < nw; ++i) if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
        return -1;
    }
};

struct FullSig {
    Col256 s1;
    std::vector<uint8_t> s2;
    std::vector<uint8_t> s3;
    bool operator==(const FullSig &o) const {
        return s1 == o.s1 && s2 == o.s2 && s3 == o.s3;
    }
    bool operator!=(const FullSig &o) const { return !(*this == o); }
};

static FullSig compute_full_signature(int m, const std::vector<Col256> &P) {
    int r = (int)P.size();
    int nw = (r + 63) / 64;
    std::vector<BitRow> rows(m);
    FullSig sig;
    for (int t = 0; t < r; ++t) {
        sig.s1 ^= P[t];
        for (int i = 0; i < m; ++i) if (P[t].get(i)) rows[i].set(t);
    }
    sig.s2.assign(m * (m - 1) / 2, 0);
    int idx2 = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            int acc = 0;
            for (int k = 0; k < nw; ++k) acc ^= __builtin_parityll(rows[i].w[k] & rows[j].w[k]);
            sig.s2[idx2++] = (uint8_t)(acc & 1);
        }
    }
    sig.s3.assign((size_t)m * (m - 1) * (m - 2) / 6, 0);
    size_t idx3 = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            u64 ij[16];
            for (int w = 0; w < nw; ++w) ij[w] = rows[i].w[w] & rows[j].w[w];
            for (int k = j + 1; k < m; ++k) {
                int acc = 0;
                for (int w = 0; w < nw; ++w) acc ^= __builtin_parityll(ij[w] & rows[k].w[w]);
                sig.s3[idx3++] = (uint8_t)(acc & 1);
            }
        }
    }
    return sig;
}

static void canonicalize_cols(std::vector<Col256> &P) {
    std::sort(P.begin(), P.end());
    std::vector<Col256> out;
    out.reserve(P.size());
    size_t i = 0;
    while (i < P.size()) {
        if (P[i].is_zero()) { ++i; continue; }
        size_t j = i + 1;
        while (j < P.size() && P[j] == P[i]) ++j;
        if ((j - i) & 1) out.push_back(P[i]);
        i = j;
    }
    P.swap(out);
}

static std::vector<BitRow> todd_nullspace_exact(int m, const std::vector<Col256> &P, const Col256 &z) {
    int r = (int)P.size();
    if (r == 0 || z.is_zero()) return {};
    int nw = (r + 63) / 64;
    if (nw > 16) return {};

    int p = z.first_set();
    std::vector<BitRow> Q;
    Q.reserve(m - 1);
    for (int i = 0; i < m; ++i) {
        if (i == p) continue;
        BitRow qi;
        bool zi = z.get(i);
        for (int t = 0; t < r; ++t) {
            if (P[t].get(i) ^ (zi ? P[t].get(p) : false)) qi.set(t);
        }
        Q.push_back(qi);
    }
    int mq = (int)Q.size();

    std::vector<BitRow> basis(r);
    std::vector<bool> has_piv(r, false);
    int rank = 0;

    auto add_row = [&](BitRow row) {
        if (rank >= r) return;
        while (true) {
            int c = row.first_set(nw);
            if (c < 0 || c >= r) return;
            if (has_piv[c]) {
                row.xor_with(basis[c], nw);
            } else {
                basis[c] = row;
                has_piv[c] = true;
                ++rank;
                return;
            }
        }
    };

    for (int i = 0; i < mq; ++i) add_row(Q[i]);
    for (int i = 0; i < mq && rank < r; ++i) {
        for (int j = i + 1; j < mq && rank < r; ++j) {
            BitRow row;
            for (int w = 0; w < nw; ++w) row.w[w] = Q[i].w[w] & Q[j].w[w];
            add_row(row);
        }
    }
    if (rank >= r) return {};

    for (int c = r - 1; c >= 0; --c) {
        if (!has_piv[c]) continue;
        for (int c2 = 0; c2 < c; ++c2) {
            if (has_piv[c2] && basis[c2].get(c)) basis[c2].xor_with(basis[c], nw);
        }
    }

    std::vector<BitRow> null_basis;
    null_basis.reserve(r - rank);
    for (int f = 0; f < r; ++f) {
        if (has_piv[f]) continue;
        BitRow v;
        v.set(f);
        for (int piv = 0; piv < r; ++piv) {
            if (has_piv[piv] && basis[piv].get(f)) v.set(piv);
        }
        null_basis.push_back(v);
    }
    return null_basis;
}

static std::vector<Col256> apply_todd_move(const std::vector<Col256> &P, const Col256 &z, const BitRow &y) {
    int r = (int)P.size();
    std::vector<Col256> Q = P;
    int wt = 0;
    for (int t = 0; t < r; ++t) {
        if (y.get(t)) { Q[t] ^= z; ++wt; }
    }
    if (wt & 1) Q.push_back(z);
    canonicalize_cols(Q);
    return Q;
}

static void run_todd_to_local_min(int m, std::vector<Col256> &P, std::mt19937_64 &rng) {
    while (true) {
        int r = (int)P.size();
        if (r <= 1) break;
        int nw = (r + 63) / 64;

        std::vector<std::pair<int, int>> pairs;
        pairs.reserve((size_t)r * (r - 1) / 2);
        for (int a = 0; a < r; ++a)
            for (int b = a + 1; b < r; ++b)
                pairs.push_back({a, b});
        std::shuffle(pairs.begin(), pairs.end(), rng);

        bool improved = false;
        for (const auto &pr : pairs) {
            int a = pr.first, b = pr.second;
            Col256 z = P[a] ^ P[b];
            auto nb = todd_nullspace_exact(m, P, z);
            if (nb.empty()) continue;

            int pivot_vec = -1;
            for (size_t i = 0; i < nb.size(); ++i) {
                if (nb[i].get(a) ^ nb[i].get(b)) { pivot_vec = (int)i; break; }
            }
            if (pivot_vec == -1) continue;

            for (size_t i = 0; i < nb.size(); ++i) {
                if ((int)i != pivot_vec && (nb[i].get(a) ^ nb[i].get(b))) {
                    nb[i].xor_with(nb[pivot_vec], nw);
                }
            }

            std::vector<Col256> best_Q;
            size_t best_sz = P.size();
            for (int tries = 0; tries < 8; ++tries) {
                BitRow y = nb[pivot_vec];
                if (tries > 0) {
                    for (size_t i = 0; i < nb.size(); ++i) {
                        if ((int)i != pivot_vec && (rng() & 1ULL)) y.xor_with(nb[i], nw);
                    }
                }
                auto Q = apply_todd_move(P, z, y);
                if (Q.size() < best_sz) { best_sz = Q.size(); best_Q.swap(Q); }
            }
            if (best_sz < P.size()) {
                P.swap(best_Q);
                improved = true;
                break;
            }
        }
        if (!improved) break;
    }
}

static bool is_lin_indep_4(Col256 a, Col256 b, Col256 c, Col256 d) {
    Col256 v[4] = {a, b, c, d};
    for (int i = 0; i < 4; ++i) {
        int p = v[i].first_set();
        if (p < 0) return false;
        for (int j = i + 1; j < 4; ++j) {
            if (v[j].get(p)) v[j] ^= v[i];
        }
    }
    return true;
}

static bool perturb(int m, std::vector<Col256> &P, std::mt19937_64 &rng, int mode) {
    int r = (int)P.size();
    if (r < 4 || mode == 0) return false;
    int nw = (r + 63) / 64;

    bool do_neutral = (mode == 1) || (mode == 3 && (rng() & 3ULL) != 0);
    if (do_neutral) {
        for (int tries = 0; tries < 25; ++tries) {
            int a = (int)(rng() % r);
            int b = (int)(rng() % r);
            if (a == b) continue;
            Col256 z = P[a] ^ P[b];
            auto nb = todd_nullspace_exact(m, P, z);
            if (nb.empty()) continue;
            BitRow y;
            for (const auto &v : nb) if (rng() & 1ULL) y.xor_with(v, nw);
            if (y.popcount(nw) == 0) y = nb[rng() % nb.size()];
            auto Q = apply_todd_move(P, z, y);
            if (Q.size() <= P.size() + 2 && Q.size() <= 1024 && Q != P) {
                P.swap(Q);
                return true;
            }
        }
        if (mode == 1) return false;
    }
    if (m < 4 || r < 4) return false;
    for (int tries = 0; tries < 32; ++tries) {
        int i0 = (int)(rng() % r);
        int i1 = (int)(rng() % (r - 1)); if (i1 >= i0) ++i1;
        int i2 = (int)(rng() % (r - 2));
        {
            int a = std::min(i0, i1), b = std::max(i0, i1);
            if (i2 >= a) ++i2;
            if (i2 >= b) ++i2;
        }
        int i3 = (int)(rng() % (r - 3));
        {
            int s[3] = {i0, i1, i2};
            std::sort(s, s + 3);
            for (int k = 0; k < 3; ++k) if (i3 >= s[k]) ++i3;
        }
        Col256 a = P[i0];
        Col256 d1 = P[i1] ^ a;
        Col256 d2 = P[i2] ^ a;
        Col256 d3 = P[i3] ^ a;
        Col256 d4;
        int b1 = (int)(rng() % m);
        d4.set(b1);
        if (rng() & 1ULL) {
            int b2 = (int)(rng() % (m - 1));
            if (b2 >= b1) ++b2;
            d4.set(b2);
        }
        if (!is_lin_indep_4(d1, d2, d3, d4)) continue;

        std::vector<Col256> Q = P;
        for (int mask = 0; mask < 16; ++mask) {
            Col256 v = a;
            if (mask & 1) v ^= d1;
            if (mask & 2) v ^= d2;
            if (mask & 4) v ^= d3;
            if (mask & 8) v ^= d4;
            Q.push_back(v);
        }
        canonicalize_cols(Q);
        if (Q.size() <= 960) {
            P.swap(Q);
            return true;
        }
    }
    return false;
}

static void save_solution_json(const std::string &path, const std::string &name, int m, const std::vector<Col256> &P) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"circuit\": \"" << name << "\",\n";
    out << "  \"m\": " << m << ",\n";
    out << "  \"t_count\": " << P.size() << ",\n";
    if (m <= 64) {
        out << "  \"parity_masks\": [";
        for (size_t i = 0; i < P.size(); ++i) out << P[i].w[0] << (i + 1 < P.size() ? ", " : "");
        out << "]\n}\n";
    } else {
        out << "  \"parity_masks_hex\": [";
        for (size_t i = 0; i < P.size(); ++i) out << "\"" << col_to_hex(P[i], m) << "\"" << (i + 1 < P.size() ? ", " : "");
        out << "]\n}\n";
    }
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::cerr << "Usage: tcount_search_v3 <input.txt> <name> <threads> <seconds> <out_json> [mode=3] [seed=0] [trace_csv]\n";
        return 1;
    }
    std::string in_path = argv[1];
    std::string cname = argv[2];
    int n_threads = std::atoi(argv[3]);
    double run_seconds = std::atof(argv[4]);
    std::string out_json = argv[5];
    int mode = (argc >= 7) ? std::atoi(argv[6]) : 3;
    uint64_t user_seed = (argc >= 8) ? std::strtoull(argv[7], nullptr, 10) : 0;
    std::string trace_csv = (argc >= 9) ? argv[8] : "";

    std::ifstream in(in_path);
    int m = 0, r0 = 0;
    in >> m >> r0;
    if (m <= 0 || m > 256 || r0 < 0 || r0 > 1024) {
        std::fprintf(stderr, "ERROR: unsupported dimensions m=%d (1..256), r=%d (0..1024)\n", m, r0);
        return 2;
    }
    std::vector<Col256> P0;
    P0.reserve(r0);
    for (int i = 0; i < r0; ++i) {
        std::string tok;
        in >> tok;
        P0.push_back(parse_col_hex_or_dec(tok, m));
    }
    canonicalize_cols(P0);

    auto sig_ref = compute_full_signature(m, P0);
    std::printf("Loaded %s: m=%d, init_T=%zu\n", cname.c_str(), m, P0.size());
    std::fflush(stdout);

    std::mutex best_mtx;
    std::vector<Col256> global_best = P0;
    std::atomic<size_t> global_best_sz{P0.size()};
    std::atomic<uint64_t> total_iters{0};
    auto t_start = std::chrono::steady_clock::now();

    std::ofstream trace_out;
    if (!trace_csv.empty()) {
        trace_out.open(trace_csv);
        trace_out << "sec,t_count\n0.000," << P0.size() << "\n";
        trace_out.flush();
    }

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    auto worker = [&](int tid) {
        uint64_t base_seed = user_seed ? user_seed : (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
        std::mt19937_64 rng(0x517cc1b727220a95ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL) ^ base_seed);

        auto check_and_record = [&](const std::vector<Col256> &cand) {
            if (cand.size() < global_best_sz.load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(best_mtx);
                if (cand.size() < global_best.size()) {
                    auto sig_c = compute_full_signature(m, cand);
                    if (sig_c != sig_ref) {
                        std::fprintf(stderr, "ERROR: FULL signature mismatch! Rejecting.\n");
                        return;
                    }
                    global_best = cand;
                    global_best_sz.store(global_best.size(), std::memory_order_relaxed);
                    save_solution_json(out_json, cname, m, global_best);
                    double el = elapsed_sec();
                    if (trace_out.is_open()) {
                        trace_out << el << "," << global_best.size() << "\n";
                        trace_out.flush();
                    }
                    std::printf("[%.2fs] %s NEW BEST T-count = %zu (init=%zu, iters=%llu)\n",
                                el, cname.c_str(), global_best.size(), P0.size(),
                                (unsigned long long)total_iters.load());
                    std::fflush(stdout);
                }
            }
        };

        std::vector<Col256> cur = P0;
        run_todd_to_local_min(m, cur, rng);
        check_and_record(cur);

        while (elapsed_sec() < run_seconds) {
            if (mode == 0) {
                std::vector<Col256> cand = P0;
                run_todd_to_local_min(m, cand, rng);
                total_iters.fetch_add(1, std::memory_order_relaxed);
                check_and_record(cand);
                continue;
            }
            if ((rng() % 4) == 0) {
                std::lock_guard<std::mutex> lk(best_mtx);
                cur = global_best;
            }
            std::vector<Col256> cand = cur;
            int k_moves = 1 + (int)(rng() % 3);
            for (int k = 0; k < k_moves; ++k) perturb(m, cand, rng, mode);
            run_todd_to_local_min(m, cand, rng);
            total_iters.fetch_add(1, std::memory_order_relaxed);
            check_and_record(cand);
            if (cand.size() <= cur.size() + 2) cur.swap(cand);
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto &th : threads) th.join();

    if (trace_out.is_open()) {
        trace_out << elapsed_sec() << "," << global_best.size() << "\n";
    }
    std::printf("Finished %s in %.2fs: best T-count = %zu (init=%zu, iters=%llu)\n",
                cname.c_str(), elapsed_sec(), global_best.size(), P0.size(),
                (unsigned long long)total_iters.load());
    return 0;
}
