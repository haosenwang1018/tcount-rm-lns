# tcount-rm-lns: Escaping Local Minima in T-Count Post-Optimization

**Full-Signature TODD Nullspace Walks and Anchored Reed–Muller 4-Cube Search**

This repository contains the C++17 solver (`src/tcount_search_v3.cpp`), three-layer independent verifier (`verify/verify_all_records.py`), verified benchmark decompositions (`records/`), and manuscript (`paper/main.pdf`) for escaping local minima in quantum circuit $T$-count optimization.

## Key Results (All Independently Verified)

1. **Full 60/60 AlphaTensor-Quantum `no_gadgets` Suite ($m \le 72$):**
   - Strictly beats **all three** published SOTA baselines (`AlphaTensor-Quantum` *Nature Machine Intelligence* 2025, `FastTODD` *Quantum* 2025, and `TOHPE` *Quantum* 2025) simultaneously on **7/60** circuits (saving up to **5** $T$-gates below the best of all three and **7** below AlphaTensor-Quantum; **16** $T$-gates saved across those 7 wins, net **14** across all 60).
   - Ties the best published baseline on **51/60** circuits (48 four-way ties + 3 ties with FastTODD beating ATQ/TOHPE by $-2$).
   - Trails FastTODD by 1 $T$-gate on **2/60** (`gf_2pow7_mult_comp1`, `gf_2pow10_mult_comp1`).

| Benchmark (out of 60) | $m$ | ATQ | FastTODD | TOHPE | **Ours** | $\Delta$ vs. Best Pub. |
|---|---:|---:|---:|---:|---:|---:|
| `hamming_15_med_block2` | 59 | 118 | 116 | 118 | **111** | **-5** |
| `hamming_15_high_block8` | 58 | 100 | 100 | 100 | **97** | **-3** |
| `mod_adder_1024_block9` | 56 | 89 | 87 | 89 | **85** | **-2** |
| `hamming_15_high_block9` | 59 | 99 | 99 | 99 | **97** | **-2** |
| `qcla_mod_7_block2` | 59 | 104 | 104 | 104 | **102** | **-2** |
| `mod_adder_1024_block3` | 53 | 76 | 76 | 76 | **75** | **-1** |
| `mod_adder_1024_block7` | 59 | 87 | 87 | 87 | **86** | **-1** |

2. **Direct Integration Downstream of Native Vandaele Pipeline (20 Raw Feynman `.qc` Circuits, up to $m = 84$, Zero ATQ):**
   - **0/20** regressions, **5/20** strict improvements, **$-26$ $T$-gates net** below Vandaele's native `FastTMerge + InternalHOpt + FastTODD` (`gf2^5_mult`: `81 -> 73`, `gf2^4_mult`: `49 -> 43`, `gf2^6_mult`: `113 -> 107`, `ham15-low`: `77 -> 73`, `qcla_adder_10`: `109 -> 107`).

## Quick Start

### 1. Build the C++17 Solver ($m \le 256, r \le 1024$)
```bash
make
```

### 2. Independently Verify All 11 Records Against Google DeepMind's `.npz` Files
```bash
git clone --depth 1 https://github.com/google-deepmind/alphatensor_quantum.git /tmp/alphatensor_quantum
python3 verify/verify_all_records.py --atq-dir /tmp/alphatensor_quantum/decompositions --records-dir records
```
Every record is verified across 3 independent layers:
1. Exact full symmetric 3-tensor equality (`np.einsum('ru,rv,rw->uvw', F, F, F) % 2`).
2. Explicit pure-Clifford ($S, Z, CZ$) residual extraction (zero non-Clifford residual).
3. Exact $\bmod 8$ phase-polynomial agreement across 10,000 random $m$-bit inputs.

## Citation
```bibtex
@misc{wang2026tcountrmlns,
  author       = {Haosen Wang},
  title        = {Escaping Local Minima in T-Count Post-Optimization: Full-Signature TODD Nullspace Walks and Anchored Reed--Muller 4-Cube Search},
  year         = {2026},
  howpublished = {\url{https://github.com/haosenwang1018/tcount-rm-lns}}
}
```
