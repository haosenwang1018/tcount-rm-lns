#!/usr/bin/env python3
"""
Portable 3-layer independent verifier for all T-count records in records/.
Usage:
  python3 verify/verify_all_records.py --atq-dir /path/to/alphatensor_quantum/decompositions --records-dir records
"""

import argparse
import json
import os
import numpy as np


def masks_to_factors(m: int, masks: list[int]) -> np.ndarray:
    F = np.zeros((len(masks), m), dtype=np.uint8)
    for t, mask in enumerate(masks):
        for i in range(m):
            if (mask >> i) & 1:
                F[t, i] = 1
    return F


def eval_phase_poly_mod8(F: np.ndarray, X: np.ndarray) -> np.ndarray:
    parities = (X @ F.T) & 1
    return np.sum(parities, axis=1) % 8


def extract_exact_clifford_correction(F_ref: np.ndarray, F_new: np.ndarray):
    m = F_ref.shape[1]
    E1 = np.eye(m, dtype=np.uint8)
    lin = (eval_phase_poly_mod8(F_ref, E1) - eval_phase_poly_mod8(F_new, E1)) % 8
    if np.any(lin % 2 != 0):
        return None, None, "non-even linear residual (not Clifford!)"

    pairs = []
    idx_pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            v = np.zeros(m, dtype=np.uint8)
            v[i] = 1
            v[j] = 1
            pairs.append(v)
            idx_pairs.append((i, j))
    E2 = np.array(pairs, dtype=np.uint8)
    d2 = (eval_phase_poly_mod8(F_ref, E2) - eval_phase_poly_mod8(F_new, E2)) % 8
    quad = {}
    for k, (i, j) in enumerate(idx_pairs):
        q = (int(d2[k]) - int(lin[i]) - int(lin[j])) % 8
        if q % 4 != 0:
            return None, None, f"non-CZ quadratic residual {q} on ({i},{j})!"
        if q == 4:
            quad[(i, j)] = 4
    return lin, quad, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atq-dir", required=True, help="Path to alphatensor_quantum/decompositions")
    ap.add_argument("--records-dir", default="records", help="Path to records directory")
    args = ap.parse_args()

    items = json.load(open(os.path.join(args.records_dir, "VERIFIED_ALL.json")))
    rng = np.random.default_rng(20261202)

    for item in items:
        key = item["key"]
        npz_path = os.path.join(args.atq_dir, item["npz"])
        cand_path = os.path.join(args.records_dir, f"{key}.json")

        F_ref = np.load(npz_path)[key][0].astype(np.uint8)
        r_atq, m = F_ref.shape
        cand = json.load(open(cand_path))
        masks = cand["parity_masks"]

        assert len(masks) == len(set(masks)), f"{key}: duplicate masks!"
        assert 0 not in masks, f"{key}: zero mask!"
        F_new = masks_to_factors(m, masks)

        T_ref = np.mod(np.einsum("ru,rv,rw->uvw", F_ref, F_ref, F_ref), 2)
        T_new = np.mod(np.einsum("ru,rv,rw->uvw", F_new, F_new, F_new), 2)
        assert np.array_equal(T_ref, T_new), f"{key}: full signature tensor mismatch!"

        lin, quad, err = extract_exact_clifford_correction(F_ref, F_new)
        assert err is None, f"{key}: {err}"

        X = rng.integers(0, 2, size=(10000, m), dtype=np.uint8)
        delta_actual = (eval_phase_poly_mod8(F_ref, X) - eval_phase_poly_mod8(F_new, X)) % 8
        delta_cliff = (X @ lin) % 8
        for (i, j) in quad:
            delta_cliff = (delta_cliff + 4 * (X[:, i] & X[:, j])) % 8
        assert np.array_equal(delta_actual, delta_cliff), f"{key}: random bitstring mismatch!"

        n_s = int(np.sum((lin == 2) | (lin == 6)))
        n_z = int(np.sum(lin == 4))
        n_cz = len(quad)
        print(f"PASS {key:26s} (m={m:2d}): ATQ={r_atq:3d} -> OURS={len(masks):3d} (-{r_atq-len(masks)}) | Clifford: {n_s} S, {n_z} Z, {n_cz} CZ | 10k: 100.0%")

    print(f"\nALL {len(items)} RECORDS PASSED FULL 3-LAYER VERIFICATION.")


if __name__ == "__main__":
    main()
