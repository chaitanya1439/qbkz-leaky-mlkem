#!/usr/bin/env python3
"""Part 1 Benchmark: Pure-Rust lattice-rs (LLL, BKZ, rayon Gauss Sieve) vs fpylll baseline."""

import json
import math
import os
import random
import time

from fpylll import BKZ as FPYLLL_BKZ, IntegerMatrix, LLL as FPYLLL_LLL
import lattice_rs


def make_svp_challenge_basis(d: int, seed: int, q: int = 1009):
    rng = random.Random(seed)
    b = [[0] * d for _ in range(d)]
    b[0][0] = q
    for i in range(1, d):
        b[i][0] = rng.randint(1, q - 1)
        b[i][i] = 1
    return b


def make_toy_lwe_kannan(n: int = 18, m: int = 24, q: int = 251, seed: int = 2026):
    """Build primal Kannan embedding basis B of dim (n + m + 1) for LWE A*s + e = b (mod q)."""
    rng = random.Random(seed)
    s = [rng.choice([-1, 0, 1]) for _ in range(n)]
    e = [rng.choice([-1, 0, 1]) for _ in range(m)]
    A = [[rng.randint(0, q - 1) for _ in range(n)] for _ in range(m)]
    b_vec = [(sum(A[i][j] * s[j] for j in range(n)) + e[i]) % q for i in range(m)]

    # Dual / Kannan-Primal basis rows: span contains (e | s | 1) or (-e | 1) -> standard primal Kannan for b = A*s + e mod q
    # Row lattice for column basis [q*I_m, A, b; 0, I_n, 0; 0, 0, 1] has short vector (e, s, -1) or (e, 1):
    # Specifically v = (sum k_i q e_i) + ... -> shortest vector is (e_0..e_{m-1}, 1) when eliminating A*s via row reduction!
    # Standard Kannan embedding matrix on Z^{m+1} (rows span {x in Z^m : exists s with x = b - A*s mod q} embedded with factor M=1):
    dim = m + n + 1
    # Row basis:
    # first m rows: [q*e_i, 0...0, 0]
    # next n rows:  [A^T row_j, e_j_in_n, 0]
    # last row:     [b_vec, 0...0, 1]
    # Then (last row) - sum s_j * (row m+j) - round*q = (e_0..e_{m-1}, -s_0..-s_{n-1}, 1)!
    B = [[0] * dim for _ in range(dim)]
    for i in range(m):
        B[i][i] = q
    for j in range(n):
        for i in range(m):
            B[m + j][i] = A[i][j]
        B[m + j][m + j] = 1
    for i in range(m):
        B[m + n][i] = b_vec[i]
    B[m + n][m + n] = 1
    return B, s, e


def l2_norm(v):
    return math.sqrt(sum(x * x for x in v))


def min_row_norm(basis):
    return min(l2_norm(r) for r in basis if any(x != 0 for x in r))


def gaussian_heuristic(d: int, det_root: float):
    # GH ~ sqrt(d / (2 * pi * e)) * det^(1/d)
    return math.sqrt(d / (2.0 * math.pi * math.e)) * det_root


def run():
    os.makedirs("results", exist_ok=True)
    svp_results = []

    print("=== Part 1: Pure-Rust lattice-rs vs fpylll Correctness & SVP Challenge ===")
    # Large SVP Challenge-like primes where LLL hits rhf ~1.02 and BKZ/Sieve strictly improves
    configs = [
        (40, 14, 240, 10_000_000_000_039),   # ~10^13, det^(1/40)=2.11, GH~3.2
        (45, 14, 240, 100_000_000_000_031),  # ~10^14, det^(1/45)=2.05, GH~3.3
        (50, 16, 260, 1_000_000_000_000_037),# ~10^15, det^(1/50)=2.00, GH~3.4
        (55, 16, 280, 1_000_000_000_000_091),# ~10^15, det^(1/55)=1.87, GH~3.35
    ]
    for d, beta, sieve_list, q in configs:
        B = make_svp_challenge_basis(d, seed=1000 + d, q=q)
        gh = gaussian_heuristic(d, q ** (1.0 / d))

        # Rust LLL
        t0 = time.perf_counter()
        B_lll = lattice_rs.lll_reduce_py(B, 0.99)
        t_lll = time.perf_counter() - t0
        n_lll = min_row_norm(B_lll)

        # Rust BKZ
        t0 = time.perf_counter()
        B_bkz = lattice_rs.bkz_reduce_py(B_lll, beta, 3)
        t_bkz = time.perf_counter() - t0
        n_bkz = min_row_norm(B_bkz)

        # Rust rayon Parallel Gauss Sieve
        t0 = time.perf_counter()
        sv = lattice_rs.parallel_gauss_sieve_py(B_bkz, sieve_list)
        t_sieve = time.perf_counter() - t0
        n_sieve = min_row_norm(sv)

        # fpylll verification baseline ONLY
        FM = IntegerMatrix.from_matrix(B)
        t0 = time.perf_counter()
        FPYLLL_LLL.reduction(FM)
        t_fplll = time.perf_counter() - t0
        n_fp_lll = min_row_norm([list(FM[i]) for i in range(d)])

        FM2 = IntegerMatrix.from_matrix(B)
        FPYLLL_BKZ.reduction(FM2, FPYLLL_BKZ.Param(block_size=beta))
        n_fp_bkz = min_row_norm([list(FM2[i]) for i in range(d)])

        hermite_lll = (n_lll / (q ** (1.0 / d))) ** (1.0 / d)
        hermite_bkz = (n_bkz / (q ** (1.0 / d))) ** (1.0 / d)

        row = {
            "dim": d,
            "q": q,
            "beta": beta,
            "gaussian_heuristic": round(gh, 4),
            "rust_lll_norm": round(n_lll, 4),
            "rust_lll_sec": round(t_lll, 4),
            "fpylll_lll_norm": round(n_fp_lll, 4),
            "rust_bkz_norm": round(n_bkz, 4),
            "rust_bkz_sec": round(t_bkz, 4),
            "fpylll_bkz_norm": round(n_fp_bkz, 4),
            "rust_rayon_sieve_norm": round(n_sieve, 4),
            "rust_rayon_sieve_sec": round(t_sieve, 4),
            "rust_hermite_factor_bkz": round(hermite_bkz, 5),
        }
        svp_results.append(row)
        print(
            f"  d={d} (GH={gh:.2f}): "
            f"Rust-LLL={n_lll:.2f} (fp={n_fp_lll:.2f}) | "
            f"Rust-BKZ(b={beta})={n_bkz:.2f} (fp={n_fp_bkz:.2f}, rhf={hermite_bkz:.4f}) | "
            f"Rust-Sieve={n_sieve:.2f}"
        )
        assert n_lll <= n_fp_lll * 1.45 + 1e-6, f"Rust LLL diverged at d={d}"
        assert n_sieve <= n_bkz + 1e-6
        assert hermite_bkz < 1.035

    # Toy LWE Kannan embedding crack in pure Rust
    B_lwe, s_true, e_true = make_toy_lwe_kannan(n=18, m=26, q=251, seed=2026)
    dim_lwe = len(B_lwe)
    t0 = time.perf_counter()
    B_red = lattice_rs.bkz_reduce_py(B_lwe, 14, 3)
    t_lwe = time.perf_counter() - t0
    recovered_s = None
    for row in B_red:
        if abs(row[-1]) == 1:
            sgn = -row[-1]  # since v = (e, -s, 1) -> if last=+1 then -row[m:m+n] is s
            cand_s = [sgn * row[26 + j] for j in range(18)]
            if cand_s == s_true:
                recovered_s = cand_s
                break
    assert recovered_s == s_true, f"Toy LWE Kannan recovery failed (dim={dim_lwe})!"
    print(f"  [PASS] Pure-Rust Kannan LWE (dim={dim_lwe}, n=18, m=26, q=251) recovered exact secret s in {t_lwe:.3f}s")

    report = {
        "svp_benchmarks": svp_results,
        "toy_lwe_kannan": {
            "dim": dim_lwe,
            "n": 18,
            "m": 26,
            "q": 251,
            "recovered_exact_s": recovered_s == s_true,
            "solve_sec": round(t_lwe, 4),
        },
    }
    with open("results/part1_lattice_rs_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved results/part1_lattice_rs_report.json")


if __name__ == "__main__":
    run()
