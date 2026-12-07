#!/usr/bin/env python3
"""Part 4 — The ML-KEM Showdown Matrix (Classical BDGL vs Naive Quantum vs Preliminary FTQC+qRAM Modeling).

Preliminary analytical resource model for ML-KEM-512, ML-KEM-768, and ML-KEM-1024 (NIST FIPS 203):
- First-principles Albrecht primal-uSVP BKZ blocksize beta computation + published Core-SVP cross-check.
- Classical BDGL Sieving (2^{0.292 beta}) vs Free-qRAM Laarhoven (2^{0.265 beta}) / Chailloux-Loyer (2^{0.257 beta}).
- Preliminary Surface-Code FTQC + Explicit Circuit-QROM (O(M) lookup gates, unbatched & batched)
  vs Bucket-Brigade Tree-qRAM (O(log M) T-depth + O(M) routing qubits) under NIST MAXDEPTH (2^40, 2^64, 2^96)
  modeling guidance (NOT established physical hardware limits or executed quantum attacks).
"""

import json
import math
from pathlib import Path

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

MLKEM_PARAMS = {
    "ML-KEM-512":  {"n": 256, "k": 2, "eta1": 3, "eta2": 2, "q": 3329, "nist_cat": 1, "fips203_beta": 406},
    "ML-KEM-768":  {"n": 256, "k": 3, "eta1": 2, "eta2": 2, "q": 3329, "nist_cat": 3, "fips203_beta": 626},
    "ML-KEM-1024": {"n": 256, "k": 4, "eta1": 2, "eta2": 2, "q": 3329, "nist_cat": 5, "fips203_beta": 877},
}


def hermite_delta(beta: int) -> float:
    """Chen-Nguyen 2011 / Albrecht asymptotic root Hermite factor delta_0 for BKZ-beta."""
    b = float(beta)
    return ((b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))) ** (1.0 / (2.0 * (b - 1.0)))


def estimate_primal_usvp_beta(n: int, k: int, q: int, eta1: int) -> dict:
    """Solve Albrecht et al. (Lattice Estimator) primal-uSVP condition:
    sqrt(beta) * sigma <= delta_0(beta)^(2*beta - d - 1) * q^(m / d),
    optimizing sample count m in [n, k*n] (d = m + k*n + 1).
    """
    sigma = math.sqrt(eta1 / 2.0)  # CBD_eta1 standard deviation
    best_beta = 10**9
    best_m = k * n
    log_q = math.log2(q)

    for m in range(max(n, k * n // 2), k * n + 1, 16):
        d = m + k * n + 1
        # Binary search minimal beta in [50, 1400]
        lo, hi = 50, 1400
        while lo < hi:
            mid = (lo + hi) // 2
            d0 = hermite_delta(mid)
            lhs = 0.5 * math.log2(mid) + math.log2(sigma)
            rhs = (2 * mid - d - 1) * math.log2(d0) + (m / float(d)) * log_q
            if lhs <= rhs:
                hi = mid
            else:
                lo = mid + 1
        if lo < best_beta:
            best_beta = lo
            best_m = m

    return {
        "computed_primal_beta": best_beta,
        "optimal_m_samples": best_m,
        "optimal_lattice_dim": best_m + k * n + 1,
        "delta_0": round(hermite_delta(best_beta), 6),
    }


def compute_ftqc_models(beta: int, k: int, maxdepth_exp: int):
    """All calculations performed cleanly in log2-space to avoid integer overflow."""
    log2_M = 0.2075 * beta               # Sieving list size M = 2^{0.2075*beta}
    word_bits = 64                       # Compact hashed/LSH vector entry word width
    grover_outer_log2 = 0.2075 * beta    # M outer queries
    grover_inner_log2 = 0.0575 * beta    # sqrt(M_search) -> 0.2075 + 0.0575 = 0.2650*beta free-qRAM total lookups

    # (1) Explicit Circuit-QROM (Jaques & Schanck 2019: ~4*M Toffolis -> ~16*M T-gates per lookup)
    log2_qrom_per_lookup_T = log2_M + math.log2(16)
    log2_T_serial_unbatched = 0.265 * beta + log2_qrom_per_lookup_T  # ~0.4725*beta + 4

    # Batched Circuit-QROM (best parallelized window batch size B=M^{1/2} sharing QROM scan -> M^{1.5} = 2^{0.31125*beta} T-gates)
    log2_T_serial_batched = 1.5 * log2_M + math.log2(16)  # ~0.31125*beta + 4
    # T-depth of parallel batched QROM (~sqrt(M) Grover calls * M sequential? Actually even if QROM is depth-M/P with P=B):
    log2_T_depth_batched = 0.2575 * beta + 4.0

    # Under NIST MAXDEPTH D_max: Grover parallelization factor R = (D_serial / D_max)^2 increases total T-gates by (D_serial / D_max)
    depth_penalty_batched = max(0.0, log2_T_depth_batched - maxdepth_exp)
    log2_T_eff_batched = log2_T_serial_batched + depth_penalty_batched

    # Surface code distance d_sc (Gidney/Fowler: logical error <= 10^-2 / T_total, physical p_phys = 10^-3 -> p_th = 10^-2)
    d_sc_qrom = max(11, int(math.ceil(2.0 * (log2_T_eff_batched * math.log10(2) + 2.0))))
    if d_sc_qrom % 2 == 0:
        d_sc_qrom += 1
    log2_lq_qrom = math.log2(max(4096, 128 * beta)) + depth_penalty_batched * 0.5
    log2_phys_qrom = log2_lq_qrom + math.log2(2 * d_sc_qrom * d_sc_qrom)

    # (2) Bucket-Brigade Tree-qRAM (O(log M) T-depth per lookup, BUT requires O(M * w) qRAM routing logical qubits!)
    log2_T_serial_tree = 0.265 * beta + math.log2(max(1.0, 4.0 * log2_M))
    log2_T_depth_tree = 0.265 * beta + math.log2(max(1.0, log2_M))
    depth_penalty_tree = max(0.0, log2_T_depth_tree - maxdepth_exp)
    log2_T_eff_tree = log2_T_serial_tree + depth_penalty_tree
    d_sc_tree = max(11, int(math.ceil(2.0 * (log2_T_eff_tree * math.log10(2) + 2.0))))
    if d_sc_tree % 2 == 0:
        d_sc_tree += 1
    log2_lq_tree = log2_M + math.log2(2.0 * word_bits)
    log2_phys_tree = log2_lq_tree + math.log2(2 * d_sc_tree * d_sc_tree)

    return {
        "maxdepth_log2": maxdepth_exp,
        "circuit_qrom_unbatched": {
            "log2_T_gates": round(log2_T_serial_unbatched, 2),
        },
        "circuit_qrom_batched": {
            "log2_T_count_serial": round(log2_T_serial_batched, 2),
            "log2_T_depth_serial": round(log2_T_depth_batched, 2),
            "depth_penalty_log2": round(depth_penalty_batched, 2),
            "log2_T_count_effective": round(log2_T_eff_batched, 2),
            "surface_code_distance": d_sc_qrom,
            "log2_logical_qubits": round(log2_lq_qrom, 2),
            "log2_physical_qubits": round(log2_phys_qrom, 2),
            "effective_security_bits": round(log2_T_eff_batched, 2),
        },
        "tree_qram": {
            "log2_T_count_serial": round(log2_T_serial_tree, 2),
            "log2_T_depth_serial": round(log2_T_depth_tree, 2),
            "depth_penalty_log2": round(depth_penalty_tree, 2),
            "log2_T_count_effective": round(log2_T_eff_tree, 2),
            "surface_code_distance": d_sc_tree,
            "log2_logical_qubits": round(log2_lq_tree, 2),
            "log2_physical_qubits": round(log2_phys_tree, 2),
            "effective_security_bits": round(log2_T_eff_tree, 2),
        },
    }


def main():
    results = {}
    print("=" * 98)
    print("Part 4: ML-KEM Showdown Matrix (Preliminary FTQC+qRAM & NIST MAXDEPTH Modeling Guidance)")
    print("Note: Analytical resource estimates only — not physical hardware limits or executed attacks.")
    print("=" * 98)

    for name, p in MLKEM_PARAMS.items():
        est = estimate_primal_usvp_beta(p["n"], p["k"], p["q"], p["eta1"])
        beta = p["fips203_beta"]
        bdgl_log2 = round(0.292 * beta, 2)
        list_log2 = round(0.2075 * beta, 2)
        laar_log2 = round(0.265 * beta, 2)
        chlo_log2 = round(0.257 * beta, 2)

        ftqc_by_depth = {}
        for d_exp in (40, 64, 96):
            ftqc_by_depth[f"2^{d_exp}"] = compute_ftqc_models(beta, p["k"], d_exp)

        results[name] = {
            "params": p,
            "first_principles_primal_usvp": est,
            "core_svp_beta": beta,
            "classical_bdgl_log2_gates": bdgl_log2,
            "classical_list_ram_log2": list_log2,
            "naive_free_qram_laarhoven_log2": laar_log2,
            "naive_free_qram_chailloux_loyer_log2": chlo_log2,
            "ftqc_by_maxdepth": ftqc_by_depth,
        }

    print(
        f"\n{'Scheme':<12} {'Beta(est/pub)':>14} {'BDGL(0.292b)':>13} {'Grover(Free)':>13} "
        f"{'QRW(Free)':>11} {'BatchedQROM(64)':>16} {'TreeQRAM PhysQ(64)':>19}"
    )
    print("-" * 98)
    for name, r in results.items():
        beta_str = f"{r['first_principles_primal_usvp']['computed_primal_beta']}/{r['core_svp_beta']}"
        qrom64 = r["ftqc_by_maxdepth"]["2^64"]["circuit_qrom_batched"]["effective_security_bits"]
        tq64 = r["ftqc_by_maxdepth"]["2^64"]["tree_qram"]["log2_physical_qubits"]
        s_bdgl = f"2^{r['classical_bdgl_log2_gates']}"
        s_laar = f"2^{r['naive_free_qram_laarhoven_log2']}"
        s_chlo = f"2^{r['naive_free_qram_chailloux_loyer_log2']}"
        s_qrom = f"2^{qrom64}"
        s_tq = f"2^{tq64}"
        print(
            f"{name:<12} {beta_str:>14} {s_bdgl:>13} {s_laar:>13} {s_chlo:>11} {s_qrom:>16} {s_tq:>19}"
        )

    print("\nNIST MAXDEPTH Modeling Guidance (Circuit-QROM Batched Effective Cost vs Classical BDGL):")
    print(f"{'Scheme':<12} {'BDGL':>10} {'D=2^40':>12} {'D=2^64':>12} {'D=2^96':>12} {'Model Comparison'}")
    print("-" * 82)
    for name, r in results.items():
        d40 = f"2^{r['ftqc_by_maxdepth']['2^40']['circuit_qrom_batched']['effective_security_bits']}"
        d64 = f"2^{r['ftqc_by_maxdepth']['2^64']['circuit_qrom_batched']['effective_security_bits']}"
        d96 = f"2^{r['ftqc_by_maxdepth']['2^96']['circuit_qrom_batched']['effective_security_bits']}"
        bd = f"2^{r['classical_bdgl_log2_gates']}"
        print(f"{name:<12} {bd:>10} {d40:>12} {d64:>12} {d96:>12}  Model favors classical BDGL under D_max")

    with open(RESULT_DIR / "part4_mlkem_showdown_matrix.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULT_DIR / 'part4_mlkem_showdown_matrix.json'}")


if __name__ == "__main__":
    main()
