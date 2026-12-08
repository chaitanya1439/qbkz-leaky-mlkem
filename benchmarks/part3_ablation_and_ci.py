#!/usr/bin/env python3
"""
Part 3 Solver Ablation & Multi-Key Statistical Confidence Interval Benchmark
===========================================================================
Addresses reviewer requirements (Part 3 Tier 1):
1. Compares naive L2 least-squares, ordinary LLL (single-shot), single-shot
   BKZ (beta=14), standard linear-algebra RANSAC (mod q), Block-RANSAC (LLL),
   and Block-RANSAC (BKZ-8) across:
   - Controlled outlier rates: 0%, 5%, 10%, 20%, 30%, 40%
   - Multiple noise models: burst_gaussian, laplace_burst, uniform_jitter
   - Real `_rdtsc` hardware timing traces collected on ML-KEM-512
2. Runs 30 unseen ML-KEM-512 keys and computes 95% Wilson confidence intervals
   for exact key recovery rate.
3. Diagnoses the ML-KEM-1024 seed=101 edge case (hints_per_block=18 vs 24 vs 28).
"""
import json
import math
import pathlib
import time

import leaky_mlkem

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_ABLATION = RESULTS_DIR / "part3_ablation_report.json"
OUT_CI = RESULTS_DIR / "part3_multikey_ci.json"

METHODS = [
    "least_squares_l2",
    "single_lll",
    "single_bkz14",
    "standard_ransac_linalg",
    "block_ransac_lll",
    "block_ransac_bkz8",
]

OUTLIER_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
NOISE_MODELS = ["burst_gaussian", "laplace_burst", "uniform_jitter"]


def read_cpu_temp_c():
    for tz in sorted(pathlib.Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            if (tz / "type").read_text().strip() == "x86_pkg_temp":
                return int((tz / "temp").read_text().strip()) / 1000.0
        except OSError:
            pass
    return None


def thermal_guard(max_c=80.0, target_c=74.0):
    t = read_cpu_temp_c()
    if t is not None and t >= max_c:
        waited = 0
        while t is not None and t >= target_c and waited < 45:
            time.sleep(5.0)
            waited += 5
            t = read_cpu_temp_c()
        print(f"  [Thermal guard] cooled to {t}C after {waited}s", flush=True)


def wilson_ci(successes: int, n: int, z: float = 1.96):
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def run_synthetic_ablations():
    print("\n[A] Controlled Solver Ablation Across Outlier Rates (0% -> 40%) & Noise Models")
    trials_per_point = 12
    n_dim = 10
    eta_max = 3
    m_hints = 18
    sigma_jitter = 4.0

    # 1. Outlier sweep under burst_gaussian
    outlier_sweep = {m: {} for m in METHODS}
    for rate in OUTLIER_RATES:
        rate_key = f"{int(round(rate * 100))}%"
        row_str = f"  [Outlier={rate_key:<3}]"
        for m in METHODS:
            exact_cnt = 0
            acc_sum = 0.0
            elapsed_sum = 0.0
            for t in range(trials_per_point):
                seed = 50000 + int(round(rate * 1000)) * 31 + t
                res = leaky_mlkem.eval_ablation_synthetic_py(
                    n_dim, eta_max, m_hints, rate, "burst_gaussian", sigma_jitter, m, seed
                )
                exact_cnt += int(res["exact"])
                acc_sum += res["coeff_acc"]
                elapsed_sum += res["elapsed_sec"]
            outlier_sweep[m][rate_key] = {
                "outlier_rate": rate,
                "trials": trials_per_point,
                "exact_count": exact_cnt,
                "exact_rate": round(exact_cnt / trials_per_point, 4),
                "wilson_ci95": wilson_ci(exact_cnt, trials_per_point),
                "mean_coeff_acc": round(acc_sum / trials_per_point, 4),
                "mean_elapsed_ms": round(1000.0 * elapsed_sum / trials_per_point, 3),
            }
            short_m = m.replace("block_ransac_", "BR-").replace("standard_ransac_", "SR-").replace("least_squares_", "LS-")
            row_str += f" {short_m}:{exact_cnt}/{trials_per_point}"
        print(row_str, flush=True)

    # 2. Noise distribution sweep at fixed 20% burst outliers
    noise_sweep = {nm: {} for nm in NOISE_MODELS}
    for nm in NOISE_MODELS:
        row_str = f"  [Noise={nm:<15} @20%]"
        for m in METHODS:
            exact_cnt = 0
            acc_sum = 0.0
            for t in range(trials_per_point):
                seed = 80000 + NOISE_MODELS.index(nm) * 100 + t
                res = leaky_mlkem.eval_ablation_synthetic_py(
                    n_dim, eta_max, m_hints, 0.20, nm, sigma_jitter, m, seed
                )
                exact_cnt += int(res["exact"])
                acc_sum += res["coeff_acc"]
            noise_sweep[nm][m] = {
                "exact_count": exact_cnt,
                "trials": trials_per_point,
                "exact_rate": round(exact_cnt / trials_per_point, 4),
                "wilson_ci95": wilson_ci(exact_cnt, trials_per_point),
                "mean_coeff_acc": round(acc_sum / trials_per_point, 4),
            }
            short_m = m.replace("block_ransac_", "BR-").replace("standard_ransac_", "SR-").replace("least_squares_", "LS-")
            row_str += f" {short_m}:{exact_cnt}/{trials_per_point}"
        print(row_str, flush=True)

    return {
        "config": {
            "block_dim": n_dim,
            "eta_max": eta_max,
            "m_hints": m_hints,
            "sigma_jitter": sigma_jitter,
            "trials_per_point": trials_per_point,
        },
        "outlier_sweep_burst_gaussian": outlier_sweep,
        "noise_distribution_sweep_20pct_outliers": noise_sweep,
    }


def run_real_trace_ablation():
    print("\n[B] End-to-End Real _rdtsc Trace Ablation on ML-KEM-512 (3 unseen keys, identical traces)")
    seeds = [101, 202, 303]
    per_seed = []
    agg = {m: {"exact_count": 0, "acc_sum": 0.0, "cons_sum": 0.0, "time_sum": 0.0} for m in METHODS}
    for seed in seeds:
        thermal_guard(80.0, 74.0)
        res = leaky_mlkem.eval_ablation_real_traces_py("ML-KEM-512", seed, 18, METHODS)
        per_seed.append({"seed": seed, "methods": res})
        line = f"  [seed={seed}]"
        for m in METHODS:
            r = res[m]
            agg[m]["exact_count"] += int(r["exact_recovery"])
            agg[m]["acc_sum"] += r["accuracy"]
            agg[m]["cons_sum"] += r["mean_consensus"]
            agg[m]["time_sum"] += r["elapsed_sec"]
            short_m = m.replace("block_ransac_", "BR-").replace("standard_ransac_", "SR-").replace("least_squares_", "LS-")
            line += f" {short_m}={r['accuracy']:.3f}({'EXACT' if r['exact_recovery'] else 'fail'})"
        print(line, flush=True)
        time.sleep(2.0)

    n = len(seeds)
    summary = {}
    for m, d in agg.items():
        summary[m] = {
            "exact_count": d["exact_count"],
            "num_keys": n,
            "exact_rate": round(d["exact_count"] / n, 4),
            "mean_coeff_accuracy": round(d["acc_sum"] / n, 4),
            "mean_consensus": round(d["cons_sum"] / n, 4),
            "mean_solve_sec": round(d["time_sum"] / n, 4),
        }
    return {"seeds": seeds, "summary": summary, "per_seed": per_seed}


def run_multikey_ci_and_1024_diagnosis():
    print("\n[C] 30-Key Statistical Benchmark (ML-KEM-512) + 95% Wilson CI")
    n_keys = 30
    seeds = [1001 + i for i in range(n_keys)]
    runs = []
    exact_cnt = 0
    for idx, seed in enumerate(seeds):
        if idx > 0:
            time.sleep(1.5)
        thermal_guard(80.0, 74.0)
        res = leaky_mlkem.blind_attack_py("ML-KEM-512", seed)
        exact_cnt += int(res["exact_recovery"])
        runs.append(
            {
                "seed": seed,
                "recovered_coeffs": res["recovered_coeffs"],
                "total_coeffs": res["total_coeffs"],
                "accuracy": res["accuracy"],
                "exact_recovery": res["exact_recovery"],
                "total_probes": res["total_probes"],
                "mean_consensus": round(res["mean_consensus"], 4),
                "elapsed_sec": round(res["elapsed_sec"], 3),
            }
        )
        if (idx + 1) % 5 == 0 or not res["exact_recovery"]:
            print(
                f"  [ML-KEM-512 {idx+1}/{n_keys} seed={seed}] "
                f"{res['recovered_coeffs']}/{res['total_coeffs']} exact={res['exact_recovery']} "
                f"running_exact={exact_cnt}/{idx+1} temp={read_cpu_temp_c()}C",
                flush=True,
            )

    ci95 = wilson_ci(exact_cnt, n_keys)
    mean_acc = sum(r["accuracy"] for r in runs) / n_keys
    mean_probes = sum(r["total_probes"] for r in runs) / n_keys
    print(
        f"  => ML-KEM-512 Exact Recovery: {exact_cnt}/{n_keys} ({100*exact_cnt/n_keys:.1f}%), "
        f"95% Wilson CI={ci95}, mean coeff acc={mean_acc:.5f}"
    )

    print("\n[D] ML-KEM-1024 seed=101 Root-Cause Check (hints_per_block=18 vs 24 vs 28)")
    diag_1024 = []
    for h in [18, 24, 28]:
        time.sleep(5.0)
        thermal_guard(80.0, 74.0)
        r = leaky_mlkem.blind_attack_with_hints_py("ML-KEM-1024", 101, h)
        rec = {
            "hints_per_block": h,
            "recovered_coeffs": r["recovered_coeffs"],
            "total_coeffs": r["total_coeffs"],
            "accuracy": r["accuracy"],
            "exact_recovery": r["exact_recovery"],
            "total_probes": r["total_probes"],
            "mean_consensus": round(r["mean_consensus"], 4),
            "elapsed_sec": round(r["elapsed_sec"], 3),
        }
        diag_1024.append(rec)
        print(
            f"  [ML-KEM-1024 seed=101 hints={h}] {rec['recovered_coeffs']}/{rec['total_coeffs']} "
            f"exact={rec['exact_recovery']} cons={rec['mean_consensus']} probes={rec['total_probes']}",
            flush=True,
        )

    return {
        "ml_kem_512_30key": {
            "num_keys": n_keys,
            "seeds": seeds,
            "exact_count": exact_cnt,
            "exact_rate": round(exact_cnt / n_keys, 4),
            "wilson_ci95_exact_rate": ci95,
            "mean_coeff_accuracy": round(mean_acc, 6),
            "min_coeff_accuracy": round(min(r["accuracy"] for r in runs), 6),
            "mean_total_probes": round(mean_probes, 1),
            "runs": runs,
        },
        "ml_kem_1024_seed101_diagnosis": diag_1024,
    }


def main():
    import sys
    ci_only = "--ci-only" in sys.argv
    print("=" * 76)
    print("Part 3 Tier-1: Block-RANSAC Solver Ablations & 30-Key Confidence Intervals")
    print("=" * 76)
    if not ci_only:
        synth = run_synthetic_ablations()
        real_ab = run_real_trace_ablation()
        ablation_report = {
            "synthetic_ablations": synth,
            "real_rdtsc_trace_ablation": real_ab,
        }
        OUT_ABLATION.write_text(json.dumps(ablation_report, indent=2))
        print(f"Saved {OUT_ABLATION}")

    ci_report = run_multikey_ci_and_1024_diagnosis()
    OUT_CI.write_text(json.dumps(ci_report, indent=2))
    print(f"Saved {OUT_CI}")


if __name__ == "__main__":
    main()

