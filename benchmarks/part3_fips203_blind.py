#!/usr/bin/env python3
"""
Part 3 Multi-Seed Unseen Blind Side-Channel Recovery Benchmark
Evaluates strictly blind physical timing key recovery across unseen FIPS 203
ML-KEM-512, ML-KEM-768, and ML-KEM-1024 keys with zero secret access in the
solver, reporting repeatable exact-key recovery rates and failure rates.
"""
import json
import pathlib
import time
import leaky_mlkem

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_BLIND = RESULTS_DIR / "part3_fips203_blind_attack.json"
OUT_REPORT = RESULTS_DIR / "part3_leaky_mlkem_report.json"
DUDECT_1M_PATH = RESULTS_DIR / "part3_fips203_dudect_1m.json"

PLAN = [
    ("ML-KEM-512", [101, 202, 303, 404, 505]),
    ("ML-KEM-768", [101, 202, 303]),
    ("ML-KEM-1024", [101, 202, 303]),
]


def read_cpu_temp_c():
    for tz in sorted(pathlib.Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            ttype = (tz / "type").read_text().strip()
            if ttype == "x86_pkg_temp":
                return int((tz / "temp").read_text().strip()) / 1000.0
        except OSError:
            pass
    return None


def main():
    print("Initial thermal cooldown (25s) before multi-seed blind recovery suite...")
    time.sleep(25)

    all_runs = []
    by_param = {}

    first = True
    for param, seeds in PLAN:
        runs = []
        for seed in seeds:
            if not first:
                print("Thermal cooldown (15s) between runs...")
                time.sleep(15)
            first = False
            temp_before = read_cpu_temp_c()
            res = leaky_mlkem.blind_attack_py(param, seed)
            temp_after = read_cpu_temp_c()
            rec = {
                "parameter_set": param,
                "seed": seed,
                "dim": res["dim"],
                "k": res["k"],
                "total_probes": res["total_probes"],
                "block_size": res["block_size"],
                "recovered_coeffs": res["recovered_coeffs"],
                "total_coeffs": res["total_coeffs"],
                "accuracy": res["accuracy"],
                "exact_recovery": res["exact_recovery"],
                "elapsed_sec": round(res["elapsed_sec"], 3),
                "mean_consensus": round(res["mean_consensus"], 4),
                "temp_before_c": temp_before,
                "temp_after_c": temp_after,
            }
            runs.append(rec)
            all_runs.append(rec)
            print(
                f"[{param} seed={seed}] {rec['recovered_coeffs']}/{rec['total_coeffs']} "
                f"acc={rec['accuracy']:.4f} exact={rec['exact_recovery']} "
                f"probes={rec['total_probes']} cons={rec['mean_consensus']:.3f} "
                f"time={rec['elapsed_sec']}s temp={temp_before}->{temp_after}C",
                flush=True,
            )

        n = len(runs)
        exact_cnt = sum(1 for r in runs if r["exact_recovery"])
        fail_cnt = n - exact_cnt
        by_param[param] = {
            "num_keys": n,
            "seeds": seeds,
            "dim": runs[0]["dim"],
            "k": runs[0]["k"],
            "exact_key_recovery_count": exact_cnt,
            "exact_key_recovery_rate": round(exact_cnt / n, 4),
            "failure_count": fail_cnt,
            "failure_rate": round(fail_cnt / n, 4),
            "mean_coeff_accuracy": round(sum(r["accuracy"] for r in runs) / n, 6),
            "min_coeff_accuracy": round(min(r["accuracy"] for r in runs), 6),
            "max_coeff_accuracy": round(max(r["accuracy"] for r in runs), 6),
            "mean_total_probes": round(sum(r["total_probes"] for r in runs) / n, 1),
            "mean_consensus": round(sum(r["mean_consensus"] for r in runs) / n, 4),
            "mean_elapsed_sec": round(sum(r["elapsed_sec"] for r in runs) / n, 2),
            "runs": runs,
        }

    blind_payload = {
        "standard": "FIPS 203 (ML-KEM, N=256, Q=3329, ZETA=17)",
        "threat_model": "Strictly blind VictimDevice physical _rdtsc timing oracle (zero secret access in solver)",
        "summary_by_param": by_param,
        "all_runs": all_runs,
    }
    OUT_BLIND.write_text(json.dumps(blind_payload, indent=2) + "\n")
    print(f"Saved -> {OUT_BLIND}")

    dudect_data = None
    if DUDECT_1M_PATH.exists():
        dudect_data = json.loads(DUDECT_1M_PATH.read_text())

    report_payload = {
        "standard": "FIPS 203 (ML-KEM)",
        "blind_side_channel_attack": by_param,
        "dudect_1m_full_decapsulation": dudect_data,
    }
    OUT_REPORT.write_text(json.dumps(report_payload, indent=2) + "\n")
    print(f"Saved -> {OUT_REPORT}")


if __name__ == "__main__":
    main()

