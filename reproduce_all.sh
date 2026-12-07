#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo "=== [1/5] Cargo Release Unit Tests (lattice-rs + leaky-mlkem) ==="
cargo test --offline --release

echo "=== [2/5] PyO3 Extension Build (maturin develop --release) ==="
CARGO_NET_OFFLINE=true .venv/bin/maturin develop --release -m crates/lattice-rs/Cargo.toml
CARGO_NET_OFFLINE=true .venv/bin/maturin develop --release -m crates/leaky-mlkem/Cargo.toml

echo "=== [3/5] Part 1: Pure-Rust LLL/BKZ/rayon-Sieve vs fpylll (d=40..55 + LWE) ==="
.venv/bin/python benchmarks/part1_rust_vs_fpylll.py

echo "=== [4/5] Part 2 & Part 4: Quantum SVP (--sim-only) & ML-KEM Showdown Matrix ==="
.venv/bin/python python/quantum_svp_oracle.py --sim-only
.venv/bin/python python/mlkem_resource_audit.py

echo "=== [5/5] Part 3 Verification (Toy ML-KEM, 15%-outlier RANSAC-DBDD, Dudect 1M) & Live QPU Integrity ==="
.venv/bin/python - <<'PY'
import json, leaky_mlkem
ml = leaky_mlkem.verify_toy_mlkem()
assert ml["all_ok"], ml
att = leaky_mlkem.run_noisy_hint_attack(corrupt_rate=0.15, seed=42)
assert att["naive_accuracy"] < 0.25 and att["ransac_exact_recovered"] is True, att
dud = leaky_mlkem.run_dudect(samples_per_class=1000000)
assert dud["leaky_ntt_leak_detected"] and dud["ct_ntt_leak_free"], dud
with open("results/part3_leaky_mlkem_report.json", "w") as f:
    json.dump({"toy_mlkem": ml, "noisy_hint_attack": att, "dudect_1m": dud}, f, indent=2)
print("Part 3 PASS:", {"toy_mlkem": ml["all_ok"], "naive_acc": att["naive_accuracy"], "ransac_acc": att["ransac_accuracy"], "leaky_t": round(dud["leaky_ntt_t_stat"], 2), "ct_t": round(dud["ct_ntt_t_stat"], 2)})

qpu = json.load(open("results/part2_ibm_qpu_svp.json"))
assert qpu["job_id"] == "dcb6fjq47qes73bm7qpg" and qpu["backend"] == "ibm_marrakesh"
assert qpu["hybrid_rust_bkz_qpu_beta4"]["accepted_updates"] == 1
assert qpu["hybrid_rust_bkz_qpu_beta4"]["final_b0_norm"] < qpu["hybrid_rust_bkz_qpu_beta4"]["initial_b0_norm"]
assert qpu["hybrid_rust_bkz_qpu_beta6"]["accepted_updates"] == 1
assert qpu["hybrid_rust_bkz_qpu_beta6"]["final_b0_norm"] < qpu["hybrid_rust_bkz_qpu_beta6"]["initial_b0_norm"]
print("Live QPU Integrity PASS:", qpu["job_id"], "beta4", qpu["hybrid_rust_bkz_qpu_beta4"]["initial_b0_norm"], "->", qpu["hybrid_rust_bkz_qpu_beta4"]["final_b0_norm"], "| beta6", qpu["hybrid_rust_bkz_qpu_beta6"]["initial_b0_norm"], "->", qpu["hybrid_rust_bkz_qpu_beta6"]["final_b0_norm"])
PY

echo "=== [6/6] Regenerate Publication Figures in assets/ ==="
.venv/bin/python python/generate_figures.py
echo "ALL PQC LATTICE SUITE CHECKS PASSED."

