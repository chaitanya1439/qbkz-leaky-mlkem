#!/usr/bin/env bash
set -euo pipefail

LIVE_QPU=0
FULL_PART3=0
for arg in "$@"; do
  case "$arg" in
    --live-qpu) LIVE_QPU=1 ;;
    --full-part3) FULL_PART3=1 ;;
    *)
      echo "Usage: $0 [--live-qpu] [--full-part3]"
      exit 1
      ;;
  esac
done

export CARGO_BUILD_JOBS=1
export CARGO_NET_OFFLINE=true

echo "=== [1/6] Running Rust Unit & Crypto Suites (single-threaded for thermal safety) ==="
cargo test --offline --release -- --test-threads=1 \
  --skip test_blind_attack_all_params --skip test_dudect_100k

echo "=== [2/6] Building PyO3 Native Extensions into .venv ==="
.venv/bin/maturin develop --release -m crates/lattice-rs/Cargo.toml
.venv/bin/maturin develop --release -m crates/leaky-mlkem/Cargo.toml

echo "=== [3/6] Part 1: Pure-Rust Lattice Benchmarks & fpylll Baseline Verification ==="
.venv/bin/python benchmarks/part1_rust_vs_fpylll.py

echo "=== [4/6] Part 2: Hybrid Quantum-BKZ SVP Oracle (IBM QPU or Noisy Sim) ==="
if [[ "$LIVE_QPU" -eq 1 ]]; then
  echo "Running live IBM Quantum QPU execution (requires QISKIT_IBM_TOKEN / saved credentials)..."
  .venv/bin/python python/quantum_svp_oracle.py
else
  echo "Running Part 2 noisy simulator verification (pass --live-qpu to execute live IBM QPU job)..."
  .venv/bin/python python/quantum_svp_oracle.py --sim-only
fi

echo "=== [5/6] Part 3: FIPS 203 ML-KEM Blind Timing Attack & Full-Decapsulation Dudect ==="
.venv/bin/python - <<'PY'
import json
import leaky_mlkem

ntt = leaky_mlkem.ntt_test(42)
assert ntt["all_pass"], f"FIPS 203 NTT verification failed: {ntt}"
for scheme in ("ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"):
    kem = leaky_mlkem.kem_roundtrip(scheme, 42)
    assert kem["roundtrip_ok"] and kem["leaky_ok"], f"{scheme} roundtrip failed: {kem}"
print("FIPS 203 NTT & ML-KEM-512/768/1024 KEM roundtrips: PASS", flush=True)

print("Running strictly blind physical _rdtsc key recovery smoke check (ML-KEM-512, seed=101)...", flush=True)
att = leaky_mlkem.blind_attack_py("ML-KEM-512", 101)
print(json.dumps(att, indent=2), flush=True)
assert att["accuracy"] >= 0.99, f"Blind attack accuracy too low: {att}"

print("Running full-decapsulation Dudect smoke check (20,000 samples/class on ML-KEM-512)...", flush=True)
dud = leaky_mlkem.dudect_test_py("ML-KEM-512", 42, 20000)
print(json.dumps(dud, indent=2), flush=True)
assert dud["leaky_decap"]["leak_detected"], "Expected leak on mlkem_decap_leaky"
assert not dud["ct_decap"]["leak_detected"], f"Patched ct_mlkem_decap failed Dudect: {dud['ct_decap']}"
PY

if [[ "$FULL_PART3" -eq 1 ]]; then
  echo "Running full 1,000,000-sample Dudect & multi-seed blind recovery suite..."
  .venv/bin/python benchmarks/part3_fips203_dudect_1m.py
  .venv/bin/python benchmarks/part3_fips203_blind.py
fi

echo "=== [6/6] Part 4: Realistic qRAM & NIST MAXDEPTH Preliminary Modeling + Figures ==="
.venv/bin/python python/mlkem_resource_audit.py
.venv/bin/python python/generate_figures.py

echo "=== Reproduction Suite Complete (Zero Errors) ==="
