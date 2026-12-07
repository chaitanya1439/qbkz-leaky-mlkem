#!/usr/bin/env python3
"""
Part 3 Full-Decapsulation Dudect Benchmark (1,000,000 samples/class)
Runs Welch's t-test over full FIPS 203 ML-KEM-512 decapsulation comparing
mlkem_decap_leaky vs branchless ct_mlkem_decap.
"""
import json
import os
import pathlib
import time
import leaky_mlkem

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "part3_fips203_dudect_1m.json"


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
    print("Thermal cooldown (10s) before 1M-sample Dudect benchmark...")
    time.sleep(10)
    temp_before = read_cpu_temp_c()
    print(f"CPU package temp before: {temp_before} C")

    t0 = time.time()
    res = leaky_mlkem.dudect_test_py("ML-KEM-512", 42, 1_000_000)
    elapsed = time.time() - t0
    temp_after = read_cpu_temp_c()

    payload = {
        "parameter_set": "ML-KEM-512",
        "seed": 42,
        "samples_per_class": 1_000_000,
        "elapsed_sec": round(elapsed, 3),
        "temp_before_c": temp_before,
        "temp_after_c": temp_after,
        "leaky_decap": res["leaky_decap"],
        "ct_decap": res["ct_decap"],
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()

