# Hybrid Quantum-BKZ, Blind FIPS 203 ML-KEM Side-Channel Suite & FTQC Resource Audit

End-to-end Post-Quantum Cryptography (PQC) research suite in **pure Rust + `rayon` + PyO3** (`lattice-rs`, `leaky-mlkem`) and **Qiskit + IBM Quantum (`ibm_marrakesh`)**, targeting **full NIST FIPS 203 ML-KEM** (`N = 256, Q = 3329, ZETA = 17`; `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024`; Final August 2024 Standard), hybrid classical-quantum small-block BKZ reduction, and preliminary FTQC/qRAM cost modeling.

![System Architecture](assets/fig0_architecture_pipeline.png)

---

## Scope, Experimental Ethics & Threat-Model Calibration

To separate real cryptographic findings from overstated quantum or toy claims:

| Audit Area | Honest Scope & Technical Reality in This Repository |
| :--- | :--- |
| **Part 1 — Pure-Rust Lattice Engine** | Zero `fpylll`/SageMath in the solver core (`lattice-rs`). Double-reorthogonalized MGS (`f64`), exact `i128` norms, LLL, Schnorr-Euchner BKZ, and `rayon` 2-List Gauss Sieve. `fpylll` is used strictly as an external verification baseline (`d = 40..55` SVP & `dim = 45` Kannan LWE). |
| **Part 2 — Live QPU Block-Update PoC & Dynamic Sim Loop** | IBM `ibm_marrakesh` (`beta = 4, 6`, Job ID `dcb6fjq47qes73bm7qpg`, `1,024` shots) ran as a **Live QPU-assisted Rust BKZ block-update PoC (`max_windows=1`)** due to QPU circuit budget, alongside a true **5-window dynamic closed-loop statevector comparison** (`max_windows=0`) where Rust recomputes GSO and invokes QAOA dynamically per window. NISQ QAOA at `beta = 4, 6` does **not** threaten production ML-KEM (`beta >= 406`). |
| **Part 3 — FIPS 203 KATs & Blind Side-Channel Recovery** | Verified bit-exact against official **NIST ACVP FIPS 203 KAT** vectors across `ML-KEM-512/768/1024` (`KeyGen(d,z)`, `Encap(pk,m)`, `Decap`) and cross-checked against unmodified `PQClean`. Secret keys stay sealed inside `VictimDevice`; Stage 2 Block-RANSAC receives only noisy physical `_rdtsc` cycle timings (`0` secret access). Controlled ablations compare LLL, BKZ-14, Linear RANSAC, L2 LS, and Block-RANSAC across `0%..40%` outliers and 30 unseen keys with 95% Wilson CIs. |
| **Part 3 — Dudect & Unmodified Third-Party C Baselines** | Evaluated with **1,000,000 samples/class** Dudect Welch's $t$-test (`|t| < 4.5`, `"no leakage detected under tested conditions"` — statistical non-detection is not a formal constant-time machine-code proof) and audited against **unmodified** third-party `PQClean` (`ml-kem-512/clean`) and historical pre-KyberSlash `pq-crystals/kyber` (`fb06c68`). |
| **Part 4 — NIST `MAXDEPTH` Preliminary Modeling** | Explicit **Circuit-QROM** vs **Tree-qRAM** resource scaling (`log2_effective_T_count` + sensitivity analysis across `p_phys`, sieve list exponent, and QROM multiplier) under NIST `MAXDEPTH` $\in \{2^{40}, 2^{64}, 2^{96}\}$. NIST `MAXDEPTH` bounds are framed as non-compulsory preliminary scenario assumptions, not formal security thresholds or physical hardware limits. |

---

## Verified Experimental Results

### Part 1 — Pure-Rust Lattice Engine ([`crates/lattice-rs/src/lib.rs`](crates/lattice-rs/src/lib.rs))
- **Zero `fpylll` in core:** Native Rust LLL, BKZ with Schnorr-Euchner enumeration, `rayon` 2-List Gauss Sieve, and `hybrid_bkz_step_with_oracle`.
- **SVP Challenge & Toy LWE ([`results/part1_lattice_rs_report.json`](results/part1_lattice_rs_report.json)):**
  - `d = 40..55` large-determinant SVP lattices match or outperform `fpylll 0.6.4` (`d = 55` Rust BKZ norm `3.7417`, `rhf = 1.01265` in `0.5772s`; `rayon` Gauss Sieve `3.7417` in `0.0289s`).
  - `dim = 45` (`n=18, m=26, q=251`) Kannan-embedded Toy LWE recovers the exact secret vector in **`0.5124s`**.

![Part 1 Pure-Rust vs fpylll Benchmarks](assets/fig1_part1_rust_vs_fpylll.png)

### Part 2 — Live QPU Block-Update PoC & Multi-Window Closed-Loop Simulator ([`python/quantum_svp_oracle.py`](python/quantum_svp_oracle.py))
- Exact zero-excluding Ising Hamiltonian $\mathbf{x}^T G_{\text{proj}} \mathbf{x} + P \prod_j (I + Z_{2j} Z_{2j+1})/2$, `beta = 3` Grover amplitude amplification (`0.1875 -> 0.9492`), and coupler dynamic-range audit across $K \in \{1, 3, 7\}$ (`6.91 -> 8.91 -> 10.91` DAC bits) ([`results/part2_quantum_svp_sim.json`](results/part2_quantum_svp_sim.json)).
- **Live IBM QPU Block-Update PoC (`ibm_marrakesh`, `max_windows=1`, Job `dcb6fjq47qes73bm7qpg`, `1,024` shots, `3s` QPU, `0.038077` RU)** ([`results/part2_ibm_qpu_svp.json`](results/part2_ibm_qpu_svp.json)):
  - **$\beta = 4$ (`8` qubits, `cz=197, depth=354`):** QPU sampled `[0, -1, -1, 0]` (`norm^2 = 21.0`) → Rust BKZ `||b*_0||`: `4.7958 -> 4.5826` (`accepted = 1`).
  - **$\beta = 6$ (`12` qubits, `cz=504, depth=575`):** QPU sampled `[0, 0, 0, -1, 1, 0]` (`norm^2 = 31.0`) → Rust BKZ `||b*_0||`: `6.0000 -> 5.5678` (`accepted = 1`).
- **True 5-Window Closed-Loop Simulator Comparison (`dim = 8, beta = 4, max_windows = 0`, `LLL_TRAP_B6` initial `||b*_0|| = 6.00`):**
  - `classical_lll_only`: `6.0000` (trapped)
  - `random_ternary_sampling` (`1,024` shots/window): `6.0000` (`0` accepted updates)
  - `qaoa_statevector_closed_loop` (regenerating QAOA per Rust GSO window): **`5.5678`** (`1` accepted update, matching exact enumeration `5.5678`)

![Part 2 QPU PoC and Multi-Window Sim Comparison](assets/fig2_part2_quantum_svp_qpu.png)

### Part 3 — FIPS 203 ACVP KATs, Block-RANSAC Ablations, 30-Key CI & Third-Party Audit ([`crates/leaky-mlkem`](crates/leaky-mlkem/src/lib.rs))
- **Official NIST ACVP FIPS 203 KAT Verification ([`results/part3_nist_kat_verification.json`](results/part3_nist_kat_verification.json)):**
  - Explicit deterministic `mlkem_keygen_derand(d, z)` and `mlkem_encap_derand(pk, m)` + full `Decap` (including implicit rejection $J(z \parallel c) = \text{SHAKE256}(z \parallel c, 32)$, where KAT validation caught and corrected our initial domain-separated `SHA3-256` placeholder!) match NIST ACVP vectors **bit-for-bit across `ML-KEM-512` (`tc=1,76`), `ML-KEM-768` (`tc=26,86`), `ML-KEM-1024` (`tc=51,96`)** and cross-validate against unmodified `PQClean ML-KEM-512`.
- **Controlled Solver Ablations & Identical Real-Trace Evaluation ([`results/part3_ablation_report.json`](results/part3_ablation_report.json)):**
  - On **identical `_rdtsc` blind traces** collected from `ML-KEM-512` (`3` unseen keys, `hints_per_block=18`):
    - `least_squares_l2` (non-modular): **`0/3` exact** (`30.73%` coeff accuracy)
    - `standard_ransac_linalg` (exact modular Gaussian elim): **`0/3` exact** (`30.86%` coeff accuracy — small phase jitter explodes `A^-1 mod 3329`)
    - `single_lll` (single-shot Kannan-DBDD, all hints): **`0/3` exact** (`75.52%` coeff accuracy)
    - `single_bkz14` (single-shot BKZ-14, all hints): **`0/3` exact** (`76.76%` coeff accuracy)
    - **`block_ransac_lll`** & **`block_ransac_bkz8`**: **`3/3` exact (`100.00%` coeff accuracy)**
  - Across synthetic `0% -> 40%` burst-outlier sweeps (`n=10, m=18, sigma=4.0`), `single_lll` and `single_bkz14` collapse at `5%` (`5/12`) and `10%` (`2/12`), whereas Block-RANSAC sustains `12/12` (`5%`), `11/12` (`10%`), and outperforms across `burst_gaussian`, `laplace_burst` (`8/12`), and `uniform_jitter` (`8/12`).
- **30-Key Statistical Benchmark & Adaptive Retry Diagnosis ([`results/part3_multikey_ci.json`](results/part3_multikey_ci.json)):**
  - `ML-KEM-512` across `30` unseen keys (`seeds 1001..1030` with consensus-triggered adaptive blind retry): **`28/30` (`93.3%`) exact whole-key recovery**, **95% Wilson CI `[0.7868, 0.9815]`**, **`99.92%` mean coefficient accuracy** (`min = 98.44%`, mean `74,074` probes). Disabling adaptive blind retry (`cons < 0.54`) drops exact recovery on the same `30` keys to `14/30` (`46.7%`).
  - Original multi-param sweep ([`results/part3_fips203_blind_attack.json`](results/part3_fips203_blind_attack.json)): `ML-KEM-512` `5/5`, `ML-KEM-768` `3/3`, `ML-KEM-1024` `2/3` (`99.74%`). Re-testing the `ML-KEM-1024 seed=101` failure with full adaptive retry (`hints=18/24/28`) recovers **`1024/1024` (`100%` exact)**.
- **Full-Decapsulation Dudect, Assembly Audit & Unmodified Third-Party C Baselines ([`results/part3_third_party_report.json`](results/part3_third_party_report.json), [`results/part3_dudect_env_metadata.json`](results/part3_dudect_env_metadata.json)):**
  - Audited on `Intel Core i5-8300H @ 2.30GHz` (`microcode 0xfa`, `powersave`, Linux `6.8.0`), `rustc 1.75.0` (`--release`), `gcc 13.3.0`, with `objdump -d` confirming `0` `div`/`idiv` instructions inside compiled `ct_mlkem_decap`.
  - **Rust 1M/class (`ML-KEM-512`):** `mlkem_decap_leaky` **`|t| = 4130.37`** (leak detected) vs branchless `ct_mlkem_decap` **`|t| = 0.709 < 4.5`** — *no leakage detected under tested conditions*.
  - **Unmodified Third-Party `PQClean` (`ml-kem-512/clean`, commit `0586a824`, `-O2`, 200k/class):** `|t| = 0.353 < 4.5`, interleaved `v_half_delta = 26.0` cycles, `0` `idiv` instructions — *no leakage detected under tested conditions* (`0%` blind key signal).
  - **Unmodified Historical `pq-crystals/kyber512` `ref` (pre-KyberSlash commit `fb06c68`, `-O2` & `-O0`, 200k/class):** `|t| = 0.680` (`-O2`) / `|t| = 1.465` (`-O0`), `0` `idiv` instructions — `gcc 13.3` on `x86_64` lowered source-level `/ KYBER_Q` into `imul` multiplication on this host.

![Part 3 FIPS 203 Ablations, 30-Key CI & Third-Party Dudect](assets/fig3_part3_leaky_mlkem_dudect.png)

### Part 4 — Preliminary FTQC+qRAM & NIST `MAXDEPTH` Modeling Guidance ([`python/mlkem_resource_audit.py`](python/mlkem_resource_audit.py))
*Disclaimer: Analytical resource-estimation scenarios ([`results/part4_mlkem_showdown_matrix.json`](results/part4_mlkem_showdown_matrix.json)), where NIST `MAXDEPTH` bounds (`2^40, 2^64, 2^96`) are non-compulsory scenario parameters and `log2_effective_T_count` measures depth-penalized T-gates (not executed attacks or physical hardware limits).*

| Scheme | Core-SVP $\beta$ (est/pub) | Classical BDGL (`0.292b`) | Free-qRAM Grover (`0.265b`) | Free-qRAM QRW (`0.257b`) | Batched Circuit-QROM `log2_effective_T_count` ($D=2^{40} / 2^{64} / 2^{96}$) | Tree-qRAM PhysQ ($D=2^{64}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-KEM-512** | `406 / 406` | `2^118.55` | `2^107.59` | `2^104.34` | `2^198.91 / 2^174.91 / 2^142.91` | `2^105.67` |
| **ML-KEM-768** | `624 / 626` | `2^182.79` | `2^165.89` | `2^160.88` | `2^324.04 / 2^300.04 / 2^268.04` | `2^152.80` |
| **ML-KEM-1024** | `874 / 877` | `2^256.08` | `2^232.41` | `2^225.39` | `2^466.79 / 2^442.79 / 2^410.79` | `2^205.99` |

Sensitivity analysis (`ML-KEM-768`, $D = 2^{64}$): varying `p_phys` ($10^{-3} \to 10^{-4}$) halves surface-code distance ($185 \to 93$, reducing physical qubits `2^82.95 -> 2^80.97` without reducing T-count `2^300.04`); varying sieve list exponent ($0.2075 \to 0.23$) shifts effective cost `2^300.04 -> 2^321.17`; varying QROM T-gate factor ($16\times \to 64\times$) shifts `2^300.04 -> 2^304.04`. Across all tested scenarios, Classical BDGL remains lower cost than depth-constrained Circuit-QROM.

![Part 4 ML-KEM FTQC & qRAM Showdown Matrix](assets/fig4_part4_mlkem_showdown.png)

---

## Reproducibility

```bash
chmod +x reproduce_all.sh
# Default end-to-end suite (Rust tests, maturin builds, NIST ACVP KATs, Part 1 fpylll check, Part 2 multi-window sim, Part 3 smoke + Dudect + env metadata, Part 4 & figures):
./reproduce_all.sh

# Optional: include live IBM QPU PoC and full heavy Part 3 benchmarks (1M Dudect, unmodified PQClean/Kyber audit, 0-40% ablations, 30-key CI):
./reproduce_all.sh --live-qpu --full-part3
```
