# Hybrid Quantum-BKZ, Blind FIPS 203 ML-KEM Side-Channel Suite & FTQC Resource Audit

End-to-end Post-Quantum Cryptography (PQC) research suite in **pure Rust + `rayon` + PyO3** (`lattice-rs`, `leaky-mlkem`) and **Qiskit + IBM Quantum (`ibm_marrakesh`)**, targeting **full NIST FIPS 203 ML-KEM** (`N = 256, Q = 3329, ZETA = 17`; `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024`), hybrid classical-quantum small-block BKZ reduction, and realistic FTQC/qRAM security modeling.

![System Architecture](assets/fig0_architecture_pipeline.png)

---

## Scope, Experimental Ethics & Threat-Model Calibration

To separate real cryptographic findings from overstated quantum/toy claims:

| Audit Area | Honest Scope & Technical Reality in This Repository |
| :--- | :--- |
| **Part 1 — Pure-Rust Lattice Engine** | Zero `fpylll`/SageMath in the solver core (`lattice-rs`). Double-reorthogonalized MGS (`f64`), exact `i128` norms, LLL, Schnorr-Euchner BKZ, and `rayon` 2-List Gauss Sieve. `fpylll` is strictly used as an external verification baseline (`d = 40..55` SVP & `dim = 45` Kannan LWE). |
| **Part 2 — Live IBM QPU Oracle** | Executed on `ibm_marrakesh` (`beta = 4, 6`, Job ID `dcb6fjq47qes73bm7qpg`, `1,024` shots) strictly as a **small-block Hybrid Quantum-BKZ oracle proof-of-concept**. Current NISQ QAOA circuits at `beta = 4, 6` do **not** threaten production FIPS 203 ML-KEM parameters (`beta >= 406`). |
| **Part 3 — Blind FIPS 203 Side-Channel** | Full stack-allocated NIST FIPS 203 `ML-KEM-512`, `ML-KEM-768`, and `ML-KEM-1024` (`mlkem_keygen`, `mlkem_encap`, `mlkem_decap`, plus an intentionally non-constant-time `mlkem_decap_leaky`). Secret keys stay isolated inside `VictimDevice`; the Stage 2 Block-RANSAC solver receives **zero secret material** and only noisy physical `_rdtsc` timings, tested across unseen keys with explicit failure rates reported. |
| **Part 3 — Constant-Time Mitigation** | Verified via **1,000,000 samples/class** (2M decapsulations/implementation) Dudect Welch's $t$-test over **full FIPS 203 `ML-KEM-512` decapsulation**: `mlkem_decap_leaky` (`|t| = 4130.37` FAIL) vs branchless division-free `ct_mlkem_decap` (`|t| = 0.709 < 4.5` PASS). |
| **Part 4 — NIST `MAXDEPTH` Audit** | Analytical **Circuit-QROM** vs **Tree-qRAM** resource scaling under NIST `MAXDEPTH` $\in \{2^{40}, 2^{64}, 2^{96}\}$ is presented strictly as **preliminary modeling guidance** under stated FTQC assumptions — not established physical hardware laws or executed attacks. |

---

## Real-World Applications

1. **Automated Full-Decapsulation Constant-Time CI/CD Gating for PQC Libraries (`dudect.rs`):**
   - Branchless arithmetic in NTT alone is insufficient if validation, compression, or FO re-encryption branches leak during full decapsulation. Running full FIPS 203 decapsulation through our interleaved Dudect Welch's $t$-test (`_mm_lfence` + `_rdtsc`, `1,000,000` samples/class) catches timing regressions (`|t| = 4130.37`) while validating constant-time patches (`|t| = 0.709 < 4.5`).
2. **Blind Physical Side-Channel Tolerance Quantification (`blind_attack.rs` + `VictimDevice`):**
   - Models real-world noisy microarchitectural/EM timing measurements (including thermal throttling jitter up to `98°C`) where textbook linear algebra collapses on outliers, measuring exact full-key recovery probabilities and failure rates across FIPS 203 `ML-KEM-512/768/1024`.
3. **PQC Migration Threat Modeling Beyond Asymptotic "Free-qRAM" (`mlkem_resource_audit.py`):**
   - Clarifies for security architects how explicit fault-tolerant QROM gate counts and surface-code physical-qubit requirements shift cost comparisons between Classical BDGL sieving and quantum sieving under NIST depth constraints.

---

## Verified Experimental Results

### Part 1 — Pure-Rust Lattice Engine ([`crates/lattice-rs/src/lib.rs`](crates/lattice-rs/src/lib.rs))
- **Zero `fpylll` in core:** Native Rust LLL, BKZ with Schnorr-Euchner enumeration, `rayon` 2-List Gauss Sieve, and `hybrid_bkz_step_with_oracle`.
- **SVP Challenge & Toy LWE ([`results/part1_lattice_rs_report.json`](results/part1_lattice_rs_report.json)):**
  - `d = 40..55` large-determinant SVP lattices match or outperform `fpylll 0.6.4` (`d = 55` Rust BKZ norm `3.7417`, `rhf = 1.01265` in `0.5772s`; `rayon` Gauss Sieve `3.7417` in `0.0289s`).
  - `dim = 45` (`n=18, m=26, q=251`) Kannan-embedded Toy LWE recovers the exact secret vector in **`0.5124s`**.

![Part 1 Pure-Rust vs fpylll Benchmarks](assets/fig1_part1_rust_vs_fpylll.png)

### Part 2 — Small-Block Hybrid Quantum-BKZ Oracle PoC ([`python/quantum_svp_oracle.py`](python/quantum_svp_oracle.py))
- Exact zero-excluding Ising Hamiltonian $\mathbf{x}^T G_{\text{proj}} \mathbf{x} + P \prod_j (I + Z_{2j} Z_{2j+1})/2$, `beta = 3` Grover amplitude amplification (`0.1875 -> 0.9492`), and coupler dynamic-range audit across $K \in \{1, 3, 7\}$ (`6.91 -> 8.91 -> 10.91` DAC bits) ([`results/part2_quantum_svp_sim.json`](results/part2_quantum_svp_sim.json)).
- **Live IBM QPU Proof-of-Concept (`ibm_marrakesh`, Job `dcb6fjq47qes73bm7qpg`, `1,024` shots, `3s` QPU, `0.038077` RU)** ([`results/part2_ibm_qpu_svp.json`](results/part2_ibm_qpu_svp.json)):
  - **$\beta = 4$ (`8` qubits, `cz=197, depth=354`):** QPU sampled `[0, -1, -1, 0]` (`norm^2 = 21.0`, `nonzero_rate = 0.9014`) → Rust BKZ `||b*_0||`: `4.7958 -> 4.5826` (`accepted = 1`).
  - **$\beta = 6$ (`12` qubits, `cz=504, depth=575`):** QPU sampled `[0, 0, 0, -1, 1, 0]` (`norm^2 = 31.0`, `nonzero_rate = 0.9775`) → Rust BKZ `||b*_0||`: `6.0000 -> 5.5678` (`accepted = 1`).

![Part 2 Live IBM QPU Hybrid BKZ & Coupler Audit](assets/fig2_part2_quantum_svp_qpu.png)

### Part 3 — Full FIPS 203 Blind Side-Channel Recovery & 1M Full-Decap Dudect ([`crates/leaky-mlkem`](crates/leaky-mlkem/src/lib.rs))
- **FIPS 203 Spec Fidelity (`N=256, Q=3329, ZETA=17`):** Verified byte sizes (`800/1632/768`, `1184/2400/1088`, `1568/3168/1568`), exact Barrett/Montgomery arithmetic (`V=20159, N_INV=3303`), Algorithm 9/10 NTT/INTT & Algorithm 11 `poly_basemul`, Shake128/Shake256/SHA3 FO transform, and division-free constant-time compression (`ct_div_q`).
- **Blind Physical Timing Attack Across Unseen Keys ([`results/part3_fips203_blind_attack.json`](results/part3_fips203_blind_attack.json)):**
  - Stage 1 queries `&VictimDevice` with negated-basis probes measured solely by hardware `_rdtsc` around an intentional early-abort validation timing flaw (`mlkem_decap_leaky`).
  - Stage 2 solves purely from noisy cycle traces using Block-RANSAC consensus (`BLOCK_SIZE=10`, `RANSAC_TRIALS=80`) with **zero access to `sk`**:

| FIPS 203 Scheme | Dim ($k \times 256$) | Unseen Keys | Exact Key Recovery | Full-Key Failure Rate | Mean Coeff Accuracy | Mean Probes | Mean Consensus | Mean Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-KEM-512** | `512` (`k=2`) | `5` (`101..505`) | **`5/5` (`100.0%`)** | `0.0%` | `100.00%` | `73,920` | `0.7977` | `14.55s` |
| **ML-KEM-768** | `768` (`k=3`) | `3` (`101..303`) | **`3/3` (`100.0%`)** | `0.0%` | `100.00%` | `107,492` | `0.7857` | `25.18s` |
| **ML-KEM-1024** | `1024` (`k=4`) | `3` (`101..303`) | **`2/3` (`66.7%`)** | **`33.3%`** (`1016/1024` on `seed=101`) | `99.74%` | `164,575` | `0.7042` | `100.21s` |

- **1,000,000-Sample/Class Full-Decapsulation Dudect Audit ([`results/part3_fips203_dudect_1m.json`](results/part3_fips203_dudect_1m.json)):**
  - `mlkem_decap_leaky` (unpatched FIPS 203 `ML-KEM-512`): **`|t| = 4130.37`** (cropped), **`|t| = 2198.60`** (uncropped), mean `255,065` vs `158,507` cycles → **`leak_detected = true` (FAIL)**.
  - `ct_mlkem_decap` (patched branchless FIPS 203 `ML-KEM-512`): **`|t| = 0.709`** (cropped), **`|t| = 1.223`** (uncropped), mean `146,898` vs `146,893` cycles → **`leak_detected = false`, `|t| < 4.5` (PASS)**.

![Part 3 FIPS 203 Blind Recovery & 1M Full-Decap Dudect](assets/fig3_part3_leaky_mlkem_dudect.png)

### Part 4 — Preliminary FTQC+qRAM & NIST `MAXDEPTH` Modeling Guidance ([`python/mlkem_resource_audit.py`](python/mlkem_resource_audit.py))
*Disclaimer: Analytical resource-estimation guidance only ([`results/part4_mlkem_showdown_matrix.json`](results/part4_mlkem_showdown_matrix.json)), not established physical hardware limits or executed attacks.*

| Scheme | Core-SVP $\beta$ (est/pub) | Classical BDGL (`0.292b`) | Free-qRAM Grover (`0.265b`) | Free-qRAM QRW (`0.257b`) | Batched Circuit-QROM ($D=2^{40} / 2^{64} / 2^{96}$) | Tree-qRAM PhysQ ($D=2^{64}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-KEM-512** | `406 / 406` | `2^118.55` | `2^107.59` | `2^104.34` | `2^198.91 / 2^174.91 / 2^142.91` | `2^105.67` |
| **ML-KEM-768** | `624 / 626` | `2^182.79` | `2^165.89` | `2^160.88` | `2^324.04 / 2^300.04 / 2^268.04` | `2^152.80` |
| **ML-KEM-1024** | `874 / 877` | `2^256.08` | `2^232.41` | `2^225.39` | `2^466.79 / 2^442.79 / 2^410.79` | `2^205.99` |

![Part 4 ML-KEM FTQC & qRAM Showdown Matrix](assets/fig4_part4_mlkem_showdown.png)

---

## Reproducibility

```bash
chmod +x reproduce_all.sh
# Default end-to-end suite (Rust tests, maturin PyO3 builds, Part 1 fpylll check, Part 2 --sim-only, Part 3 FIPS 203 smoke attack + 20k Dudect, Part 4 & figures):
./reproduce_all.sh

# Optional: include live IBM QPU execution (requires IBM Quantum credentials) and full 1M Dudect + 11-key blind sweep (~16 min):
./reproduce_all.sh --live-qpu --full-part3
```
