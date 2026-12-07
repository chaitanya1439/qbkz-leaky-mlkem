# Hybrid Quantum-BKZ & Leaky-ML-KEM Cryptanalysis Suite

End-to-end Post-Quantum Cryptography (PQC) attack, side-channel hardening, and realistic fault-tolerant quantum resource auditing suite targeting Module-LWE (`ML-KEM`, NIST FIPS 203) in **pure Rust + `rayon` + PyO3** (`lattice-rs`, `leaky-mlkem`) and **Qiskit + Live IBM Quantum (`ibm_marrakesh`)**.

![System Architecture](assets/fig0_architecture_pipeline.png)

---

## Real-World Applications

1. **Automated Constant-Time CI/CD Gating for PQC Libraries (`leaky-mlkem` + Dudect):**
   - Production TLS 1.3 stacks (`ML-KEM-768`), VPN key exchanges, SSH (`mlkem768x25519`), and hardware security module (HSM) / TPM firmware must guarantee zero secret-dependent timing branches in Number Theoretic Transforms (NTT).
   - Our branchless Barrett arithmetic (`ct_ntt`) + `1,000,000`-sample/class Dudect Welch's $t$-test (`_mm_lfence` + `_rdtsc`) provides an automated regression gate detecting leaky code (`|t| = 3561.03`) vs verified constant-time code (`|t| = 1.29 < 4.5`) before release.

2. **Physical Side-Channel & Fault-Noise Resilience Auditing (`RANSAC-DBDD`):**
   - Real-world EM, power-trace, and Flush+Reload cache measurements on smartcards and microcontrollers routinely suffer `10–25%` hint misclassification errors, breaking textbook Kannan/DBDD key recovery (`0.0%` naive accuracy).
   - Combining lattice consensus outlier filtering (**Block-RANSAC**) with Rust BKZ reduction proves whether noisy partial leakage (`18.95%` corrupted outliers) still allows `100%` (`128/128`) recovery of secret Module-LWE coefficients — helping hardware teams quantify leakage thresholds accurately.

3. **Enterprise & Government PQC Threat Modeling Under Real FTQC Constraints (`mlkem_resource_audit.py`):**
   - Security architects planning NIST FIPS 203 migration often confuse asymptotic `"free-qRAM"` quantum exponents (`2^{0.257 beta}` / `2^{0.265 beta}`) with realistic fault-tolerant hardware requirements.
   - Modeling **Circuit-QROM** ($O(M)$ Clifford+$T$ lookup gates) and **Bucket-Brigade Tree-qRAM** ($O(M)$ physical routing qubits + surface code distance $d_{\text{sc}}$) under **NIST `MAXDEPTH` ($2^{40}, 2^{64}, 2^{96}$)** gives CISOs concrete physical-qubit and T-count bounds demonstrating why Classical BDGL sieving remains faster across all ML-KEM parameter sets.

4. **Hybrid Classical–Quantum Optimization & Compiler Benchmarking (`lattice-rs` ↔ Qiskit):**
   - Provides a clean, zero-`fpylll` Rust lattice engine (`PyO3`-scriptable) to benchmark QAOA/Ising coupler dynamic-range bottlenecks (`K = 1, 3, 7`) and measure whether NISQ/early-FTQC hardware can strictly break local LLL-0.99 minima via live `ibm_marrakesh` QPU shots.

---

## Verified Technical Deliverables

### Part 1 — Pure-Rust Lattice Engine ([`crates/lattice-rs/src/lib.rs`](crates/lattice-rs/src/lib.rs))
- Zero `fpylll`/SageMath in the core solver (`fpylll 0.6.4` used only as external unit-test baseline in [`benchmarks/part1_rust_vs_fpylll.py`](benchmarks/part1_rust_vs_fpylll.py)).
- Lazy-watermark Modified Gram-Schmidt (`f64`, double re-orthogonalization pass) + exact `i128` norms/dots, rank-preserving LLL, BKZ with Schnorr-Euchner projected SVP enumeration (`se_enum_svp`), `rayon`-parallelized 2-List Gauss Sieve, and `hybrid_bkz_step_with_oracle`.
- Solves `d = 40..55` large-determinant SVP Challenge lattices (matching/beating `fpylll` down to `rhf = 1.01265`) and cracks a `dim = 45` (`n=18, m=26, q=251`) Toy LWE instance via Kannan embedding in **`0.491s`** ([`results/part1_lattice_rs_report.json`](results/part1_lattice_rs_report.json)).

![Part 1 Pure-Rust vs fpylll Benchmarks](assets/fig1_part1_rust_vs_fpylll.png)

### Part 2 — Quantum SVP Oracle & Live IBM QPU Loop ([`python/quantum_svp_oracle.py`](python/quantum_svp_oracle.py))
- Exact zero-excluding Ising Hamiltonian $\mathbf{x}^T G_{\text{proj}} \mathbf{x} + P \prod_j (I + Z_{2j} Z_{2j+1})/2$, `beta = 3` Grover amplitude amplification (`0.1875 -> 0.9492`), and $K \in \{1, 3, 7\}$ coupler dynamic-range explosion audit (`6.91 -> 8.91 -> 10.91` DAC bits).
- **Live IBM QPU Execution (`ibm_marrakesh`, Job ID `dcb6fjq47qes73bm7qpg`, `1,024` shots, `3s` QPU, `0.038077` RU)** ([`results/part2_ibm_qpu_svp.json`](results/part2_ibm_qpu_svp.json)):
  - **$\beta = 4$ (`8` qubits, `cz=197, depth=354`):** QPU recovered `[0, -1, -1, 0]` (`norm^2 = 21.0`) → Rust BKZ **`||b*_0||`: `4.7958 -> 4.5826` (`accepted = 1`)**.
  - **$\beta = 6$ (`12` qubits, `cz=504, depth=575`):** QPU recovered `[0, 0, 0, -1, 1, 0]` (`norm^2 = 31.0`) → Rust BKZ **`||b*_0||`: `6.0000 -> 5.5678` (`accepted = 1`)**.

![Part 2 Live IBM QPU Hybrid BKZ & Coupler Audit](assets/fig2_part2_quantum_svp_qpu.png)

### Part 3 — `leaky-mlkem` Attack & Dudect Constant-Time Proof ([`crates/leaky-mlkem/src/lib.rs`](crates/leaky-mlkem/src/lib.rs))
- Exact negacyclic $\mathbb{Z}_{3329}[X]/(X^{64}+1)$ NTT ($\psi = 33$, $\psi^{64} \equiv -1$) + KeyGen/Encap/Decap (`5/5` Rust unit tests pass).
- **`dim = 128` Noisy Hint-LWE (`512` hints, `97` corrupted outliers ~`18.95%`):** Naive Kannan-DBDD scores `0.0%`, while Rust Block-RANSAC + Kannan-DBDD recovers **`100.0%` (`128/128`)** (`81.05%` consensus).
- **Dudect (`1,000,000` samples/class):** `leaky_ntt` **`|t| = 2127.29`** (leakage detected) vs constant-time `ct_ntt` **`|t| = 0.92 < 4.5`** ([`results/part3_leaky_mlkem_report.json`](results/part3_leaky_mlkem_report.json)).

![Part 3 Leaky-ML-KEM Attack & Dudect Proof](assets/fig3_part3_leaky_mlkem_dudect.png)

### Part 4 — ML-KEM Showdown Matrix ([`python/mlkem_resource_audit.py`](python/mlkem_resource_audit.py))
- Primal-uSVP Core-SVP $\beta = 406, 624/626, 874/877$ across **ML-KEM-512 / 768 / 1024** ([`results/part4_mlkem_showdown_matrix.json`](results/part4_mlkem_showdown_matrix.json)): proves Batched Circuit-QROM (`2^174.91`, `2^300.04`, `2^442.79` at $D=2^{64}$) and Tree-qRAM physical qubit requirements (`2^105.67`, `2^152.80`, `2^205.99`) eliminate free-qRAM speedups relative to Classical BDGL (`2^118.55`, `2^182.79`, `2^256.08`) under NIST `MAXDEPTH` $\in \{2^{40}, 2^{64}, 2^{96}\}$.

![Part 4 ML-KEM FTQC & qRAM Showdown Matrix](assets/fig4_part4_mlkem_showdown.png)

---

## Reproducibility

```bash
chmod +x reproduce_all.sh
./reproduce_all.sh
```
Verified end-to-end exit `0` (`3m 41s`): Rust unit tests, PyO3 `maturin` builds, Part 1 `d=40..55` SVP & LWE benchmarks, Part 2 `--sim-only`, Part 4 Showdown Matrix, Part 3 `1,000,000`-sample Dudect & `dim=128` RANSAC-DBDD, and live QPU integrity checks.
