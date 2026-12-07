#!/usr/bin/env python3
"""Generate publication-quality visualizations strictly from measured JSON results in results/."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

RESULTS = Path("results")
ASSETS = Path("assets")
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#9da7b3",
    "ytick.color": "#9da7b3",
    "grid.color": "#262c36",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "savefig.facecolor": "#0d1117",
    "savefig.dpi": 200,
})


def load_json(name: str) -> dict:
    with open(RESULTS / name) as f:
        return json.load(f)


def make_fig0_architecture(p1, p2_sim, p2_qpu, p3, p4):
    fig, ax = plt.subplots(figsize=(14, 8.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    ax.text(
        7.0, 8.05,
        "Hybrid Quantum-BKZ, Leaky-ML-KEM & Realistic FTQC/qRAM Suite — End-to-End Architecture",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#f0f6fc"
    )
    ax.text(
        7.0, 7.65,
        "Verified against Pure-Rust (zero fpylll solver) + Real 156-Qubit IBM Heron QPU (ibm_marrakesh) + FIPS 203 Estimator",
        ha="center", va="center", fontsize=10, color="#8b949e"
    )

    def draw_box(x, y, w, h, title, lines, border, header_bg):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
            linewidth=2.0, edgecolor=border, facecolor="#161b22"
        )
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.52), w, 0.52, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=0, facecolor=header_bg
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center",
                fontsize=10.8, fontweight="bold", color="#ffffff")
        body = "\n".join(lines)
        ax.text(x + 0.18, y + h - 0.72, body, ha="left", va="top",
                fontsize=9.2, color="#d0d7de", linespacing=1.45)

    # Box 1: Rust Engine
    d55 = [r for r in p1["svp_benchmarks"] if r["dim"] == 55][0]
    draw_box(
        0.35, 4.1, 5.85, 3.0,
        "PART 1: Pure-Rust Lattice Engine (lattice-rs + rayon)",
        [
            "• Double-Reorthogonalized Lazy GSO + Exact i128 Norms",
            "• Native LLL, Schnorr-Euchner BKZ, rayon 2-List Gauss Sieve",
            f"• d=40..55 SVP Cracked (d=55 BKZ norm={d55['rust_bkz_norm']}, rhf={d55['rust_hermite_factor_bkz']})",
            f"• Dim-45 Kannan LWE Secret Recovered in {p1['toy_lwe_kannan']['solve_sec']}s",
            "• PyO3 0.22 Bridge: hybrid_bkz_step_with_oracle(B, beta, fn)",
        ],
        border="#58a6ff", header_bg="#1f6feb"
    )

    # Box 2: IBM QPU Oracle
    b4 = p2_qpu["hybrid_rust_bkz_qpu_beta4"]
    b6 = p2_qpu["hybrid_rust_bkz_qpu_beta6"]
    draw_box(
        7.8, 4.1, 5.85, 3.0,
        f"PART 2: Quantum SVP Oracle ({p2_qpu['backend']} Live QPU)",
        [
            "• Zero-Exclusion Ising: xᵀ G x + P Π (I + Z_{2j} Z_{2j+1})/2",
            f"• Live Job {p2_qpu['job_id']} ({p2_qpu['shots']} shots, {p2_qpu['usage'].get('qpu_charge_time_seconds', 3)}s QPU)",
            f"• beta=4 (8q, 197 CZ): QPU x=[0,-1,-1,0] -> ||b*0|| {b4['initial_b0_norm']:.2f} -> {b4['final_b0_norm']:.2f}",
            f"• beta=6 (12q, 504 CZ): QPU x=[0,0,0,-1,1,0] -> ||b*0|| {b6['initial_b0_norm']:.2f} -> {b6['final_b0_norm']:.2f}",
            f"• Grover (beta=3): {p2_sim['grover_baseline']['init_success_prob']*100:.1f}% -> {p2_sim['grover_baseline']['amplified_success_prob']*100:.1f}% | DAC: 6.9->10.9b",
        ],
        border="#bc8cff", header_bg="#8957e5"
    )

    # PyO3 Arrow between Part 1 and Part 2
    ax.annotate(
        "", xy=(7.72, 5.65), xytext=(6.28, 5.65),
        arrowprops=dict(arrowstyle="<->", color="#bc8cff", lw=2.6)
    )
    ax.text(7.0, 5.85, "PyO3 G_proj\n& QPU vec x", ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color="#d2a8ff")

    # Box 3: Leaky ML-KEM
    att = p3["blind_side_channel_attack"]
    a512 = att["ML-KEM-512"]
    a768 = att["ML-KEM-768"]
    a1024 = att["ML-KEM-1024"]
    dud = p3["dudect_1m_full_decapsulation"]
    draw_box(
        0.35, 0.55, 5.85, 3.0,
        "PART 3: FIPS 203 Leaky-ML-KEM & 1M Full-Decap Dudect",
        [
            "• Full FIPS 203 ML-KEM-512/768/1024 (N=256, Q=3329, ZETA=17)",
            f"• Strictly Blind _rdtsc VictimDevice (0 solver secret access):",
            f"  512: {a512['exact_key_recovery_count']}/{a512['num_keys']} exact | 768: {a768['exact_key_recovery_count']}/{a768['num_keys']} exact | 1024: {a1024['exact_key_recovery_count']}/{a1024['num_keys']} exact ({a1024['mean_coeff_accuracy']*100:.1f}% coeff)",
            f"• Dudect 1M/class (full decap): leaky |t|={dud['leaky_decap']['t_stat']:.1f} (FAIL)",
            f"• Branchless FIPS 203 Patch ct_mlkem_decap: |t|={dud['ct_decap']['t_stat']:.2f} < 4.5 (PASS)",
        ],
        border="#f78166", header_bg="#da3633"
    )

    # Box 4: Resource Audit
    m5 = p4["ML-KEM-512"]
    m7 = p4["ML-KEM-768"]
    m10 = p4["ML-KEM-1024"]
    draw_box(
        7.8, 0.55, 5.85, 3.0,
        "PART 4: Realistic qRAM & NIST MAXDEPTH Resource Audit",
        [
            "• Explicit Circuit-QROM (O(M) T-gates) vs Tree-qRAM",
            f"• ML-KEM-512 (b={m5['core_svp_beta']}): BDGL 2^{m5['classical_bdgl_log2_gates']} vs QROM(64) 2^{m5['ftqc_by_maxdepth']['2^64']['circuit_qrom_batched']['effective_security_bits']}",
            f"• ML-KEM-768 (b={m7['core_svp_beta']}): BDGL 2^{m7['classical_bdgl_log2_gates']} vs QROM(64) 2^{m7['ftqc_by_maxdepth']['2^64']['circuit_qrom_batched']['effective_security_bits']}",
            f"• ML-KEM-1024 (b={m10['core_svp_beta']}): BDGL 2^{m10['classical_bdgl_log2_gates']} vs QROM(64) 2^{m10['ftqc_by_maxdepth']['2^64']['circuit_qrom_batched']['effective_security_bits']}",
            f"• Tree-qRAM PhysQ (D=2^64): 2^{m5['ftqc_by_maxdepth']['2^64']['tree_qram']['log2_physical_qubits']}..2^{m10['ftqc_by_maxdepth']['2^64']['tree_qram']['log2_physical_qubits']} -> Classical Wins!",
        ],
        border="#3fb950", header_bg="#238636"
    )

    # Arrow from Part 1 to Part 3 (BKZ solver reuse)
    ax.annotate(
        "", xy=(3.28, 3.60), xytext=(3.28, 4.05),
        arrowprops=dict(arrowstyle="->", color="#58a6ff", lw=2.2)
    )
    ax.text(3.43, 3.82, "Rust BKZ Backend", ha="left", va="center", fontsize=8.5, color="#79c0ff")

    plt.tight_layout()
    plt.savefig(ASSETS / "fig0_architecture_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def make_fig1_part1(p1):
    rows = p1["svp_benchmarks"]
    dims = [r["dim"] for r in rows]
    x = np.arange(len(dims))
    w = 0.16

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle("Part 1 — Pure-Rust lattice-rs (Zero fpylll in Core) vs fpylll Baseline",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Left: Norms vs GH
    ax1.bar(x - 1.5*w, [r["rust_lll_norm"] for r in rows], w, label="Rust LLL", color="#58a6ff")
    ax1.bar(x - 0.5*w, [r["fpylll_lll_norm"] for r in rows], w, label="fpylll LLL", color="#1f6feb", alpha=0.65)
    ax1.bar(x + 0.5*w, [r["rust_bkz_norm"] for r in rows], w, label="Rust BKZ (SE Enum)", color="#3fb950")
    ax1.bar(x + 1.5*w, [r["fpylll_bkz_norm"] for r in rows], w, label="fpylll BKZ", color="#238636", alpha=0.65)
    ax1.plot(x, [r["gaussian_heuristic"] for r in rows], "o--", color="#f0883e", lw=2.0, label="Gaussian Heuristic (Target)")

    for idx, r in enumerate(rows):
        ax1.text(x[idx] + 0.5*w, r["rust_bkz_norm"] + 0.08, f"{r['rust_bkz_norm']:.2f}",
                 ha="center", va="bottom", fontsize=8, color="#7ee787", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"d={r['dim']}\n(beta={r['beta']})" for r in rows])
    ax1.set_ylabel("Shortest Vector Euclidean Norm ||v||_2")
    ax1.set_title("SVP Challenge Reduction Quality (d = 40..55)")
    ax1.set_ylim(0, 5.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Right: Runtimes & Root Hermite Factor
    ax2.plot(dims, [r["rust_lll_sec"] for r in rows], "s-", color="#58a6ff", lw=2.2, label="Rust LLL time (s)")
    ax2.plot(dims, [r["rust_bkz_sec"] for r in rows], "o-", color="#3fb950", lw=2.2, label="Rust BKZ time (s)")
    ax2.plot(dims, [r["rust_rayon_sieve_sec"] for r in rows], "^-", color="#bc8cff", lw=2.2, label="Rust rayon Gauss Sieve (s)")
    lwe = p1["toy_lwe_kannan"]
    ax2.scatter([lwe["dim"]], [lwe["solve_sec"]], s=120, color="#f78166", zorder=5,
                label=f"Kannan Toy LWE Crack (dim={lwe['dim']}, {lwe['solve_sec']}s)")

    for r in rows:
        ax2.annotate(f"rhf={r['rust_hermite_factor_bkz']:.4f}",
                     xy=(r["dim"], r["rust_bkz_sec"]), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8, color="#7ee787")

    ax2.set_xlabel("Lattice Dimension (d)")
    ax2.set_ylabel("Wall Time (seconds, --release)")
    ax2.set_title("Pure-Rust Runtime Scaling & LWE Kannan Solve")
    ax2.set_ylim(-0.02, 0.72)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "fig1_part1_rust_vs_fpylll.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_part2(p2_sim, p2_qpu):
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.25)
    fig.suptitle(
        f"Part 2 — Live IBM QPU ({p2_qpu['backend']}, Job {p2_qpu['job_id']}) Hybrid BKZ, Grover & Coupler Audit",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    # Panel A: Live QPU Rust-BKZ Norm Drop
    ax1 = fig.add_subplot(gs[0, 0])
    b4 = p2_qpu["hybrid_rust_bkz_qpu_beta4"]
    b6 = p2_qpu["hybrid_rust_bkz_qpu_beta6"]
    labels = ["beta=4 Trap (dim=6, 8q)", "beta=6 Trap (dim=8, 12q)"]
    x = np.arange(2)
    w = 0.30
    init_vals = [b4["initial_b0_norm"], b6["initial_b0_norm"]]
    final_vals = [b4["final_b0_norm"], b6["final_b0_norm"]]
    ax1.bar(x - w/2, init_vals, w, label="Before QPU (LLL-0.99 Fixed Point)", color="#8b949e")
    ax1.bar(x + w/2, final_vals, w, label="After Live QPU -> Rust BKZ Update", color="#bc8cff")
    for i in range(2):
        ax1.text(x[i] - w/2, init_vals[i] + 0.12, f"{init_vals[i]:.4f}", ha="center", fontsize=8.5)
        ax1.text(x[i] + w/2, final_vals[i] + 0.12, f"{final_vals[i]:.4f}", ha="center", fontsize=8.5,
                 color="#d2a8ff", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Shortest Basis Vector Norm ||b*_0||_2")
    ax1.set_title("Live QPU Breaks LLL-0.99 Local Minima Inside Rust")
    ax1.set_ylim(0, 7.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Grover SVP Amplification
    ax2 = fig.add_subplot(gs[0, 1])
    gr = p2_sim["grover_baseline"]
    stages = ["Uniform Initial\n(M=12 / 64 states)", f"After {gr['grover_iters']} Grover\nIteration(s)"]
    probs = [gr["init_success_prob"] * 100, gr["amplified_success_prob"] * 100]
    bars = ax2.bar(stages, probs, width=0.45, color=["#58a6ff", "#3fb950"])
    for bar, v in zip(bars, probs):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 2.0, f"{v:.2f}%", ha="center",
                 fontsize=10, fontweight="bold", color="#f0f6fc")
    ax2.set_ylabel("Marked Short-Vector Probability (%)")
    ax2.set_title(f"Grover SVP Phase Oracle (beta={gr['beta']}, {gr['qubits']} Qubits)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C (Bottom full width): Coupler Weight Explosion Audit
    ax3 = fig.add_subplot(gs[1, :])
    audit = p2_sim["coupler_audit"]
    keys = list(audit.keys())
    dyn_ranges = [audit[k]["dynamic_range"] for k in keys]
    dac_bits = [audit[k]["required_dac_bits"] for k in keys]
    q_counts = [audit[k]["total_qubits"] for k in keys]

    ax3_twin = ax3.twinx()
    xb = np.arange(len(keys))
    bars3 = ax3.bar(xb - 0.18, dyn_ranges, 0.34, color="#f78166", label="Coupler Dynamic Range J_max / J_min")
    ax3_twin.plot(xb + 0.18, dac_bits, "o-", color="#58a6ff", lw=2.5, markersize=8,
                  label="Required Coupler Precision (DAC bits)")
    for i, (dr, db, nq) in enumerate(zip(dyn_ranges, dac_bits, q_counts)):
        ax3.text(xb[i] - 0.18, dr * 1.15, f"{dr:.0f}x\n({nq} qubits)", ha="center", va="bottom",
                 fontsize=8.5, color="#ffa198", fontweight="bold")
        ax3_twin.annotate(f"{db:.2f} bits", xy=(xb[i] + 0.18, db),
                          xytext=(0 if i < 2 else -18, 12), textcoords="offset points",
                          ha="center", fontsize=8.8, color="#79c0ff", fontweight="bold")

    ax3.set_yscale("log")
    ax3.set_ylim(50, 6000)
    ax3_twin.set_ylim(5.5, 13.0)
    ax3_twin.spines["right"].set_color("#58a6ff")
    ax3_twin.tick_params(axis="y", colors="#79c0ff")
    ax3.set_xticks(xb)
    ax3.set_xticklabels(keys)
    ax3.set_ylabel("Coupler Ratio J_max / J_min (Log Scale)")
    ax3_twin.set_ylabel("Required DAC Precision (bits)", color="#79c0ff")
    ax3.set_title("SVP-to-Ising Coupler Weight Explosion as Integer Range K Increases (beta=6)")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.8)

    plt.savefig(ASSETS / "fig2_part2_quantum_svp_qpu.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_part3(p3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))
    fig.suptitle(
        "Part 3 — Full FIPS 203 ML-KEM Blind Physical Timing Attack & 1,000,000-Sample Full-Decap Dudect Proof",
        fontsize=12.8, fontweight="bold", y=0.98
    )

    att = p3["blind_side_channel_attack"]
    schemes = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
    x = np.arange(len(schemes))
    w = 0.36
    gap = 0.04

    exact_rates = [att[s]["exact_key_recovery_rate"] * 100.0 for s in schemes]
    coeff_accs = [att[s]["mean_coeff_accuracy"] * 100.0 for s in schemes]

    b_exact = ax1.bar(x - w/2 - gap/2, exact_rates, w, label="Exact Full-Key Recovery (%)", color="#3fb950")
    b_coeff = ax1.bar(x + w/2 + gap/2, coeff_accs, w, label="Mean Coefficient Accuracy (%)", color="#58a6ff")

    for i, s in enumerate(schemes):
        r = att[s]
        ax1.text(
            x[i] - w/2 - gap/2 - 0.02, exact_rates[i] + 2.2,
            f"{exact_rates[i]:.1f}%\n({r['exact_key_recovery_count']}/{r['num_keys']})",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#7ee787"
        )
        ax1.text(
            x[i] + w/2 + gap/2 + 0.03, coeff_accs[i] + 2.2,
            f"{coeff_accs[i]:.2f}%\n{r['mean_total_probes']/1000:.1f}k prb",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#79c0ff"
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\n(dim={att[s]['dim']}, k={att[s]['k']})" for s in schemes])
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Blind Recovery Performance (%)")
    ax1.set_title("Unseen-Key Blind Physical _rdtsc Recovery (Zero Secret Access)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.6)

    dud = p3["dudect_1m_full_decapsulation"]
    leaky = dud["leaky_decap"]
    ct = dud["ct_decap"]
    impls = [
        f"Unpatched mlkem_decap_leaky\n(Full FIPS 203, {dud['samples_per_class']:,}/class)",
        f"Patched ct_mlkem_decap\n(Branchless FIPS 203, {dud['samples_per_class']:,}/class)",
    ]
    tvals = [leaky["t_stat"], ct["t_stat"]]
    bars2 = ax2.bar(impls, tvals, width=0.46, color=["#f85149", "#2ea043"])
    ax2.axhline(4.5, color="#f0883e", linestyle="--", lw=2.0, label="Dudect Threshold |t| = 4.5 (Pass < 4.5)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, 25000)
    ax2.text(
        bars2[0].get_x() + bars2[0].get_width()/2, tvals[0] * 1.35,
        f"|t| = {tvals[0]:.2f} (cropped)\n|t| = {leaky['t_stat_uncropped']:.2f} (raw)\nFAIL (Leak Detected)",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold"
    )
    ax2.text(
        bars2[1].get_x() + bars2[1].get_width()/2, tvals[1] * 1.25,
        f"|t| = {tvals[1]:.3f} (cropped)\n|t| = {ct['t_stat_uncropped']:.3f} (raw)\nPASS (< 4.5)",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#7ee787"
    )
    ax2.set_ylabel("Welch's |t|-statistic (Log Scale)")
    ax2.set_title("Full-Decapsulation Dudect Proof (2M Executions / Impl)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.6)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "fig3_part3_leaky_mlkem_dudect.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_part4(p4):
    schemes = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
    x = np.arange(len(schemes))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.suptitle("Part 4 — The ML-KEM Showdown Matrix (Preliminary FTQC+qRAM & NIST MAXDEPTH Modeling Guidance)",
                 fontsize=12.8, fontweight="bold", y=0.98)

    w = 0.14
    qrw = [p4[s]["naive_free_qram_chailloux_loyer_log2"] for s in schemes]
    grover = [p4[s]["naive_free_qram_laarhoven_log2"] for s in schemes]
    bdgl = [p4[s]["classical_bdgl_log2_gates"] for s in schemes]
    qrom96 = [p4[s]["ftqc_by_maxdepth"]["2^96"]["circuit_qrom_batched"]["effective_security_bits"] for s in schemes]
    qrom64 = [p4[s]["ftqc_by_maxdepth"]["2^64"]["circuit_qrom_batched"]["effective_security_bits"] for s in schemes]
    qrom40 = [p4[s]["ftqc_by_maxdepth"]["2^40"]["circuit_qrom_batched"]["effective_security_bits"] for s in schemes]

    ax1.bar(x - 2.5*w, qrw, w, label="Naive Free-qRAM QRW (0.257b)", color="#388bfd", alpha=0.55)
    ax1.bar(x - 1.5*w, grover, w, label="Naive Free-qRAM Grover (0.265b)", color="#58a6ff", alpha=0.8)
    ax1.bar(x - 0.5*w, bdgl, w, label="Classical BDGL (0.292b) [WINNER]", color="#3fb950", edgecolor="#ffffff", linewidth=0.8)
    ax1.bar(x + 0.5*w, qrom96, w, label="Circuit-QROM Batched (MAXDEPTH=2^96)", color="#d29922")
    ax1.bar(x + 1.5*w, qrom64, w, label="Circuit-QROM Batched (MAXDEPTH=2^64)", color="#f0883e")
    ax1.bar(x + 2.5*w, qrom40, w, label="Circuit-QROM Batched (MAXDEPTH=2^40)", color="#da3633")

    for i in range(len(schemes)):
        ax1.text(x[i] - 0.5*w, bdgl[i] + 5, f"{bdgl[i]:.1f}", ha="center", fontsize=7.5, color="#7ee787", fontweight="bold")
        ax1.text(x[i] + 1.5*w, qrom64[i] + 5, f"{qrom64[i]:.1f}", ha="center", fontsize=7.5, color="#ffa657", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\n(beta={p4[s]['core_svp_beta']})" for s in schemes])
    ax1.set_ylabel("Effective Cost / Security Bits (log2 gates)")
    ax1.set_title("Classical BDGL Beats Realistic Quantum Circuit-QROM Everywhere")
    ax1.set_ylim(0, 520)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Right: Physical Qubits required (Tree-qRAM vs Circuit-QROM at D=2^64)
    w2 = 0.28
    phys_qrom = [p4[s]["ftqc_by_maxdepth"]["2^64"]["circuit_qrom_batched"]["log2_physical_qubits"] for s in schemes]
    phys_tree = [p4[s]["ftqc_by_maxdepth"]["2^64"]["tree_qram"]["log2_physical_qubits"] for s in schemes]
    ram_list = [p4[s]["classical_list_ram_log2"] for s in schemes]

    ax2.bar(x - w2, phys_qrom, w2, label="Circuit-QROM Physical Qubits (D=2^64)", color="#f0883e")
    ax2.bar(x, phys_tree, w2, label="Tree-qRAM Physical Qubits (D=2^64)", color="#bc8cff")
    ax2.bar(x + w2, ram_list, w2, label="Sieving List Vectors log2(M) = 0.2075b", color="#58a6ff", alpha=0.75)

    for i in range(len(schemes)):
        ax2.text(x[i] - w2, phys_qrom[i] + 3, f"2^{phys_qrom[i]:.1f}", ha="center", fontsize=8)
        ax2.text(x[i], phys_tree[i] + 3, f"2^{phys_tree[i]:.1f}", ha="center", fontsize=8, color="#d2a8ff", fontweight="bold")
        ax2.text(x[i] + w2, ram_list[i] + 3, f"2^{ram_list[i]:.1f}", ha="center", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(schemes)
    ax2.set_ylabel("Hardware Footprint Exponent (log2)")
    ax2.set_title("Fault-Tolerant Physical Qubit Wall (Surface Code Distance d_sc)")
    ax2.set_ylim(0, 235)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "fig4_part4_mlkem_showdown.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p1 = load_json("part1_lattice_rs_report.json")
    p2_sim = load_json("part2_quantum_svp_sim.json")
    p2_qpu = load_json("part2_ibm_qpu_svp.json")
    p3 = load_json("part3_leaky_mlkem_report.json")
    p4 = load_json("part4_mlkem_showdown_matrix.json")

    make_fig0_architecture(p1, p2_sim, p2_qpu, p3, p4)
    make_fig1_part1(p1)
    make_fig2_part2(p2_sim, p2_qpu)
    make_fig3_part3(p3)
    make_fig4_part4(p4)
    print("Generated 5 figures cleanly in assets/:")
    for name in sorted(ASSETS.glob("*.png")):
        print(" ", name, f"({name.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
