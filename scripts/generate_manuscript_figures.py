#!/usr/bin/env python3
"""
Generate publication-grade 300 DPI figures (Figure 1 - Figure 5) strictly from
canonical JSON outputs (results/manuscript_canonical_numbers.json and
results/gate2e_1_benchmark_summary.json). Colorblind-safe Okabe-Ito palette.
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(BASE, "results")
OUT_DIR = os.path.join(BASE, "manuscript", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"
C_DARK = "#222222"


def load_canonical():
    can = json.load(open(os.path.join(RESULTS, "manuscript_canonical_numbers.json"), encoding="utf-8"))
    g2e1 = json.load(open(os.path.join(RESULTS, "gate2e_1_benchmark_summary.json"), encoding="utf-8"))
    return can, g2e1


def make_figure1(can: dict) -> None:
    """Figure 1: Three-tier benchmark architecture, independence units, and information budgets."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(5.25, 5.15, "Three-Tier Engineering Benchmark Architecture & Independence Hierarchy",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_DARK)

    boxes = [
        (0.25, 3.0, 2.3, 1.75, "#EBF5FB", C_BLUE,
         "Tier 1: Exp A (Synthetic FM)\nKnown Clean Ground Truth",
         "• 96 kHz, 3 overlap regimes\n• 54-cell grid (1,620; A1/A2 n=360)\n• 0.5–7.5 kHz band limit (n=30)\n• Exact WDO vs PSD overlap\n• Achieved SNR = 5.0 dB; 2×2 surr\n• Task T2: ΔSI-SDR (dB)"),
        (2.85, 3.0, 2.3, 1.75, "#FEF5E7", C_ORANGE,
         "Tier 2: Exp B (Azores Dev)\nSingle-Day Archive (207 clips)",
         "• 163 Tursiops (10 parent recs)\n• 44 Grampus (5 parent recs)\n• 5-fold parent-rec group CV\n• Info-matched (rank 12, 2.0 s)\n• Low-energy 80 ms BG audit\n• Clean-FM BG stress"),
        (5.45, 3.0, 2.3, 1.75, "#FDEDEC", C_RED,
         "Tier 3a: Exp C1 (DCLDE 2011)\nOpen-Ocean Waveform Stress",
         "• 61 WAVs (6.074 GB), 328 events\n• 100% candidate dep coverage:\n  SoCal 3×14 (25 cross-dep)\n  Palmyra 3×8 (14 cross-dep)\n• Shared dates isolated\n• Task T2: Observed-clip ΔSI-SDR"),
        (8.05, 3.0, 2.25, 1.75, "#E8F8F5", C_GREEN,
         "Tier 3b: Exp C2 (DCLDE 2011)\nNatural Contour Tracking",
         "• All 20 official eval recordings\n• 17 eval vs 14 train dep groups\n  (3 shared official deps excluded)\n• 246 × 10 s windows (229 active)\n• Identical tracker; strict ≥0.15 s\n• Task T4: Dep Macro F1 & Det."),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=C_DARK)
        ax.text(x + 0.08, y + h - 0.65, body, ha="left", va="top", fontsize=7.4, color=C_DARK, linespacing=1.32)

    # Arrows across tiers
    for x0 in [2.62, 5.22, 7.82]:
        ax.annotate("", xy=(x0 + 0.18, 3.85), xytext=(x0 - 0.02, 3.85),
                    arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.5))

    # Bottom banner: Information-budget separation
    rect_b = mpatches.FancyBboxPatch((0.25, 0.35), 10.05, 2.15, boxstyle="round,pad=0.08",
                                     facecolor="#F8F9F9", edgecolor=C_GREY, lw=1.3)
    ax.add_patch(rect_b)
    ax.text(5.275, 2.30, "Strict Separation of Information Budgets & Non-Interchangeable Estimands",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_DARK)

    cols = [
        (0.45, "Unsupervised / Signal-Only",
         "• Unprocessed / Raw\n• TF Ridge Mask (local peak)\n  (zero training audio)"),
        (2.95, "Target-Only Learned Prior",
         "• M0 Learned Target-Band Mask\n  (5th–95th PSD pct >1 kHz)\n• M1p Target-Only Wiener\n• M3 Target-Only NMF (rank 12)"),
        (5.65, "Two-Class Supervised Prior",
         "• M1p Two-Class Wiener\n• M3 Two-Class NMF\n  (evaluated separately in C1;\n   never ranked with target-only)"),
        (8.15, "Oracle Diagnostic Only",
         "• Oracle IRM (known clean\n  component spectrograms)\n• Diagnostic ceiling only;\n  excluded from operational rank"),
    ]
    for cx, ct, cb in cols:
        ax.text(cx, 1.95, ct, ha="left", va="top", fontsize=8.2, fontweight="bold", color=C_BLUE)
        ax.text(cx, 1.68, cb, ha="left", va="top", fontsize=7.5, color=C_DARK, linespacing=1.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Figure1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2(can: dict, g2e1: dict) -> None:
    """Figure 2: Experiment A controlled FM failure boundary (WDO/PSD, BW/SNR, Paired 2x2)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300, constrained_layout=True)

    # Panel A: WDO vs M3 delta colored by regime (with PSD overlap in legend)
    ax = axes[0]
    w_sum = can["exp_a_gate2e_1_followup"]["wdo_regime_summary"]
    pts = g2e1["exp_a"]["wdo_points"]
    specs = [
        ("low_disjoint_bands", "Disjoint bands", C_GREEN, "o"),
        ("medium_partial_overlap", "Partial overlap", C_ORANGE, "s"),
        ("high_crossing_same_band", "Same-band crossing", C_RED, "^"),
    ]
    for rn, lbl, col, mk in specs:
        sub = [p for p in pts if p["regime"] == rn]
        psd_ov = w_sum[rn]["mean_psd_overlap"]
        ax.scatter([p["wdo"] for p in sub], [p["M3_delta"] for p in sub],
                   color=col, marker=mk, s=28, alpha=0.85,
                   label=f"{lbl}\n(PSD ov={psd_ov:.2f}, μ={w_sum[rn]['mean_M3_delta']:+.2f} dB)")
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.axhline(1.5, color=C_GREY, ls="--", lw=0.9, label="1.5 dB practical ref")
    ax.set_xlabel("Oracle W-Disjoint Orthogonality (WDO)")
    ax.set_ylabel("M3 Target-Only ΔSI-SDR (dB)")
    ax.set_title("(a) Recovery Collapse vs. PSD Overlap (SNR = 5 dB)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.3)

    # Panel B: Bandwidth truncation & Achieved-SNR stress
    ax = axes[1]
    bw = can["exp_a_gate2e_bandwidth"]
    st = can["exp_a_gate2e_1_followup"]["stress_fixed"]
    labels = [
        "Fullband\nM3 Δ",
        "0.5–7.5 kHz\n(Full ref)",
        "0.5–7.5 kHz\n(Common ref)",
        "Low-pass 12k\nWhite (5 dB)",
        "Rescaled Ping\n(5.0 dB)",
    ]
    vals = [
        bw["fullband_M3_delta_sisdr_db"],
        bw["bandlimited_M3_vs_fullband_truth_delta_sisdr_db"],
        bw["bandlimited_M3_vs_commonband_truth_delta_sisdr_db"],
        st["lowpass_12khz_white_snr5"]["M3_nmf_target_only"],
        st["impulsive_ping_rescaled_snr5"]["M3_nmf_target_only"],
    ]
    cols = [C_BLUE, C_RED, C_ORANGE, C_GREEN, C_SKY]
    bars = ax.bar(range(len(labels)), vals, color=cols, alpha=0.88, width=0.62)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.35 if v >= 0 else -0.65),
                f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("M3 Target-Only ΔSI-SDR (dB)")
    ax.set_ylim(-7.5, 5.2)
    ax.set_title("(b) 0.5–7.5 kHz Band Limit & Calibrated Stress")

    # Panel C: Paired 2x2 Surrogate
    ax = axes[2]
    s2 = can["exp_a_gate2e_1_followup"]["paired_surrogate_2x2_M3"]
    ks = ["orig_train__orig_test", "orig_train__surr_test", "surr_train__orig_test", "surr_train__surr_test"]
    kl = ["Orig→Orig", "Orig→Surr", "Surr→Orig", "Surr→Surr"]
    sv = [s2[k] for k in ks]
    bars2 = ax.bar(range(4), sv, color=[C_BLUE, C_ORANGE, C_GREEN, C_PURPLE], alpha=0.88, width=0.58)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    for b, v in zip(bars2, sv):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:+.2f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(kl, fontsize=8.2)
    ax.set_ylim(0, 5.0)
    ax.set_ylabel("Paired Mean ΔSI-SDR (dB)")
    ax.set_title("(c) Paired 2×2 Phase-Surrogate Diagnostic (n = 20)")

    plt.savefig(os.path.join(OUT_DIR, "Figure2.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure3(can: dict) -> None:
    """Figure 3: Experiment B Azores low-energy candidate controls & clean-FM stress."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300, constrained_layout=True)

    # Panel A: Info-matched controls (K=10 parent recordings)
    ax = axes[0]
    ps = can["exp_b_gate2e_1"]["parent_recording_level_summary"]
    keys = ["M1p_full_delta", "M3_full_matched_delta", "M3_min80bg_matched_delta", "M3_edge80bg_matched_delta"]
    lbls = ["M1p Wiener\n(Full Clip)", "M3 NMF\n(Full Clip)", "M3 NMF\n(Min-80ms Cand.)", "M3 NMF\n(Edge-80ms Cand.)"]
    means = [ps[k]["mean"] for k in keys]
    elo = [ps[k]["mean"] - ps[k]["ci95_lo"] for k in keys]
    ehi = [ps[k]["ci95_hi"] - ps[k]["mean"] for k in keys]
    bars = ax.bar(range(4), means, yerr=[elo, ehi], capsize=4,
                  color=[C_BLUE, C_GREEN, C_ORANGE, C_RED], alpha=0.88, width=0.58)
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    for b, m, l, h in zip(bars, means, elo, ehi):
        y_pos = m + h + 0.35 if m >= 0 else m - l - 0.35
        ax.text(b.get_x() + b.get_width() / 2, y_pos,
                f"{m:+.2f}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8.0)
    ax.set_ylim(-9.8, 4.2)
    clf_acc = can["exp_b_gate2e_1"]["bg_only_species_clf_5fold_acc"]["mean"] * 100.0
    ax.set_xticks(range(4))
    ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylabel("Parent-Recording Mean ΔSI-SDR (dB, SIR = 0 dB)")
    ax.set_title(f"(a) Matched-Budget Controls (K = 10, rank 12, 2.0 s/sp)\nLow-Energy 80 ms Group-CV Clip Acc = {clf_acc:.1f}%")

    # Panel B: Counterfactual Clean FM + Independent BG stress
    ax = axes[1]
    cf = can["exp_b_gate2e_1"]["counterfactual_clean_fm_bg_swap"]
    conds = ["species_matched_bg", "species_swapped_bg", "random_bg"]
    clbls = ["BN-Associated\nLow-Energy Cand.", "Risso-Associated\nLow-Energy Cand.", "White Gaussian\nNoise Control"]
    xc = np.arange(3)
    w = 0.34
    v_full = [cf[c]["M3_full_trained"] for c in conds]
    v_bg = [cf[c]["M3_bg_trained"] for c in conds]
    b1 = ax.bar(xc - w / 2, v_full, w, label="M3 Full-Clip Trained", color=C_BLUE, alpha=0.88)
    b2 = ax.bar(xc + w / 2, v_bg, w, label="M3 Min-80ms Cand. Trained", color=C_ORANGE, alpha=0.88)
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v - 0.25, f"{v:+.2f}", ha="center", va="top", fontsize=7.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=8.2)
    ax.set_ylim(-8.6, 1.0)
    ax.set_ylabel("Clean FM Truth ΔSI-SDR (dB, SIR = 0, SNR = 5 dB)")
    ax.set_title("(b) Clean-FM + Azores Low-Energy Candidate Stress")
    ax.legend(loc="lower right", frameon=True)

    plt.savefig(os.path.join(OUT_DIR, "Figure3.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure4(can: dict) -> None:
    """Figure 4: Experiment C1 open-ocean cross-deployment waveform stress (100% coverage)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300, constrained_layout=True)
    cohorts = [
        ("SoCal_Tursiops_vs_Delphinus", "(a) SoCal Bight: Tursiops vs. Delphinus spp.\n(3×14 Deps, 100% Coverage, n = 25 Cross-Dep)"),
        ("Palmyra_Tursiops_vs_Peponocephala", "(b) Palmyra Atoll: Tursiops vs. Peponocephala\n(3×8 Deps, 100% Coverage, n = 14 Cross-Dep)"),
    ]
    models = [
        ("M0_bandpass", "M0 Learned\nBand", C_GREY),
        ("M1p_wiener_target_only", "M1p Wiener\n(Tgt)", C_BLUE),
        ("M3_nmf_target_only", "M3 NMF\n(Tgt)", C_GREEN),
        ("M3_nmf_two_class", "M3 NMF\n(2-Class)", C_PURPLE),
        ("TF_ridge_mask", "TF Ridge\n(Unsup)", C_RED),
        ("Oracle_IRM", "Oracle IRM\n(Diagnostic)", C_ORANGE),
    ]
    for ax, (cname, title) in zip(axes, cohorts):
        cr = can["exp_c1_gate2e_1"]["cohorts"][cname]["cross_deployment_pairs_only"]["mean_delta_sisdr_db"]
        vals = [cr[m[0]] for m in models]
        cols = [m[2] for m in models]
        lbls = [m[1] for m in models]
        bars = ax.bar(range(len(models)), vals, color=cols, alpha=0.88, width=0.60)
        bars[-1].set_hatch("//")
        bars[-1].set_edgecolor(C_DARK)
        ax.axvline(4.5, color=C_DARK, ls=":", lw=1.1)
        ax.axhline(0.0, color=C_DARK, lw=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.6 if v >= 0 else -0.8),
                    f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.6)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(lbls, fontsize=7.8)
        ax.set_ylim(-28.5, 16.0)
        ax.set_ylabel("Mean Observed-Clip ΔSI-SDR (dB, SIR = 0 dB)")
        ax.set_title(title)
        ax.text(5.0, 15.2, "Oracle (Non-op)", ha="center", va="top", fontsize=7.4, style="italic", color=C_DARK)

    plt.savefig(os.path.join(OUT_DIR, "Figure4.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure5(can: dict) -> None:
    """Figure 5: Experiment C2 natural contour tracking (246 windows, K=17 deployments)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=300, constrained_layout=True)

    c2 = can["exp_c2_gate2e_1"]
    s_all = c2["all_windows_strict"]

    # Panel A: Per-deployment paired M3 - Raw
    ax = axes[0]
    per_dep = s_all["per_deployment_m3_minus_raw"]
    deps = sorted(per_dep.keys(), key=lambda d: per_dep[d])
    diffs = [per_dep[d] for d in deps]
    cols = [C_GREEN if v > 0 else C_RED for v in diffs]
    short = [d.split(":")[0][:5] + ":" + d.split(":")[-1] for d in deps]
    ax.barh(range(len(deps)), diffs, color=cols, alpha=0.88)
    ax.axvline(0.0, color=C_DARK, lw=0.9)
    pm = s_all["paired_M3_minus_raw_deployment"]
    ax.axvline(pm["mean"], color=C_BLUE, ls="--", lw=1.4,
               label=f"Mean = {pm['mean']:+.4f}\n95% CI [{pm['ci95_lo']:+.4f}, {pm['ci95_hi']:+.4f}]\nWilcoxon p = {pm['wilcoxon_p']:.3f}")
    ax.set_yticks(range(len(deps)))
    ax.set_yticklabels(short, fontsize=7.0)
    ax.set_xlabel("Deployment Macro F1 Diff (M3 − Raw)")
    ax.set_title("(a) Per-Deployment Paired M3 − Raw (K = 17)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    # Panel B: Partition & matching-rule sensitivity
    ax = axes[1]
    fes = ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "M3_nmf_sens_clean15", "TF_ridge_mask"]
    fl = ["Raw", "M0\nBand", "M1p\nWiener", "M3\nPrim", "M3\nClean15", "TF\nRidge"]
    x = np.arange(len(fes))
    w = 0.27
    v_all = [c2["all_windows_strict"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    v_new = [c2["strictly_new_windows_strict"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    v_leg = [c2["all_windows_legacy_rule"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    ax.bar(x - w, v_all, w, label="All 246w (Strict ≥0.15s, ≥30%)", color=C_BLUE, alpha=0.9)
    ax.bar(x, v_new, w, label="Strictly New 226w (Strict)", color=C_GREEN, alpha=0.9)
    ax.bar(x + w, v_leg, w, label="All 246w (Legacy ≥0.10s)", color=C_ORANGE, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(fl, fontsize=7.6)
    ax.set_ylim(0, 0.56)
    ax.set_ylabel("Deployment-Weighted Macro F1")
    ax.set_title("(b) Partition & Matching-Rule Sensitivity")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)

    # Panel C: No-annotated-contour false alarm rate (17 windows = 170 s)
    ax = axes[2]
    fa_fes = ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask"]
    fa_lbls = ["Raw", "M0\nBand", "M1p\nWiener", "M3\nNMF", "TF\nRidge"]
    fa_rates = [c2["all_windows_strict"]["frontends"][f]["no_annotated_fa_per_min"] for f in fa_fes]
    fa_cnts = [c2["all_windows_strict"]["frontends"][f]["no_annotated_total_fa"] for f in fa_fes]
    bars3 = ax.bar(range(len(fa_fes)), fa_rates, color=[C_GREY, C_SKY, C_BLUE, C_GREEN, C_RED], alpha=0.9, width=0.58)
    ax.set_yscale("symlog", linthresh=1.0)
    for b, r, cnt in zip(bars3, fa_rates, fa_cnts):
        ax.text(b.get_x() + b.get_width() / 2, r + (0.25 if r < 10 else 25),
                f"{r:.2f}/m\n(n={cnt})", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(range(len(fa_fes)))
    ax.set_xticklabels(fa_lbls, fontsize=7.8)
    ax.set_ylim(0, 600)
    ax.set_ylabel("Unannotated-Window Detection Rate (det./min, symlog)")
    ax.set_title("(c) No-Eligible-Annotation Windows (17w = 170 s)")

    plt.savefig(os.path.join(OUT_DIR, "Figure5.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    can, g2e1 = load_canonical()
    make_figure1(can)
    make_figure2(can, g2e1)
    make_figure3(can)
    make_figure4(can)
    make_figure5(can)
    print("Generated 5 publication figures (300 DPI) in", OUT_DIR)


if __name__ == "__main__":
    main()
