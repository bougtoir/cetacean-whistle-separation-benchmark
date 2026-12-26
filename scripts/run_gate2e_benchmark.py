"""Gate 2E Three-Tier CPU Engineering Benchmark (Experiments A, B, C1, C2).

Executes under frozen `docs/GATE2E_CONFIG.yaml` + `docs/GATE2E_FREEZE_RECEIPT.json`:
- Experiment A: Controlled synthetic FM whistles (exact ground truth, 30 seeds/cell, unseen FM family,
  colored/ping noise, bandwidth ablation separating fullband-truth vs common-band, 2x2 surrogate).
- Experiment B: Azores 96 kHz near-field development archive (strict 5-fold parent-recording group CV
  + recording-background negative control).
- Experiment C1: DCLDE 2011 real-ocean PAM semi-synthetic T2 stress test (within-region SoCal & Palmyra
  deployment-date group CV across clean, low-SNR, and echosounder strata).
- Experiment C2: DCLDE 2011 real multi-whistle natural recording T4 contour tracking (1-to-1 Hungarian
  matching against full Silbido point sequences; zero SI-SDR computed on natural mixtures).
"""

from __future__ import annotations

from collections import defaultdict
import csv
import datetime as dt
import json
import math
import os
import resource
import time
from typing import Any
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
import soundfile as sf

from src.acoustic_qc import compute_acoustic_qc
from src.gate2e_baselines import (
    EPS,
    compute_corr,
    compute_si_sdr,
    fit_target_model,
    match_contours_one_to_one,
    separate_all_baselines,
    track_whistle_contours,
)
from src.gate2e_guard import (
    load_yaml_strict,
    run_gate2e_preflight,
    validate_group_folds,
    validate_mixture_pair,
)
from src.silbido_parser import parse_silbido_ann_strict
from src.surrogates import phase_randomized_surrogate


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = BASE_DIR if os.path.exists(os.path.join(BASE_DIR, ".git")) else os.path.dirname(BASE_DIR)
DOCS_DIR = os.path.join(BASE_DIR, "docs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
AZORES_DIR = os.path.join(BASE_DIR, "data", "raw", "external")
DCLDE_WAV_DIR = os.path.join(BASE_DIR, "data", "raw", "external_candidates", "dclde2011", "wav")
DCLDE_ANN_DIR = os.path.join(BASE_DIR, "data", "raw", "external_candidates", "dclde2011", "ann")


def scale_to_rms(x: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    r = math.sqrt(float(np.mean(x ** 2))) + EPS
    return x * (target_rms / r)


def mix_at_sir_snr(
    target: np.ndarray,
    interf: np.ndarray,
    sir_db: float,
    snr_db: float | str,
    rng: np.random.Generator,
    noise_type: str = "white",
    sr: int = 96000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = min(len(target), len(interf))
    t_s = scale_to_rms(target[:n], 0.1)
    i_rms = 0.1 / (10.0 ** (sir_db / 20.0))
    i_s = scale_to_rms(interf[:n], i_rms)
    if snr_db == "inf" or snr_db is None:
        noi = np.zeros(n, dtype=np.float64)
    else:
        w = rng.standard_normal(n)
        if noise_type == "colored_pink":
            b, a = signal.butter(2, 12000.0 / (sr / 2.0), btype="low")
            w = signal.lfilter(b, a, w)
        n_rms = 0.1 / (10.0 ** (float(snr_db) / 20.0))
        noi = scale_to_rms(w, n_rms)
        if noise_type == "impulsive_ping":
            p0 = int(0.35 * n)
            p1 = min(n, p0 + int(0.004 * sr))
            noi[p0:p1] += 8.0 * n_rms * rng.standard_normal(p1 - p0)
    mix = t_s + i_s + noi
    return mix, t_s, i_s, noi


def paired_ci_and_p(diffs: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n < 2:
        return {"n": n, "mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_val": float("nan")}
    mean_v = float(np.mean(diffs))
    boots = np.array([float(np.mean(rng.choice(diffs, size=n, replace=True))) for _ in range(1000)])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    _, p_t = stats.ttest_1samp(diffs, 0.0)
    return {"n": n, "mean": round(mean_v, 3), "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3), "p_val": float(p_t)}


# ====================== EXPERIMENT A: CONTROLLED SYNTHETIC FM ======================

def synth_fm_whistle(
    sr: int, dur_s: float, family: str, f_start: float, f_end: float, rng: np.random.Generator
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    u = t / dur_s
    if family == "linear_chirp":
        f_inst = f_start + (f_end - f_start) * u
    elif family == "sinusoidal_fm":
        fm = rng.uniform(2.0, 4.5)
        amp = rng.uniform(900.0, 2200.0)
        f_inst = f_start + (f_end - f_start) * u + amp * np.sin(2 * np.pi * fm * t + rng.uniform(0, 2 * np.pi))
    elif family == "quadratic_arch":
        mid = 0.5 * (f_start + f_end) + rng.uniform(-2500.0, 2500.0)
        f_inst = (1 - u) ** 2 * f_start + 2 * (1 - u) * u * mid + u ** 2 * f_end
    elif family == "piecewise_inflected":
        knot = rng.uniform(0.35, 0.65)
        f_mid = 0.5 * (f_start + f_end) + rng.choice([-1.0, 1.0]) * rng.uniform(1800.0, 3200.0)
        f_inst = np.where(u < knot, f_start + (f_mid - f_start) * (u / knot), f_mid + (f_end - f_mid) * ((u - knot) / (1 - knot)))
    else:
        raise ValueError(family)
    f_inst = np.clip(f_inst, 1500.0, 0.45 * sr)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr + rng.uniform(0, 2 * np.pi)
    env = signal.windows.tukey(n, alpha=0.18)
    # Optional slight 2nd harmonic (-14 dB)
    w = env * (np.cos(phase) + 0.2 * np.cos(2.0 * phase))
    return scale_to_rms(w, 0.1)


def run_experiment_a(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ac = cfg["exp_a_synthetic"]
    sr = int(ac["sr_hz"])
    dur_s = float(ac["duration_s"])
    n_seeds = int(ac["n_seeds_per_cell"])
    rng = np.random.default_rng(int(cfg["random_seed"]) + 100)

    train_fams = ["linear_chirp", "sinusoidal_fm", "quadratic_arch"]
    # Train target & interferer models per overlap regime on independent training seeds
    models_by_ov: dict[str, tuple[dict, dict]] = {}
    band_defs = {
        "low": ((7000.0, 12000.0), (15500.0, 21500.0)),
        "medium": ((8000.0, 15000.0), (11500.0, 18500.0)),
        "high_crossing": ((8000.0, 18000.0), (18000.0, 8000.0)),  # Exact same carrier band, crossing trajectories!
    }
    for ov, ((tf0, tf1), (if0, if1)) in band_defs.items():
        tr_t = [
            synth_fm_whistle(sr, dur_s, train_fams[k % 3], tf0 + rng.uniform(-600, 600), tf1 + rng.uniform(-600, 600), rng)
            for k in range(18)
        ]
        tr_i = [
            synth_fm_whistle(sr, dur_s, train_fams[k % 3], if0 + rng.uniform(-600, 600), if1 + rng.uniform(-600, 600), rng)
            for k in range(18)
        ]
        models_by_ov[ov] = (fit_target_model(tr_t, sr, n_components=12, seed=42), fit_target_model(tr_i, sr, n_components=12, seed=43))

    # 1. Primary factorial grid (overlap x SIR x SNR)
    grid_rows = []
    primary_diff_m3_vs_m1p = []
    primary_diff_tf_vs_m1p = []

    for ov in ac["overlap_regimes"]:
        (tf0, tf1), (if0, if1) = band_defs[ov]
        mt, mi = models_by_ov[ov]
        for sir_db in ac["sir_db_grid"]:
            for snr_db in ac["snr_db_grid"]:
                cell_scores: dict[str, list[float]] = defaultdict(list)
                for s_i in range(n_seeds):
                    fam_t = train_fams[s_i % 3]
                    fam_i = train_fams[(s_i + 1) % 3]
                    wt = synth_fm_whistle(sr, dur_s, fam_t, tf0 + rng.uniform(-500, 500), tf1 + rng.uniform(-500, 500), rng)
                    wi = synth_fm_whistle(sr, dur_s, fam_i, if0 + rng.uniform(-500, 500), if1 + rng.uniform(-500, 500), rng)
                    mix, t_s, i_s, noi = mix_at_sir_snr(wt, wi, float(sir_db), snr_db, rng, "white", sr)
                    outs = separate_all_baselines(mix, sr, mt, interf_model=mi, oracle_target=t_s, oracle_non_target=i_s + noi)
                    in_sdr = compute_si_sdr(mix, t_s)
                    for mname, est in outs.items():
                        if mname == "unprocessed":
                            continue
                        cell_scores[mname].append(compute_si_sdr(est, t_s) - in_sdr)
                    # Record primary contrasts on reference SIR=0 dB, SNR>=5 dB cells
                    if float(sir_db) == 0.0 and snr_db in (5.0, 10.0, 20.0, "inf"):
                        primary_diff_m3_vs_m1p.append(cell_scores["M3_nmf_target_only"][-1] - cell_scores["M1p_wiener_target_only"][-1])
                        primary_diff_tf_vs_m1p.append(cell_scores["TF_ridge_mask"][-1] - cell_scores["M1p_wiener_target_only"][-1])

                row = {"overlap": ov, "sir_db": sir_db, "snr_db": str(snr_db), "n": n_seeds}
                for mname, vals in cell_scores.items():
                    row[f"{mname}_mean"] = round(float(np.mean(vals)), 3)
                    row[f"{mname}_sd"] = round(float(np.std(vals, ddof=1)), 3)
                grid_rows.append(row)

    # 2. Extra stress: colored noise, impulsive ping, and unseen FM family (piecewise_inflected) at medium overlap, SIR=0, SNR=5
    stress_results = {}
    mt_med, mi_med = models_by_ov["medium"]
    (tf0, tf1), (if0, if1) = band_defs["medium"]
    for st_name, ntype, fam_override in [
        ("colored_pink_snr5", "colored_pink", None),
        ("impulsive_ping_snr5", "impulsive_ping", None),
        ("unseen_family_piecewise_snr10", "white", "piecewise_inflected"),
    ]:
        sc: dict[str, list[float]] = defaultdict(list)
        snr_u = 10.0 if fam_override else 5.0
        for s_i in range(n_seeds):
            ft = fam_override or train_fams[s_i % 3]
            fi = fam_override or train_fams[(s_i + 1) % 3]
            wt = synth_fm_whistle(sr, dur_s, ft, tf0 + rng.uniform(-500, 500), tf1 + rng.uniform(-500, 500), rng)
            wi = synth_fm_whistle(sr, dur_s, fi, if0 + rng.uniform(-500, 500), if1 + rng.uniform(-500, 500), rng)
            mix, t_s, i_s, noi = mix_at_sir_snr(wt, wi, 0.0, snr_u, rng, ntype, sr)
            outs = separate_all_baselines(mix, sr, mt_med, interf_model=mi_med, oracle_target=t_s, oracle_non_target=i_s + noi)
            in_sdr = compute_si_sdr(mix, t_s)
            for mname, est in outs.items():
                if mname != "unprocessed":
                    sc[mname].append(compute_si_sdr(est, t_s) - in_sdr)
        stress_results[st_name] = {k: round(float(np.mean(v)), 3) for k, v in sc.items()}

    # 3. Bandwidth ablation at native 96 kHz: Fullband vs 0.5-7.5 kHz (separating fullband-truth loss & common-band recovery!)
    sos_bl = signal.butter(4, [500.0, 7500.0], btype="bandpass", fs=sr, output="sos")
    # Use target spanning 5-14 kHz so part is inside 0.5-7.5 kHz and part is cut off!
    tr_bw_t = [synth_fm_whistle(sr, dur_s, train_fams[k % 3], 5200.0, 13500.0, rng) for k in range(15)]
    tr_bw_i = [synth_fm_whistle(sr, dur_s, train_fams[k % 3], 6000.0, 16000.0, rng) for k in range(15)]
    mt_fb = fit_target_model(tr_bw_t, sr, n_components=12, seed=44)
    mt_bl = fit_target_model([signal.sosfiltfilt(sos_bl, w) for w in tr_bw_t], sr, n_components=12, seed=44)
    bw_fb_vals, bw_bl_vs_fb_vals, bw_bl_vs_bl_vals, bw_filt_only_vals = [], [], [], []
    for s_i in range(n_seeds):
        wt = synth_fm_whistle(sr, dur_s, train_fams[s_i % 3], 5200.0, 13500.0, rng)
        wi = synth_fm_whistle(sr, dur_s, train_fams[(s_i + 1) % 3], 6000.0, 16000.0, rng)
        mix, t_s, i_s, noi = mix_at_sir_snr(wt, wi, 0.0, 10.0, rng, "white", sr)
        mix_bl = signal.sosfiltfilt(sos_bl, mix)
        t_bl = signal.sosfiltfilt(sos_bl, t_s)
        in_fb = compute_si_sdr(mix, t_s)
        in_bl_cb = compute_si_sdr(mix_bl, t_bl)
        out_fb = separate_all_baselines(mix, sr, mt_fb)["M3_nmf_target_only"]
        out_bl = separate_all_baselines(mix_bl, sr, mt_bl)["M3_nmf_target_only"]
        bw_fb_vals.append(compute_si_sdr(out_fb, t_s) - in_fb)
        bw_bl_vs_fb_vals.append(compute_si_sdr(out_bl, t_s) - in_fb)
        bw_bl_vs_bl_vals.append(compute_si_sdr(out_bl, t_bl) - in_bl_cb)
        bw_filt_only_vals.append(compute_si_sdr(t_bl, t_s))

    bw_diffs_fb_truth = np.array(bw_fb_vals) - np.array(bw_bl_vs_fb_vals)
    bandwidth_ablation = {
        "n": n_seeds,
        "fullband_M3_delta_sisdr_db": round(float(np.mean(bw_fb_vals)), 3),
        "bandlimited_M3_vs_fullband_truth_delta_sisdr_db": round(float(np.mean(bw_bl_vs_fb_vals)), 3),
        "bandlimited_M3_vs_commonband_truth_delta_sisdr_db": round(float(np.mean(bw_bl_vs_bl_vals)), 3),
        "filter_only_irreversible_sisdr_db": round(float(np.mean(bw_filt_only_vals)), 3),
        "fullband_minus_bandlimited_fullband_truth": paired_ci_and_p(bw_diffs_fb_truth, rng),
    }

    # 4. 2x2 Surrogate matrix (orig/phase_rand train x orig/phase_rand test)
    tr_orig_t = [synth_fm_whistle(sr, dur_s, train_fams[k % 3], tf0, tf1, rng) for k in range(15)]
    tr_surr_t = [phase_randomized_surrogate(w, rng) for w in tr_orig_t]
    m_orig = fit_target_model(tr_orig_t, sr, n_components=12, seed=45)
    m_surr = fit_target_model(tr_surr_t, sr, n_components=12, seed=45)
    surr_2x2: dict[str, list[float]] = defaultdict(list)
    for s_i in range(n_seeds):
        wt = synth_fm_whistle(sr, dur_s, train_fams[s_i % 3], tf0, tf1, rng)
        wi = synth_fm_whistle(sr, dur_s, train_fams[(s_i + 1) % 3], if0, if1, rng)
        wt_s = phase_randomized_surrogate(wt, rng)
        wi_s = phase_randomized_surrogate(wi, rng)
        for tr_lbl, mod in [("orig_train", m_orig), ("surr_train", m_surr)]:
            for te_lbl, (tt, ii) in [("orig_test", (wt, wi)), ("surr_test", (wt_s, wi_s))]:
                mix, t_s, _, _ = mix_at_sir_snr(tt, ii, 0.0, 10.0, rng, "white", sr)
                out_m3 = separate_all_baselines(mix, sr, mod)["M3_nmf_target_only"]
                surr_2x2[f"{tr_lbl}__{te_lbl}"].append(compute_si_sdr(out_m3, t_s) - compute_si_sdr(mix, t_s))
    surr_summary = {k: round(float(np.mean(v)), 3) for k, v in surr_2x2.items()}

    # 5. Family A-F1 Holm-Bonferroni adjustment across the 3 primary contrasts
    c1 = paired_ci_and_p(np.array(primary_diff_m3_vs_m1p), rng)
    c2 = paired_ci_and_p(np.array(primary_diff_tf_vs_m1p), rng)
    c3 = bandwidth_ablation["fullband_minus_bandlimited_fullband_truth"]
    pvals = [c1["p_val"], c2["p_val"], c3["p_val"]]
    order = np.argsort(pvals)
    holm_p = [0.0, 0.0, 0.0]
    running = 0.0
    for rank, idx_p in enumerate(order):
        adj = min(1.0, pvals[idx_p] * (3 - rank))
        running = max(running, adj)
        holm_p[idx_p] = running
    c1["holm_p"] = holm_p[0]
    c2["holm_p"] = holm_p[1]
    c3["holm_p"] = holm_p[2]

    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "primary_contrasts_holm": {
            "A1_M3_target_only_minus_M1p_wiener_target_only": c1,
            "A2_TF_ridge_minus_M1p_wiener_target_only": c2,
            "A3_Fullband_minus_Bandlimited_fullband_truth": c3,
        },
        "grid_rows": grid_rows,
        "stress_results": stress_results,
        "bandwidth_ablation": bandwidth_ablation,
        "surrogate_2x2_M3_target_only": surr_summary,
    }


# ====================== EXPERIMENT B: AZORES 5-FOLD PARENT-RECORDING GROUP CV ======================

def load_azores_by_parent_recording() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    inv_p = os.path.join(DOCS_DIR, "RECONCILED_RECORDING_INVENTORY.csv")
    bn_by_rec: dict[str, list[dict]] = defaultdict(list)
    rs_by_rec: dict[str, list[dict]] = defaultdict(list)
    z_bn = zipfile.ZipFile(os.path.join(AZORES_DIR, "bottlenose_dolphin_Azores.zip"))
    z_rs = zipfile.ZipFile(os.path.join(AZORES_DIR, "rissos_dolphin_Azores.zip"))
    bn_map = {os.path.basename(n): n for n in z_bn.namelist() if n.endswith(".wav")}
    rs_map = {os.path.basename(n): n for n in z_rs.namelist() if n.endswith(".wav")}
    with open(inv_p, encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if r["dataset_id"] != "AZORES_ZENODO_23927414":
                continue
            is_bn = r["species"] == "Bottlenose_Dolphin"
            zf = z_bn if is_bn else z_rs
            m_map = bn_map if is_bn else rs_map
            member = m_map[f"{r['clip_id']}.wav"]
            with zf.open(member) as mf:
                wav, sr = sf.read(mf, dtype="float64", always_2d=True)
            item = {
                "clip_id": r["clip_id"],
                "raw_recording_id": r["raw_recording_id"],
                "pcm_sha256": r["pcm_sha256"],
                "wave": wav[:, 0],
                "sr": int(sr),
            }
            if r["species"] == "Bottlenose_Dolphin":
                bn_by_rec[r["raw_recording_id"]].append(item)
            else:
                rs_by_rec[r["raw_recording_id"]].append(item)
    return dict(bn_by_rec), dict(rs_by_rec)


def run_experiment_b(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    bn_by_rec, rs_by_rec = load_azores_by_parent_recording()
    bn_recs = sorted(bn_by_rec.keys())  # 10 parent recordings
    rs_recs = sorted(rs_by_rec.keys())  # 5 parent recordings
    sr = int(cfg["exp_b_azores_dev_cv"]["sr_hz"])
    rng = np.random.default_rng(int(cfg["random_seed"]) + 200)

    # Non-overlapping 5-fold parent-recording group CV (2 BN + 1 RS test recordings per fold)
    folds = []
    for f_i in range(5):
        te_bn = bn_recs[2 * f_i : 2 * f_i + 2]
        tr_bn = [r for r in bn_recs if r not in te_bn]
        te_rs = [rs_recs[f_i]]
        tr_rs = [r for r in rs_recs if r not in te_rs]
        folds.append({
            "fold": f_i,
            "train_groups": tr_bn + tr_rs,
            "test_groups": te_bn + te_rs,
            "tr_bn": tr_bn, "te_bn": te_bn, "tr_rs": tr_rs, "te_rs": te_rs,
        })
    validate_group_folds(folds, known_group_ids=set(bn_recs) | set(rs_recs))

    per_rec_rows = []
    agg_by_sir: dict[str, dict[str, list[float]]] = {str(s): defaultdict(list) for s in cfg["exp_b_azores_dev_cv"]["sir_db_grid"]}
    bg_neg_control_scores: dict[str, list[float]] = defaultdict(list)

    for fd in folds:
        tr_bn_w = [c["wave"] for r in fd["tr_bn"] for c in bn_by_rec[r][:8]]
        tr_rs_w = [c["wave"] for r in fd["tr_rs"] for c in rs_by_rec[r][:8]]
        m_bn = fit_target_model(tr_bn_w, sr, n_components=12, seed=42 + fd["fold"])
        m_rs = fit_target_model(tr_rs_w, sr, n_components=12, seed=52 + fd["fold"])

        # Recording-background negative control: fit NMF/PSD ONLY on edge 40ms background segments!
        edge_n = int(0.04 * sr)
        bg_bn_w = [np.concatenate([w[:edge_n], w[-edge_n:]]) for w in tr_bn_w if len(w) > 2 * edge_n]
        bg_rs_w = [np.concatenate([w[:edge_n], w[-edge_n:]]) for w in tr_rs_w if len(w) > 2 * edge_n]
        m_bn_bg = fit_target_model(bg_bn_w, sr, n_components=8, seed=62 + fd["fold"])
        m_rs_bg = fit_target_model(bg_rs_w, sr, n_components=8, seed=72 + fd["fold"])

        te_bn_clips = [c for r in fd["te_bn"] for c in bn_by_rec[r][:6]]
        te_rs_clips = [c for r in fd["te_rs"] for c in rs_by_rec[r][:6]]
        n_pairs = min(len(te_bn_clips), len(te_rs_clips))

        for sir_db in cfg["exp_b_azores_dev_cv"]["sir_db_grid"]:
            for idx_p in range(n_pairs):
                cb, cr = te_bn_clips[idx_p], te_rs_clips[idx_p]
                validate_mixture_pair(cb["clip_id"], cr["clip_id"], cb["pcm_sha256"], cr["pcm_sha256"])
                for direction, tc, ic, mt, mi, mt_bg in [
                    ("BN_vs_RS", cb, cr, m_bn, m_rs, m_bn_bg),
                    ("RS_vs_BN", cr, cb, m_rs, m_bn, m_rs_bg),
                ]:
                    mix, t_s, i_s, _ = mix_at_sir_snr(tc["wave"], ic["wave"], float(sir_db), "inf", rng, "white", sr)
                    outs = separate_all_baselines(mix, sr, mt, interf_model=mi, oracle_target=t_s, oracle_non_target=i_s)
                    in_sdr = compute_si_sdr(mix, t_s)
                    row = {
                        "fold": fd["fold"], "direction": direction, "sir_db": sir_db,
                        "target_recording": tc["raw_recording_id"], "interf_recording": ic["raw_recording_id"],
                    }
                    for mname, est in outs.items():
                        if mname == "unprocessed":
                            continue
                        d = compute_si_sdr(est, t_s) - in_sdr
                        row[mname] = round(d, 3)
                        agg_by_sir[str(sir_db)][mname].append(d)
                    per_rec_rows.append(row)

                    # Evaluate background-only negative control at SIR=0 dB
                    if float(sir_db) == 0.0:
                        outs_bg = separate_all_baselines(mix, sr, mt_bg)
                        for mname in ("M1p_wiener_target_only", "M3_nmf_target_only"):
                            bg_neg_control_scores[mname].append(compute_si_sdr(outs_bg[mname], t_s) - in_sdr)

    summary_by_sir = {
        sir_k: {m: round(float(np.mean(vs)), 3) for m, vs in mdict.items()}
        for sir_k, mdict in agg_by_sir.items()
    }
    bg_ctrl = {m: round(float(np.mean(vs)), 3) for m, vs in bg_neg_control_scores.items()}
    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "scope_note": "WITHIN_ARCHIVE_DEV_GROUP_CV_NOT_EXTERNAL_VALIDATION",
        "n_parent_recordings": {"Bottlenose_Dolphin": len(bn_recs), "Rissos_Dolphin": len(rs_recs)},
        "n_folds": len(folds),
        "n_evaluated_mixtures_per_sir": len(per_rec_rows) // len(cfg["exp_b_azores_dev_cv"]["sir_db_grid"]),
        "summary_mean_delta_sisdr_by_sir": summary_by_sir,
        "background_only_negative_control_sir0": bg_ctrl,
        "per_mixture_rows": per_rec_rows,
    }


# ====================== EXPERIMENT C: DCLDE 2011 REAL-OCEAN PAM STRESS TEST ======================

def _load_dclde_clip_at_96k(cinfo: dict[str, Any], target_sr: int = 96000) -> np.ndarray:
    x, sr = sf.read(cinfo["wav_path"], start=cinfo["s0"], stop=cinfo["s1"], dtype="float64", always_2d=True)
    x0 = x[:, 0]
    if sr != target_sr:
        g = math.gcd(int(sr), target_sr)
        x0 = signal.resample_poly(x0, target_sr // g, int(sr) // g)
    return x0


def run_experiment_c1_t2(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ev_rows = list(csv.DictReader(open(os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"), encoding="utf-8")))
    cidx = json.load(open(os.path.join(RESULTS_DIR, "gate2e_dclde2011_contours_index.json"), encoding="utf-8"))
    sr = 96000
    rng = np.random.default_rng(int(cfg["random_seed"]) + 300)
    usable_strata = {"CLEAN_HIGH_SNR_GE3DB", "STRESS_LOW_SNR_LT3DB", "STRESS_ECHOSOUNDER_ARTIFACT"}

    cohorts_out = {}
    for coh in cfg["exp_c_dclde2011_stress"]["c1_cohorts"]:
        reg = coh["region"]
        sp_t, sp_i = coh["target_species"], coh["interf_species"]
        t_rows = [r for r in ev_rows if r["region"] == reg and r["species"] == sp_t and r["qc_stratum"] in usable_strata]
        i_rows = [r for r in ev_rows if r["region"] == reg and r["species"] == sp_i and r["qc_stratum"] in usable_strata]
        t_deps = sorted({r["deployment_id"] for r in t_rows}, key=lambda d: (d.split(":")[-1], d))
        i_deps = sorted({r["deployment_id"] for r in i_rows}, key=lambda d: (d.split(":")[-1], d))
        shared_deps = set(t_deps) & set(i_deps)

        if len(t_deps) < 2 or len(i_deps) < 2:
            cohorts_out[coh["name"]] = {"status": "not_estimable", "reason": f"Insufficient deployments: {len(t_deps)} vs {len(i_deps)}"}
            continue

        # 3-fold deployment-date group CV: hold out 1 target deployment + non-shared interferer deployments
        i_nonshared = [d for d in i_deps if d not in shared_deps]
        folds = []
        for f_i, te_td in enumerate(t_deps):
            tr_td = [d for d in t_deps if d != te_td]
            # Partition non-shared interferer deployments across folds; keep shared date on SAME side as te_td/tr_td!
            te_id = [d for k, d in enumerate(i_nonshared) if k % len(t_deps) == f_i]
            tr_id = [d for d in i_nonshared if d not in te_id]
            for sd in shared_deps:
                if sd == te_td:
                    te_id.append(sd)
                else:
                    tr_id.append(sd)
            if not te_id or not tr_id:
                continue
            folds.append({
                "fold": f_i,
                "train_groups": list(dict.fromkeys(tr_td + tr_id)),
                "test_groups": list(dict.fromkeys(te_td_l := [te_td] + te_id)),
                "tr_t": tr_td, "te_t": [te_td], "tr_i": tr_id, "te_i": te_id,
            })
        validate_group_folds(folds, known_group_ids=set(t_deps) | set(i_deps))

        mix_rows = []
        by_stratum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for fd in folds:
            tr_t_ev = [r for r in t_rows if r["deployment_id"] in fd["tr_t"]][:12]
            tr_i_ev = [r for r in i_rows if r["deployment_id"] in fd["tr_i"]][:12]
            te_t_ev = [r for r in t_rows if r["deployment_id"] in fd["te_t"]][:10]
            te_i_ev = [r for r in i_rows if r["deployment_id"] in fd["te_i"]][:10]
            if not tr_t_ev or not tr_i_ev or not te_t_ev or not te_i_ev:
                continue

            mt = fit_target_model([_load_dclde_clip_at_96k(cidx[r["event_id"]], sr) for r in tr_t_ev], sr, n_components=10, seed=42 + fd["fold"])
            mi = fit_target_model([_load_dclde_clip_at_96k(cidx[r["event_id"]], sr) for r in tr_i_ev], sr, n_components=10, seed=52 + fd["fold"])

            n_p = min(len(te_t_ev), len(te_i_ev))
            for k in range(n_p):
                rt, ri = te_t_ev[k], te_i_ev[k]
                validate_mixture_pair(rt["event_id"], ri["event_id"], rt["pcm_sha256"], ri["pcm_sha256"])
                wt = _load_dclde_clip_at_96k(cidx[rt["event_id"]], sr)
                wi = _load_dclde_clip_at_96k(cidx[ri["event_id"]], sr)
                mix, t_s, i_s, _ = mix_at_sir_snr(wt, wi, 0.0, "inf", rng, "white", sr)
                outs = separate_all_baselines(mix, sr, mt, interf_model=mi, oracle_target=t_s, oracle_non_target=i_s)
                in_sdr = compute_si_sdr(mix, t_s)
                st_lbl = rt["qc_stratum"]
                row = {
                    "fold": fd["fold"], "target_event": rt["event_id"], "interf_event": ri["event_id"],
                    "target_deployment": rt["deployment_id"], "interf_deployment": ri["deployment_id"],
                    "target_stratum": st_lbl, "target_tube_snr_db": rt["contour_tube_snr_db"],
                    "echosounder_flag": rt["echosounder_flag"],
                }
                for mname, est in outs.items():
                    if mname == "unprocessed":
                        continue
                    d = compute_si_sdr(est, t_s) - in_sdr
                    row[mname] = round(d, 3)
                    by_stratum[st_lbl][mname].append(d)
                    by_stratum["ALL"][mname].append(d)
                mix_rows.append(row)

        cohorts_out[coh["name"]] = {
            "status": "evaluated_descriptive_stress",
            "n_target_deployments": len(t_deps),
            "n_interf_deployments": len(i_deps),
            "shared_deployments_isolated": sorted(shared_deps),
            "n_mixtures": len(mix_rows),
            "summary_by_stratum": {
                st: {"n": len(next(iter(md.values()))), **{m: round(float(np.mean(v)), 3) for m, v in md.items()}}
                for st, md in by_stratum.items()
            },
            "per_mixture_rows": mix_rows,
        }

    return {"runtime_s": round(time.perf_counter() - t0, 2), "cohorts": cohorts_out}


def run_experiment_c2_t4(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """T4 Real-Recording Multi-Whistle Contour Tracking (ZERO SI-SDR on natural mixtures)."""
    t0 = time.perf_counter()
    rec_rows = list(csv.DictReader(open(os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv"), encoding="utf-8")))
    cidx = json.load(open(os.path.join(RESULTS_DIR, "gate2e_dclde2011_contours_index.json"), encoding="utf-8"))
    ev_rows = list(csv.DictReader(open(os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"), encoding="utf-8")))
    sr_eval = 96000
    t4c = cfg["exp_c_dclde2011_stress"]["c2_t4_tracking"]
    win_s = float(t4c["window_s"])

    # Fit a generic odontocete whistle model strictly on development-split DCLDE 2011 isolated clips (held-out from evaluation split!)
    dev_ev = [r for r in ev_rows if r["orig_dclde_split"] == "development" and r["qc_stratum"] == "CLEAN_HIGH_SNR_GE3DB"][:15]
    mt_dev = fit_target_model([_load_dclde_clip_at_96k(cidx[r["event_id"]], sr_eval) for r in dev_ev], sr_eval, n_components=12, seed=77)

    # Select evaluation-split recordings with rich natural whistle activity (performance-blind!)
    eval_recs = [r for r in rec_rows if r["orig_dclde_split"] == "evaluation" and int(r["n_total_contours"]) >= 15][:10]
    seg_results = []
    noise_only_fa = defaultdict(int)
    noise_only_n = 0
    spec_examples = []

    for r in eval_recs:
        sp, bn = r["species"], r["raw_recording_id"]
        wav_p = os.path.join(DCLDE_WAV_DIR, f"{sp}__{bn}.wav")
        ann_p = os.path.join(DCLDE_ANN_DIR, f"{r['orig_dclde_split']}__{sp}__{bn}.ann")
        parsed = parse_silbido_ann_strict(open(ann_p, "rb").read())
        info = sf.info(wav_p)
        dur_tot = info.frames / info.samplerate
        if dur_tot < win_s + 2.0:
            continue

        # Find first 10s window with >= min_contours_per_window natural contours
        chosen_t0 = None
        chosen_gt = []
        for cand_t0 in np.arange(5.0, max(6.0, dur_tot - win_s - 2.0), win_s):
            gts = [
                {"times_s": np.array(c.times_s) - cand_t0, "freqs_hz": np.array(c.freqs_hz),
                 "t0_s": c.t0_s - cand_t0, "t1_s": c.t1_s - cand_t0}
                for c in parsed.contours
                if c.t0_s >= cand_t0 + 0.1 and c.t1_s <= cand_t0 + win_s - 0.1 and (c.t1_s - c.t0_s) >= 0.20
            ]
            if len(gts) >= int(t4c["min_contours_per_window"]):
                chosen_t0 = float(cand_t0)
                chosen_gt = gts
                break

        if chosen_t0 is not None:
            s0 = int(round(chosen_t0 * info.samplerate))
            s1 = int(round((chosen_t0 + win_s) * info.samplerate))
            x, sr_orig = sf.read(wav_p, start=s0, stop=s1, dtype="float64", always_2d=True)
            x0 = x[:, 0]
            if sr_orig != sr_eval:
                g = math.gcd(int(sr_orig), sr_eval)
                x0 = signal.resample_poly(x0, sr_eval // g, int(sr_orig) // g)
            outs = separate_all_baselines(x0, sr_eval, mt_dev)
            row = {
                "recording_id": bn, "species": sp, "region": r["region"],
                "deployment_id": r["deployment_id"], "t0_s": chosen_t0, "n_gt_contours": len(chosen_gt),
            }
            for fname, sig_in in [
                ("raw", outs["unprocessed"]),
                ("M1p_wiener_target_only", outs["M1p_wiener_target_only"]),
                ("M3_nmf_target_only", outs["M3_nmf_target_only"]),
                ("TF_ridge_mask", outs["TF_ridge_mask"]),
            ]:
                preds = track_whistle_contours(sig_in, sr_eval)
                m = match_contours_one_to_one(
                    preds, chosen_gt,
                    min_time_overlap_s=float(t4c["match_min_time_overlap_s"]),
                    max_freq_err_hz=float(t4c["match_max_freq_err_hz"]),
                )
                row[f"{fname}_f1"] = m["f1"]
                row[f"{fname}_prec"] = m["precision"]
                row[f"{fname}_rec"] = m["recall"]
                row[f"{fname}_cov"] = m["mean_coverage"]
                row[f"{fname}_fp"] = m["fp"]
            seg_results.append(row)
            if len(spec_examples) < 2:
                spec_examples.append({
                    "title": f"{sp} ({r['region']} {r['deployment_date']}, GT={len(chosen_gt)})",
                    "raw": x0[: int(5.0 * sr_eval)], "sr": sr_eval,
                    "gt": [g for g in chosen_gt if g["t0_s"] < 5.0],
                    "preds_raw": [p for p in track_whistle_contours(x0[: int(5.0 * sr_eval)], sr_eval)],
                    "preds_m3": [p for p in track_whistle_contours(outs["M3_nmf_target_only"][: int(5.0 * sr_eval)], sr_eval)],
                })

        # Also check 1 noise-only 5s window (zero annotated contours) for false-alarm measurement
        if noise_only_n < 6:
            for cand_t0 in np.arange(5.0, max(6.0, dur_tot - 7.0), 5.0):
                any_c = any(c.t0_s < cand_t0 + 5.5 and c.t1_s > cand_t0 - 0.5 for c in parsed.contours)
                if not any_c:
                    s0 = int(round(cand_t0 * info.samplerate))
                    s1 = int(round((cand_t0 + 5.0) * info.samplerate))
                    x, sr_orig = sf.read(wav_p, start=s0, stop=s1, dtype="float64", always_2d=True)
                    x0 = x[:, 0]
                    if sr_orig != sr_eval:
                        g = math.gcd(int(sr_orig), sr_eval)
                        x0 = signal.resample_poly(x0, sr_eval // g, int(sr_orig) // g)
                    outs = separate_all_baselines(x0, sr_eval, mt_dev)
                    for fname, sig_in in [
                        ("raw", outs["unprocessed"]),
                        ("M1p_wiener_target_only", outs["M1p_wiener_target_only"]),
                        ("M3_nmf_target_only", outs["M3_nmf_target_only"]),
                        ("TF_ridge_mask", outs["TF_ridge_mask"]),
                    ]:
                        noise_only_fa[fname] += len(track_whistle_contours(sig_in, sr_eval))
                    noise_only_n += 1
                    break

    agg = {}
    for fname in ("raw", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask"):
        agg[fname] = {
            "mean_f1": round(float(np.mean([r[f"{fname}_f1"] for r in seg_results])), 4) if seg_results else None,
            "mean_precision": round(float(np.mean([r[f"{fname}_prec"] for r in seg_results])), 4) if seg_results else None,
            "mean_recall": round(float(np.mean([r[f"{fname}_rec"] for r in seg_results])), 4) if seg_results else None,
            "mean_coverage": round(float(np.mean([r[f"{fname}_cov"] for r in seg_results])), 4) if seg_results else None,
            "total_fp_on_active_windows": sum(r[f"{fname}_fp"] for r in seg_results),
            "total_fa_on_noise_only_windows": noise_only_fa[fname],
        }
    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_active_windows": len(seg_results),
        "total_gt_contours": sum(r["n_gt_contours"] for r in seg_results),
        "n_noise_only_windows_5s": noise_only_n,
        "summary_by_frontend": agg,
        "per_window_rows": seg_results,
    }, spec_examples


# ====================== PUBLICATION-GRADE FIGURES (ALL MACHINE-GENERATED) ======================

def generate_figures(res_a: dict, res_b: dict, res_c1: dict, res_c2: dict, spec_ex: list[dict]) -> None:
    # Fig 1: Exp A Performance Surface & Failure Boundaries
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=150)
    snrs = ["-5.0", "0.0", "5.0", "10.0", "20.0", "inf"]
    ovs = ["low", "medium", "high_crossing"]
    mat_m3 = np.zeros((3, 6))
    mat_diff = np.zeros((3, 6))
    for r in res_a["grid_rows"]:
        if float(r["sir_db"]) != 0.0:
            continue
        i = ovs.index(r["overlap"])
        j = snrs.index(r["snr_db"])
        mat_m3[i, j] = r["M3_nmf_target_only_mean"]
        mat_diff[i, j] = r["M3_nmf_target_only_mean"] - r["M1p_wiener_target_only_mean"]

    im0 = axes[0].imshow(mat_m3, aspect="auto", cmap="RdYlGn", vmin=-2, vmax=12)
    axes[0].set_xticks(range(6)); axes[0].set_xticklabels(snrs, fontsize=8)
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels(ovs, fontsize=8)
    axes[0].set_xlabel("Input SNR (dB)"); axes[0].set_title("Exp A: M3 Target-Only ΔSI-SDR (SIR=0 dB)")
    for i in range(3):
        for j in range(6):
            axes[0].text(j, i, f"{mat_m3[i,j]:+.1f}", ha="center", va="center", fontsize=8, color="black")
    plt.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(mat_diff, aspect="auto", cmap="coolwarm", vmin=-4, vmax=6)
    axes[1].set_xticks(range(6)); axes[1].set_xticklabels(snrs, fontsize=8)
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels(ovs, fontsize=8)
    axes[1].set_xlabel("Input SNR (dB)"); axes[1].set_title("M3 Target-Only − M1p Wiener (Equal Info)")
    for i in range(3):
        for j in range(6):
            axes[1].text(j, i, f"{mat_diff[i,j]:+.1f}", ha="center", va="center", fontsize=8, color="black")
    plt.colorbar(im1, ax=axes[1], shrink=0.8)

    # Panel 3: Bandwidth ablation & 2x2 surrogate
    bw = res_a["bandwidth_ablation"]
    s2 = res_a["surrogate_2x2_M3_target_only"]
    lbls = ["Fullband\nM3", "BL vs\nFB truth", "BL vs\nCB truth", "Orig→\nOrig", "Surr→\nSurr"]
    vals = [
        bw["fullband_M3_delta_sisdr_db"], bw["bandlimited_M3_vs_fullband_truth_delta_sisdr_db"],
        bw["bandlimited_M3_vs_commonband_truth_delta_sisdr_db"],
        s2["orig_train__orig_test"], s2["surr_train__surr_test"],
    ]
    axes[2].bar(range(len(lbls)), vals, color=["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4", "#9467bd"])
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].axhline(1.5, color="gray", linestyle="--", linewidth=0.8, label="1.5 dB ref")
    axes[2].set_xticks(range(len(lbls))); axes[2].set_xticklabels(lbls, fontsize=8)
    axes[2].set_ylabel("ΔSI-SDR (dB)"); axes[2].set_title("Bandwidth Reference & Surrogate Diagnostics")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_gate2e_expA_surface_and_boundaries.png"), dpi=150)
    plt.close(fig)

    # Fig 2: Exp B Azores 5-Fold Group CV + Background Negative Control
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=150)
    models_plot = ["M0_bandpass", "M1_stationary_psd", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask", "M1p_wiener_two_class", "M3_nmf_two_class"]
    s0 = res_b["summary_mean_delta_sisdr_by_sir"]["0.0"]
    vals_b = [s0[m] for m in models_plot]
    cols_b = ["#7f7f7f", "#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#17becf", "#9467bd"]
    axes[0].barh(range(len(models_plot)), vals_b, color=cols_b)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].axvline(1.5, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_yticks(range(len(models_plot))); axes[0].set_yticklabels(models_plot, fontsize=8)
    axes[0].set_xlabel("Mean ΔSI-SDR (dB, SIR=0 dB, 5-fold group CV)")
    axes[0].set_title("Exp B: Azores Dev Archive (Observed-Clip Recovery)")

    # Right panel: Signal-trained vs Background-only negative control
    bg = res_b["background_only_negative_control_sir0"]
    x_p = np.arange(2)
    axes[1].bar(x_p - 0.18, [s0["M1p_wiener_target_only"], s0["M3_nmf_target_only"]], 0.35, label="Whistle-trained", color="#2ca02c")
    axes[1].bar(x_p + 0.18, [bg["M1p_wiener_target_only"], bg["M3_nmf_target_only"]], 0.35, label="Background-only Neg Control", color="#d62728")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x_p); axes[1].set_xticklabels(["M1p Wiener\n(Target-Only)", "M3 NMF\n(Target-Only)"])
    axes[1].set_ylabel("Mean ΔSI-SDR (dB, SIR=0 dB)")
    axes[1].set_title("Exp B: Recording-Background Shortcut Negative Control")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_gate2e_expB_azores_groupcv.png"), dpi=150)
    plt.close(fig)

    # Fig 3: Exp C1 (DCLDE T2 Stress) + Exp C2 (DCLDE T4 Contour Tracking)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), dpi=150)
    sc_coh = res_c1["cohorts"]["SoCal_Tursiops_vs_Delphinus"]["summary_by_stratum"]
    strata_order = [s for s in ("CLEAN_HIGH_SNR_GE3DB", "STRESS_LOW_SNR_LT3DB", "STRESS_ECHOSOUNDER_ARTIFACT", "ALL") if s in sc_coh]
    xp = np.arange(len(strata_order))
    w = 0.24
    for k, (m, col) in enumerate([("M1p_wiener_target_only", "#1f77b4"), ("M3_nmf_target_only", "#2ca02c"), ("TF_ridge_mask", "#ff7f0e")]):
        axes[0].bar(xp + (k - 1) * w, [sc_coh[s][m] for s in strata_order], w, label=m, color=col)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([f"{s.replace('STRESS_', '').replace('_GE3DB', '')}\n(n={sc_coh[s]['n']})" for s in strata_order], fontsize=7.5)
    axes[0].set_ylabel("Mean ΔSI-SDR (dB, Observed-Clip)")
    axes[0].set_title("Exp C1: DCLDE SoCal Tursiops×Delphinus Stress Strata")
    axes[0].legend(fontsize=7.5)

    t4s = res_c2["summary_by_frontend"]
    fnames = ["raw", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask"]
    xf = np.arange(len(fnames))
    axes[1].bar(xf - 0.2, [t4s[f]["mean_precision"] for f in fnames], 0.2, label="Precision", color="#1f77b4")
    axes[1].bar(xf, [t4s[f]["mean_recall"] for f in fnames], 0.2, label="Recall", color="#2ca02c")
    axes[1].bar(xf + 0.2, [t4s[f]["mean_f1"] for f in fnames], 0.2, label="F1", color="#ff7f0e")
    axes[1].set_xticks(xf)
    axes[1].set_xticklabels(["Raw", "Post-M1p", "Post-M3", "Post-TF\nRidge"], fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("1-to-1 Contour Matching Score")
    axes[1].set_title(f"Exp C2 (T4): Natural PAM Tracking (n={res_c2['n_active_windows']} wins, GT={res_c2['total_gt_contours']})")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_gate2e_expC_dclde_stress_and_t4.png"), dpi=150)
    plt.close(fig)

    # Fig 4: Exp C2 Real PAM Spectrogram with Silbido GT & Blind Tracker Overlay
    if spec_ex:
        fig, axes = plt.subplots(1, len(spec_ex), figsize=(6.5 * len(spec_ex), 4.2), dpi=150)
        if len(spec_ex) == 1:
            axes = [axes]
        for ax, ex in zip(axes, spec_ex):
            f, t, sxx = signal.spectrogram(ex["raw"], fs=ex["sr"], nperseg=1024, noverlap=768)
            m = f <= 30000.0
            ax.pcolormesh(t, f[m] / 1000.0, 10 * np.log10(sxx[m, :] + 1e-18), shading="auto", cmap="magma")
            for k, g in enumerate(ex["gt"]):
                ax.plot(g["times_s"], g["freqs_hz"] / 1000.0, color="cyan", linewidth=1.2, alpha=0.9, label="Silbido GT" if k == 0 else None)
            for k, p in enumerate(ex["preds_m3"]):
                ax.plot(p["times_s"], p["freqs_hz"] / 1000.0, color="lime", linestyle="--", linewidth=1.0, alpha=0.9, label="Post-M3 Tracker" if k == 0 else None)
            ax.set_xlim(0, 5.0); ax.set_ylim(0, 30.0)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Freq (kHz)")
            ax.set_title(ex["title"], fontsize=9)
            ax.legend(fontsize=7.5, loc="upper right")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig_gate2e_expC2_spectrogram_examples.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    cfg_path = os.path.join(DOCS_DIR, "GATE2E_CONFIG.yaml")
    rec_path = os.path.join(DOCS_DIR, "GATE2E_FREEZE_RECEIPT.json")
    leg_path = os.path.join(DOCS_DIR, "GATE2_CONFIG_DRAFT.yaml")

    # Authoritative Gate 2E preflight guard (fail-closed, clean git required!)
    preflight = run_gate2e_preflight(
        REPO_DIR, cfg_path, rec_path, legacy_gate2_config_path=leg_path, require_clean_git=True
    )
    cfg = load_yaml_strict(cfg_path)
    print("Preflight PASSED:", json.dumps(preflight), flush=True)

    print("Running Experiment A (Controlled Synthetic FM)...", flush=True)
    res_a = run_experiment_a(cfg)
    print(f"  Exp A done in {res_a['runtime_s']}s", flush=True)

    print("Running Experiment B (Azores 5-Fold Parent-Recording Group CV)...", flush=True)
    res_b = run_experiment_b(cfg)
    print(f"  Exp B done in {res_b['runtime_s']}s", flush=True)

    print("Running Experiment C1 (DCLDE 2011 Semi-Synthetic Stress T2)...", flush=True)
    res_c1 = run_experiment_c1_t2(cfg)
    print(f"  Exp C1 done in {res_c1['runtime_s']}s", flush=True)

    print("Running Experiment C2 (DCLDE 2011 Natural Multi-Whistle Tracking T4)...", flush=True)
    res_c2, spec_ex = run_experiment_c2_t4(cfg)
    print(f"  Exp C2 done in {res_c2['runtime_s']}s", flush=True)

    print("Generating publication figures...", flush=True)
    generate_figures(res_a, res_b, res_c1, res_c2, spec_ex)

    peak_ram_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    total_runtime_s = round(time.perf_counter() - t_start, 2)

    master = {
        "utc_completed": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preflight": preflight,
        "total_runtime_s": total_runtime_s,
        "peak_ram_mb": peak_ram_mb,
        "exp_a": res_a,
        "exp_b": {k: v for k, v in res_b.items() if k != "per_mixture_rows"},
        "exp_c1": {
            "runtime_s": res_c1["runtime_s"],
            "cohorts": {k: {kk: vv for kk, vv in v.items() if kk != "per_mixture_rows"} for k, v in res_c1["cohorts"].items()},
        },
        "exp_c2": res_c2,
    }
    with open(os.path.join(RESULTS_DIR, "gate2e_benchmark_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(master, fp, indent=2)
    with open(os.path.join(RESULTS_DIR, "gate2e_expB_per_mixture.json"), "w", encoding="utf-8") as fp:
        json.dump(res_b["per_mixture_rows"], fp, indent=2)
    with open(os.path.join(RESULTS_DIR, "gate2e_expC1_per_mixture.json"), "w", encoding="utf-8") as fp:
        json.dump({k: v.get("per_mixture_rows", []) for k, v in res_c1["cohorts"].items()}, fp, indent=2)

    print(f"ALL GATE 2E EXPERIMENTS COMPLETED in {total_runtime_s}s, peak RAM={peak_ram_mb} MB", flush=True)


if __name__ == "__main__":
    main()
