"""Gate 2E.1 Authoritative Bounded Engineering Follow-Up Benchmark (CPU-only, Fail-Closed).

Executes all four Gate 2E.1 priorities strictly after clean-git freeze preflight:
- Priority 1 (Exp C2): Deployment-safe natural PAM contour tracking (T4) across ALL 20 official
  DCLDE 2011 evaluation recordings (17 deployments, 246 x 10.0 s non-overlapping windows:
  226 strictly new + 20 legacy-overlapping; 229 active + 17 no-annotated-contour = 170 s),
  comparing raw, M0_bandpass, M1p_wiener_target_only, M3_nmf_target_only, and TF_ridge_mask
  under both strict overlap-ratio matching (primary: >=0.15 s, >=30% GT & pred overlap, <=1500 Hz)
  and legacy Gate 2E matching (sensitivity), with deployment-level macro F1, cluster bootstrap 95% CI,
  paired Wilcoxon test, and leave-one-deployment-out (LOO) sensitivity.
- Priority 2 (Exp B): Information-matched Azores background confounding audit (rank=12, matched
  training frames & RMS) comparing full-clip, min-energy 80 ms BG, legacy 40 ms edge BG,
  background-only species classification, and counterfactual clean-FM + Azores-BG swap.
- Priority 3 (Exp C1): Full-deployment-coverage balanced 3-fold stress benchmark on DCLDE 2011
  (SoCal 3x14 = 26 pairs; Palmyra 3x8 = 15 pairs; 100% candidate deployment participation)
  with explicit shared-date stratum isolation and active estimated SIR logging.
- Priority 4 (Exp A): Targeted semantic/implementation corrections (lowpass_12khz_white renaming,
  achieved-SNR rescaled impulsive ping, paired 2x2 surrogate mixtures, filter-only absolute vs
  delta SI-SDR separation, and measured PSD overlap / exact WDO diagnostics).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import resource
import sys
import time
import zipfile
from collections import defaultdict
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import optimize, signal, stats
from sklearn.linear_model import LogisticRegression

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = BASE if os.path.exists(os.path.join(BASE, ".git")) else os.path.dirname(BASE)
sys.path.insert(0, BASE)

from src.gate2e_1_guard import (
    assert_oracle_isolated,
    load_yaml_strict,
    run_gate2e_1_preflight,
    validate_disjoint_groups,
    validate_mixture_pair,
)
from src.gate2e_baselines import (
    compute_si_sdr,
    fit_target_model,
    separate_all_baselines,
    track_whistle_contours,
)
from src.silbido_parser import parse_silbido_ann_strict
from src.surrogates import phase_randomized_surrogate

DOCS = os.path.join(BASE, "docs")
RESULTS = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figures")
ANN_ROOT = os.path.join(BASE, "data/raw/external_candidates/dclde2011/ann")
WAV_ROOT = os.path.join(BASE, "data/raw/external_candidates/dclde2011/wav")
AZORES_DIR = os.path.join(BASE, "data/raw/external")


# ====================== SHARED HELPERS ======================

def resample_to_sr(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return x.astype(np.float64)
    g = math.gcd(orig_sr, target_sr)
    return signal.resample_poly(x, target_sr // g, orig_sr // g).astype(np.float64)


def mix_at_sir_snr(
    target: np.ndarray,
    interf: np.ndarray,
    sir_db: float,
    snr_db: float | None,
    rng: np.random.Generator,
    noise_wave: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n = min(len(target), len(interf))
    t = target[:n].astype(np.float64)
    i = interf[:n].astype(np.float64)
    t = t / (np.sqrt(np.mean(t ** 2)) + 1e-12)
    i = i / (np.sqrt(np.mean(i ** 2)) + 1e-12)
    i_scaled = i * (10.0 ** (-sir_db / 20.0))
    clean_mix = t + i_scaled
    if snr_db is None or math.isinf(snr_db):
        return clean_mix, t, i_scaled, float("inf")
    if noise_wave is None:
        nw = rng.standard_normal(n)
    else:
        if len(noise_wave) < n:
            reps = int(math.ceil(n / len(noise_wave)))
            nw = np.tile(noise_wave, reps)[:n].astype(np.float64)
        else:
            nw = noise_wave[:n].astype(np.float64)
    nw = nw - np.mean(nw)
    nw = nw / (np.sqrt(np.mean(nw ** 2)) + 1e-12)
    noise_scaled = nw * (10.0 ** (-snr_db / 20.0))
    achieved_snr = float(10.0 * np.log10((np.mean(t ** 2) + 1e-12) / (np.mean(noise_scaled ** 2) + 1e-12)))
    return clean_mix + noise_scaled, t, i_scaled + noise_scaled, achieved_snr


def match_contours_strict(
    pred_contours: list[dict[str, Any]],
    gt_contours: list[dict[str, Any]],
    *,
    min_time_overlap_s: float = 0.15,
    min_rel_overlap_gt: float = 0.30,
    min_rel_overlap_pred: float = 0.30,
    max_freq_err_hz: float = 1500.0,
) -> dict[str, Any]:
    """One-to-one Hungarian matching maximizing valid matches then minimizing median freq error."""
    n_p, n_g = len(pred_contours), len(gt_contours)
    if n_p == 0 or n_g == 0:
        return {
            "tp": 0, "fp": n_p, "fn": n_g,
            "precision": 0.0 if n_p > 0 else 1.0,
            "recall": 0.0 if n_g > 0 else 1.0,
            "f1": 1.0 if (n_p == 0 and n_g == 0) else 0.0,
            "mean_coverage": 0.0,
            "mean_freq_rmse_hz": None,
            "fragmented_gt_count": 0,
        }

    # Cost matrix: valid matches get cost = median_freq_err (0..1500), invalid get BIG_COST
    BIG_COST = 1e6
    cost = np.full((n_p, n_g), BIG_COST, dtype=np.float64)
    cov_mat = np.zeros((n_p, n_g), dtype=np.float64)
    rmse_mat = np.full((n_p, n_g), np.nan, dtype=np.float64)
    valid_mask = np.zeros((n_p, n_g), dtype=bool)

    for pi, p in enumerate(pred_contours):
        pt = np.asarray(p["times_s"], dtype=np.float64)
        pf = np.asarray(p["freqs_hz"], dtype=np.float64)
        p_dur = max(float(p["t1_s"] - p["t0_s"]), 1e-6)
        for gi, g in enumerate(gt_contours):
            ov0 = max(float(p["t0_s"]), float(g["t0_s"]))
            ov1 = min(float(p["t1_s"]), float(g["t1_s"]))
            ov = ov1 - ov0
            if ov < min_time_overlap_s:
                continue
            g_dur = max(float(g["t1_s"] - g["t0_s"]), 1e-6)
            rel_g = ov / g_dur
            rel_p = ov / p_dur
            if rel_g < min_rel_overlap_gt or rel_p < min_rel_overlap_pred:
                continue
            gt = np.asarray(g["times_s"], dtype=np.float64)
            gf = np.asarray(g["freqs_hz"], dtype=np.float64)
            grid = np.linspace(ov0, ov1, 25)
            p_interp = np.interp(grid, pt, pf)
            g_interp = np.interp(grid, gt, gf)
            diff = np.abs(p_interp - g_interp)
            med_err = float(np.median(diff))
            if med_err <= max_freq_err_hz:
                valid_mask[pi, gi] = True
                cost[pi, gi] = med_err
                cov_mat[pi, gi] = rel_g
                rmse_mat[pi, gi] = float(np.sqrt(np.mean(diff ** 2)))

    r_ind, c_ind = optimize.linear_sum_assignment(cost)
    tp = 0
    covs = []
    rmses = []
    for ri, ci in zip(r_ind, c_ind):
        if valid_mask[ri, ci]:
            tp += 1
            covs.append(float(cov_mat[ri, ci]))
            rmses.append(float(rmse_mat[ri, ci]))

    # Fragmentation: count GT contours matched by >=2 distinct predictions passing time/freq criteria
    frag_gt = int(np.sum(np.sum(valid_mask, axis=0) >= 2))
    fp = n_p - tp
    fn = n_g - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "mean_coverage": float(np.mean(covs)) if covs else 0.0,
        "mean_freq_rmse_hz": float(np.mean(rmses)) if rmses else None,
        "fragmented_gt_count": frag_gt,
    }


def group_bootstrap_ci(vals: list[float], n_boot: int = 4000, seed: int = 2026) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n_groups": 0, "mean": None, "ci95_lo": None, "ci95_hi": None, "wilcoxon_p": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if n >= 5 and np.any(arr != 0):
        try:
            w_p = float(stats.wilcoxon(arr).pvalue)
        except Exception:
            w_p = None
    else:
        w_p = None
    return {
        "n_groups": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "wilcoxon_p": w_p,
    }


# ====================== PRIORITY 1: EXP C2 (ALL 246 WINDOWS, DEPLOYMENT-SAFE) ======================

def run_exp_c2_full(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    sr_t = int(cfg["exp_c2_natural_tracking"]["sr_hz"])
    f_min = float(cfg["exp_c2_natural_tracking"]["f_min_hz"])
    f_max = float(cfg["exp_c2_natural_tracking"]["f_max_hz"])
    min_dur = float(cfg["exp_c2_natural_tracking"]["min_dur_s"])
    n_comp = int(cfg["exp_c2_natural_tracking"]["n_components"])
    pm = cfg["exp_c2_natural_tracking"]["primary_matching"]
    lm = cfg["exp_c2_natural_tracking"]["sensitivity_legacy_matching"]

    c_idx = json.load(open(os.path.join(RESULTS, "gate2e_dclde2011_contours_index.json")))
    tr_manifest = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv"))))
    win_manifest = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_WINDOW_MANIFEST.csv"))))
    rec_manifest = {
        r["raw_recording_id"]: r
        for r in csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv")))
    }

    def load_train_waves(role: str) -> tuple[list[np.ndarray], list[str]]:
        waves, deps = [], []
        for row in tr_manifest:
            if row["train_set_role"] != role:
                continue
            meta = c_idx[row["event_id"]]
            wav, sr = sf.read(meta["wav_path"], start=int(meta["s0"]), stop=int(meta["s1"]), dtype="float64", always_2d=True)
            waves.append(resample_to_sr(wav[:, 0], int(sr), sr_t))
            deps.append(row["deployment_id"])
        return waves, sorted(set(deps))

    tr_waves_prim, tr_deps_prim = load_train_waves("primary_disjoint_balanced")
    tr_waves_sens, tr_deps_sens = load_train_waves("sensitivity_clean_disjoint_15")
    eval_deps = sorted({w["deployment_id"] for w in win_manifest})
    validate_disjoint_groups(tr_deps_prim, eval_deps, label="C2_runtime_primary")
    validate_disjoint_groups(tr_deps_sens, eval_deps, label="C2_runtime_sensitivity")

    model_prim = fit_target_model(tr_waves_prim, sr_t, n_components=n_comp, seed=2026)
    model_sens = fit_target_model(tr_waves_sens, sr_t, n_components=n_comp, seed=2026)

    # Pre-parse .ann files per eval recording once
    ann_cache: dict[str, list[Any]] = {}
    wav_path_cache: dict[str, str] = {}
    for w in win_manifest:
        rid = w["raw_recording_id"]
        if rid not in ann_cache:
            rm = rec_manifest[rid]
            ann_p = os.path.join(ANN_ROOT, f"{rm['orig_dclde_split']}__{rm['species']}__{rid}.ann")
            ann_cache[rid] = parse_silbido_ann_strict(open(ann_p, "rb").read()).contours
            wav_path_cache[rid] = os.path.join(WAV_ROOT, f"{rm['species']}__{rid}.wav")

    frontends = ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "M3_nmf_sens_clean15", "TF_ridge_mask"]
    for fe in frontends:
        assert_oracle_isolated(fe, uses_ground_truth_contours=False)

    per_window_rows = []
    for wi, w in enumerate(win_manifest):
        if wi % 40 == 0:
            print(f"    C2 progress: {wi}/{len(win_manifest)} ({round(time.perf_counter()-t0,1)}s)", flush=True)
        rid = w["raw_recording_id"]
        wt0 = float(w["t0_s"])
        wt1 = float(w["t1_s"])
        sr_orig = int(w["sr_hz"])
        wp = wav_path_cache[rid]
        info = sf.info(wp)
        s0 = int(round(wt0 * info.samplerate))
        s1 = min(info.frames, int(round(wt1 * info.samplerate)))
        seg, sr_r = sf.read(wp, start=s0, stop=s1, dtype="float64", always_2d=True)
        x = resample_to_sr(seg[:, 0], int(sr_r), sr_t)

        # Build eligible GT contours in [0, wt1-wt0] relative time
        gt_contours = []
        for c in ann_cache[rid]:
            if c.t1_s <= wt0 or c.t0_s >= wt1:
                continue
            ta = np.asarray(c.times_s, dtype=np.float64)
            fa = np.asarray(c.freqs_hz, dtype=np.float64)
            m = (ta >= wt0) & (ta <= wt1)
            if np.sum(m) < 2:
                continue
            ct = ta[m] - wt0
            cf = fa[m]
            if float(ct[-1] - ct[0]) < min_dur:
                continue
            if float(np.median(cf)) < f_min or float(np.median(cf)) > f_max:
                continue
            gt_contours.append({"times_s": ct, "freqs_hz": cf, "t0_s": float(ct[0]), "t1_s": float(ct[-1])})

        # Run frontends (NO ground truth passed!)
        seps_prim = separate_all_baselines(x, sr_t, model_prim, seed=42 + wi)
        seps_sens = separate_all_baselines(x, sr_t, model_sens, seed=42 + wi)
        fe_waves = {
            "raw": x,
            "M0_bandpass": seps_prim["M0_bandpass"],
            "M1p_wiener_target_only": seps_prim["M1p_wiener_target_only"],
            "M3_nmf_target_only": seps_prim["M3_nmf_target_only"],
            "M3_nmf_sens_clean15": seps_sens["M3_nmf_target_only"],
            "TF_ridge_mask": seps_prim["TF_ridge_mask"],
        }

        row_out: dict[str, Any] = {
            "window_id": w["window_id"],
            "raw_recording_id": rid,
            "deployment_id": w["deployment_id"],
            "region": w["region"],
            "species": w["species"],
            "t0_s": wt0,
            "t1_s": wt1,
            "window_dur_s": 10.0,
            "density_stratum": w["density_stratum"],
            "has_temporal_overlap": int(w["has_temporal_overlap"]),
            "eval_partition": w["eval_partition"],
            "n_gt_contours": len(gt_contours),
        }
        for fe in frontends:
            preds = track_whistle_contours(
                fe_waves[fe], sr_t, f_min_hz=f_min, f_max_hz=f_max, min_dur_s=min_dur
            )
            m_prim = match_contours_strict(
                preds, gt_contours,
                min_time_overlap_s=float(pm["min_time_overlap_s"]),
                min_rel_overlap_gt=float(pm["min_rel_overlap_gt"]),
                min_rel_overlap_pred=float(pm["min_rel_overlap_pred"]),
                max_freq_err_hz=float(pm["max_freq_err_hz"]),
            )
            m_leg = match_contours_strict(
                preds, gt_contours,
                min_time_overlap_s=float(lm["min_time_overlap_s"]),
                min_rel_overlap_gt=float(lm["min_rel_overlap_gt"]),
                min_rel_overlap_pred=float(lm["min_rel_overlap_pred"]),
                max_freq_err_hz=float(lm["max_freq_err_hz"]),
            )
            row_out[fe] = {
                "n_pred": len(preds),
                "strict": m_prim,
                "legacy": m_leg,
            }
        per_window_rows.append(row_out)

    # Aggregate helper (deployment-weighted macro F1 + micro F1 + FP/min + no-annotated FA/min)
    def summarize_subset(rows: list[dict[str, Any]], rule: str) -> dict[str, Any]:
        active = [r for r in rows if r["n_gt_contours"] > 0]
        neg = [r for r in rows if r["n_gt_contours"] == 0]
        deps = sorted({r["deployment_id"] for r in active})
        fe_summary = {}
        dep_f1_by_fe: dict[str, dict[str, float]] = {fe: {} for fe in frontends}

        for fe in frontends:
            for d in deps:
                dr = [r for r in active if r["deployment_id"] == d]
                dep_f1_by_fe[fe][d] = float(np.mean([r[fe][rule]["f1"] for r in dr]))
            tot_tp = sum(r[fe][rule]["tp"] for r in active)
            tot_fp = sum(r[fe][rule]["fp"] for r in active)
            tot_fn = sum(r[fe][rule]["fn"] for r in active)
            micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
            micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
            micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
            neg_fa = sum(r[fe]["n_pred"] for r in neg)
            neg_min = len(neg) * 10.0 / 60.0
            act_min = len(active) * 10.0 / 60.0
            rmses = [r[fe][rule]["mean_freq_rmse_hz"] for r in active if r[fe][rule]["mean_freq_rmse_hz"] is not None]
            fe_summary[fe] = {
                "deployment_macro_f1": float(np.mean(list(dep_f1_by_fe[fe].values()))) if deps else None,
                "window_macro_f1": float(np.mean([r[fe][rule]["f1"] for r in active])) if active else None,
                "micro_f1": float(micro_f1),
                "micro_precision": float(micro_p),
                "micro_recall": float(micro_r),
                "mean_coverage": float(np.mean([r[fe][rule]["mean_coverage"] for r in active])) if active else None,
                "mean_freq_rmse_hz": float(np.mean(rmses)) if rmses else None,
                "active_fp_per_min": float(tot_fp / act_min) if act_min > 0 else None,
                "zero_detection_active_windows": sum(1 for r in active if r[fe]["n_pred"] == 0),
                "no_annotated_windows_n": len(neg),
                "no_annotated_total_fa": int(neg_fa),
                "no_annotated_fa_per_min": float(neg_fa / neg_min) if neg_min > 0 else None,
                "total_fragmented_gt": sum(r[fe][rule]["fragmented_gt_count"] for r in active),
            }

        # Primary paired contrast: M3_nmf_target_only - raw at deployment level
        paired_m3_raw = [dep_f1_by_fe["M3_nmf_target_only"][d] - dep_f1_by_fe["raw"][d] for d in deps]
        paired_m3_wiener = [dep_f1_by_fe["M3_nmf_target_only"][d] - dep_f1_by_fe["M1p_wiener_target_only"][d] for d in deps]
        paired_sens_raw = [dep_f1_by_fe["M3_nmf_sens_clean15"][d] - dep_f1_by_fe["raw"][d] for d in deps]
        loo_means = [
            float(np.mean([paired_m3_raw[j] for j in range(len(deps)) if j != i]))
            for i in range(len(deps))
        ] if len(deps) > 1 else []

        return {
            "n_windows_total": len(rows),
            "n_active_windows": len(active),
            "n_no_annotated_windows": len(neg),
            "n_active_deployments": len(deps),
            "frontends": fe_summary,
            "paired_M3_minus_raw_deployment": group_bootstrap_ci(paired_m3_raw, seed=20261),
            "paired_M3_minus_Wiener_deployment": group_bootstrap_ci(paired_m3_wiener, seed=20262),
            "paired_M3sens15_minus_raw_deployment": group_bootstrap_ci(paired_sens_raw, seed=20263),
            "loo_M3_minus_raw_range": [float(min(loo_means)), float(max(loo_means))] if loo_means else None,
            "per_deployment_m3_minus_raw": {d: float(dep_f1_by_fe["M3_nmf_target_only"][d] - dep_f1_by_fe["raw"][d]) for d in deps},
            "per_deployment_raw_f1": dep_f1_by_fe["raw"],
            "per_deployment_m3_f1": dep_f1_by_fe["M3_nmf_target_only"],
        }

    strictly_new_rows = [r for r in per_window_rows if r["eval_partition"] == "strictly_new_non_overlapping"]
    legacy_ov_rows = [r for r in per_window_rows if r["eval_partition"] == "overlaps_legacy_10"]

    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "train_deployments_primary": tr_deps_prim,
        "train_deployments_sens15": tr_deps_sens,
        "eval_deployments": eval_deps,
        "all_windows_strict": summarize_subset(per_window_rows, "strict"),
        "all_windows_legacy_rule": summarize_subset(per_window_rows, "legacy"),
        "strictly_new_windows_strict": summarize_subset(strictly_new_rows, "strict"),
        "strictly_new_windows_legacy_rule": summarize_subset(strictly_new_rows, "legacy"),
        "legacy_overlapping_windows_strict": summarize_subset(legacy_ov_rows, "strict"),
        "by_region_strict": {
            reg: summarize_subset([r for r in per_window_rows if r["region"] == reg], "strict")
            for reg in sorted({r["region"] for r in per_window_rows})
        },
        "per_window_rows": per_window_rows,
    }


# ====================== PRIORITY 2: EXP B (INFO-MATCHED BG + COUNTERFACTUAL SWAP) ======================

def run_exp_b_background_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    sr = int(cfg["exp_b_background_confounding"]["sr_hz"])
    rank = int(cfg["exp_b_background_confounding"]["matched_n_components"])
    match_n = int(float(cfg["exp_b_background_confounding"]["matched_train_seconds_per_species"]) * sr)
    sir_db = float(cfg["exp_b_background_confounding"]["sir_db"])

    bg_rows = {
        r["clip_id"]: r
        for r in csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_AZORES_BACKGROUND_MANIFEST.csv")))
    }
    inv_rows = [
        r for r in csv.DictReader(open(os.path.join(DOCS, "RECONCILED_RECORDING_INVENTORY.csv")))
        if r["dataset_id"] == "AZORES_ZENODO_23927414"
    ]
    z_bn = zipfile.ZipFile(os.path.join(AZORES_DIR, "bottlenose_dolphin_Azores.zip"))
    z_rs = zipfile.ZipFile(os.path.join(AZORES_DIR, "rissos_dolphin_Azores.zip"))
    bn_map = {os.path.basename(n): n for n in z_bn.namelist() if n.endswith(".wav")}
    rs_map = {os.path.basename(n): n for n in z_rs.namelist() if n.endswith(".wav")}

    bn_by_rec: dict[str, list[dict]] = defaultdict(list)
    rs_by_rec: dict[str, list[dict]] = defaultdict(list)
    for r in inv_rows:
        is_bn = r["species"] == "Bottlenose_Dolphin"
        zf = z_bn if is_bn else z_rs
        member = (bn_map if is_bn else rs_map)[f"{r['clip_id']}.wav"]
        with zf.open(member) as mf:
            wav, sr_r = sf.read(mf, dtype="float64", always_2d=True)
        x = wav[:, 0]
        bm = bg_rows[r["clip_id"]]
        s0, s1 = int(bm["min_energy_bg_s0"]), int(bm["min_energy_bg_s1"])
        edge_n = int(0.04 * sr)
        bg_min = x[s0:s1]
        bg_edge = np.concatenate([x[:edge_n], x[-edge_n:]]) if len(x) > 2 * edge_n else x
        item = {
            "clip_id": r["clip_id"],
            "raw_recording_id": r["raw_recording_id"],
            "species": r["species"],
            "pcm_sha256": r["pcm_sha256"],
            "wave": x,
            "bg_min80": bg_min,
            "bg_edge80": bg_edge,
            "suspected_residual": int(bm["suspected_residual_whistle_flag"]),
        }
        (bn_by_rec if is_bn else rs_by_rec)[r["raw_recording_id"]].append(item)

    bn_recs = sorted(bn_by_rec.keys())  # 10
    rs_recs = sorted(rs_by_rec.keys())  # 5

    def match_budget(waves: list[np.ndarray]) -> list[np.ndarray]:
        """Normalize each segment RMS and concatenate/tile to EXACTLY match_n samples."""
        normed = [w / (np.sqrt(np.mean(w ** 2)) + 1e-12) for w in waves if len(w) > 0]
        cat = np.concatenate(normed)
        if len(cat) < match_n:
            cat = np.tile(cat, int(math.ceil(match_n / len(cat))))[:match_n]
        else:
            cat = cat[:match_n]
        # Split into 10 equal 0.2s chunks so NMF sees identical frame count & structure
        chunk = match_n // 10
        return [cat[i * chunk : (i + 1) * chunk] for i in range(10)]

    # 1. Parent-recording-disjoint 5-fold CV: info-matched models + BG-only species classification + counterfactual FM swap
    per_mix_rows = []
    bg_clf_accs = []
    cf_scores: dict[str, dict[str, list[float]]] = {
        cond: defaultdict(list) for cond in ("species_matched_bg", "species_swapped_bg", "random_bg")
    }
    rng = np.random.default_rng(202612242)

    for f_i in range(5):
        te_bn = bn_recs[2 * f_i : 2 * f_i + 2]
        tr_bn = [r for r in bn_recs if r not in te_bn]
        te_rs = [rs_recs[f_i]]
        tr_rs = [r for r in rs_recs if r not in te_rs]
        validate_disjoint_groups(tr_bn + tr_rs, te_bn + te_rs, label=f"ExpB_fold{f_i}")

        tr_bn_clips = [c for r in tr_bn for c in bn_by_rec[r][:8]]
        tr_rs_clips = [c for r in tr_rs for c in rs_by_rec[r][:8]]

        # Exactly matched NMF rank=12, 2.0 s training budget, normalized RMS!
        m_bn_full = fit_target_model(match_budget([c["wave"] for c in tr_bn_clips]), sr, n_components=rank, seed=42 + f_i)
        m_rs_full = fit_target_model(match_budget([c["wave"] for c in tr_rs_clips]), sr, n_components=rank, seed=52 + f_i)
        m_bn_minbg = fit_target_model(match_budget([c["bg_min80"] for c in tr_bn_clips]), sr, n_components=rank, seed=42 + f_i)
        m_rs_minbg = fit_target_model(match_budget([c["bg_min80"] for c in tr_rs_clips]), sr, n_components=rank, seed=52 + f_i)
        m_bn_edge = fit_target_model(match_budget([c["bg_edge80"] for c in tr_bn_clips]), sr, n_components=rank, seed=42 + f_i)
        m_rs_edge = fit_target_model(match_budget([c["bg_edge80"] for c in tr_rs_clips]), sr, n_components=rank, seed=52 + f_i)

        # Descriptive species classification from min-energy 80 ms background PSD alone (group CV!)
        def bg_psd_feat(seg: np.ndarray) -> np.ndarray:
            _, pxx = signal.welch(seg / (np.sqrt(np.mean(seg ** 2)) + 1e-12), fs=sr, nperseg=512)
            return np.log10(pxx[:128] + 1e-12)

        X_tr = np.vstack([bg_psd_feat(c["bg_min80"]) for c in tr_bn_clips + tr_rs_clips])
        y_tr = np.array([1] * len(tr_bn_clips) + [0] * len(tr_rs_clips))
        te_bn_clips = [c for r in te_bn for c in bn_by_rec[r][:6]]
        te_rs_clips = [c for r in te_rs for c in rs_by_rec[r][:6]]
        X_te = np.vstack([bg_psd_feat(c["bg_min80"]) for c in te_bn_clips + te_rs_clips])
        y_te = np.array([1] * len(te_bn_clips) + [0] * len(te_rs_clips))
        clf = LogisticRegression(max_iter=500, C=0.5).fit(X_tr, y_tr)
        bg_clf_accs.append(float(np.mean(clf.predict(X_te) == y_te)))

        # Evaluate 56 directed observed-clip mixtures (28 pairs x 2 directions)
        n_pairs = min(len(te_bn_clips), len(te_rs_clips))
        for pi in range(n_pairs):
            cb, cr = te_bn_clips[pi], te_rs_clips[pi]
            validate_mixture_pair(cb["clip_id"], cr["clip_id"], cb["pcm_sha256"], cr["pcm_sha256"])
            for direction, tc, ic, m_full, m_minbg, m_edge in [
                ("BN_vs_RS", cb, cr, m_bn_full, m_bn_minbg, m_bn_edge),
                ("RS_vs_BN", cr, cb, m_rs_full, m_rs_minbg, m_rs_edge),
            ]:
                mix, t_ref, _, _ = mix_at_sir_snr(tc["wave"], ic["wave"], sir_db, None, rng)
                in_s = compute_si_sdr(mix, t_ref)
                s_full = separate_all_baselines(mix, sr, m_full, seed=10 + f_i)
                s_min = separate_all_baselines(mix, sr, m_minbg, seed=10 + f_i)
                s_edg = separate_all_baselines(mix, sr, m_edge, seed=10 + f_i)
                per_mix_rows.append({
                    "fold": f_i,
                    "direction": direction,
                    "target_clip_id": tc["clip_id"],
                    "target_parent_rec": tc["raw_recording_id"],
                    "target_pcm_sha256": tc["pcm_sha256"],
                    "interf_clip_id": ic["clip_id"],
                    "interf_parent_rec": ic["raw_recording_id"],
                    "interf_pcm_sha256": ic["pcm_sha256"],
                    "ref_len_samples": len(t_ref),
                    "M1p_full_delta": float(compute_si_sdr(s_full["M1p_wiener_target_only"], t_ref) - in_s),
                    "M3_full_matched_delta": float(compute_si_sdr(s_full["M3_nmf_target_only"], t_ref) - in_s),
                    "M3_min80bg_matched_delta": float(compute_si_sdr(s_min["M3_nmf_target_only"], t_ref) - in_s),
                    "M3_edge80bg_matched_delta": float(compute_si_sdr(s_edg["M3_nmf_target_only"], t_ref) - in_s),
                })

        # Counterfactual Clean-Truth FM + Azores Independent Parent Background Swap
        n_cf = int(cfg["exp_b_background_confounding"]["counterfactual_n_trials_per_fold"])
        cf_snr = float(cfg["exp_b_background_confounding"]["counterfactual_snr_db"])
        n_s = int(0.6 * sr)
        t_ax = np.arange(n_s) / sr
        for ci in range(n_cf):
            # Clean synthetic target FM (7-12 kHz) + interferer FM (13-18 kHz)
            f_t = 7500.0 + 4000.0 * (t_ax / 0.6) + 500.0 * np.sin(2 * np.pi * 3.0 * t_ax)
            f_i = 13500.0 + 3500.0 * (1.0 - t_ax / 0.6)
            w_t = np.cos(2 * np.pi * np.cumsum(f_t) / sr) * signal.windows.tukey(n_s, 0.1)
            w_i = np.cos(2 * np.pi * np.cumsum(f_i) / sr) * signal.windows.tukey(n_s, 0.1)
            bg_bn = te_bn_clips[ci % len(te_bn_clips)]["bg_min80"]
            bg_rs = te_rs_clips[ci % len(te_rs_clips)]["bg_min80"]
            bg_rand = rng.standard_normal(n_s)
            for cond, bg_use in [
                ("species_matched_bg", bg_bn),
                ("species_swapped_bg", bg_rs),
                ("random_bg", bg_rand),
            ]:
                mix_cf, t_clean, _, _ = mix_at_sir_snr(w_t, w_i, 0.0, cf_snr, rng, noise_wave=bg_use)
                in_cf = compute_si_sdr(mix_cf, t_clean)
                out_full = separate_all_baselines(mix_cf, sr, m_bn_full, seed=70 + ci)
                out_bg = separate_all_baselines(mix_cf, sr, m_bn_minbg, seed=70 + ci)
                cf_scores[cond]["M3_full_trained"].append(float(compute_si_sdr(out_full["M3_nmf_target_only"], t_clean) - in_cf))
                cf_scores[cond]["M3_bg_trained"].append(float(compute_si_sdr(out_bg["M3_nmf_target_only"], t_clean) - in_cf))

    # Aggregate at parent-recording unit (K = 15 parent recordings)
    by_rec = defaultdict(list)
    for row in per_mix_rows:
        by_rec[row["target_parent_rec"]].append(row)
    rec_means = {
        k: [float(np.mean([r[k] for r in rows])) for rows in by_rec.values()]
        for k in ("M1p_full_delta", "M3_full_matched_delta", "M3_min80bg_matched_delta", "M3_edge80bg_matched_delta")
    }
    diff_full_vs_minbg = [a - b for a, b in zip(rec_means["M3_full_matched_delta"], rec_means["M3_min80bg_matched_delta"])]

    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_directed_mixtures": len(per_mix_rows),
        "n_unique_clip_pairs": len(per_mix_rows) // 2,
        "n_parent_recordings": len(by_rec),
        "matched_budget": {"n_components": rank, "train_seconds_per_species": 2.0, "rms_normalized": True},
        "parent_recording_level_summary": {k: group_bootstrap_ci(v, seed=300 + i) for i, (k, v) in enumerate(rec_means.items())},
        "full_minus_min80bg_parent_level": group_bootstrap_ci(diff_full_vs_minbg, seed=399),
        "bg_only_species_clf_5fold_acc": {"mean": float(np.mean(bg_clf_accs)), "per_fold": bg_clf_accs},
        "counterfactual_clean_fm_bg_swap": {
            cond: {m: float(np.mean(vals)) for m, vals in d.items()} for cond, d in cf_scores.items()
        },
        "per_mixture_rows": per_mix_rows,
    }


# ====================== PRIORITY 3: EXP C1 (FULL DEPLOYMENT COVERAGE BALANCED 3-FOLD) ======================

def run_exp_c1_balanced(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    sr_t = int(cfg["exp_c1_balanced_stress"]["sr_hz"])
    nom_sir = float(cfg["exp_c1_balanced_stress"]["nominal_sir_db"])
    rank = int(cfg["exp_c1_balanced_stress"]["n_components"])

    c_idx = json.load(open(os.path.join(RESULTS, "gate2e_dclde2011_contours_index.json")))
    ev_map = {
        r["event_id"]: r
        for r in csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv")))
    }
    pair_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C1_BALANCED_PAIRING_MANIFEST.csv"))))

    def load_ev(ev_id: str) -> np.ndarray:
        meta = c_idx[ev_id]
        wav, sr = sf.read(meta["wav_path"], start=int(meta["s0"]), stop=int(meta["s1"]), dtype="float64", always_2d=True)
        return resample_to_sr(wav[:, 0], int(sr), sr_t)

    per_mix_rows = []
    cohorts_out = {}
    rng = np.random.default_rng(202612243)

    for cname in cfg["exp_c1_balanced_stress"]["cohorts"]:
        c_pairs = [p for p in pair_rows if p["cohort"] == cname]
        by_fold = defaultdict(list)
        for p in c_pairs:
            by_fold[int(p["fold"])].append(p)

        c_rows = []
        for f_i, f_pairs in sorted(by_fold.items()):
            tr_t_deps = f_pairs[0]["train_target_deployments"].split(";")
            tr_i_deps = f_pairs[0]["train_interf_deployments"].split(";")
            t_sp = ev_map[f_pairs[0]["target_event_id"]]["species"]
            i_sp = ev_map[f_pairs[0]["interf_event_id"]]["species"]
            reg = ev_map[f_pairs[0]["target_event_id"]]["region"]

            # Balanced training waves: up to 3 events per train deployment
            tr_t_waves = []
            for d in tr_t_deps:
                evs_d = [e for e in ev_map.values() if e["deployment_id"] == d and e["species"] == t_sp and e["region"] == reg and e["event_id"] in c_idx][:3]
                tr_t_waves.extend([load_ev(e["event_id"]) for e in evs_d])
            tr_i_waves = []
            for d in tr_i_deps:
                evs_d = [e for e in ev_map.values() if e["deployment_id"] == d and e["species"] == i_sp and e["region"] == reg and e["event_id"] in c_idx][:2]
                tr_i_waves.extend([load_ev(e["event_id"]) for e in evs_d])

            m_t = fit_target_model(tr_t_waves, sr_t, n_components=rank, seed=100 + f_i)
            m_i = fit_target_model(tr_i_waves, sr_t, n_components=rank, seed=200 + f_i)

            for p in f_pairs:
                validate_mixture_pair(
                    p["target_event_id"], p["interf_event_id"], p["target_pcm_sha256"], p["interf_pcm_sha256"]
                )
                wt = load_ev(p["target_event_id"])
                wi = load_ev(p["interf_event_id"])
                mix, t_ref, _, _ = mix_at_sir_snr(wt, wi, nom_sir, None, rng)
                in_s = compute_si_sdr(mix, t_ref)
                seps = separate_all_baselines(mix, sr_t, m_t, interf_model=m_i, oracle_target=t_ref, oracle_non_target=mix - t_ref, seed=300 + f_i)

                # Estimate active contour SIR when both clips have valid contour_tube_snr_db
                tsnr = ev_map[p["target_event_id"]]["contour_tube_snr_db"]
                isnr = ev_map[p["interf_event_id"]]["contour_tube_snr_db"]
                if tsnr not in ("", "None", "null") and isnr not in ("", "None", "null"):
                    # Signal fraction = snr_lin / (1 + snr_lin) under equal clip RMS
                    st = 10.0 ** (float(tsnr) / 10.0)
                    si = 10.0 ** (float(isnr) / 10.0)
                    act_sir = float(10.0 * np.log10((st / (1.0 + st)) / (si / (1.0 + si) + 1e-12)))
                else:
                    act_sir = None

                row = {
                    "cohort": cname,
                    "fold": f_i,
                    "pair_id": p["pair_id"],
                    "target_event_id": p["target_event_id"],
                    "target_deployment_id": p["target_deployment_id"],
                    "target_qc_stratum": p["target_qc_stratum"],
                    "interf_event_id": p["interf_event_id"],
                    "interf_deployment_id": p["interf_deployment_id"],
                    "interf_qc_stratum": p["interf_qc_stratum"],
                    "same_deployment_pair": int(p["same_deployment_pair"]),
                    "nominal_clip_sir_db": nom_sir,
                    "active_estimated_sir_db": act_sir,
                    "metrics_delta_sisdr_db": {
                        k: float(compute_si_sdr(v, t_ref) - in_s) for k, v in seps.items()
                    },
                }
                c_rows.append(row)
                per_mix_rows.append(row)

        def agg_rows(rs: list[dict]) -> dict[str, Any]:
            if not rs:
                return {"n": 0}
            keys = list(rs[0]["metrics_delta_sisdr_db"].keys())
            return {
                "n": len(rs),
                "mean_delta_sisdr_db": {k: float(np.mean([r["metrics_delta_sisdr_db"][k] for r in rs])) for k in keys},
            }

        cross_dep = [r for r in c_rows if r["same_deployment_pair"] == 0]
        same_dep = [r for r in c_rows if r["same_deployment_pair"] == 1]
        cohorts_out[cname] = {
            "n_pairs_total": len(c_rows),
            "participating_target_deployments": sorted({r["target_deployment_id"] for r in c_rows}),
            "participating_interf_deployments": sorted({r["interf_deployment_id"] for r in c_rows}),
            "all_pairs": agg_rows(c_rows),
            "cross_deployment_pairs_only": agg_rows(cross_dep),
            "same_deployment_shared_date_pairs": agg_rows(same_dep),
            "by_target_qc_stratum": {
                st: agg_rows([r for r in c_rows if r["target_qc_stratum"] == st])
                for st in sorted({r["target_qc_stratum"] for r in c_rows})
            },
        }

    return {"runtime_s": round(time.perf_counter() - t0, 2), "cohorts": cohorts_out, "per_mixture_rows": per_mix_rows}


# ====================== PRIORITY 4: EXP A SEMANTIC & IMPLEMENTATION FIXES ======================

def run_exp_a_semantic_fixes(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    sr = int(cfg["exp_a_semantic_fixes"]["sr_hz"])
    n_tr = int(cfg["exp_a_semantic_fixes"]["n_trials_per_condition"])
    snr_db = float(cfg["exp_a_semantic_fixes"]["snr_db"])
    rank = int(cfg["exp_a_semantic_fixes"]["n_components"])
    rng = np.random.default_rng(202612244)
    n_s = int(0.6 * sr)
    t_ax = np.arange(n_s) / sr

    def synth_fm(f0: float, f1: float, kind: str, r: np.random.Generator) -> np.ndarray:
        if kind == "linear":
            f = np.linspace(f0, f1, n_s)
        elif kind == "sin":
            f = 0.5 * (f0 + f1) + 0.5 * abs(f1 - f0) * np.sin(2 * np.pi * r.uniform(1.5, 4.0) * t_ax + r.uniform(0, 6.28))
        else:
            u = np.linspace(0, 1, n_s)
            f = f0 + (f1 - f0) * (u ** 2)
        return np.cos(2 * np.pi * np.cumsum(f) / sr) * signal.windows.tukey(n_s, 0.08)

    def psd_overlap_and_wdo(wt: np.ndarray, wi: np.ndarray) -> tuple[float, float]:
        _, pt = signal.welch(wt, fs=sr, nperseg=1024)
        _, pi = signal.welch(wi, fs=sr, nperseg=1024)
        pt = pt / (np.sum(pt) + 1e-12)
        pi = pi / (np.sum(pi) + 1e-12)
        psd_ov = float(np.sum(np.minimum(pt, pi)))
        _, _, Zt = signal.stft(wt, fs=sr, nperseg=1024, noverlap=768)
        _, _, Zi = signal.stft(wi, fs=sr, nperseg=1024, noverlap=768)
        Mt, Mi = np.abs(Zt), np.abs(Zi)
        mask = (Mt >= Mi).astype(np.float64)
        e_tot = float(np.sum(Mt ** 2) + 1e-12)
        psr = float(np.sum((mask * Mt) ** 2) / e_tot)
        sir_leak = float(np.sum((mask * Mi) ** 2) / e_tot)
        wdo = float(psr - sir_leak)
        return psd_ov, wdo

    # 1. Measured PSD overlap & WDO across overlap regimes
    regimes = {
        "low_disjoint_bands": ((7000, 12000), (15500, 21500)),
        "medium_partial_overlap": ((8000, 15000), (11500, 18500)),
        "high_crossing_same_band": ((9000, 16000), (16000, 9000)),
    }
    wdo_points = []
    for rname, ((tf0, tf1), (if0, if1)) in regimes.items():
        tr_t = [synth_fm(tf0, tf1, ["linear", "sin", "quad"][k % 3], rng) for k in range(12)]
        m_t = fit_target_model(tr_t, sr, n_components=rank, seed=11)
        for k in range(n_tr):
            wt = synth_fm(tf0 + rng.uniform(-400, 400), tf1 + rng.uniform(-400, 400), ["linear", "sin", "quad"][k % 3], rng)
            wi = synth_fm(if0 + rng.uniform(-400, 400), if1 + rng.uniform(-400, 400), ["linear", "sin", "quad"][(k + 1) % 3], rng)
            psd_ov, wdo = psd_overlap_and_wdo(wt, wi)
            mix, t_ref, _, _ = mix_at_sir_snr(wt, wi, 0.0, snr_db, rng)
            in_s = compute_si_sdr(mix, t_ref)
            seps = separate_all_baselines(mix, sr, m_t, seed=20 + k)
            wdo_points.append({
                "regime": rname,
                "psd_overlap": psd_ov,
                "wdo": wdo,
                "M1p_delta": float(compute_si_sdr(seps["M1p_wiener_target_only"], t_ref) - in_s),
                "M3_delta": float(compute_si_sdr(seps["M3_nmf_target_only"], t_ref) - in_s),
            })

    # 2. Accurately named lowpass_12khz_white vs rescaled impulsive_ping (achieved SNR == 5.0 dB)
    tr_med = [synth_fm(8000, 15000, ["linear", "sin", "quad"][k % 3], rng) for k in range(12)]
    m_med = fit_target_model(tr_med, sr, n_components=rank, seed=31)
    sos_lp12 = signal.butter(4, 12000.0, btype="lowpass", fs=sr, output="sos")
    stress_fixed = {}
    for sname in ("lowpass_12khz_white_snr5", "impulsive_ping_rescaled_snr5"):
        m1_vals, m3_vals, ach_snrs = [], [], []
        for k in range(n_tr):
            wt = synth_fm(8000, 15000, ["linear", "sin", "quad"][k % 3], rng)
            wi = synth_fm(11500, 18500, ["linear", "sin", "quad"][(k + 1) % 3], rng)
            if sname.startswith("lowpass"):
                nw = signal.sosfiltfilt(sos_lp12, rng.standard_normal(n_s))
            else:
                nw = rng.standard_normal(n_s)
                for p0 in (int(0.15 * sr), int(0.35 * sr), int(0.50 * sr)):
                    nw[p0 : p0 + int(0.004 * sr)] += 8.0 * rng.standard_normal(int(0.004 * sr))
            # Rescale total noise to achieve EXACT 5.0 dB SNR!
            mix, t_ref, _, ach_snr = mix_at_sir_snr(wt, wi, 0.0, snr_db, rng, noise_wave=nw)
            in_s = compute_si_sdr(mix, t_ref)
            seps = separate_all_baselines(mix, sr, m_med, seed=40 + k)
            m1_vals.append(float(compute_si_sdr(seps["M1p_wiener_target_only"], t_ref) - in_s))
            m3_vals.append(float(compute_si_sdr(seps["M3_nmf_target_only"], t_ref) - in_s))
            ach_snrs.append(ach_snr)
        stress_fixed[sname] = {
            "n": n_tr,
            "nominal_snr_db": snr_db,
            "achieved_snr_db_mean": float(np.mean(ach_snrs)),
            "M1p_wiener_target_only": float(np.mean(m1_vals)),
            "M3_nmf_target_only": float(np.mean(m3_vals)),
        }

    # 3. Paired 2x2 Surrogate Matrix (EXACT same underlying mixtures & noise RNG across all 4 cells)
    tr_surr = [phase_randomized_surrogate(w, np.random.default_rng(500 + i)) for i, w in enumerate(tr_med)]
    m_surr = fit_target_model(tr_surr, sr, n_components=rank, seed=31)
    surr_2x2: dict[str, list[float]] = {
        "orig_train__orig_test": [],
        "orig_train__surr_test": [],
        "surr_train__orig_test": [],
        "surr_train__surr_test": [],
    }
    for k in range(n_tr):
        wt = synth_fm(8000, 15000, ["linear", "sin", "quad"][k % 3], rng)
        wi = synth_fm(11500, 18500, ["linear", "sin", "quad"][(k + 1) % 3], rng)
        wt_s = phase_randomized_surrogate(wt, np.random.default_rng(600 + k))
        wi_s = phase_randomized_surrogate(wi, np.random.default_rng(700 + k))
        fixed_noise = rng.standard_normal(n_s)
        mix_o, t_o, _, _ = mix_at_sir_snr(wt, wi, 0.0, snr_db, rng, noise_wave=fixed_noise)
        mix_s, t_s, _, _ = mix_at_sir_snr(wt_s, wi_s, 0.0, snr_db, rng, noise_wave=fixed_noise)
        in_o, in_s = compute_si_sdr(mix_o, t_o), compute_si_sdr(mix_s, t_s)
        surr_2x2["orig_train__orig_test"].append(float(compute_si_sdr(separate_all_baselines(mix_o, sr, m_med, seed=80 + k)["M3_nmf_target_only"], t_o) - in_o))
        surr_2x2["orig_train__surr_test"].append(float(compute_si_sdr(separate_all_baselines(mix_s, sr, m_med, seed=80 + k)["M3_nmf_target_only"], t_s) - in_s))
        surr_2x2["surr_train__orig_test"].append(float(compute_si_sdr(separate_all_baselines(mix_o, sr, m_surr, seed=80 + k)["M3_nmf_target_only"], t_o) - in_o))
        surr_2x2["surr_train__surr_test"].append(float(compute_si_sdr(separate_all_baselines(mix_s, sr, m_surr, seed=80 + k)["M3_nmf_target_only"], t_s) - in_s))

    g2e_sum_path = os.path.join(RESULTS, "gate2e_benchmark_summary.json")
    with open(g2e_sum_path, encoding="utf-8") as fp_g2e:
        g2e_bw = json.load(fp_g2e)["exp_a"]["bandwidth_ablation"]

    return {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "wdo_points": wdo_points,
        "wdo_regime_summary": {
            rn: {
                "mean_psd_overlap": float(np.mean([p["psd_overlap"] for p in wdo_points if p["regime"] == rn])),
                "mean_wdo": float(np.mean([p["wdo"] for p in wdo_points if p["regime"] == rn])),
                "mean_M3_delta": float(np.mean([p["M3_delta"] for p in wdo_points if p["regime"] == rn])),
                "mean_M1p_delta": float(np.mean([p["M1p_delta"] for p in wdo_points if p["regime"] == rn])),
            }
            for rn in regimes
        },
        "stress_fixed": stress_fixed,
        "paired_surrogate_2x2_M3": {k: float(np.mean(v)) for k, v in surr_2x2.items()},
        "bw_filter_only_clarification": {
            "source_json": "results/gate2e_benchmark_summary.json",
            "gate2e_filter_only_bandlimited_truth_vs_fullband_truth_absolute_sisdr_db": float(g2e_bw["filter_only_irreversible_sisdr_db"]),
            "gate2e_bandlimited_M3_vs_fullband_truth_delta_sisdr_db": float(g2e_bw["bandlimited_M3_vs_fullband_truth_delta_sisdr_db"]),
            "gate2e_bandlimited_M3_vs_commonband_truth_delta_sisdr_db": float(g2e_bw["bandlimited_M3_vs_commonband_truth_delta_sisdr_db"]),
            "note": "Read dynamically from results/gate2e_benchmark_summary.json; filter_only value is absolute SI-SDR(bandlimited_truth, fullband_truth), distinct from delta SI-SDR.",
        },
    }


# ====================== PUBLICATION FIGURES ======================

def generate_gate2e_1_figures(res_c2: dict, res_b: dict, res_c1: dict, res_a: dict) -> None:
    # Fig 1: C2 Deployment-level paired F1 (K=17), strictly-new vs legacy, strict vs legacy rule
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
    ax = axes[0]
    s_all = res_c2["all_windows_strict"]
    deps = sorted(s_all["per_deployment_m3_minus_raw"].keys(), key=lambda d: s_all["per_deployment_m3_minus_raw"][d])
    diffs = [s_all["per_deployment_m3_minus_raw"][d] for d in deps]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in diffs]
    short_lbls = [d.split(":")[0][:6] + ":" + d.split(":")[-1] for d in deps]
    ax.barh(range(len(deps)), diffs, color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.axvline(s_all["paired_M3_minus_raw_deployment"]["mean"], color="navy", ls="--", lw=1.5,
               label=f"Mean = {s_all['paired_M3_minus_raw_deployment']['mean']:+.4f}")
    ax.set_yticks(range(len(deps)))
    ax.set_yticklabels(short_lbls, fontsize=7.5)
    ax.set_xlabel("Deployment Macro F1 Difference (M3 − Raw, Strict Rule)")
    ax.set_title("Exp C2: Per-Deployment Paired M3 − Raw (K=17, 246 Windows)")
    ax.legend(fontsize=8)

    ax = axes[1]
    fes = ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask"]
    fe_lbls = ["Raw", "M0 BP", "M1p Wiener", "M3 NMF", "TF Ridge"]
    x = np.arange(len(fes))
    w = 0.26
    v_all = [res_c2["all_windows_strict"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    v_new = [res_c2["strictly_new_windows_strict"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    v_leg = [res_c2["all_windows_legacy_rule"]["frontends"][f]["deployment_macro_f1"] for f in fes]
    ax.bar(x - w, v_all, w, label="All 246w (Strict >=30%)")
    ax.bar(x, v_new, w, label="Strictly New 226w (Strict)")
    ax.bar(x + w, v_leg, w, label="All 246w (Legacy >=0.1s)")
    ax.set_xticks(x)
    ax.set_xticklabels(fe_lbls, fontsize=8.5)
    ax.set_ylabel("Deployment-Weighted Macro F1")
    ax.set_title("Exp C2: Partition & Matching-Rule Sensitivity")
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=8)
    plt.savefig(os.path.join(FIGS, "fig_gate2e_1_c2_deployment_and_loo.png"), dpi=150)
    plt.close(fig)

    # Fig 2: Exp B Info-matched BG controls + Counterfactual Clean FM BG Swap
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    ax = axes[0]
    p_sum = res_b["parent_recording_level_summary"]
    keys = ["M1p_full_delta", "M3_full_matched_delta", "M3_min80bg_matched_delta", "M3_edge80bg_matched_delta"]
    lbls = ["M1p Wiener\n(Full Clip)", "M3 NMF\n(Full Clip)", "M3 NMF\n(Min-80ms BG)", "M3 NMF\n(Edge-80ms BG)"]
    means = [p_sum[k]["mean"] for k in keys]
    errs_lo = [p_sum[k]["mean"] - p_sum[k]["ci95_lo"] for k in keys]
    errs_hi = [p_sum[k]["ci95_hi"] - p_sum[k]["mean"] for k in keys]
    ax.bar(range(len(keys)), means, yerr=[errs_lo, errs_hi], capsize=4, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("Parent-Recording Mean ΔSI-SDR (dB, SIR=0)")
    ax.set_title(f"Exp B: Info-Matched Controls (Rank=12, 2.0s)\nBG-Only Species Clf 5-Fold Acc = {res_b['bg_only_species_clf_5fold_acc']['mean']*100:.1f}%")

    ax = axes[1]
    cf = res_b["counterfactual_clean_fm_bg_swap"]
    conds = ["species_matched_bg", "species_swapped_bg", "random_bg"]
    clbls = ["Species-Matched\nAzores BG", "Species-Swapped\nAzores BG", "Random White\nBG"]
    xc = np.arange(len(conds))
    ax.bar(xc - 0.18, [cf[c]["M3_full_trained"] for c in conds], 0.36, label="M3 Full-Clip Trained")
    ax.bar(xc + 0.18, [cf[c]["M3_bg_trained"] for c in conds], 0.36, label="M3 Min-80ms BG Trained")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=8.5)
    ax.set_ylabel("Clean FM Truth ΔSI-SDR (dB, SIR=0, SNR=5)")
    ax.set_title("Exp B Counterfactual: Clean FM + Independent BG Swap")
    ax.legend(fontsize=8)
    plt.savefig(os.path.join(FIGS, "fig_gate2e_1_expB_background_counterfactual.png"), dpi=150)
    plt.close(fig)

    # Fig 3: Exp C1 Balanced Full-Deployment Coverage
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    for ax, cname, title in zip(
        axes,
        ["SoCal_Tursiops_vs_Delphinus", "Palmyra_Tursiops_vs_Peponocephala"],
        ["C1 SoCal (3×14 Deps, 100% Coverage, n=26)", "C1 Palmyra (3×8 Deps, 100% Coverage, n=15)"],
    ):
        co = res_c1["cohorts"][cname]
        ms = ["M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "M3_nmf_two_class", "Oracle_IRM"]
        ml = ["M0 BP", "M1p Tgt", "M3 Tgt", "M3 2-Cls", "Oracle"]
        xv = np.arange(len(ms))
        v_cr = [co["cross_deployment_pairs_only"]["mean_delta_sisdr_db"][m] for m in ms]
        ax.bar(xv, v_cr, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd", "#bcbd22"])
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(xv)
        ax.set_xticklabels(ml, fontsize=8.5)
        ax.set_ylabel("Mean ΔSI-SDR (dB, Cross-Deployment Pairs)")
        ax.set_title(title)
    plt.savefig(os.path.join(FIGS, "fig_gate2e_1_expC1_balanced_deployments.png"), dpi=150)
    plt.close(fig)

    # Fig 4: Exp A WDO & PSD overlap vs M3 + Paired 2x2 Surrogate
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    ax = axes[0]
    for rn, col in [("low_disjoint_bands", "#2ca02c"), ("medium_partial_overlap", "#ff7f0e"), ("high_crossing_same_band", "#d62728")]:
        pts = [p for p in res_a["wdo_points"] if p["regime"] == rn]
        ax.scatter([p["wdo"] for p in pts], [p["M3_delta"] for p in pts], label=rn, color=col, alpha=0.8)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(1.5, color="gray", ls="--", lw=0.9, label="1.5 dB practical ref")
    ax.set_xlabel("Exact W-Disjoint Orthogonality (WDO)")
    ax.set_ylabel("M3 Target-Only ΔSI-SDR (dB, SNR=5)")
    ax.set_title("Exp A: Empirical Recovery vs True WDO")
    ax.legend(fontsize=8)

    ax = axes[1]
    s2 = res_a["paired_surrogate_2x2_M3"]
    ks = ["orig_train__orig_test", "orig_train__surr_test", "surr_train__orig_test", "surr_train__surr_test"]
    kl = ["Orig→Orig", "Orig→Surr", "Surr→Orig", "Surr→Surr"]
    ax.bar(range(4), [s2[k] for k in ks], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(kl, fontsize=8.5)
    ax.set_ylabel("Paired Mean ΔSI-SDR (dB, M3 Target-Only)")
    ax.set_title("Exp A: Paired 2×2 Surrogate Diagnostic (Shared Noise RNG)")
    plt.savefig(os.path.join(FIGS, "fig_gate2e_1_expA_wdo_and_fixes.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    cfg_path = os.path.join(DOCS, "GATE2E_1_CONFIG.yaml")
    rec_path = os.path.join(DOCS, "GATE2E_1_FREEZE_RECEIPT.json")
    leg_path = os.path.join(DOCS, "GATE2_CONFIG_DRAFT.yaml")

    preflight = run_gate2e_1_preflight(
        REPO_DIR, cfg_path, rec_path, legacy_gate2_config_path=leg_path, require_clean_git=True
    )
    cfg = load_yaml_strict(cfg_path)
    print("Gate 2E.1 Preflight PASSED:", json.dumps(preflight), flush=True)

    print("Running Priority 1 — Exp C2 (ALL 246 x 10s windows, 17 eval deployments)...", flush=True)
    res_c2 = run_exp_c2_full(cfg)
    print(f"  Exp C2 done in {res_c2['runtime_s']}s", flush=True)

    print("Running Priority 2 — Exp B (Info-Matched BG Controls + Counterfactual Swap)...", flush=True)
    res_b = run_exp_b_background_audit(cfg)
    print(f"  Exp B done in {res_b['runtime_s']}s", flush=True)

    print("Running Priority 3 — Exp C1 (Full-Deployment Balanced 3-Fold Stress)...", flush=True)
    res_c1 = run_exp_c1_balanced(cfg)
    print(f"  Exp C1 done in {res_c1['runtime_s']}s", flush=True)

    print("Running Priority 4 — Exp A (Targeted Semantic & Implementation Fixes)...", flush=True)
    res_a = run_exp_a_semantic_fixes(cfg)
    print(f"  Exp A done in {res_a['runtime_s']}s", flush=True)

    print("Generating Gate 2E.1 publication figures...", flush=True)
    generate_gate2e_1_figures(res_c2, res_b, res_c1, res_a)

    peak_ram_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    total_runtime_s = round(time.perf_counter() - t_start, 2)

    master = {
        "utc_completed": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preflight": preflight,
        "total_runtime_s": total_runtime_s,
        "peak_ram_mb": peak_ram_mb,
        "exp_c2": {k: v for k, v in res_c2.items() if k != "per_window_rows"},
        "exp_b": {k: v for k, v in res_b.items() if k != "per_mixture_rows"},
        "exp_c1": {k: v for k, v in res_c1.items() if k != "per_mixture_rows"},
        "exp_a": res_a,
    }
    with open(os.path.join(RESULTS, "gate2e_1_benchmark_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(master, fp, indent=2)
    with open(os.path.join(RESULTS, "gate2e_1_expC2_per_window.json"), "w", encoding="utf-8") as fp:
        json.dump(res_c2["per_window_rows"], fp, indent=2)
    with open(os.path.join(RESULTS, "gate2e_1_expB_per_mixture.json"), "w", encoding="utf-8") as fp:
        json.dump(res_b["per_mixture_rows"], fp, indent=2)
    with open(os.path.join(RESULTS, "gate2e_1_expC1_per_mixture.json"), "w", encoding="utf-8") as fp:
        json.dump(res_c1["per_mixture_rows"], fp, indent=2)

    print(f"ALL GATE 2E.1 CLOSURE EXPERIMENTS COMPLETED in {total_runtime_s}s, peak RAM={peak_ram_mb} MB", flush=True)


if __name__ == "__main__":
    main()
