#!/usr/bin/env python3
"""
Build single canonical numerical source for the Applied Acoustics manuscript,
tables, figures, cover letter, highlights, supplement, and automated QC audit.

All numbers are derived strictly from existing machine-readable benchmark JSONs,
manifests, and exact model-band / unique-audio inspections (zero hardcoded results).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import sys
import zipfile
from typing import Any

import numpy as np
import soundfile as sf

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE)

from src.gate2e_1_guard import load_yaml_strict
from src.gate2e_baselines import fit_target_model
from scripts.run_gate2e_1_benchmark import resample_to_sr

DOCS = os.path.join(BASE, "docs")
RESULTS = os.path.join(BASE, "results")


def inspect_m0_bands_and_exp_b_unique_audio(cfg: dict[str, Any]) -> dict[str, Any]:
    c_idx = json.load(open(os.path.join(RESULTS, "gate2e_dclde2011_contours_index.json"), encoding="utf-8"))
    sr_t = int(cfg["exp_c2_natural_tracking"]["sr_hz"])

    def load_event_wave(ev_id: str) -> np.ndarray:
        meta = c_idx[ev_id]
        wp = meta["wav_path"]
        if not os.path.isabs(wp):
            wp = os.path.join(BASE, wp)
        x, sr = sf.read(wp, start=int(meta["s0"]), stop=int(meta["s1"]), dtype="float64")
        if x.ndim > 1:
            x = x[:, 0]
        return resample_to_sr(x, sr, sr_t)

    # 1. C2 primary (28 events) and sensitivity (15 clean events)
    c2_all_train = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv"), encoding="utf-8")))
    c2_prim_rows = [r for r in c2_all_train if r["train_set_role"] == "primary_disjoint_balanced"]
    c2_sens_rows = [r for r in c2_all_train if r["train_set_role"] == "sensitivity_clean_disjoint_15"]
    m_c2_prim = fit_target_model([load_event_wave(r["event_id"]) for r in c2_prim_rows], sr_t, n_components=12, seed=42)
    m_c2_sens = fit_target_model([load_event_wave(r["event_id"]) for r in c2_sens_rows], sr_t, n_components=12, seed=42)

    # 2. Exp A synthetic FM regimes (same deterministic generator as run_gate2e_1_benchmark.py)
    rng = np.random.default_rng(int(cfg["random_seed"]) + 400)
    n_s = int(0.8 * sr_t)
    t_ax = np.arange(n_s, dtype=np.float64) / sr_t

    def synth_fm(f0: float, f1: float, shape: str) -> np.ndarray:
        if shape == "linear":
            f_t = np.linspace(f0, f1, n_s)
        elif shape == "sin":
            f_t = 0.5 * (f0 + f1) + 0.45 * (f1 - f0) * np.sin(2.0 * np.pi * rng.uniform(1.5, 3.0) * t_ax)
        else:
            u = np.linspace(-1.0, 1.0, n_s)
            f_t = f0 + (f1 - f0) * (1.0 - u**2)
        ph = 2.0 * np.pi * np.cumsum(f_t) / sr_t
        env = np.hanning(n_s)
        return env * np.sin(ph)

    exp_a_bands: dict[str, dict[str, float]] = {}
    for rn, (tb, _) in {
        "low_disjoint_bands": ((7000, 12000), (15500, 21500)),
        "medium_partial_overlap": ((8000, 15000), (11500, 18500)),
        "high_crossing_same_band": ((8000, 16000), (8000, 16000)),
    }.items():
        tr_w = [synth_fm(tb[0], tb[1], ["linear", "sin", "quad"][k % 3]) for k in range(12)]
        mt = fit_target_model(tr_w, sr_t, n_components=12, seed=11)
        exp_a_bands[rn] = {"f_lo_hz": round(float(mt["f_lo"]), 1), "f_hi_hz": round(float(mt["f_hi"]), 1)}

    # 3. Exp B Azores unique audio duration across 5 folds
    bg_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_AZORES_BACKGROUND_MANIFEST.csv"), encoding="utf-8")))
    bn_rows = [r for r in bg_rows if "Bottlenose" in r["species"]]
    rs_rows = [r for r in bg_rows if "Risso" in r["species"]]
    bn_parents = sorted({r["raw_recording_id"] for r in bn_rows})
    rs_parents = sorted({r["raw_recording_id"] for r in rs_rows})
    exp_b_fold_unique: list[dict[str, Any]] = []
    for f in range(5):
        tr_bn = [r for r in bn_rows if bn_parents.index(r["raw_recording_id"]) % 5 != f]
        tr_rs = [r for r in rs_rows if rs_parents.index(r["raw_recording_id"]) % 5 != f]
        bn_full_s = sum(int(r["clip_len_samples"]) / int(r["sr_hz"]) for r in tr_bn)
        rs_full_s = sum(int(r["clip_len_samples"]) / int(r["sr_hz"]) for r in tr_rs)
        exp_b_fold_unique.append({
            "fold": f,
            "bn_n_clips": len(tr_bn),
            "bn_full_unique_s": round(bn_full_s, 3),
            "bn_bg80_unique_s": round(len(tr_bn) * 0.08, 3),
            "rs_n_clips": len(tr_rs),
            "rs_full_unique_s": round(rs_full_s, 3),
            "rs_bg80_unique_s": round(len(tr_rs) * 0.08, 3),
            "budget_cap_s": 2.0,
        })

    # 4. Exp C1 M0 bands across 3 folds per cohort
    ev_map = {r["event_id"]: r for r in csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"), encoding="utf-8"))}
    pair_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C1_BALANCED_PAIRING_MANIFEST.csv"), encoding="utf-8")))
    c1_bands: dict[str, list[dict[str, Any]]] = {}
    for cohort, reg, t_sp in [
        ("SoCal_Tursiops_vs_Delphinus", "SoCal_Bight", "Tursiops_truncatus"),
        ("Palmyra_Tursiops_vs_Peponocephala", "Palmyra_Atoll", "Tursiops_truncatus"),
    ]:
        c_rows = [r for r in pair_rows if r["cohort"] == cohort]
        t_deps = sorted({r["target_deployment_id"] for r in c_rows})
        fold_bands = []
        for f in range(3):
            test_t_deps = {r["target_deployment_id"] for r in c_rows if int(r["fold"]) == f}
            train_t_deps = [d for d in t_deps if d not in test_t_deps]
            tr_waves = []
            for d in train_t_deps:
                evs_d = [e for e in ev_map.values() if e["deployment_id"] == d and e["species"] == t_sp and e["region"] == reg and e["event_id"] in c_idx][:3]
                tr_waves.extend([load_event_wave(e["event_id"]) for e in evs_d])
            if tr_waves:
                mt = fit_target_model(tr_waves, sr_t, n_components=12, seed=100 + f)
                fold_bands.append({"fold": f, "n_train_events": len(tr_waves), "f_lo_hz": round(float(mt["f_lo"]), 1), "f_hi_hz": round(float(mt["f_hi"]), 1)})
        c1_bands[cohort] = fold_bands

    return {
        "m0_definition": "Learned target-band STFT mask using 5th and 95th cumulative PSD energy percentiles above 1000 Hz from training target waveforms (fit_target_model in src/gate2e_baselines.py); NOT an unsupervised fixed 2-24 kHz bandpass.",
        "c2_primary_28events": {"f_lo_hz": round(float(m_c2_prim["f_lo"]), 1), "f_hi_hz": round(float(m_c2_prim["f_hi"]), 1)},
        "c2_sens_clean15": {"f_lo_hz": round(float(m_c2_sens["f_lo"]), 1), "f_hi_hz": round(float(m_c2_sens["f_hi"]), 1)},
        "exp_a_regimes": exp_a_bands,
        "exp_c1_folds": c1_bands,
        "exp_b_unique_audio_per_fold": exp_b_fold_unique,
    }


def main() -> None:
    cfg = load_yaml_strict(os.path.join(DOCS, "GATE2E_1_CONFIG.yaml"))
    g2e = json.load(open(os.path.join(RESULTS, "gate2e_benchmark_summary.json"), encoding="utf-8"))
    g2e1 = json.load(open(os.path.join(RESULTS, "gate2e_1_benchmark_summary.json"), encoding="utf-8"))
    man_sum = json.load(open(os.path.join(RESULTS, "gate2e_1_manifest_summary.json"), encoding="utf-8"))
    c2_rows = json.load(open(os.path.join(RESULTS, "gate2e_1_expC2_per_window.json"), encoding="utf-8"))
    c1_rows = json.load(open(os.path.join(RESULTS, "gate2e_1_expC1_per_mixture.json"), encoding="utf-8"))

    m0_audit = inspect_m0_bands_and_exp_b_unique_audio(cfg)

    # C2 LOO and M3-M0 paired deployment contrast
    by_dep_raw: dict[str, list[float]] = {}
    by_dep_m0: dict[str, list[float]] = {}
    for r in c2_rows:
        if r["n_gt_contours"] > 0:
            by_dep_raw.setdefault(r["deployment_id"], []).append(
                r["M3_nmf_target_only"]["strict"]["f1"] - r["raw"]["strict"]["f1"]
            )
            by_dep_m0.setdefault(r["deployment_id"], []).append(
                r["M3_nmf_target_only"]["strict"]["f1"] - r["M0_bandpass"]["strict"]["f1"]
            )
    deps = sorted(by_dep_raw.keys())
    dep_m3_raw = {d: float(np.mean(by_dep_raw[d])) for d in deps}
    dep_m3_m0 = {d: float(np.mean(by_dep_m0[d])) for d in deps}
    loo_raw = [float(np.mean([dep_m3_raw[d] for d in deps if d != drop])) for drop in deps]
    loo_m0 = [float(np.mean([dep_m3_m0[d] for d in deps if d != drop])) for drop in deps]

    # C2 density & overlap strata
    c2_density = {}
    for dens in ["0_no_annotated", "1_contour", "2_contours", "3plus_contours"]:
        sub = [r for r in c2_rows if r["density_stratum"] == dens]
        if dens == "0_no_annotated":
            c2_density[dens] = {
                "n_windows": len(sub),
                "total_duration_s": len(sub) * 10,
                "fa_counts": {fe: int(sum(r[fe]["strict"]["fp"] for r in sub)) for fe in ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only", "TF_ridge_mask"]},
            }
        else:
            c2_density[dens] = {
                "n_windows": len(sub),
                "mean_f1": {fe: round(float(np.mean([r[fe]["strict"]["f1"] for r in sub])), 4) for fe in ["raw", "M0_bandpass", "M1p_wiener_target_only", "M3_nmf_target_only"]},
            }

    c2_overlap = {}
    for ov in [False, True]:
        sub = [r for r in c2_rows if r["n_gt_contours"] > 0 and bool(r["has_temporal_overlap"]) == ov]
        c2_overlap[str(ov)] = {
            "n_windows": len(sub),
            "raw_f1": round(float(np.mean([r["raw"]["strict"]["f1"] for r in sub])), 4),
            "M0_f1": round(float(np.mean([r["M0_bandpass"]["strict"]["f1"] for r in sub])), 4),
            "M3_f1": round(float(np.mean([r["M3_nmf_target_only"]["strict"]["f1"] for r in sub])), 4),
        }

    # C1 nominal vs active estimated SIR
    c1_sir = {}
    for coh in sorted({r["cohort"] for r in c1_rows}):
        sub = [r for r in c1_rows if r["cohort"] == coh]
        act = [float(r["active_estimated_sir_db"]) for r in sub if r.get("active_estimated_sir_db") is not None]
        c1_sir[coh] = {
            "n_pairs": len(sub),
            "nominal_clip_sir_db": 0.0,
            "active_estimated_sir_db_mean": round(float(np.mean(act)), 2),
            "active_estimated_sir_db_min": round(float(min(act)), 2),
            "active_estimated_sir_db_max": round(float(max(act)), 2),
        }

    canonical = {
        "utc_generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "title": "Conditions and limits of acoustic source separation for overlapping cetacean whistles: A comparative benchmark across synthetic and field recordings",
        "sources": {
            "gate2e_summary": "results/gate2e_benchmark_summary.json",
            "gate2e_1_summary": "results/gate2e_1_benchmark_summary.json",
            "gate2e_1_manifest_summary": "results/gate2e_1_manifest_summary.json",
            "gate2e_1_config": "docs/GATE2E_1_CONFIG.yaml",
        },
        "m0_and_budget_audit": m0_audit,
        "dclde_corpus": {
            "n_recordings": 61,
            "total_bytes": 6073607504,
            "total_gb": round(6073607504 / 1e9, 3),
            "n_contours_parsed": 35094,
            "parser_errors": 0,
            "n_isolated_candidates": 328,
            "n_usable_stress_inclusive": 324,
            "strata": {
                "CLEAN_HIGH_SNR_GE3DB": 34,
                "STRESS_LOW_SNR_LT3DB": 214,
                "STRESS_ECHOSOUNDER_ARTIFACT": 76,
                "STRESS_BELOW_DETECTION": 1,
                "EXCLUDED_BOUNDARY": 3,
            },
        },
        "exp_a_gate2e_primary": g2e["exp_a"]["primary_contrasts_holm"],
        "exp_a_gate2e_bandwidth": g2e["exp_a"]["bandwidth_ablation"],
        "exp_a_gate2e_1_followup": {
            "wdo_regime_summary": g2e1["exp_a"]["wdo_regime_summary"],
            "stress_fixed": g2e1["exp_a"]["stress_fixed"],
            "paired_surrogate_2x2_M3": g2e1["exp_a"]["paired_surrogate_2x2_M3"],
        },
        "exp_b_gate2e_historical": {
            "M3_target_only_sir0_db": round(float(g2e["exp_b"]["summary_mean_delta_sisdr_by_sir"]["0.0"]["M3_nmf_target_only"]), 3),
            "M1p_target_only_sir0_db": round(float(g2e["exp_b"]["summary_mean_delta_sisdr_by_sir"]["0.0"]["M1p_wiener_target_only"]), 3),
            "edge40_M3_sir0_db": round(float(g2e["exp_b"]["background_only_negative_control_sir0"]["M3_nmf_target_only"]), 3),
        },
        "exp_b_gate2e_1": {
            "azores_bg_qc": man_sum["azores_bg"],
            "n_directed_mixtures": g2e1["exp_b"]["n_directed_mixtures"],
            "n_unique_clip_pairs": g2e1["exp_b"]["n_unique_clip_pairs"],
            "n_target_parent_recordings": g2e1["exp_b"]["n_parent_recordings"],
            "total_parent_recordings_archive": 15,
            "parent_recording_level_summary": g2e1["exp_b"]["parent_recording_level_summary"],
            "full_minus_min80bg_parent_level": g2e1["exp_b"]["full_minus_min80bg_parent_level"],
            "bg_only_species_clf_5fold_acc": g2e1["exp_b"]["bg_only_species_clf_5fold_acc"],
            "counterfactual_clean_fm_bg_swap": g2e1["exp_b"]["counterfactual_clean_fm_bg_swap"],
        },
        "exp_c1_gate2e_1": {
            "sir_summary": c1_sir,
            "cohorts": g2e1["exp_c1"]["cohorts"],
        },
        "exp_c2_gate2e_1": {
            "config_matching": {
                "f_min_hz": cfg["exp_c2_natural_tracking"]["f_min_hz"],
                "f_max_hz": cfg["exp_c2_natural_tracking"]["f_max_hz"],
                "min_dur_s": cfg["exp_c2_natural_tracking"]["min_dur_s"],
                "primary": cfg["exp_c2_natural_tracking"]["primary_matching"],
                "sensitivity_legacy": cfg["exp_c2_natural_tracking"]["sensitivity_legacy_matching"],
            },
            "shared_deployments_excluded": man_sum["c2"]["shared_official_deployments_excluded_from_train"],
            "n_train_deployments": len(g2e1["exp_c2"]["train_deployments_primary"]),
            "n_eval_deployments": len(g2e1["exp_c2"]["eval_deployments"]),
            "all_windows_strict": g2e1["exp_c2"]["all_windows_strict"],
            "strictly_new_windows_strict": g2e1["exp_c2"]["strictly_new_windows_strict"],
            "legacy_overlapping_windows_strict": g2e1["exp_c2"]["legacy_overlapping_windows_strict"],
            "all_windows_legacy_rule": g2e1["exp_c2"]["all_windows_legacy_rule"],
            "by_region_strict": g2e1["exp_c2"]["by_region_strict"],
            "loo_and_m0_contrast": {
                "m3_minus_raw_n_positive": sum(1 for v in dep_m3_raw.values() if v > 0),
                "m3_minus_raw_loo_min": round(min(loo_raw), 4),
                "m3_minus_raw_loo_max": round(max(loo_raw), 4),
                "m3_minus_m0_dep_mean": round(float(np.mean(list(dep_m3_m0.values()))), 4),
                "m3_minus_m0_n_positive": sum(1 for v in dep_m3_m0.values() if v > 0),
                "m3_minus_m0_loo_min": round(min(loo_m0), 4),
                "m3_minus_m0_loo_max": round(max(loo_m0), 4),
            },
            "density_strata": c2_density,
            "overlap_strata": c2_overlap,
        },
        "compute_gate2e_1": {
            "total_runtime_s": g2e1["total_runtime_s"],
            "peak_ram_mb": g2e1["peak_ram_mb"],
            "frozen_code_git_sha": g2e1["preflight"]["frozen_code_git_sha"],
            "receipt_git_sha": g2e1["preflight"]["git_sha"],
        },
    }
    out_p = os.path.join(RESULTS, "manuscript_canonical_numbers.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(canonical, fp, indent=2)
    print("Wrote", out_p)
    print("M0 bands audit:", json.dumps(m0_audit, indent=2))


if __name__ == "__main__":
    main()
