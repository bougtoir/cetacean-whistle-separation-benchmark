"""Gate 2E.1 comprehensive unit & negative tests covering all closure requirements."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest

from scripts.run_gate2e_1_benchmark import group_bootstrap_ci, match_contours_strict, mix_at_sir_snr
from src.gate2e_1_guard import (
    Gate2E1GuardError,
    assert_oracle_isolated,
    run_gate2e_1_preflight,
    validate_disjoint_groups,
    validate_mixture_pair,
    validate_no_window_time_overlap,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(BASE, "docs")
RESULTS = os.path.join(BASE, "results")


def test_c2_official_split_shared_dates_are_excluded_from_train() -> None:
    tr = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv"))))
    wn = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_WINDOW_MANIFEST.csv"))))
    tr_deps = sorted({r["deployment_id"] for r in tr if r["train_set_role"] == "primary_disjoint_balanced"})
    ev_deps = sorted({r["deployment_id"] for r in wn})
    validate_disjoint_groups(tr_deps, ev_deps, label="test_c2_disjoint")
    assert len(ev_deps) == 17
    assert len(wn) == 246


def test_strictly_new_windows_have_zero_overlap_with_legacy_10_windows() -> None:
    old = json.load(open(os.path.join(RESULTS, "gate2e_benchmark_summary.json")))
    legacy_10 = [(w["recording_id"], float(w["t0_s"]), float(w["t0_s"]) + 10.0) for w in old["exp_c2"]["per_window_rows"]]
    wn = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C2_WINDOW_MANIFEST.csv"))))
    new_w = [(w["raw_recording_id"], float(w["t0_s"]), float(w["t1_s"])) for w in wn if w["eval_partition"] == "strictly_new_non_overlapping"]
    validate_no_window_time_overlap(legacy_10, new_w)
    # Negative test: overlapping window MUST fail
    with pytest.raises(Gate2E1GuardError, match="overlaps legacy window"):
        validate_no_window_time_overlap(legacy_10, [legacy_10[0]])


def test_c1_balanced_pairing_achieves_full_deployment_coverage() -> None:
    rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_1_C1_BALANCED_PAIRING_MANIFEST.csv"))))
    socal = [r for r in rows if r["cohort"] == "SoCal_Tursiops_vs_Delphinus"]
    pal = [r for r in rows if r["cohort"] == "Palmyra_Tursiops_vs_Peponocephala"]
    assert len({r["target_deployment_id"] for r in socal}) == 3
    assert len({r["interf_deployment_id"] for r in socal}) == 14
    assert len({r["target_deployment_id"] for r in pal}) == 3
    assert len({r["interf_deployment_id"] for r in pal}) == 8
    # Verify zero train/test deployment overlap in every row
    for r in rows:
        tr_all = set(r["train_target_deployments"].split(";")) | set(r["train_interf_deployments"].split(";"))
        assert r["target_deployment_id"] not in tr_all
        assert r["interf_deployment_id"] not in tr_all


def test_strict_contour_matching_rejects_short_partial_and_handles_zero_cases() -> None:
    # Zero GT & zero pred -> F1=1.0, TP=FP=FN=0
    z = match_contours_strict([], [])
    assert z["tp"] == 0 and z["fp"] == 0 and z["fn"] == 0 and z["f1"] == 1.0
    # Zero GT & 2 preds -> FP=2, F1=0.0
    p1 = {"times_s": np.array([1.0, 2.0]), "freqs_hz": np.array([10000.0, 11000.0]), "t0_s": 1.0, "t1_s": 2.0}
    z_fp = match_contours_strict([p1, p1], [])
    assert z_fp["fp"] == 2 and z_fp["tp"] == 0 and z_fp["f1"] == 0.0
    # Short partial match (0.12 s overlap on 1.0 s GT -> 12% < 30%) rejected by strict rule, accepted by legacy
    gt = [{"times_s": np.array([1.0, 2.0]), "freqs_hz": np.array([10000.0, 10000.0]), "t0_s": 1.0, "t1_s": 2.0}]
    pr_short = [{"times_s": np.array([1.0, 1.12]), "freqs_hz": np.array([10000.0, 10000.0]), "t0_s": 1.0, "t1_s": 1.12}]
    m_strict = match_contours_strict(pr_short, gt, min_time_overlap_s=0.15, min_rel_overlap_gt=0.30, min_rel_overlap_pred=0.30)
    m_legacy = match_contours_strict(pr_short, gt, min_time_overlap_s=0.10, min_rel_overlap_gt=0.0, min_rel_overlap_pred=0.0)
    assert m_strict["tp"] == 0 and m_legacy["tp"] == 1


def test_guard_negative_loopholes_and_achieved_snr() -> None:
    with pytest.raises(Gate2E1GuardError, match="leakage"):
        validate_disjoint_groups(["D1", "D2"], ["D2", "D3"])
    with pytest.raises(Gate2E1GuardError, match="Identical"):
        validate_mixture_pair("a", "b", "same_hash", "same_hash")
    with pytest.raises(Gate2E1GuardError, match="Oracle leakage"):
        assert_oracle_isolated("M3_nmf_target_only", uses_ground_truth_contours=True)

    # Achieved SNR matches nominal 5.0 dB after ping noise rescaling
    rng = np.random.default_rng(1)
    t = np.sin(2 * np.pi * 1000 * np.arange(4800) / 48000)
    i = np.sin(2 * np.pi * 2000 * np.arange(4800) / 48000)
    nw = rng.standard_normal(4800)
    nw[1000:1200] += 10.0 * rng.standard_normal(200)
    _, _, _, ach = mix_at_sir_snr(t, i, 0.0, 5.0, rng, noise_wave=nw)
    assert abs(ach - 5.0) < 0.05

    # Group bootstrap CI sanity
    ci = group_bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_boot=500, seed=1)
    assert ci["n_groups"] == 5 and ci["ci95_lo"] <= ci["mean"] <= ci["ci95_hi"]


def test_gate2e_1_preflight_blocks_config_tampering(tmp_path) -> None:
    fake_cfg = tmp_path / "bad.yaml"
    fake_cfg.write_text("task_scope: bounded_engineering_benchmark_followup\ngate2e_1_author_approved: true\ngpu_allowed: false\n")
    with pytest.raises(Gate2E1GuardError, match="Config SHA mismatch"):
        run_gate2e_1_preflight(
            os.path.dirname(BASE),
            str(fake_cfg),
            os.path.join(DOCS, "GATE2E_1_FREEZE_RECEIPT.json"),
            legacy_gate2_config_path=os.path.join(DOCS, "GATE2_CONFIG_DRAFT.yaml"),
            require_clean_git=False,
        )
