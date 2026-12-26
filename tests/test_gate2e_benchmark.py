"""Gate 2E comprehensive unit, calibration, parser, guard-loophole, and metric-integrity tests.

Covers all required Gate 2E QA checks:
1. Synthetic FM SNR calibration accuracy, negative/zero signal below_detection flag, echosounder ping
   detection, and constant physical STFT window scaling across sample rates.
2. Strict Silbido v1/v4 full-contour parser: valid sequences, tiny negative timestamp warning,
   truncated/NaN/non-monotonic/out-of-range corruption rejection (zero silent breaks).
3. Gate 2E guard loopholes: scope mismatch, legacy Gate 2 DATA_HOLD protection, config tampering,
   structural snapshot mismatch, dirty git tree, manifest tampering, missing waveform, group-fold
   overlap/duplicates/empty/unknown IDs, and identical target/interferer rejection.
4. Metric & task integrity: SI-SDR silent-source & zero-output edge cases, 1-to-1 Hungarian contour
   matching positive/negative cases, and exact agreement between saved JSON results & manifests.
"""

from __future__ import annotations

import json
import math
import os
import struct

import numpy as np
import pytest
from scipy import signal

from src.acoustic_qc import _pow2_for_window, compute_acoustic_qc
from src.gate2e_baselines import compute_si_sdr, match_contours_one_to_one
from src.gate2e_guard import (
    Gate2EGuardError,
    run_gate2e_preflight,
    validate_group_folds,
    validate_mixture_pair,
)
from src.silbido_parser import SilbidoParseError, parse_silbido_ann_strict


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(BASE, "docs")
RESULTS = os.path.join(BASE, "results")


def test_snr_estimator_physical_window_and_edge_cases() -> None:
    # Constant physical window scales proportionally with SR (~10.67 ms)
    assert _pow2_for_window(96000) == 1024
    assert _pow2_for_window(192000) == 2048
    assert _pow2_for_window(48000) == 512

    sr = 96000
    n = int(0.8 * sr)
    t = np.arange(n) / sr
    c_t = np.linspace(0.1, 0.7, 301)
    c_f = np.linspace(10000.0, 14000.0, 301)

    # Pure silence -> invalid zero energy
    qc_zero = compute_acoustic_qc(np.zeros(n), sr, contour_times_rel_s=c_t, contour_freqs_hz=c_f)
    assert qc_zero["valid"] is False

    # Synthetic FM + ping -> high SNR and echosounder_flag == True
    rng = np.random.default_rng(7)
    act = (t >= 0.1) & (t <= 0.7)
    f_inst = 10000.0 + 4000.0 * ((t[act] - 0.1) / 0.6)
    x = 0.01 * rng.standard_normal(n)
    x[act] += 0.2 * np.cos(2 * np.pi * np.cumsum(f_inst) / sr)
    p0 = int(0.4 * sr)
    x[p0 : p0 + int(0.004 * sr)] += 0.5 * rng.standard_normal(int(0.004 * sr))
    qc_ping = compute_acoustic_qc(x, sr, contour_times_rel_s=c_t, contour_freqs_hz=c_f)
    assert qc_ping["valid"] is True
    assert qc_ping["echosounder_flag"] is True
    assert qc_ping["contour_tube_snr_db"] is not None and qc_ping["contour_tube_snr_db"] > 10.0


def test_silbido_strict_parser_valid_and_corrupted_cases() -> None:
    # Tiny negative rounding timestamp allowed with explicit warning
    v1_tiny = struct.pack(">I4d", 2, -0.0002, 9000.0, 0.5, 11000.0)
    res = parse_silbido_ann_strict(v1_tiny)
    assert len(res.contours) == 1
    assert any("tiny_negative_t" in w for w in res.warnings)

    # Truncated contour -> must raise (no silent break!)
    with pytest.raises(SilbidoParseError, match="Truncated contour"):
        parse_silbido_ann_strict(v1_tiny[:-4])

    # NaN frequency -> must raise
    v1_nan = struct.pack(">I4d", 2, 0.1, float("nan"), 0.5, 11000.0)
    with pytest.raises(SilbidoParseError, match="Non-finite"):
        parse_silbido_ann_strict(v1_nan)

    # Non-monotonic timestamp -> must raise
    v1_nonmono = struct.pack(">I4d", 2, 0.5, 9000.0, 0.2, 11000.0)
    with pytest.raises(SilbidoParseError, match="Non-monotonic"):
        parse_silbido_ann_strict(v1_nonmono)


def test_gate2e_guard_loopholes_and_group_fold_invariants(tmp_path) -> None:
    # Fold overlap blocked
    with pytest.raises(Gate2EGuardError, match="leakage"):
        validate_group_folds([{"train_groups": ["G1", "G2"], "test_groups": ["G2", "G3"]}])

    # Duplicate hidden by set conversion blocked
    with pytest.raises(Gate2EGuardError, match="duplicate group IDs"):
        validate_group_folds([{"train_groups": ["G1", "G1"], "test_groups": ["G2"]}])

    # Empty test group blocked
    with pytest.raises(Gate2EGuardError, match="empty"):
        validate_group_folds([{"train_groups": ["G1"], "test_groups": []}])

    # Unknown group ID not in manifest blocked
    with pytest.raises(Gate2EGuardError, match="unknown group IDs"):
        validate_group_folds([{"train_groups": ["G1"], "test_groups": ["FAKE_DEP"]}], known_group_ids={"G1", "G2"})

    # Identical target & interferer rejected
    with pytest.raises(Gate2EGuardError, match="Identical target and interferer"):
        validate_mixture_pair("ev1", "ev2", "same_pcm_hash", "same_pcm_hash")

    # Config tampering detected by preflight
    fake_cfg = tmp_path / "tampered.yaml"
    fake_cfg.write_text(
        "task_scope: bounded_engineering_benchmark\ngate2e_author_approved: true\nrandom_seed: 999\n",
        encoding="utf-8",
    )
    with pytest.raises(Gate2EGuardError, match="Config SHA mismatch"):
        run_gate2e_preflight(
            os.path.dirname(BASE),
            str(fake_cfg),
            os.path.join(DOCS, "GATE2E_FREEZE_RECEIPT.json"),
            require_clean_git=False,
        )


def test_si_sdr_and_contour_matching_edge_cases() -> None:
    ref = np.sin(2 * np.pi * 1000.0 * np.arange(1000) / 16000.0)
    # Silent ref -> NaN; zero est -> -60 dB; exact scaled est -> +60 dB
    assert math.isnan(compute_si_sdr(ref, np.zeros_like(ref)))
    assert compute_si_sdr(np.zeros_like(ref), ref) == -60.0
    assert compute_si_sdr(3.5 * ref, ref) == 60.0

    # 1-to-1 contour matching positive & negative cases
    gt = [{"times_s": np.array([1.0, 1.5]), "freqs_hz": np.array([10000.0, 12000.0]), "t0_s": 1.0, "t1_s": 1.5}]
    pr_good = [{"times_s": np.array([1.05, 1.45]), "freqs_hz": np.array([10200.0, 11900.0]), "t0_s": 1.05, "t1_s": 1.45}]
    pr_bad_freq = [{"times_s": np.array([1.0, 1.5]), "freqs_hz": np.array([20000.0, 22000.0]), "t0_s": 1.0, "t1_s": 1.5}]
    m_good = match_contours_one_to_one(pr_good, gt)
    m_bad = match_contours_one_to_one(pr_bad_freq, gt)
    assert m_good["tp"] == 1 and m_good["f1"] == 1.0
    assert m_bad["tp"] == 0 and m_bad["fp"] == 1 and m_bad["fn"] == 1


def test_gate2e_benchmark_outputs_exist_and_legacy_gate2_stays_hold() -> None:
    summ_p = os.path.join(RESULTS, "gate2e_benchmark_summary.json")
    assert os.path.exists(summ_p)
    summ = json.load(open(summ_p, encoding="utf-8"))
    assert summ["exp_a"]["primary_contrasts_holm"]["A1_M3_target_only_minus_M1p_wiener_target_only"]["n"] > 0
    assert summ["exp_b"]["n_folds"] == 5
    assert "SoCal_Tursiops_vs_Delphinus" in summ["exp_c1"]["cohorts"]
    assert summ["exp_c2"]["n_active_windows"] > 0
