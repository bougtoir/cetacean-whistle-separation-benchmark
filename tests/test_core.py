"""Unit tests for Gate 0 & Gate 1 signal processing, surrogates, bicoherence, and leakage guards."""

import numpy as np
import pytest
from scipy import signal

from src.bicoherence import (
    benjamini_hochberg,
    compute_kim_powers_bicoherence,
    generate_synthetic_controls,
)
from src.h1_recovery import (
    ClassAcousticModel,
    assert_no_session_leak,
    evaluate_recovery,
    mix_at_sir_snr,
    run_all_decoders,
    si_sdr,
)
from src.surrogates import (
    bandwidth_matched_noise,
    iaaft_surrogate,
    phase_randomized_surrogate,
    temporal_block_permutation,
)


def test_phase_randomized_surrogate_preserves_psd_destroys_temporal_structure():
    """Verify phase randomization preserves exact |FFT| while destroying a localized pulse."""
    rng = np.random.default_rng(7)
    n = 4096
    t = np.arange(n) / 8000.0
    # Localized Gaussian-enveloped click burst (high kurtosis / strong temporal structure)
    x = np.exp(-0.5 * ((t - 0.25) / 0.005) ** 2) * np.cos(2 * np.pi * 1200 * t)
    y = phase_randomized_surrogate(x, rng)

    # Exact FFT magnitude preservation
    np.testing.assert_allclose(np.abs(np.fft.rfft(y)), np.abs(np.fft.rfft(x)), rtol=1e-10, atol=1e-10)
    # Temporal localization (peak-to-RMS crest factor) must collapse dramatically
    crest_x = np.max(np.abs(x)) / np.sqrt(np.mean(x**2))
    crest_y = np.max(np.abs(y)) / np.sqrt(np.mean(y**2))
    assert crest_x > 6.0
    assert crest_y < crest_x * 0.5


def test_iaaft_surrogate_preserves_amplitude_and_spectrum():
    rng = np.random.default_rng(11)
    n = 2048
    t = np.arange(n) / 4000.0
    x = np.sin(2 * np.pi * 300 * t) + 0.5 * np.sin(2 * np.pi * 600 * t) ** 2 + 0.1 * rng.standard_normal(n)
    y = iaaft_surrogate(x, rng, n_iter=40)
    # Exact amplitude distribution preserved
    np.testing.assert_allclose(np.sort(y), np.sort(x), rtol=1e-12, atol=1e-12)
    # PSD correlation > 0.99
    _, px = signal.welch(x, fs=4000, nperseg=256)
    _, py = signal.welch(y, fs=4000, nperseg=256)
    corr = np.corrcoef(px, py)[0, 1]
    assert corr > 0.99


def test_temporal_block_permutation_preserves_energy_and_changes_order():
    rng = np.random.default_rng(3)
    x = np.concatenate([np.ones(256) * i for i in range(1, 9)])
    y = temporal_block_permutation(x, block_len=256, rng=rng)
    np.testing.assert_allclose(np.sum(y**2), np.sum(x**2))
    assert not np.array_equal(x, y)


def test_bandwidth_matched_noise_matches_rms():
    rng = np.random.default_rng(5)
    t = np.arange(8000) / 8000.0
    x = np.cos(2 * np.pi * 1500 * t) + 0.5 * np.cos(2 * np.pi * 2200 * t)
    y = bandwidth_matched_noise(x, sr=8000, rng=rng)
    np.testing.assert_allclose(np.sqrt(np.mean(y**2)), np.sqrt(np.mean(x**2)), rtol=1e-3)


def test_kim_powers_bicoherence_bounds_and_synthetic_controls():
    """Verify Kim-Powers bicoherence is bounded in [0,1] and separates positive vs negative controls."""
    controls = generate_synthetic_controls(sr=8000, duration_s=4.0, seed=123)
    res = {
        name: compute_kim_powers_bicoherence(sig, sr=8000, nperseg=256, f_min=30.0, f_max=3500.0)
        for name, sig in controls.items()
    }
    # Verify the 62.5 Hz beat difference-frequency bin (1000 Hz, 62.5 Hz) is inside principal_mask
    r_beat = res["3_linear_envelope_beat"]
    idx_1000 = int(np.argmin(np.abs(r_beat.freqs - 1000.0)))
    idx_62_5 = int(np.argmin(np.abs(r_beat.freqs - 62.5)))
    assert r_beat.principal_mask[idx_1000, idx_62_5], "Beat difference frequency bin (1000 Hz, 62.5 Hz) must be tested"
    assert r_beat.n_fdr_significant == 0, f"Linear envelope beat yielded false positives: {r_beat.n_fdr_significant}"
    for name, r in res.items():
        vals = r.b2[r.principal_mask]
        assert np.all((vals >= 0.0) & (vals <= 1.0 + 1e-12)), f"Out-of-bounds b2 in {name}"

    # Negative controls: Gaussian noise & non-stationary linear should have low max b2 and very low FDR fraction
    assert res["1_gaussian_noise"].max_b2 < 0.35
    assert res["1_gaussian_noise"].frac_fdr_significant < 0.02
    assert res["6_nonstationary_linear"].max_b2 < 0.45

    # Positive controls: QPC and nonlinear difference tone must exhibit strong bicoherence (>0.7)
    assert res["5_quadratic_phase_coupling"].max_b2 > 0.75
    assert res["4_nonlinear_diff_tone"].max_b2 > 0.75

    # Linear envelope beat and delayed sinusoid must be far below QPC positive control
    assert res["2_delayed_sinusoid"].max_b2 < res["5_quadratic_phase_coupling"].max_b2
    assert res["3_linear_envelope_beat"].max_b2 < res["5_quadratic_phase_coupling"].max_b2


def test_benjamini_hochberg():
    pvals = np.array([0.001, 0.01, 0.04, 0.5, 0.9])
    sig = benjamini_hochberg(pvals, alpha=0.05)
    assert sig.tolist() == [True, True, False, False, False]


def test_session_leak_guard():
    assert_no_session_leak({"s1", "s2"}, {"s3", "s4"})
    with pytest.raises(ValueError, match="Session leakage"):
        assert_no_session_leak({"s1", "s2"}, {"s2", "s3"})


def test_h1_decoders_and_metrics_on_synthetic_mixture():
    rng = np.random.default_rng(42)
    sr = 8000
    t = np.arange(sr) / sr
    # Two distinct spectral/TF signals
    target_train = [np.sin(2 * np.pi * (800 + 200 * t) * t) + 0.05 * rng.standard_normal(sr) for _ in range(3)]
    interf_train = [np.sin(2 * np.pi * (2400 - 300 * t) * t) + 0.05 * rng.standard_normal(sr) for _ in range(3)]
    target_test = np.sin(2 * np.pi * (800 + 200 * t) * t)
    interf_test = np.sin(2 * np.pi * (2400 - 300 * t) * t)

    mix, s, i_s = mix_at_sir_snr(target_test, interf_test, sir_db=0.0, snr_db=25.0, rng=rng)
    tm = ClassAcousticModel(sr=sr, nperseg=256, n_nmf_components=4, seed=1).fit(target_train)
    im = ClassAcousticModel(sr=sr, nperseg=256, n_nmf_components=4, seed=2).fit(interf_train)
    ests = run_all_decoders(mix, s, i_s, tm, im)

    m_unproc = evaluate_recovery(ests["unprocessed"], s, i_s)
    m_m3 = evaluate_recovery(ests["M3_tf_nmf"], s, i_s)
    m_oracle = evaluate_recovery(ests["oracle_irm_upper_bound"], s, i_s)
    assert m_m3["si_sdr_db"] > m_unproc["si_sdr_db"] + 3.0
    assert m_oracle["si_sdr_db"] >= m_m3["si_sdr_db"] - 1.0
    assert si_sdr(s, s) > 100.0
