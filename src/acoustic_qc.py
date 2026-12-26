"""Acoustic quality & contour-tracked SNR estimation calibrated on synthetic FM ground truth.

Addresses Gate 1.7 audit defects:
1. Preserves `legacy_event_to_background_db` ((S+N)/N rectangular Welch ratio) explicitly labeled as legacy.
2. Implements `contour_tube_snr_db`:
   - Constant physical STFT window (10.67 ms -> ~93.75 Hz bin spacing across all sample rates 48-480 kHz).
   - Integrates power strictly inside a narrow time-frequency tube (+/- 750 Hz) following the full (t, f)
     contour sequence.
   - Estimates local background noise power per frequency bin from guard-separated off-contour bands
     (+/- [1.5, 4.0] kHz) and pre/post edge windows using robust median scaling (calibrated to Gaussian
     exponential power distribution: mean = median / ln(2)) so narrowband tones or transient pings do not
     corrupt the noise floor.
   - Computes P_signal_est = P_total - P_noise_est. When P_signal_est <= 0 (or non-stationary noise
     invalidates the estimate), NEVER clamps to a tiny positive constant; returns None and sets
     `snr_status = "below_detection_or_nonstationary"`.
3. Implements `echosounder_impulse_flag`: detects short-duration broadband vertical impulses across
   5-45 kHz (typical CalCOFI vessel echosounders) via frame-wise high-band median power crest factor.
4. Renames `eff_bw_95_hz` -> `energy_f95_above_1khz_hz` and separately reports `f95_minus_f05_above_1khz_hz`
   and `contour_span_hz`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal


# Frozen physical QC parameters (calibrated on synthetic FM before touching DCLDE separation scores)
STFT_WIN_S = 0.0106667        # 10.67 ms -> 1024 samples @ 96 kHz, 2048 @ 192 kHz (~93.75 Hz resolution)
STFT_HOP_FRAC = 0.25          # 2.67 ms hop
TUBE_HALF_WIDTH_HZ = 750.0    # +/- 750 Hz tube around instantaneous contour frequency f(t)
OFF_BAND_INNER_HZ = 1500.0    # guard exclusion around contour
OFF_BAND_OUTER_HZ = 4000.0    # local off-contour noise reference band
ECHOSOUNDER_CREST_DB = 10.0   # broadband (5-45 kHz) frame-power spike >= 10 dB above clip median
ECHOSOUNDER_MIN_BAND_FRAC = 0.55  # spike must span >=55% of sub-bands (distinguishes broadband ping from narrowband whistle)
LN2 = math.log(2.0)


def _pow2_for_window(sr: int, win_s: float = STFT_WIN_S) -> int:
    target = max(256, int(round(sr * win_s)))
    p = 256
    while p * 2 <= target:
        p *= 2
    return p if abs(p - target) <= abs(2 * p - target) else 2 * p


def detect_echosounder_impulse(x: np.ndarray, sr: int) -> dict[str, Any]:
    """Detect broadband vertical impulse artifacts (e.g., CalCOFI vessel echosounder pings)."""
    nperseg = _pow2_for_window(sr, win_s=0.0053333)  # ~5.3 ms to resolve short pings
    noverlap = int(round(nperseg * 0.75))
    freqs, _times, sxx = signal.spectrogram(
        x, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, mode="psd", scaling="density"
    )
    # Check 8 disjoint sub-bands between 4 kHz and min(44 kHz, 0.45*sr)
    f_hi = min(44000.0, 0.45 * sr)
    if f_hi <= 8000.0 or sxx.shape[1] < 5:
        return {"echosounder_flag": False, "max_broadband_crest_db": 0.0, "n_impulse_frames": 0}
    edges = np.linspace(4000.0, f_hi, 9)
    sub_db = []
    for k in range(8):
        m = (freqs >= edges[k]) & (freqs < edges[k + 1])
        if not np.any(m):
            continue
        band_p = np.mean(sxx[m, :], axis=0)
        med_p = float(np.median(band_p)) + 1e-20
        sub_db.append(10.0 * np.log10((band_p + 1e-20) / med_p))
    if len(sub_db) < 4:
        return {"echosounder_flag": False, "max_broadband_crest_db": 0.0, "n_impulse_frames": 0}
    mat = np.vstack(sub_db)  # (n_sub, n_frames)
    # A broadband ping spikes simultaneously across >= ECHOSOUNDER_MIN_BAND_FRAC of sub-bands
    frac_above = np.mean(mat >= ECHOSOUNDER_CREST_DB, axis=0)
    frame_med_crest = np.median(mat, axis=0)
    imp_frames = (frac_above >= ECHOSOUNDER_MIN_BAND_FRAC) & (frame_med_crest >= ECHOSOUNDER_CREST_DB)
    return {
        "echosounder_flag": bool(np.any(imp_frames)),
        "max_broadband_crest_db": round(float(np.max(frame_med_crest)), 2),
        "n_impulse_frames": int(np.sum(imp_frames)),
    }


def compute_acoustic_qc(
    x: np.ndarray,
    sr: int,
    *,
    contour_times_rel_s: np.ndarray,
    contour_freqs_hz: np.ndarray,
    pad_s: float = 0.10,
) -> dict[str, Any]:
    """Compute legacy (S+N)/N, calibrated contour-tube SNR_est, echosounder flag, and bandwidth metrics.

    `contour_times_rel_s` are relative to the start of `x` (so whistle starts near `pad_s`).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    n_samples = len(x)
    clipped_frac = float(np.mean(np.abs(x) >= 0.999))

    f0 = float(np.min(contour_freqs_hz))
    f1 = float(np.max(contour_freqs_hz))
    t0_rel = float(np.min(contour_times_rel_s))
    t1_rel = float(np.max(contour_times_rel_s))

    # 1. Renamed spectral energy percentiles above 1 kHz (NOT called "effective bandwidth")
    nperseg_bw = _pow2_for_window(sr, win_s=STFT_WIN_S)
    freqs_w, psd_w = signal.welch(x, fs=sr, nperseg=min(nperseg_bw, n_samples))
    hp_mask = freqs_w >= 1000.0
    if not np.any(hp_mask) or float(np.sum(psd_w[hp_mask])) <= 0.0:
        return {"valid": False, "reason": "zero_energy_above_1khz"}
    f_hp = freqs_w[hp_mask]
    cum = np.cumsum(psd_w[hp_mask]) / float(np.sum(psd_w[hp_mask]))
    energy_f05 = float(f_hp[min(len(f_hp) - 1, int(np.searchsorted(cum, 0.05)))])
    energy_f95 = float(f_hp[min(len(f_hp) - 1, int(np.searchsorted(cum, 0.95)))])

    # 2. Legacy rectangular Welch (S+N)/N ratio preserved for backward audit comparison ONLY
    pad_n = max(1, int(round(pad_s * sr)))
    sig_seg = x[pad_n : max(pad_n + 16, n_samples - pad_n)]
    noise_seg = np.concatenate([x[:pad_n], x[max(pad_n, n_samples - pad_n) :]])
    f_s, p_s = signal.welch(sig_seg, fs=sr, nperseg=min(512, len(sig_seg)))
    f_n, p_n = signal.welch(noise_seg, fs=sr, nperseg=min(512, len(noise_seg)))
    band_s = (f_s >= max(1000.0, f0 - 500.0)) & (f_s <= min(sr / 2 - 500.0, f1 + 500.0))
    band_n = (f_n >= max(1000.0, f0 - 500.0)) & (f_n <= min(sr / 2 - 500.0, f1 + 500.0))
    p_sig_leg = float(np.mean(p_s[band_s])) if np.any(band_s) else 1e-15
    p_noi_leg = float(np.mean(p_n[band_n])) if np.any(band_n) else 1e-15
    legacy_e2b_db = float(10.0 * np.log10(max(p_sig_leg, 1e-15) / max(p_noi_leg, 1e-15)))

    # 3. Calibrated contour-tracked TF-tube SNR: P_signal_est = P_total - P_noise_est
    nperseg = _pow2_for_window(sr, win_s=STFT_WIN_S)
    noverlap = int(round(nperseg * (1.0 - STFT_HOP_FRAC)))
    f_stft, t_stft, sxx = signal.spectrogram(
        x, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, mode="psd", scaling="density"
    )
    df = float(f_stft[1] - f_stft[0]) if len(f_stft) > 1 else 1.0

    # Active STFT frames spanning contour [t0_rel, t1_rel]
    active_idx = np.where((t_stft >= t0_rel) & (t_stft <= t1_rel))[0]
    if len(active_idx) == 0:
        return {"valid": False, "reason": "contour_shorter_than_stft_frame"}

    # Edge (pre/post pad) frames for per-bin stationary noise floor check
    edge_idx = np.where((t_stft < max(0.0, t0_rel - 0.01)) | (t_stft > min(n_samples / sr, t1_rel + 0.01)))[0]

    # Interpolate instantaneous contour frequency f(t) at each active STFT frame
    f_interp = np.interp(t_stft[active_idx], contour_times_rel_s, contour_freqs_hz)

    tube_tot_powers = []
    tube_noi_powers = []
    edge_noi_powers = []
    for k_i, fr_i in enumerate(active_idx):
        fc = float(f_interp[k_i])
        tube_mask = np.abs(f_stft - fc) <= TUBE_HALF_WIDTH_HZ
        if not np.any(tube_mask):
            continue
        p_tot_f = float(np.sum(sxx[tube_mask, fr_i]) * df)
        n_bins_tube = int(np.sum(tube_mask))

        # Off-contour local noise estimate at same frame (immune to slow time nonstationarity)
        off_mask = (
            (np.abs(f_stft - fc) >= OFF_BAND_INNER_HZ)
            & (np.abs(f_stft - fc) <= OFF_BAND_OUTER_HZ)
            & (f_stft >= 1000.0)
            & (f_stft <= 0.48 * sr)
        )
        if np.any(off_mask):
            # Robust median -> unbiased exponential mean estimator for complex Gaussian STFT power
            psd_noi_off = float(np.median(sxx[off_mask, fr_i])) / LN2
        else:
            psd_noi_off = float("nan")

        if len(edge_idx) >= 2:
            psd_noi_edge = float(np.median(sxx[tube_mask][:, edge_idx])) / LN2
            edge_noi_powers.append(psd_noi_edge * n_bins_tube * df)
        else:
            psd_noi_edge = float("nan")

        # Prefer edge-time estimate in the exact same frequency bins (unbiased for colored noise!);
        # fall back to off-contour only if edge frames are unavailable.
        if math.isfinite(psd_noi_edge) and psd_noi_edge > 0.0:
            p_noi_f = psd_noi_edge * n_bins_tube * df
        elif math.isfinite(psd_noi_off) and psd_noi_off > 0.0:
            p_noi_f = psd_noi_off * n_bins_tube * df
        else:
            continue

        tube_tot_powers.append(p_tot_f)
        tube_noi_powers.append(p_noi_f)

    if not tube_tot_powers:
        return {"valid": False, "reason": "no_valid_tube_frames"}

    p_total = float(np.mean(tube_tot_powers))
    p_noise = float(np.mean(tube_noi_powers))
    p_signal_est = p_total - p_noise

    # Check pre vs post edge noise stationarity
    nonstationary_flag = False
    pre_idx = np.where(t_stft < max(0.0, t0_rel - 0.01))[0]
    post_idx = np.where(t_stft > min(n_samples / sr, t1_rel + 0.01))[0]
    if len(pre_idx) >= 2 and len(post_idx) >= 2:
        band_m = (f_stft >= max(1000.0, f0 - 500.0)) & (f_stft <= min(0.48 * sr, f1 + 500.0))
        if np.any(band_m):
            p_pre = float(np.median(sxx[band_m][:, pre_idx])) + 1e-20
            p_post = float(np.median(sxx[band_m][:, post_idx])) + 1e-20
            if abs(10.0 * math.log10(p_pre / p_post)) > 6.0:
                nonstationary_flag = True

    if p_noise <= 0.0 or p_signal_est <= 0.0:
        contour_snr_db: float | None = None
        snr_status = "below_detection_or_nonstationary"
    else:
        contour_snr_db = round(float(10.0 * math.log10(p_signal_est / p_noise)), 2)
        snr_status = "ok_nonstationary_warning" if nonstationary_flag else "ok"

    echo = detect_echosounder_impulse(x, sr)

    return {
        "valid": True,
        "sr_hz": int(sr),
        "stft_nperseg": int(nperseg),
        "stft_df_hz": round(df, 2),
        "clipped_frac": round(clipped_frac, 6),
        "energy_f05_above_1khz_hz": round(energy_f05, 1),
        "energy_f95_above_1khz_hz": round(energy_f95, 1),
        "f95_minus_f05_above_1khz_hz": round(energy_f95 - energy_f05, 1),
        "contour_span_hz": round(f1 - f0, 1),
        "legacy_event_to_background_db": round(legacy_e2b_db, 2),
        "contour_tube_snr_db": contour_snr_db,
        "snr_status": snr_status,
        "nonstationary_background_flag": nonstationary_flag,
        "echosounder_flag": echo["echosounder_flag"],
        "max_broadband_crest_db": echo["max_broadband_crest_db"],
        "n_impulse_frames": echo["n_impulse_frames"],
    }
