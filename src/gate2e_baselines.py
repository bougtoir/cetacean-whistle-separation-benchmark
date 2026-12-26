"""Fair equal-information-budget baselines (T2 selective recovery & T4 contour tracking) for Gate 2E.

Information-budget layers (strictly separated):
- Layer 0 (Blind / Unsupervised DSP): `unprocessed`, `TF_ridge_blind`
- Layer 1 (Target-Only Supervised — PRIMARY STATIONARY vs TF CONTRAST):
    `M0_bandpass`, `M1_stationary_psd`, `M1p_wiener_target_only`, `M3_nmf_target_only` (target dict + unsupervised bg basis)
- Layer 2 (Two-Class Supervised — EQUAL TWO-CLASS INFORMATION):
    `M1p_wiener_two_class` (target PSD + interferer PSD), `M3_nmf_two_class` (target dict + interferer dict)
- Diagnostic Only (NEVER ranked as deployable):
    `Oracle_IRM`

All STFT operations use constant physical window (~10.67 ms, 75% overlap) across sample rates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import optimize, signal
from sklearn.decomposition import NMF

from src.acoustic_qc import _pow2_for_window


EPS = 1e-12


def compute_si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = EPS) -> float:
    """Scale-invariant SDR (dB) with explicit handling of silent ref or zero est."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = min(len(est), len(ref))
    est = est[:n] - np.mean(est[:n])
    ref = ref[:n] - np.mean(ref[:n])
    ref_e = float(np.dot(ref, ref))
    est_e = float(np.dot(est, est))
    if ref_e <= eps:
        return float("nan")
    if est_e <= eps:
        return -60.0
    alpha = float(np.dot(est, ref)) / ref_e
    s_target = alpha * ref
    e_noise = est - s_target
    num = float(np.dot(s_target, s_target))
    den = float(np.dot(e_noise, e_noise))
    if den <= eps:
        return 60.0
    if num <= eps:
        return -60.0
    return float(10.0 * math.log10(num / den))


def compute_corr(est: np.ndarray, ref: np.ndarray, eps: float = EPS) -> float:
    n = min(len(est), len(ref))
    a = est[:n] - np.mean(est[:n])
    b = ref[:n] - np.mean(ref[:n])
    denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > eps else 0.0


def stft_params(sr: int) -> tuple[int, int]:
    nperseg = _pow2_for_window(sr, win_s=0.0106667)  # ~10.67 ms
    noverlap = int(round(nperseg * 0.75))
    return nperseg, noverlap


def _stft(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    nperseg, noverlap = stft_params(sr)
    f, t, z = signal.stft(x, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    return f, t, z, nperseg, noverlap


def _istft(z: np.ndarray, sr: int, nperseg: int, noverlap: int, target_len: int) -> np.ndarray:
    _, y = signal.istft(z, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def fit_target_model(train_waves: list[np.ndarray], sr: int, n_components: int = 12, seed: int = 42) -> dict[str, Any]:
    """Learn stationary PSD, 90% energy band, and fixed NMF dictionary W from target training clips ONLY."""
    nperseg, noverlap = stft_params(sr)
    mags = []
    psds = []
    for w in train_waves:
        w = np.asarray(w, dtype=np.float64)
        rms = math.sqrt(float(np.mean(w ** 2))) + EPS
        wn = w / rms
        f, _, z = signal.stft(wn, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
        m = np.abs(z)
        mags.append(m)
        psds.append(np.mean(m ** 2, axis=1))

    psd_mean = np.mean(psds, axis=0)
    hp = f >= 1000.0
    cum = np.cumsum(psd_mean[hp]) / (float(np.sum(psd_mean[hp])) + EPS)
    f_hp = f[hp]
    f_lo = float(f_hp[min(len(f_hp) - 1, int(np.searchsorted(cum, 0.05)))])
    f_hi = float(f_hp[min(len(f_hp) - 1, int(np.searchsorted(cum, 0.95)))])
    if f_hi <= f_lo + 500.0:
        f_hi = min(0.48 * sr, f_lo + 4000.0)

    V = np.hstack(mags) + EPS
    k_eff = min(n_components, max(2, V.shape[1] - 1))
    nmf = NMF(n_components=k_eff, init="nndsvda", random_state=seed, max_iter=150)
    W = nmf.fit_transform(V)  # (n_freq, k_eff)
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + EPS)
    return {
        "sr": sr,
        "freqs": f,
        "psd": psd_mean,
        "f_lo": f_lo,
        "f_hi": f_hi,
        "W": W,
        "n_train_clips": len(train_waves),
    }


def _nmf_project_fixed_W(V_mix: np.ndarray, W_all: np.ndarray, n_iter: int = 35) -> np.ndarray:
    """Multiplicative-update NMF activation projection H >= 0 for fixed basis matrix W_all."""
    H = np.ones((W_all.shape[1], V_mix.shape[1]), dtype=np.float64) * 0.1
    Wt = W_all.T
    for _ in range(n_iter):
        num = Wt @ V_mix
        den = (Wt @ (W_all @ H)) + EPS
        H *= num / den
    return H


def separate_all_baselines(
    mix: np.ndarray,
    sr: int,
    target_model: dict[str, Any],
    *,
    interf_model: dict[str, Any] | None = None,
    oracle_target: np.ndarray | None = None,
    oracle_non_target: np.ndarray | None = None,
    n_unsupervised_bg: int = 8,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run all Layer 0/1/2 baselines (+ optional diagnostic Oracle_IRM) on the exact same mixture."""
    mix = np.asarray(mix, dtype=np.float64)
    n = len(mix)
    f, _t, Z_mix, nperseg, noverlap = _stft(mix, sr)
    V_mix = np.abs(Z_mix)
    P_mix = V_mix ** 2
    psd_t = target_model["psd"]
    f_lo, f_hi = target_model["f_lo"], target_model["f_hi"]
    W_t = target_model["W"]

    out: dict[str, np.ndarray] = {"unprocessed": mix.copy()}

    # Layer 1 (Target-only): M0 Bandpass
    m0 = ((f >= f_lo) & (f <= f_hi)).astype(np.float64)[:, None]
    out["M0_bandpass"] = _istft(Z_mix * m0, sr, nperseg, noverlap, n)

    # Layer 1 (Target-only): M1 Stationary PSD filter (normalized target spectral shape)
    m1 = (psd_t / (float(np.max(psd_t)) + EPS))[:, None]
    out["M1_stationary_psd"] = _istft(Z_mix * m1, sr, nperseg, noverlap, n)

    # Layer 1 (Target-only): M1p Wiener target-only (target PSD vs mixture-estimated residual floor)
    p_mix_mean = np.mean(P_mix, axis=1) + EPS
    # Scale target PSD to match median active ratio inside target band (target-only, no oracle!)
    band_m = (f >= f_lo) & (f <= f_hi)
    scale_t = float(np.median(p_mix_mean[band_m] / (psd_t[band_m] + EPS))) if np.any(band_m) else 1.0
    p_t_est = np.maximum(0.5 * scale_t * psd_t, EPS)
    p_bg_est = np.maximum(p_mix_mean - p_t_est, 0.1 * p_mix_mean)
    m1p = (p_t_est / (p_t_est + p_bg_est + EPS))[:, None]
    out["M1p_wiener_target_only"] = _istft(Z_mix * m1p, sr, nperseg, noverlap, n)

    # Layer 1 (Target-only): M3 NMF target-only (fixed W_t + unsupervised smooth/broadband background basis)
    # Construct deterministic broadband/smooth DCT-like non-negative background basis (target-only info!)
    n_f = len(f)
    W_bg = np.zeros((n_f, n_unsupervised_bg), dtype=np.float64)
    edges = np.linspace(0, n_f, n_unsupervised_bg + 1, dtype=int)
    for k in range(n_unsupervised_bg):
        W_bg[edges[k] : max(edges[k] + 1, edges[k + 1]), k] = 1.0
    W_bg /= (np.linalg.norm(W_bg, axis=0, keepdims=True) + EPS)
    W_ubm = np.hstack([W_t, W_bg])
    H_ubm = _nmf_project_fixed_W(V_mix, W_ubm)
    kt = W_t.shape[1]
    V_t_ubm = W_t @ H_ubm[:kt, :]
    V_b_ubm = W_bg @ H_ubm[kt:, :]
    m3_to = (V_t_ubm ** 2) / (V_t_ubm ** 2 + V_b_ubm ** 2 + EPS)
    out["M3_nmf_target_only"] = _istft(Z_mix * m3_to, sr, nperseg, noverlap, n)

    # Layer 1 (Target-only band-guided): TF ridge tracking soft mask (DP narrowband ridge inside [f_lo, f_hi])
    band_idx = np.where((f >= max(1000.0, f_lo - 1000.0)) & (f <= min(0.48 * sr, f_hi + 1000.0)))[0]
    if len(band_idx) >= 3:
        sub_p = P_mix[band_idx, :]
        # Local spectral prominence relative to frame median
        prom = np.log10(sub_p / (np.median(sub_p, axis=0, keepdims=True) + EPS) + 1.0)
        n_b, n_fr = prom.shape
        dp = np.zeros_like(prom)
        ptr = np.zeros((n_b, n_fr), dtype=np.int32)
        dp[:, 0] = prom[:, 0]
        max_jump = max(2, int(round(600.0 / max(1.0, float(f[1] - f[0])))))
        for t_i in range(1, n_fr):
            for b_i in range(n_b):
                lo = max(0, b_i - max_jump)
                hi = min(n_b, b_i + max_jump + 1)
                best_rel = int(np.argmax(dp[lo:hi, t_i - 1]))
                best_prev = lo + best_rel
                dp[b_i, t_i] = prom[b_i, t_i] + dp[best_prev, t_i - 1] - 0.02 * abs(b_i - best_prev)
                ptr[b_i, t_i] = best_prev
        ridge_b = np.zeros(n_fr, dtype=np.int32)
        ridge_b[-1] = int(np.argmax(dp[:, -1]))
        for t_i in range(n_fr - 2, -1, -1):
            ridge_b[t_i] = ptr[ridge_b[t_i + 1], t_i + 1]
        ridge_hz = f[band_idx[ridge_b]]
        # Soft Gaussian TF mask (+/- 600 Hz) around tracked ridge, gated by local prominence
        dist = np.abs(f[:, None] - ridge_hz[None, :])
        gate = (np.max(prom, axis=0) > 0.35).astype(np.float64)[None, :]
        m_ridge = np.exp(-0.5 * (dist / 600.0) ** 2) * gate
        out["TF_ridge_mask"] = _istft(Z_mix * m_ridge, sr, nperseg, noverlap, n)
    else:
        out["TF_ridge_mask"] = out["M0_bandpass"].copy()

    # Layer 2 (Two-class equal information): M1p_wiener_two_class & M3_nmf_two_class
    if interf_model is not None:
        psd_i = interf_model["psd"]
        W_i = interf_model["W"]
        # Normalize both PSDs to equal total power (equal prior when SIR is unknown)
        pt_n = psd_t / (float(np.sum(psd_t)) + EPS)
        pi_n = psd_i / (float(np.sum(psd_i)) + EPS)
        m1p_2c = (pt_n / (pt_n + pi_n + EPS))[:, None]
        out["M1p_wiener_two_class"] = _istft(Z_mix * m1p_2c, sr, nperseg, noverlap, n)

        W_2c = np.hstack([W_t, W_i])
        H_2c = _nmf_project_fixed_W(V_mix, W_2c)
        V_t2 = W_t @ H_2c[:kt, :]
        V_i2 = W_i @ H_2c[kt:, :]
        m3_2c = (V_t2 ** 2) / (V_t2 ** 2 + V_i2 ** 2 + EPS)
        out["M3_nmf_two_class"] = _istft(Z_mix * m3_2c, sr, nperseg, noverlap, n)

    # Diagnostic ONLY: Oracle IRM (never ranked as deployable)
    if oracle_target is not None and oracle_non_target is not None:
        _, _, Z_t, _, _ = _stft(oracle_target[:n], sr)
        _, _, Z_nt, _, _ = _stft(oracle_non_target[:n], sr)
        m_irm = (np.abs(Z_t) ** 2) / (np.abs(Z_t) ** 2 + np.abs(Z_nt) ** 2 + EPS)
        out["Oracle_IRM"] = _istft(Z_mix * m_irm, sr, nperseg, noverlap, n)

    return out


# ---------------------- T4 Blind Whistle Contour Tracker & 1-to-1 Matcher ----------------------

def track_whistle_contours(
    x: np.ndarray,
    sr: int,
    *,
    f_min_hz: float = 2000.0,
    f_max_hz: float = 45000.0,
    prominence_db: float = 7.0,
    max_df_per_frame_hz: float = 800.0,
    min_dur_s: float = 0.15,
) -> list[dict[str, Any]]:
    """Simple, deterministic, transparent blind multi-ridge STFT contour tracker for T4 evaluation."""
    f, t, Z, _, _ = _stft(np.asarray(x, dtype=np.float64), sr)
    P = np.abs(Z) ** 2
    band = np.where((f >= f_min_hz) & (f <= min(f_max_hz, 0.45 * sr)))[0]
    if len(band) < 5 or P.shape[1] < 5:
        return []
    fb = f[band]
    Pb = P[band, :]
    # Local frequency-normalized SNR proxy in dB (median across band per frame)
    snr_db = 10.0 * np.log10((Pb + EPS) / (np.median(Pb, axis=0, keepdims=True) + EPS))

    active_tracks: list[list[tuple[float, float]]] = []
    finished: list[list[tuple[float, float]]] = []

    for fi in range(Pb.shape[1]):
        col = snr_db[:, fi]
        peaks, _ = signal.find_peaks(col, height=prominence_db, distance=max(2, int(round(500.0 / (fb[1] - fb[0])))))
        # Keep top 4 peaks per frame
        if len(peaks) > 4:
            peaks = peaks[np.argsort(col[peaks])[-4:]]
        peak_freqs = [float(fb[p]) for p in peaks]
        used_p = set()
        next_active = []
        for tr in active_tracks:
            last_f = tr[-1][1]
            best_j, best_d = -1, max_df_per_frame_hz
            for j, pf in enumerate(peak_freqs):
                if j in used_p:
                    continue
                d = abs(pf - last_f)
                if d <= best_d:
                    best_d = d
                    best_j = j
            if best_j >= 0:
                tr.append((float(t[fi]), peak_freqs[best_j]))
                used_p.add(best_j)
                next_active.append(tr)
            else:
                finished.append(tr)
        for j, pf in enumerate(peak_freqs):
            if j not in used_p:
                next_active.append([(float(t[fi]), pf)])
        active_tracks = next_active

    finished.extend(active_tracks)
    out = []
    for tr in finished:
        ts = np.array([p[0] for p in tr], dtype=np.float64)
        fs = np.array([p[1] for p in tr], dtype=np.float64)
        if float(ts[-1] - ts[0]) >= min_dur_s:
            out.append({"times_s": ts, "freqs_hz": fs, "t0_s": float(ts[0]), "t1_s": float(ts[-1])})
    return out


def match_contours_one_to_one(
    pred_contours: list[dict[str, Any]],
    gt_contours: list[dict[str, Any]],
    *,
    min_time_overlap_s: float = 0.10,
    max_freq_err_hz: float = 1500.0,
) -> dict[str, Any]:
    """Strict 1-to-1 Hungarian contour matching with frozen physical tolerances (T4 metric)."""
    n_pred = len(pred_contours)
    n_gt = len(gt_contours)
    if n_gt == 0:
        return {
            "n_gt": 0, "n_pred": n_pred, "tp": 0, "fp": n_pred, "fn": 0,
            "precision": 0.0 if n_pred > 0 else 1.0, "recall": float("nan"), "f1": float("nan"),
            "mean_coverage": float("nan"), "mean_freq_rmse_hz": float("nan"),
        }
    if n_pred == 0:
        return {
            "n_gt": n_gt, "n_pred": 0, "tp": 0, "fp": 0, "fn": n_gt,
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "mean_coverage": 0.0, "mean_freq_rmse_hz": float("nan"),
        }

    INF = 1e9
    cost = np.full((n_pred, n_gt), INF, dtype=np.float64)
    cov_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    rmse_mat = np.full((n_pred, n_gt), float("nan"), dtype=np.float64)

    for i, pr in enumerate(pred_contours):
        for j, gt in enumerate(gt_contours):
            ov0 = max(pr["t0_s"], gt["t0_s"])
            ov1 = min(pr["t1_s"], gt["t1_s"])
            ov = ov1 - ov0
            if ov < min_time_overlap_s:
                continue
            grid = np.linspace(ov0, ov1, max(5, int(ov / 0.005)))
            fp = np.interp(grid, pr["times_s"], pr["freqs_hz"])
            fg = np.interp(grid, gt["times_s"], gt["freqs_hz"])
            med_err = float(np.median(np.abs(fp - fg)))
            if med_err <= max_freq_err_hz:
                rmse = float(np.sqrt(np.mean((fp - fg) ** 2)))
                gt_dur = max(EPS, gt["t1_s"] - gt["t0_s"])
                cost[i, j] = rmse
                cov_mat[i, j] = min(1.0, ov / gt_dur)
                rmse_mat[i, j] = rmse

    r_idx, c_idx = optimize.linear_sum_assignment(cost)
    tp = 0
    covs, rmses = [], []
    for r, c in zip(r_idx, c_idx):
        if cost[r, c] < INF:
            tp += 1
            covs.append(cov_mat[r, c])
            rmses.append(rmse_mat[r, c])

    fp = n_pred - tp
    fn = n_gt - tp
    prec = tp / n_pred if n_pred > 0 else 0.0
    rec = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "mean_coverage": round(float(np.mean(covs)), 4) if covs else 0.0,
        "mean_freq_rmse_hz": round(float(np.mean(rmses)), 1) if rmses else float("nan"),
    }
