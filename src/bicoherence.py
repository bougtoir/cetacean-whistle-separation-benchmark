"""Validated frequency-pair bicoherence estimator (Kim & Powers, 1979) and synthetic controls.

Implements the normalized squared bicoherence:
    b^2(f1, f2) = |E[X(f1) X(f2) X*(f1 + f2)]|^2
                  / (E[|X(f1) X(f2)|^2] * E[|X(f1 + f2)|^2])

By Cauchy-Schwarz, 0 <= b^2(f1, f2) <= 1 for every frequency pair (f1, f2).
Under a stationary Gaussian null with K independent segments, 2*K*b^2(f1, f2)
follows approximately chi^2_2, giving analytical p-value exp(-K * b^2).
We additionally support empirical phase-randomized / IAAFT surrogate significance
testing and Benjamini-Hochberg FDR multiple-comparison correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal

from .surrogates import iaaft_surrogate, phase_randomized_surrogate


@dataclass
class BicoherenceResult:
    b2: np.ndarray  # shape (n_freq, n_freq), NaN outside principal domain
    freqs: np.ndarray
    n_segments: int
    nperseg: int
    noverlap: int
    sr: int
    f_min: float
    f_max: float
    principal_mask: np.ndarray
    mean_b2: float
    max_b2: float
    max_pair_hz: tuple[float, float]
    p_analytical: np.ndarray
    fdr_significant_mask: np.ndarray
    n_fdr_significant: int
    frac_fdr_significant: float


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Return boolean mask of hypotheses rejected by BH-FDR at level alpha."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passed = ranked <= thresholds
    mask = np.zeros(m, dtype=bool)
    if np.any(passed):
        max_k = int(np.max(np.where(passed)[0]))
        mask[order[: max_k + 1]] = True
    return mask


def compute_kim_powers_bicoherence(
    x: np.ndarray,
    sr: int,
    nperseg: int = 256,
    overlap_frac: float = 0.5,
    f_min: float | None = None,
    f_max: float | None = None,
    fdr_alpha: float = 0.05,
    eps: float = 1e-18,
) -> BicoherenceResult:
    """Compute Kim-Powers (1979) normalized squared bicoherence on the principal domain.

    Principal domain: f_min <= f2 <= f1 and f1 + f2 <= f_max (<= sr/2).
    Each segment has DC mean removed and a Hann taper applied.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < nperseg:
        nperseg = max(32, 2 ** int(np.floor(np.log2(len(x)))))
    noverlap = int(nperseg * overlap_frac)
    step = max(1, nperseg - noverlap)
    n_segments = 1 + (len(x) - nperseg) // step

    taper = signal.windows.hann(nperseg, sym=False)
    n_freqs = nperseg // 2 + 1
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / sr)

    if f_min is None:
        f_min = float(freqs[2]) if n_freqs > 2 else float(freqs[1])
    if f_max is None:
        f_max = float(sr / 2.0)

    # Collect windowed FFTs (K, n_freqs)
    X = np.empty((n_segments, n_freqs), dtype=np.complex128)
    for k in range(n_segments):
        seg = x[k * step : k * step + nperseg]
        seg = (seg - np.mean(seg)) * taper
        X[k] = np.fft.rfft(seg)

    # Restrict index grid to f_max
    max_idx = int(np.searchsorted(freqs, f_max, side="right")) - 1
    max_idx = max(2, min(max_idx, n_freqs - 1))
    min_idx = int(np.searchsorted(freqs, f_min, side="left"))
    min_idx = max(1, min_idx)

    # Principal domain indices: min_idx <= j <= i and i + j <= max_idx
    b2 = np.full((max_idx + 1, max_idx + 1), np.nan, dtype=np.float64)
    mask = np.zeros((max_idx + 1, max_idx + 1), dtype=bool)
    for i in range(min_idx, max_idx + 1):
        j_max = min(i, max_idx - i)
        if j_max < min_idx:
            continue
        js = np.arange(min_idx, j_max + 1)
        ks = i + js
        Xi = X[:, i : i + 1]  # (K, 1)
        Xj = X[:, js]  # (K, M)
        Xk_conj = np.conj(X[:, ks])  # (K, M)
        prod_ij = Xi * Xj
        num = np.abs(np.mean(prod_ij * Xk_conj, axis=0)) ** 2
        den = np.mean(np.abs(prod_ij) ** 2, axis=0) * np.mean(np.abs(Xk_conj) ** 2, axis=0)
        vals = np.clip(num / (den + eps), 0.0, 1.0)
        b2[i, js] = vals
        mask[i, js] = True

    valid_vals = b2[mask]
    # Effective independent segments under 50% Hann overlap (~0.5 * n_segments conservative;
    # exact Welch variance factor for Hann 50% is ~K_eff = K / (1 + 2*(0.167)^2) ~ 0.95*K;
    # we use conservative non-overlapping equivalent K_eff = max(1, len(x) // nperseg) for analytical p)
    k_eff = max(1, len(x) // nperseg)
    p_valid = np.exp(-k_eff * valid_vals)
    sig_valid = benjamini_hochberg(p_valid, alpha=fdr_alpha)

    p_mat = np.full_like(b2, np.nan)
    p_mat[mask] = p_valid
    sig_mat = np.zeros_like(mask, dtype=bool)
    sig_mat[mask] = sig_valid

    if len(valid_vals) > 0:
        mean_b2 = float(np.mean(valid_vals))
        max_flat = int(np.argmax(valid_vals))
        coords = np.argwhere(mask)
        mi, mj = coords[max_flat]
        max_b2 = float(b2[mi, mj])
        max_pair_hz = (float(freqs[mi]), float(freqs[mj]))
    else:
        mean_b2 = 0.0
        max_b2 = 0.0
        max_pair_hz = (0.0, 0.0)

    return BicoherenceResult(
        b2=b2,
        freqs=freqs[: max_idx + 1],
        n_segments=n_segments,
        nperseg=nperseg,
        noverlap=noverlap,
        sr=sr,
        f_min=f_min,
        f_max=float(freqs[max_idx]),
        principal_mask=mask,
        mean_b2=mean_b2,
        max_b2=max_b2,
        max_pair_hz=max_pair_hz,
        p_analytical=p_mat,
        fdr_significant_mask=sig_mat,
        n_fdr_significant=int(np.sum(sig_valid)),
        frac_fdr_significant=float(np.mean(sig_valid)) if len(sig_valid) > 0 else 0.0,
    )


def bicoherence_surrogate_test(
    x: np.ndarray,
    sr: int,
    nperseg: int = 256,
    n_surrogates: int = 30,
    method: str = "iaaft",
    f_min: float | None = None,
    f_max: float | None = None,
    seed: int = 42,
) -> dict:
    """Evaluate observed bicoherence against matched surrogates (IAAFT or phase-rand)."""
    obs = compute_kim_powers_bicoherence(x, sr, nperseg=nperseg, f_min=f_min, f_max=f_max)
    rng = np.random.default_rng(seed)
    surr_means = []
    surr_maxs = []
    for _ in range(n_surrogates):
        if method == "iaaft":
            xs = iaaft_surrogate(x, rng, n_iter=30)
        else:
            xs = phase_randomized_surrogate(x, rng)
        res = compute_kim_powers_bicoherence(xs, sr, nperseg=nperseg, f_min=f_min, f_max=f_max)
        surr_means.append(res.mean_b2)
        surr_maxs.append(res.max_b2)

    surr_means = np.array(surr_means)
    surr_maxs = np.array(surr_maxs)
    p_mean = float((np.sum(surr_means >= obs.mean_b2) + 1) / (n_surrogates + 1))
    p_max = float((np.sum(surr_maxs >= obs.max_b2) + 1) / (n_surrogates + 1))
    return {
        "obs_mean_b2": obs.mean_b2,
        "obs_max_b2": obs.max_b2,
        "obs_max_pair_hz": list(obs.max_pair_hz),
        "n_segments": obs.n_segments,
        "n_fdr_significant": obs.n_fdr_significant,
        "frac_fdr_significant": obs.frac_fdr_significant,
        "surr_method": method,
        "n_surrogates": n_surrogates,
        "surr_mean_b2_mean": float(np.mean(surr_means)),
        "surr_mean_b2_sd": float(np.std(surr_means)),
        "surr_max_b2_mean": float(np.mean(surr_maxs)),
        "surr_max_b2_p95": float(np.percentile(surr_maxs, 95)),
        "p_surr_mean": p_mean,
        "p_surr_max": p_max,
    }


def generate_synthetic_controls(sr: int = 8000, duration_s: float = 4.0, seed: int = 123) -> dict[str, np.ndarray]:
    """Generate the 6 synthetic positive/negative controls specified in Section 9.1."""
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.arange(n) / sr

    # 1. Independent Gaussian noise (negative control)
    c1_gauss = rng.standard_normal(n)

    # 2. Stationary sinusoid + delayed copy (negative control: linear delay != beat or QPC)
    f0 = 1000.0
    delay_s = 0.0037
    c2_delayed_sine = (
        np.cos(2 * np.pi * f0 * t)
        + 0.8 * np.cos(2 * np.pi * f0 * (t - delay_s))
        + 0.05 * rng.standard_normal(n)
    )

    # 3. Linear superposition of two nearby frequencies (envelope beat, NO nonlinear QPC)
    f1, f2 = 1000.0, 1062.5  # difference = 62.5 Hz (exact bin at sr=8000, nperseg=256 -> df=31.25)
    c3_linear_beat = (
        np.cos(2 * np.pi * f1 * t + 0.3)
        + np.cos(2 * np.pi * f2 * t + 1.1)
        + 0.1 * rng.standard_normal(n)
    )

    # 4. Known nonlinear difference-frequency generation y = x + eps * x^2 (positive control)
    fa, fb = 1250.0, 1750.0  # diff = 500 Hz, sum = 3000 Hz
    base = np.cos(2 * np.pi * fa * t + 0.2) + np.cos(2 * np.pi * fb * t + 0.9)
    # Use random phase per segment? Keep stationary + mild noise so QPC is phase-locked across segments
    c4_nonlinear_diff = base + 0.4 * (base**2) + 0.1 * rng.standard_normal(n)

    # 5. Known quadratic phase coupling (QPC) with random per-realization phases phi1, phi2
    #    and phi3 = phi1 + phi2 (classic Kim & Powers positive control)
    seg_len = 256
    n_segs = n // seg_len
    c5_qpc = np.zeros(n)
    fp1, fp2 = 750.0, 1125.0  # sum = 1875 Hz (all exact multiples of 31.25 Hz)
    t_seg = np.arange(seg_len) / sr
    for k in range(n_segs):
        phi1 = rng.uniform(-np.pi, np.pi)
        phi2 = rng.uniform(-np.pi, np.pi)
        seg = (
            np.cos(2 * np.pi * fp1 * t_seg + phi1)
            + np.cos(2 * np.pi * fp2 * t_seg + phi2)
            + np.cos(2 * np.pi * (fp1 + fp2) * t_seg + phi1 + phi2)
            + 0.15 * rng.standard_normal(seg_len)
        )
        c5_qpc[k * seg_len : (k + 1) * seg_len] = seg

    # 6. Non-stationary linear signal without explicit nonlinear coupling (AM-modulated narrowband noise)
    sos = signal.butter(4, [800.0 / (sr / 2), 1600.0 / (sr / 2)], btype="bandpass", output="sos")
    nb_noise = signal.sosfiltfilt(sos, rng.standard_normal(n))
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 2.0 * t))
    c6_nonstat_linear = env * nb_noise + 0.05 * rng.standard_normal(n)

    return {
        "1_gaussian_noise": c1_gauss,
        "2_delayed_sinusoid": c2_delayed_sine,
        "3_linear_envelope_beat": c3_linear_beat,
        "4_nonlinear_diff_tone": c4_nonlinear_diff,
        "5_quadratic_phase_coupling": c5_qpc,
        "6_nonstationary_linear": c6_nonstat_linear,
    }
