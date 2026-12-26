"""Surrogate signal generators for controlled acoustic structure ablations.

Each surrogate explicitly documents which signal properties it preserves and
which properties it destroys:
- phase_randomized_surrogate: preserves exact power spectral density (FFT magnitude),
  destroys phase relationships, temporal envelope, and nonlinear phase coupling.
- temporal_block_permutation: preserves short-term local spectral/temporal structure
  within each block, destroys global temporal order and inter-pulse interval patterns.
- iaaft_surrogate: preserves both amplitude distribution and power spectrum (iteratively),
  destroys nonlinear phase coupling and higher-order temporal dependencies.
- bandwidth_matched_noise: preserves effective bandwidth and RMS energy only,
  destroys detailed PSD shape, temporal envelope, and phase structure.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def phase_randomized_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate a Fourier phase-randomized surrogate preserving exact |FFT|."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return x.copy()
    X = np.fft.rfft(x)
    mag = np.abs(X)
    phases = np.angle(X)
    # Randomize all non-DC, non-Nyquist bins
    rand_phases = rng.uniform(-np.pi, np.pi, size=len(X))
    rand_phases[0] = phases[0]
    if n % 2 == 0:
        rand_phases[-1] = phases[-1]
    X_surr = mag * np.exp(1j * rand_phases)
    y = np.fft.irfft(X_surr, n=n)
    return y


def temporal_block_permutation(
    x: np.ndarray, block_len: int, rng: np.random.Generator
) -> np.ndarray:
    """Permute non-overlapping temporal blocks while preserving within-block structure."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if block_len <= 0 or block_len >= n:
        return x.copy()
    n_blocks = n // block_len
    rem = n % block_len
    blocks = x[: n_blocks * block_len].reshape(n_blocks, block_len)
    perm = rng.permutation(n_blocks)
    y = blocks[perm].reshape(-1)
    if rem > 0:
        y = np.concatenate([y, x[n_blocks * block_len :]])
    return y


def iaaft_surrogate(
    x: np.ndarray, rng: np.random.Generator, n_iter: int = 50, tol: float = 1e-6
) -> np.ndarray:
    """Iterative Amplitude Adjusted Fourier Transform (Schreiber & Schmitz, 1996).

    Preserves both the empirical amplitude distribution and the power spectrum
    while destroying nonlinear phase coupling and higher-order temporal structure.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 8:
        return x.copy()
    sorted_x = np.sort(x)
    target_mag = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    prev_err = np.inf
    for _ in range(n_iter):
        Y = np.fft.rfft(y)
        Y_matched = target_mag * np.exp(1j * np.angle(Y))
        s = np.fft.irfft(Y_matched, n=n)
        ranks = np.argsort(np.argsort(s))
        y_new = sorted_x[ranks]
        err = np.linalg.norm(y_new - y) / (np.linalg.norm(y) + 1e-12)
        y = y_new
        if abs(prev_err - err) < tol:
            break
        prev_err = err
    return y


def bandwidth_matched_noise(
    x: np.ndarray, sr: int, rng: np.random.Generator, energy_frac: float = 0.90
) -> np.ndarray:
    """Generate Gaussian noise matched to the signal's effective bandwidth and RMS."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    freqs, psd = signal.welch(x, fs=sr, nperseg=min(1024, max(64, n // 4)))
    cdf = np.cumsum(psd) / (np.sum(psd) + 1e-15)
    low_q = (1.0 - energy_frac) / 2.0
    high_q = 1.0 - low_q
    f_low = float(freqs[np.searchsorted(cdf, low_q)])
    f_high = float(freqs[min(len(freqs) - 1, np.searchsorted(cdf, high_q))])
    nyq = sr / 2.0
    f_low = max(1.0, min(f_low, nyq * 0.90))
    f_high = max(f_low + 1.0, min(f_high, nyq * 0.98))

    noise = rng.standard_normal(n)
    sos = signal.butter(4, [f_low / nyq, f_high / nyq], btype="bandpass", output="sos")
    y = signal.sosfiltfilt(sos, noise)
    rms_x = np.sqrt(np.mean(x**2)) + 1e-12
    rms_y = np.sqrt(np.mean(y**2)) + 1e-12
    return y * (rms_x / rms_y)
