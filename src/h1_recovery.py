"""H1 Pilot: Selective signal recovery under controlled interference.

Implements:
- Controlled digital mixing of independent target & interferer recordings at specified SIR/SNR
- Session-grouped train/test splitting with explicit zero-leakage assertions
- 8 comparative baselines + Ablation hierarchy M0-M4 + Oracle IRM upper bound:
  * unprocessed
  * M0_bandpass (band only)
  * M1_species_spectral (average PSD ratio filter)
  * M1p_wiener (local spectral subtraction / Wiener filter)
  * M2_spectral_temporal_env (M1 + temporal modulation envelope filter)
  * conventional_matched_filter (time-domain matched template filter)
  * mismatched_template_control (deliberately wrong class template)
  * M3_tf_nmf (supervised time-frequency NMF dictionary masking)
  * M4_structure_aware (M3 + spectrotemporal continuity & phase-consistent refinement)
  * oracle_irm (upper bound using ground-truth target/interferer STFT; reported separately)
- Recovery metrics: SI-SDR (dB), delta SI-SDR, output SIR (dB), NRMSE, Pearson correlation.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter


def assert_no_session_leak(train_sessions: set[str], test_sessions: set[str]) -> None:
    """Fail immediately if any recording session overlaps between train and test."""
    overlap = train_sessions & test_sessions
    if overlap:
        raise ValueError(f"Session leakage detected between train and test: {sorted(overlap)}")


def normalize_rms(x: np.ndarray, target_rms: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x**2)) + 1e-12
    return x * (target_rms / rms)


def mix_at_sir_snr(
    target: np.ndarray,
    interferer: np.ndarray,
    sir_db: float,
    snr_db: float | None = 20.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix target and interferer at exact SIR (dB) and optional Gaussian noise SNR (dB).

    Returns (mixture, scaled_target, scaled_interferer).
    """
    n = min(len(target), len(interferer))
    s = normalize_rms(target[:n], 1.0)
    i_raw = normalize_rms(interferer[:n], 1.0)
    interf_scale = 10.0 ** (-sir_db / 20.0)
    i_scaled = i_raw * interf_scale
    mix = s + i_scaled
    if snr_db is not None:
        if rng is None:
            rng = np.random.default_rng(0)
        noise_scale = 10.0 ** (-snr_db / 20.0)
        noise = normalize_rms(rng.standard_normal(n), noise_scale)
        mix = mix + noise
    return mix, s, i_scaled


def spectral_overlap_index(x: np.ndarray, y: np.ndarray, sr: int, nperseg: int = 512) -> float:
    """Cosine similarity of Welch PSDs (0 = disjoint bands, 1 = identical PSD)."""
    n = min(len(x), len(y))
    npseg = min(nperseg, max(64, n // 4))
    _, px = signal.welch(x[:n], fs=sr, nperseg=npseg)
    _, py = signal.welch(y[:n], fs=sr, nperseg=npseg)
    denom = (np.linalg.norm(px) * np.linalg.norm(py)) + 1e-15
    return float(np.dot(px, py) / denom)


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio in dB."""
    est = np.asarray(est, dtype=np.float64) - np.mean(est)
    ref = np.asarray(ref, dtype=np.float64) - np.mean(ref)
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    proj = alpha * ref
    err = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + eps) / (np.dot(err, err) + eps)))


def output_sir(est: np.ndarray, ref: np.ndarray, interf: np.ndarray, eps: float = 1e-12) -> float:
    """Output Signal-to-Interference Ratio in dB via 2-source least-squares projection."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    interf = np.asarray(interf, dtype=np.float64)
    A = np.column_stack([ref, interf])
    coeffs, _, _, _ = np.linalg.lstsq(A, est, rcond=None)
    e_target = np.sum((coeffs[0] * ref) ** 2)
    e_interf = np.sum((coeffs[1] * interf) ** 2)
    return float(10.0 * np.log10((e_target + eps) / (e_interf + eps)))


def nrmse(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-aligned Normalized Root Mean Square Error."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    alpha = np.dot(est, ref) / (np.dot(est, est) + eps)
    aligned = alpha * est
    return float(np.sqrt(np.mean((aligned - ref) ** 2)) / (np.sqrt(np.mean(ref**2)) + eps))


def recovery_corr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    """Pearson correlation between recovered signal and ground-truth target."""
    est = np.asarray(est, dtype=np.float64) - np.mean(est)
    ref = np.asarray(ref, dtype=np.float64) - np.mean(ref)
    denom = np.sqrt(np.dot(est, est) * np.dot(ref, ref)) + eps
    return float(np.dot(est, ref) / denom)


def evaluate_recovery(est: np.ndarray, ref: np.ndarray, interf: np.ndarray) -> dict[str, float]:
    n = min(len(est), len(ref), len(interf))
    est, ref, interf = est[:n], ref[:n], interf[:n]
    return {
        "si_sdr_db": si_sdr(est, ref),
        "output_sir_db": output_sir(est, ref, interf),
        "nrmse": nrmse(est, ref),
        "corr": recovery_corr(est, ref),
    }


def _stft(x: np.ndarray, sr: int, nperseg: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, Z = signal.stft(x, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    return f, t, Z


def _istft(Z: np.ndarray, sr: int, nperseg: int, target_len: int) -> np.ndarray:
    _, x = signal.istft(Z, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    if len(x) >= target_len:
        return x[:target_len]
    return np.pad(x, (0, target_len - len(x)))


def _fit_nmf_basis(V: np.ndarray, n_components: int = 8, n_iter: int = 40, seed: int = 0) -> np.ndarray:
    """Simple multiplicative-update NMF on non-negative magnitude spectrogram V (F, T)."""
    rng = np.random.default_rng(seed)
    F, T = V.shape
    k = min(n_components, F, T)
    V = np.maximum(V, 1e-10)
    W = rng.uniform(0.1, 1.0, size=(F, k))
    H = rng.uniform(0.1, 1.0, size=(k, T))
    eps = 1e-10
    for _ in range(n_iter):
        H *= (W.T @ V) / (W.T @ W @ H + eps)
        W *= (V @ H.T) / (W @ (H @ H.T) + eps)
        col_norm = np.linalg.norm(W, axis=0, keepdims=True) + eps
        W /= col_norm
        H *= col_norm.T
    return W


def _nmf_project_fixed_W(V: np.ndarray, W: np.ndarray, n_iter: int = 40, seed: int = 0) -> np.ndarray:
    """Estimate activations H for fixed dictionary W such that V ~ W @ H."""
    rng = np.random.default_rng(seed)
    V = np.maximum(V, 1e-10)
    H = rng.uniform(0.1, 1.0, size=(W.shape[1], V.shape[1]))
    eps = 1e-10
    WT = W.T
    WTW = WT @ W
    for _ in range(n_iter):
        H *= (WT @ V) / (WTW @ H + eps)
    return H


class ClassAcousticModel:
    """Acoustic templates learned strictly from training recordings of a single class."""

    def __init__(
        self,
        sr: int,
        nperseg: int = 512,
        n_nmf_components: int = 8,
        seed: int = 0,
    ):
        self.sr = sr
        self.nperseg = nperseg
        self.n_nmf_components = n_nmf_components
        self.seed = seed
        self.f_low: float = 50.0
        self.f_high: float = sr * 0.45
        self.mean_psd: np.ndarray | None = None
        self.W_nmf: np.ndarray | None = None
        self.template_wave: np.ndarray | None = None
        self.mod_low_hz: float = 0.5
        self.mod_high_hz: float = 40.0

    def fit(self, train_waves: list[np.ndarray]) -> "ClassAcousticModel":
        if not train_waves:
            raise ValueError("train_waves must not be empty")
        psds = []
        mags = []
        mod_psds = []
        for w in train_waves:
            wn = normalize_rms(w, 1.0)
            freqs, _, Z = _stft(wn, self.sr, self.nperseg)
            P = np.abs(Z) ** 2
            psds.append(np.mean(P, axis=1))
            mags.append(np.abs(Z))
            # Temporal energy envelope (frame-level RMS)
            env = np.sqrt(np.mean(P, axis=0) + 1e-12)
            env = env - np.mean(env)
            if len(env) >= 16:
                fs_env = self.sr / (self.nperseg // 2)
                mf, mp = signal.welch(env, fs=fs_env, nperseg=min(64, len(env)))
                mod_psds.append((mf, mp))

        self.mean_psd = np.mean(psds, axis=0)
        cdf = np.cumsum(self.mean_psd) / (np.sum(self.mean_psd) + 1e-15)
        nyq = self.sr / 2.0
        self.f_low = float(max(10.0, min(freqs[np.searchsorted(cdf, 0.05)], nyq * 0.85)))
        self.f_high = float(max(self.f_low + 20.0, min(freqs[min(len(freqs) - 1, np.searchsorted(cdf, 0.95))], nyq * 0.97)))

        V = np.concatenate(mags, axis=1)
        # Subsample frames if very long to keep pilot fast and deterministic
        if V.shape[1] > 400:
            idx = np.linspace(0, V.shape[1] - 1, 400, dtype=int)
            V = V[:, idx]
        self.W_nmf = _fit_nmf_basis(V, n_components=self.n_nmf_components, n_iter=35, seed=self.seed)

        # Representative waveform segment (highest energy 0.25s slice from first training wave)
        seg_len = min(len(train_waves[0]), int(0.25 * self.sr))
        w0 = normalize_rms(train_waves[0], 1.0)
        if len(w0) > seg_len:
            energy = np.convolve(w0**2, np.ones(seg_len), mode="valid")
            start = int(np.argmax(energy))
            self.template_wave = w0[start : start + seg_len]
        else:
            self.template_wave = w0

        if mod_psds:
            mf0 = mod_psds[0][0]
            aligned = [mp for mf, mp in mod_psds if len(mp) == len(mf0)]
            if aligned:
                m_mean = np.mean(aligned, axis=0)
                mcdf = np.cumsum(m_mean) / (np.sum(m_mean) + 1e-15)
                self.mod_low_hz = float(max(0.2, mf0[np.searchsorted(mcdf, 0.05)]))
                self.mod_high_hz = float(max(self.mod_low_hz + 1.0, mf0[min(len(mf0) - 1, np.searchsorted(mcdf, 0.90))]))
        return self


def run_all_decoders(
    mix: np.ndarray,
    ref_target: np.ndarray,
    ref_interf: np.ndarray,
    target_model: ClassAcousticModel,
    interf_model: ClassAcousticModel,
    mismatched_model: ClassAcousticModel | None = None,
) -> dict[str, np.ndarray]:
    """Run all 8 baselines + M0-M4 ablations + Oracle IRM on a single mixture."""
    sr = target_model.sr
    nperseg = target_model.nperseg
    n = len(mix)
    nyq = sr / 2.0

    _, _, Z_mix = _stft(mix, sr, nperseg)
    mag_mix = np.abs(Z_mix)
    phase_mix = np.angle(Z_mix)

    # 1. Unprocessed mixture
    est_unproc = mix.copy()

    # 2. M0: Bandpass filter (band only)
    sos = signal.butter(4, [target_model.f_low / nyq, target_model.f_high / nyq], btype="bandpass", output="sos")
    est_m0 = signal.sosfiltfilt(sos, mix)

    # 3. M1: Species-specific stationary spectral filter (PSD ratio)
    Pt = target_model.mean_psd[:, None]
    Pi = interf_model.mean_psd[:, None]
    H_m1 = Pt / (Pt + Pi + 1e-12)
    est_m1 = _istft(Z_mix * H_m1, sr, nperseg, n)

    # 4. M1+: Local Wiener filter using interference PSD estimate
    P_mix = mag_mix**2
    scale_i = np.median(P_mix) / (np.median(Pi) + 1e-12)
    P_est_t = np.maximum(P_mix - 0.5 * scale_i * Pi, 0.0)
    H_wiener = P_est_t / (P_mix + 1e-12)
    est_wiener = _istft(Z_mix * H_wiener, sr, nperseg, n)

    # 5. M2: PSD + Temporal energy envelope modulation gating
    #    Uses M1 spectral estimate, then filters the temporal envelope to the learned target modulation band
    _, _, Z_m1 = _stft(est_m1, sr, nperseg)
    env_t = np.sqrt(np.mean(np.abs(Z_m1) ** 2, axis=0) + 1e-12)
    fs_env = sr / (nperseg // 2)
    nyq_env = fs_env / 2.0
    m_lo = float(np.clip(target_model.mod_low_hz, 0.2, nyq_env * 0.85))
    m_hi = float(np.clip(target_model.mod_high_hz, m_lo + 0.5, nyq_env * 0.95))
    if len(env_t) > 15 and m_hi > m_lo:
        # Zero-phase modulation-band filter applied to centered envelope, then shifted back by mean
        sos_mod = signal.butter(2, [m_lo / nyq_env, m_hi / nyq_env], btype="bandpass", output="sos")
        env_mod = np.mean(env_t) + signal.sosfiltfilt(sos_mod, env_t - np.mean(env_t))
    else:
        env_mod = env_t
    thr = np.percentile(env_mod, 35)
    gate = 1.0 / (1.0 + np.exp(-3.0 * (env_mod - thr) / (np.std(env_mod) + 1e-12)))
    est_m2 = _istft(Z_m1 * gate[None, :], sr, nperseg, n)

    # 6. Conventional matched filter (zero-lag frequency-domain matched template projection)
    tpl = target_model.template_wave
    n_fft = int(2 ** np.ceil(np.log2(n + len(tpl))))
    X_f = np.fft.rfft(mix, n=n_fft)
    H_f = np.fft.rfft(tpl, n=n_fft)
    # Zero-lag autocorrelation projection X(f) * |H(f)|^2 eliminates the 1-sample even-length correlate shift
    est_mf = np.fft.irfft(X_f * (np.abs(H_f) ** 2), n=n_fft)[:n]
    est_mf = normalize_rms(est_mf, np.sqrt(np.mean(mix**2)))

    # 7. Mismatched-template control (use interferer or third-class model as if it were target)
    mm = mismatched_model if mismatched_model is not None else interf_model
    Pm = mm.mean_psd[:, None]
    H_mm = Pm / (Pm + Pt + 1e-12)
    est_mismatch = _istft(Z_mix * H_mm, sr, nperseg, n)

    # 8. M3: Supervised Time-Frequency NMF dictionary masking
    Wt = target_model.W_nmf
    Wi = interf_model.W_nmf
    W_joint = np.concatenate([Wt, Wi], axis=1)
    H_joint = _nmf_project_fixed_W(mag_mix, W_joint, n_iter=35, seed=0)
    kt = Wt.shape[1]
    V_t = Wt @ H_joint[:kt, :]
    V_i = Wi @ H_joint[kt:, :]
    M_m3 = (V_t**2) / (V_t**2 + V_i**2 + 1e-12)
    est_m3 = _istft(Z_mix * M_m3, sr, nperseg, n)

    # 9. M4: Structure-aware decoder (M3 + spectrotemporal continuity smoothing + phase-consistent Griffin-Lim)
    #    Median filter along time axis reinforces contiguous tonal/pulse motifs while suppressing isolated TF speckles
    M_smooth = median_filter(M_m3, size=(1, 3))
    M_m4 = 0.7 * M_m3 + 0.3 * M_smooth
    mag_est = mag_mix * M_m4
    # 3 iterations of phase-consistent STFT/ISTFT refinement
    Z_cur = mag_est * np.exp(1j * phase_mix)
    for _ in range(3):
        x_tmp = _istft(Z_cur, sr, nperseg, n)
        _, _, Z_tmp = _stft(x_tmp, sr, nperseg)
        Z_cur = mag_est * np.exp(1j * np.angle(Z_tmp))
    est_m4 = _istft(Z_cur, sr, nperseg, n)

    # 10. Oracle IRM (upper bound — explicitly separated from realistic baselines)
    _, _, Z_s = _stft(ref_target, sr, nperseg)
    _, _, Z_i = _stft(ref_interf, sr, nperseg)
    M_oracle = (np.abs(Z_s) ** 2) / (np.abs(Z_s) ** 2 + np.abs(Z_i) ** 2 + 1e-12)
    est_oracle = _istft(Z_mix * M_oracle, sr, nperseg, n)

    return {
        "unprocessed": est_unproc,
        "M0_bandpass": est_m0,
        "M1_species_spectral": est_m1,
        "M1p_wiener": est_wiener,
        "M2_spectral_temporal_env": est_m2,
        "conventional_matched_filter": est_mf,
        "mismatched_template_control": est_mismatch,
        "M3_tf_nmf": est_m3,
        "M4_structure_aware": est_m4,
        "oracle_irm_upper_bound": est_oracle,
    }
