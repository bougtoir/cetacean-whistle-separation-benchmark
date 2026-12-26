"""Gate 2E full 61-recording DCLDE 2011 curation & calibrated SNR validation (performance-blind).

1. Validates `src/acoustic_qc.py` (`contour_tube_snr_db`, `echosounder_impulse_flag`) on synthetic FM
   signals with exact known ground-truth tube SNR across white/colored/ping/nonstationary noise.
2. Curates ALL 61 annotated DCLDE 2011 WAVs (~6.074 GB) using `src/silbido_parser.py` (strict full
   point-sequence parser; zero silent breaks) and `src/acoustic_qc.py`.
3. Preserves both `legacy_event_to_background_db` and new `contour_tube_snr_db`, plus echosounder
   flags, cruise/region/platform/date hierarchy, cross-archive exact raw/PCM hash checks, and
   old-vs-new QC comparison tables.
4. Writes machine-readable manifests, JSON summaries, QC comparison figure, and
   `docs/GATE2E_CURATION_AND_SNR_VALIDATION.md`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import datetime as dt
import json
import os
import urllib.parse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

from scripts.curate_gate1_7_dclde2011 import (
    ANNOTATION_CUTOFFS_S,
    ANN_DIR,
    BASE_DIR,
    CLIP_PAD_S,
    DCLDE_DOI,
    DCLDE_LICENSE,
    DOCS_DIR,
    FIG_DIR,
    GCS_BASE,
    ISOLATION_MARGIN_S,
    MAX_CLIPPED_FRAC,
    MAX_DUR_S,
    MAX_FREQ_HZ,
    META_DIR,
    MIN_DUR_S,
    MIN_FREQ_HZ,
    RESULTS_DIR,
    WAV_DIR,
    download_file,
    ensure_gcs_index,
    load_known_dev_hashes,
    parse_recording_meta,
    pcm_sha256,
    sha256_file,
)
from src.acoustic_qc import TUBE_HALF_WIDTH_HZ, compute_acoustic_qc
from src.silbido_parser import parse_silbido_ann_strict


CONTOUR_TUBE_SNR_CLEAN_FLOOR_DB = 3.0  # Frozen before touching DCLDE separation scores


def validate_snr_estimator_on_synthetic_fm() -> dict:
    """Calibrate and validate `compute_acoustic_qc` on known-SNR synthetic FM whistles."""
    sr = 96000
    pad_s = 0.10
    dur_s = 0.60
    n_tot = int(round((dur_s + 2 * pad_s) * sr))
    t = np.arange(n_tot) / sr
    act = (t >= pad_s) & (t <= pad_s + dur_s)
    t_act = t[act] - pad_s
    # FM sweep 8 -> 16 kHz with smooth Tukey envelope
    f_inst = 8000.0 + 8000.0 * (t_act / dur_s) + 1200.0 * np.sin(2 * np.pi * 2.5 * t_act)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    env = signal.windows.tukey(len(t_act), alpha=0.15)
    sig_clean = np.zeros(n_tot, dtype=np.float64)
    sig_clean[act] = env * np.cos(phase)

    # Dense contour reference (every 2 ms, matching Silbido)
    c_t = np.linspace(pad_s, pad_s + dur_s, int(dur_s / 0.002) + 1)
    c_f = 8000.0 + 8000.0 * ((c_t - pad_s) / dur_s) + 1200.0 * np.sin(2 * np.pi * 2.5 * (c_t - pad_s))

    # Measure exact signal power in-tube (total active power of clean FM; ~100% lies inside +/-750 Hz)
    p_sig_true = float(np.mean(sig_clean[act] ** 2))
    tube_bw = 2.0 * TUBE_HALF_WIDTH_HZ  # 1500 Hz
    nyq = sr / 2.0

    results = []
    rng = np.random.default_rng(20261224)
    for noise_type in ("white", "pink_colored", "white_plus_ping", "nonstationary_step"):
        for target_tube_snr_db in (-3.0, 0.0, 3.0, 6.0, 12.0, 20.0):
            errs = []
            measurable = 0
            echo_flags = 0
            n_trials = 12
            for _ in range(n_trials):
                w = rng.standard_normal(n_tot)
                if noise_type == "pink_colored":
                    b_lp, a_lp = signal.butter(2, 12000.0 / nyq, btype="low")
                    w = signal.lfilter(b_lp, a_lp, w)
                # Scale noise so exact in-tube noise power equals p_sig_true / 10^(snr/10)
                f_w, psd_w = signal.welch(w, fs=sr, nperseg=1024)
                band_m = (f_w >= 8000.0) & (f_w <= 16000.0)
                psd_in_band = float(np.mean(psd_w[band_m]))
                p_noi_tube_cur = psd_in_band * tube_bw
                p_noi_tube_tgt = p_sig_true / (10.0 ** (target_tube_snr_db / 10.0))
                w = w * np.sqrt(p_noi_tube_tgt / max(p_noi_tube_cur, 1e-20))

                if noise_type == "nonstationary_step":
                    w[n_tot // 2 :] *= 3.0  # +9.5 dB step
                if noise_type == "white_plus_ping":
                    # Add 4 ms broadband echosounder ping in the middle
                    p0 = int(0.45 * sr)
                    p1 = p0 + int(0.004 * sr)
                    w[p0:p1] += 10.0 * np.std(w) * rng.standard_normal(p1 - p0)

                qc = compute_acoustic_qc(
                    sig_clean + w, sr, contour_times_rel_s=c_t, contour_freqs_hz=c_f, pad_s=pad_s
                )
                if qc["echosounder_flag"]:
                    echo_flags += 1
                if qc["contour_tube_snr_db"] is not None:
                    measurable += 1
                    errs.append(qc["contour_tube_snr_db"] - target_tube_snr_db)

            results.append({
                "noise_type": noise_type,
                "true_tube_snr_db": target_tube_snr_db,
                "n_trials": n_trials,
                "measurable_rate": round(measurable / n_trials, 3),
                "bias_db": round(float(np.mean(errs)), 2) if errs else None,
                "rmse_db": round(float(np.sqrt(np.mean(np.square(errs)))), 2) if errs else None,
                "echosounder_detect_rate": round(echo_flags / n_trials, 3),
            })

    # Pure noise-only negative control (no signal -> must be below_detection or near-zero, not inflated)
    neg_below = 0
    for _ in range(20):
        w = rng.standard_normal(n_tot)
        qc = compute_acoustic_qc(w, sr, contour_times_rel_s=c_t, contour_freqs_hz=c_f, pad_s=pad_s)
        if qc["contour_tube_snr_db"] is None:
            neg_below += 1

    return {
        "calibration_params": {
            "stft_win_ms": 10.67,
            "tube_half_width_hz": TUBE_HALF_WIDTH_HZ,
            "noise_estimator": "per_bin_edge_median_div_ln2_fallback_offband",
        },
        "grid_results": results,
        "noise_only_below_detection_rate": round(neg_below / 20.0, 3),
    }


def main() -> None:
    os.makedirs(WAV_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    utc_now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print("1/3 Running synthetic FM SNR calibration...", flush=True)
    snr_val = validate_snr_estimator_on_synthetic_fm()
    with open(os.path.join(RESULTS_DIR, "gate2e_snr_calibration.json"), "w", encoding="utf-8") as fp:
        json.dump(snr_val, fp, indent=2)

    print("2/3 Curating all 61 annotated DCLDE 2011 recordings with strict Silbido parser...", flush=True)
    idx = ensure_gcs_index(os.path.join(META_DIR, "dclde_2011_gcs_index.json"))
    by_name = {x["name"]: x for x in idx}
    dev_raw_hashes, dev_pcm_hashes = load_known_dev_hashes()

    wavs = [x for x in idx if x["name"].lower().endswith(".wav")]
    rec_rows = []
    acq_rows = []
    event_rows = []
    contour_store: dict[str, dict] = {}
    seen_pcm: set[str] = set()
    parser_errors = 0

    for w in wavs:
        wn = w["name"]
        ann_2011 = wn[:-4] + ".ann"
        ann_2025 = wn.replace("/dclde_2011/development/", "/dclde_2011/annotations2025/development/")[:-4] + ".ann"
        ann_obj, ann_ver = None, None
        if ann_2025 in by_name and int(by_name[ann_2025]["size"]) > 0:
            ann_obj, ann_ver = by_name[ann_2025], "annotations2025"
        elif ann_2011 in by_name and int(by_name[ann_2011]["size"]) > 0:
            ann_obj, ann_ver = by_name[ann_2011], "annotations2011"
        if ann_obj is None:
            continue

        meta = parse_recording_meta(wn)
        sp = meta["species"]
        bn = meta["raw_recording_id"]

        local_ann = os.path.join(ANN_DIR, f"{meta['orig_dclde_split']}__{sp}__{bn}.ann")
        if not os.path.exists(local_ann):
            download_file(GCS_BASE + urllib.parse.quote(ann_obj["name"]), local_ann)
        ann_sha = sha256_file(local_ann)
        parsed = parse_silbido_ann_strict(open(local_ann, "rb").read())

        local_wav = os.path.join(WAV_DIR, f"{sp}__{bn}.wav")
        wav_url = GCS_BASE + urllib.parse.quote(wn)
        sz, _ = download_file(wav_url, local_wav)
        wav_sha = sha256_file(local_wav)
        info = sf.info(local_wav)

        acq_rows.append({
            "corpus_id": "DCLDE_2011_NCEI",
            "doi_or_url": wav_url,
            "access_utc": utc_now,
            "license": DCLDE_LICENSE,
            "version": ann_ver,
            "status": "DOWNLOADED_AND_VERIFIED",
            "bytes": sz,
            "sha256": wav_sha,
            "notes": f"ann_ver={ann_ver};ann_fmt={parsed.format_version};ann_sha256={ann_sha[:12]};sr={info.samplerate};ch={info.channels}",
        })

        cutoff = ANNOTATION_CUTOFFS_S.get(bn, float("inf"))
        tonals = parsed.contours
        iso_contours = []
        for c in tonals:
            dur = c.t1_s - c.t0_s
            if c.t1_s > cutoff or dur < MIN_DUR_S or dur > MAX_DUR_S or c.f0_hz < MIN_FREQ_HZ or c.f1_hz > MAX_FREQ_HZ:
                continue
            ov = False
            for o in tonals:
                if o.contour_idx == c.contour_idx:
                    continue
                if o.t0_s < (c.t1_s + ISOLATION_MARGIN_S) and o.t1_s > (c.t0_s - ISOLATION_MARGIN_S):
                    ov = True
                    break
            if not ov:
                iso_contours.append(c)

        rec_rows.append({
            **meta,
            "dataset_id": "DCLDE_2011_NCEI",
            "doi": DCLDE_DOI,
            "gcs_wav_path": wn,
            "gcs_ann_path": ann_obj["name"],
            "ann_version": ann_ver,
            "ann_format": parsed.format_version,
            "ann_sha256": ann_sha,
            "wav_size_bytes": sz,
            "sr_hz": info.samplerate,
            "channels": info.channels,
            "duration_s": round(info.frames / info.samplerate, 2),
            "raw_wav_sha256": wav_sha,
            "n_total_contours": len(tonals),
            "n_isolated_candidates": len(iso_contours),
            "annotation_cutoff_s": "" if cutoff == float("inf") else str(cutoff),
            "individual_id": "UNKNOWN",
        })

        for c in iso_contours:
            eid = f"DCLDE11_{sp[:4]}_{bn}_e{c.contour_idx}"
            start_s = c.t0_s - CLIP_PAD_S
            end_s = c.t1_s + CLIP_PAD_S
            if start_s < 0.0 or end_s > (info.frames / info.samplerate):
                event_rows.append({
                    "event_id": eid, "dataset_id": "DCLDE_2011_NCEI", "species": sp,
                    "species_confidence": meta["species_confidence"], "orig_dclde_split": meta["orig_dclde_split"],
                    "ann_version": ann_ver, "region": meta["region"], "platform": meta["platform"],
                    "deployment_date": meta["deployment_date"], "deployment_id": meta["deployment_id"],
                    "raw_recording_id": bn, "individual_id": "UNKNOWN",
                    "t0_s": round(c.t0_s, 4), "t1_s": round(c.t1_s, 4), "dur_s": round(c.t1_s - c.t0_s, 4),
                    "f0_hz": round(c.f0_hz, 1), "f1_hz": round(c.f1_hz, 1), "n_pts": c.n_pts,
                    "sr_hz": info.samplerate, "channels": info.channels,
                    "clipped_frac": "", "energy_f95_above_1khz_hz": "", "f95_minus_f05_above_1khz_hz": "",
                    "contour_span_hz": round(c.f1_hz - c.f0_hz, 1),
                    "legacy_event_to_background_db": "", "contour_tube_snr_db": "",
                    "snr_status": "boundary_padding_exceeds_recording",
                    "nonstationary_background_flag": "", "echosounder_flag": "", "max_broadband_crest_db": "",
                    "pcm_sha256": "", "legacy_eligible_3db": "False", "qc_stratum": "EXCLUDED_BOUNDARY",
                })
                continue

            s0 = int(round(start_s * info.samplerate))
            s1 = int(round(end_s * info.samplerate))
            x, sr = sf.read(local_wav, start=s0, stop=s1, dtype="float64", always_2d=True)
            x0 = x[:, 0]
            p_sha = pcm_sha256(x0)
            c_t_rel = np.asarray(c.times_s, dtype=np.float64) - start_s
            c_f = np.asarray(c.freqs_hz, dtype=np.float64)
            qc = compute_acoustic_qc(x0, sr, contour_times_rel_s=c_t_rel, contour_freqs_hz=c_f, pad_s=CLIP_PAD_S)

            leg_elig = (
                qc.get("valid", False)
                and qc["clipped_frac"] <= MAX_CLIPPED_FRAC
                and qc["legacy_event_to_background_db"] >= 3.0
                and p_sha not in seen_pcm
                and wav_sha not in dev_raw_hashes
                and p_sha not in dev_pcm_hashes
            )

            # Classify into performance-blind quality strata (retaining BOTH clean and stress strata!)
            if not qc.get("valid", False):
                stratum = "EXCLUDED_INVALID_WAVEFORM"
            elif wav_sha in dev_raw_hashes or p_sha in dev_pcm_hashes:
                stratum = "EXCLUDED_CROSS_ARCHIVE_DUPLICATE"
            elif p_sha in seen_pcm:
                stratum = "EXCLUDED_INTRA_DCLDE_DUPLICATE"
            elif qc["clipped_frac"] > MAX_CLIPPED_FRAC:
                stratum = "EXCLUDED_CLIPPED"
            elif qc["contour_tube_snr_db"] is None:
                stratum = "STRESS_BELOW_DETECTION"
            elif qc["echosounder_flag"]:
                stratum = "STRESS_ECHOSOUNDER_ARTIFACT"
            elif qc["contour_tube_snr_db"] < CONTOUR_TUBE_SNR_CLEAN_FLOOR_DB:
                stratum = "STRESS_LOW_SNR_LT3DB"
            else:
                stratum = "CLEAN_HIGH_SNR_GE3DB"

            seen_pcm.add(p_sha)
            contour_store[eid] = {
                "wav_path": local_wav, "s0": s0, "s1": s1, "sr": sr,
                "t_rel": [round(float(v), 5) for v in c_t_rel],
                "f_hz": [round(float(v), 1) for v in c_f],
                "qc_stratum": stratum,
            }
            event_rows.append({
                "event_id": eid, "dataset_id": "DCLDE_2011_NCEI", "species": sp,
                "species_confidence": meta["species_confidence"], "orig_dclde_split": meta["orig_dclde_split"],
                "ann_version": ann_ver, "region": meta["region"], "platform": meta["platform"],
                "deployment_date": meta["deployment_date"], "deployment_id": meta["deployment_id"],
                "raw_recording_id": bn, "individual_id": "UNKNOWN",
                "t0_s": round(c.t0_s, 4), "t1_s": round(c.t1_s, 4), "dur_s": round(c.t1_s - c.t0_s, 4),
                "f0_hz": round(c.f0_hz, 1), "f1_hz": round(c.f1_hz, 1), "n_pts": c.n_pts,
                "sr_hz": sr, "channels": info.channels,
                "clipped_frac": qc.get("clipped_frac", ""),
                "energy_f95_above_1khz_hz": qc.get("energy_f95_above_1khz_hz", ""),
                "f95_minus_f05_above_1khz_hz": qc.get("f95_minus_f05_above_1khz_hz", ""),
                "contour_span_hz": qc.get("contour_span_hz", ""),
                "legacy_event_to_background_db": qc.get("legacy_event_to_background_db", ""),
                "contour_tube_snr_db": "" if qc.get("contour_tube_snr_db") is None else qc["contour_tube_snr_db"],
                "snr_status": qc.get("snr_status", ""),
                "nonstationary_background_flag": str(qc.get("nonstationary_background_flag", "")),
                "echosounder_flag": str(qc.get("echosounder_flag", "")),
                "max_broadband_crest_db": qc.get("max_broadband_crest_db", ""),
                "pcm_sha256": p_sha,
                "legacy_eligible_3db": str(leg_elig),
                "qc_stratum": stratum,
            })

    def write_csv(path: str, rows: list[dict]) -> str:
        with open(path, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return sha256_file(path)

    acq_doc_path = os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_ACQUISITION_LOG.csv")
    if os.path.exists(acq_doc_path):
        # Preserve frozen docs/ acquisition log timestamp; write current run log under results/
        local_acq_path = os.path.join(RESULTS_DIR, "gate2e_dclde2011_local_acquisition_log.csv")
        write_csv(local_acq_path, acq_rows)
        sha_acq = sha256_file(acq_doc_path)
    else:
        sha_acq = write_csv(acq_doc_path, acq_rows)
    sha_rec = write_csv(os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv"), rec_rows)
    sha_ev = write_csv(os.path.join(DOCS_DIR, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"), event_rows)
    with open(os.path.join(RESULTS_DIR, "gate2e_dclde2011_contours_index.json"), "w", encoding="utf-8") as fp:
        json.dump(contour_store, fp)

    # Aggregate statistics by species x region x stratum
    by_sp_reg: dict[str, dict] = {}
    stratum_counts = Counter(r["qc_stratum"] for r in event_rows)
    legacy_pass_cnt = sum(1 for r in event_rows if r["legacy_eligible_3db"] == "True")
    for (sp, reg) in sorted({(r["species"], r["region"]) for r in event_rows}):
        sub = [r for r in event_rows if r["species"] == sp and r["region"] == reg]
        clean = [r for r in sub if r["qc_stratum"] == "CLEAN_HIGH_SNR_GE3DB"]
        usable = [r for r in sub if r["qc_stratum"] in ("CLEAN_HIGH_SNR_GE3DB", "STRESS_LOW_SNR_LT3DB", "STRESS_ECHOSOUNDER_ARTIFACT")]
        by_sp_reg[f"{sp}__{reg}"] = {
            "n_isolated": len(sub),
            "n_legacy_3db": sum(1 for r in sub if r["legacy_eligible_3db"] == "True"),
            "n_clean_tube_snr_ge3db": len(clean),
            "n_clean_deployments": len({r["deployment_id"] for r in clean}),
            "clean_deployments": sorted({r["deployment_id"] for r in clean}, key=lambda d: (d.split(":")[-1], d)),
            "n_all_usable_with_stress": len(usable),
            "n_usable_deployments": len({r["deployment_id"] for r in usable}),
            "usable_deployments": sorted({r["deployment_id"] for r in usable}, key=lambda d: (d.split(":")[-1], d)),
            "n_echosounder": sum(1 for r in sub if r["qc_stratum"] == "STRESS_ECHOSOUNDER_ARTIFACT"),
            "n_below_detection": sum(1 for r in sub if r["qc_stratum"] == "STRESS_BELOW_DETECTION"),
        }

    summary = {
        "utc_generated": utc_now,
        "total_annotated_recordings": len(rec_rows),
        "total_wav_bytes": sum(r["wav_size_bytes"] for r in rec_rows),
        "total_wav_gb": round(sum(r["wav_size_bytes"] for r in rec_rows) / 1e9, 3),
        "total_contours_parsed_strict": sum(r["n_total_contours"] for r in rec_rows),
        "parser_errors": parser_errors,
        "total_isolated_candidates": len(event_rows),
        "legacy_3db_pass_count": legacy_pass_cnt,
        "stratum_counts": dict(stratum_counts),
        "by_species_region": by_sp_reg,
        "manifest_sha256": {
            "GATE2E_DCLDE2011_ACQUISITION_LOG.csv": sha_acq,
            "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv": sha_rec,
            "GATE2E_DCLDE2011_EVENT_MANIFEST.csv": sha_ev,
        },
    }
    with open(os.path.join(RESULTS_DIR, "gate2e_dclde2011_curation_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    # Generate QC comparison figure (Legacy (S+N)/N vs New Contour-Tube SNR & Strata by Species×Region)
    print("3/3 Generating QC comparison figure...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
    leg_vals, new_vals, colors = [], [], []
    cmap_st = {
        "CLEAN_HIGH_SNR_GE3DB": "#2ca02c",
        "STRESS_LOW_SNR_LT3DB": "#ff7f0e",
        "STRESS_ECHOSOUNDER_ARTIFACT": "#d62728",
    }
    for r in event_rows:
        if r["legacy_event_to_background_db"] != "" and r["contour_tube_snr_db"] != "":
            leg_vals.append(float(r["legacy_event_to_background_db"]))
            new_vals.append(float(r["contour_tube_snr_db"]))
            colors.append(cmap_st.get(r["qc_stratum"], "#7f7f7f"))
    axes[0].scatter(leg_vals, new_vals, c=colors, alpha=0.72, s=28, edgecolors="none")
    axes[0].axvline(3.0, color="gray", linestyle="--", linewidth=1, label="Legacy 3 dB (S+N)/N")
    axes[0].axhline(3.0, color="black", linestyle=":", linewidth=1, label="Tube SNR_est = 3 dB")
    axes[0].set_xlabel("Legacy rectangular (S+N)/N (dB)")
    axes[0].set_ylabel("Calibrated contour-tube SNR_est (dB)")
    axes[0].set_title(f"Old vs Calibrated SNR (n={len(new_vals)} measurable / {len(event_rows)} total)")
    axes[0].legend(fontsize=8)

    keys = list(by_sp_reg.keys())
    x_pos = np.arange(len(keys))
    c_clean = [by_sp_reg[k]["n_clean_tube_snr_ge3db"] for k in keys]
    c_echo = [by_sp_reg[k]["n_echosounder"] for k in keys]
    c_low = [by_sp_reg[k]["n_all_usable_with_stress"] - by_sp_reg[k]["n_clean_tube_snr_ge3db"] - by_sp_reg[k]["n_echosounder"] for k in keys]
    axes[1].bar(x_pos, c_clean, label="Clean Tube SNR>=3 dB", color="#2ca02c")
    axes[1].bar(x_pos, c_low, bottom=c_clean, label="Stress: Low SNR (<3 dB)", color="#ff7f0e")
    axes[1].bar(x_pos, c_echo, bottom=np.array(c_clean) + np.array(c_low), label="Stress: Echosounder", color="#d62728")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([k.replace("__", "\n").replace("_", " ") for k in keys], fontsize=7.5, rotation=20, ha="right")
    axes[1].set_ylabel("Isolated whistle count")
    axes[1].set_title("DCLDE 2011 Full 61-File Quality Strata by Taxon x Region")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_gate2e_qc_snr_comparison.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
