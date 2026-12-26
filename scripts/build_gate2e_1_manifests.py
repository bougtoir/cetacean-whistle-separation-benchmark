"""Build all Gate 2E.1 prospectively-locked manifests BEFORE any performance evaluation.

Generates (blind to any new performance results):
1. docs/GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv
   - Primary deployment-disjoint balanced training events from DCLDE 2011 official development split
     strictly excluding the 3 deployments shared with the official evaluation split
     (Palmyra 2007-09-24, 2007-09-27, 2007-10-11).
   - Sensitivity comparison subset (legacy-style clean clips with shared deployments removed).
2. docs/GATE2E_1_C2_WINDOW_MANIFEST.csv
   - Complete 10.0 s non-overlapping window grid within official annotation_cutoff_s across ALL 20
     official DCLDE 2011 evaluation recordings (17 deployments, 246 windows total: 238 active,
     8 no-annotated-contour).
   - Explicitly tags legacy 10 windows (from Gate 2E) and any window overlapping them, so legacy
     comparison, strictly-new non-overlapping windows, and full-archive windows are cleanly separated.
3. docs/GATE2E_1_C1_BALANCED_PAIRING_MANIFEST.csv
   - Deployment-balanced 3-fold group CV pairing for SoCal (all 3 target x 14 interferer deployments)
     and Palmyra (all 3 target x 8 interferer deployments), fixing the Gate 2E [:12]/[:10] truncation
     bias while isolating shared observation dates (SoCal 2006-08-14, Palmyra 2007-09-24).
4. docs/GATE2E_1_AZORES_BACKGROUND_MANIFEST.csv + figures/fig_gate2e_1_azores_bg_qc.png
   - Performance-blind extraction of lowest-energy 80 ms background segments and 40 ms edge segments
     across all 207 Azores clips (15 parent recordings), with whistle-band energy-ratio QC flags
     and visual spectrogram audit of representative samples.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from src.gate2e_1_guard import validate_disjoint_groups, validate_no_window_time_overlap
from src.silbido_parser import parse_silbido_ann_strict

DOCS = os.path.join(BASE, "docs")
RESULTS = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figures")
ANN_ROOT = os.path.join(BASE, "data/raw/external_candidates/dclde2011/ann")
WAV_ROOT = os.path.join(BASE, "data/raw/external_candidates/dclde2011/wav")
AZORES_DIR = os.path.join(BASE, "data/raw/external")


def build_c2_manifests() -> dict:
    rec_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv"))))
    ev_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"))))
    old_res = json.load(open(os.path.join(RESULTS, "gate2e_benchmark_summary.json")))

    # Legacy 10 windows (each was 10.0 s starting at t0_s in actual Gate 2E code!)
    legacy_10 = [
        (w["recording_id"], float(w["t0_s"]), float(w["t0_s"]) + 10.0)
        for w in old_res["exp_c2"]["per_window_rows"]
    ]
    legacy_by_rec: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for rid, t0, t1 in legacy_10:
        legacy_by_rec[rid].append((t0, t1))

    eval_recs = [r for r in rec_rows if r["orig_dclde_split"] == "evaluation"]
    eval_deps = sorted({r["deployment_id"] for r in eval_recs})
    dev_recs = [r for r in rec_rows if r["orig_dclde_split"] == "development"]
    dev_deps = sorted({r["deployment_id"] for r in dev_recs})
    shared_official_deps = sorted(set(eval_deps) & set(dev_deps))

    # 1. Build C2 deployment-disjoint training event manifest
    dev_disjoint_clean = [
        e for e in ev_rows
        if e["orig_dclde_split"] == "development"
        and e["deployment_id"] not in eval_deps
        and e["qc_stratum"] == "CLEAN_HIGH_SNR_GE3DB"
    ]
    dev_disjoint_low = [
        e for e in ev_rows
        if e["orig_dclde_split"] == "development"
        and e["deployment_id"] not in eval_deps
        and e["qc_stratum"] == "STRESS_LOW_SNR_LT3DB"
    ]

    # Performance-blind balanced selection: up to 2 events per parent recording,
    # prioritizing CLEAN_HIGH_SNR_GE3DB, then topping up underrepresented regions (Palmyra)
    # from STRESS_LOW_SNR_LT3DB so both SoCal and Palmyra are represented without single-rec dominance.
    selected_primary: list[dict] = []
    rec_cap: Counter = Counter()
    for e in sorted(dev_disjoint_clean, key=lambda x: (x["region"], x["deployment_id"], x["event_id"])):
        if rec_cap[e["raw_recording_id"]] < 2:
            rec_cap[e["raw_recording_id"]] += 1
            selected_primary.append({**e, "train_set_role": "primary_disjoint_balanced"})

    # Add up to 6 Palmyra low-SNR events (max 1 per rec, clean-free recs) for regional balance
    pal_added = 0
    for e in sorted(
        [x for x in dev_disjoint_low if x["region"] == "Palmyra_Atoll"],
        key=lambda x: (-float(x["contour_tube_snr_db"] or -99), x["event_id"]),
    ):
        if pal_added >= 6:
            break
        if rec_cap[e["raw_recording_id"]] == 0:
            rec_cap[e["raw_recording_id"]] += 1
            selected_primary.append({**e, "train_set_role": "primary_disjoint_balanced"})
            pal_added += 1

    # Also record clean-only disjoint sensitivity set (first 15 sorted by event_id, zero eval overlap)
    sens_clean15 = [
        {**e, "train_set_role": "sensitivity_clean_disjoint_15"}
        for e in sorted(dev_disjoint_clean, key=lambda x: x["event_id"])[:15]
    ]

    train_out = selected_primary + sens_clean15
    tr_primary_deps = sorted({e["deployment_id"] for e in selected_primary})
    validate_disjoint_groups(tr_primary_deps, eval_deps, label="C2_primary_vs_eval")

    tr_fields = [
        "train_set_role", "event_id", "species", "region", "deployment_id",
        "raw_recording_id", "orig_dclde_split", "qc_stratum", "contour_tube_snr_db", "pcm_sha256",
    ]
    with open(os.path.join(DOCS, "GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=tr_fields)
        w.writeheader()
        for row in train_out:
            w.writerow({k: row[k] for k in tr_fields})

    # 2. Build complete 10.0 s non-overlapping window grid across ALL 20 official evaluation recordings
    win_rows = []
    strictly_new_tuples = []
    for r in sorted(eval_recs, key=lambda x: (x["region"], x["deployment_id"], x["raw_recording_id"])):
        rid = r["raw_recording_id"]
        ann_p = os.path.join(ANN_ROOT, f"{r['orig_dclde_split']}__{r['species']}__{rid}.ann")
        parsed = parse_silbido_ann_strict(open(ann_p, "rb").read())
        dur = float(r["duration_s"])
        cut = float(r["annotation_cutoff_s"]) if r["annotation_cutoff_s"] not in ("", "None", "null") else dur
        eff_dur = min(dur, cut)
        sr_hz = int(r["sr_hz"])
        f_max_eval = min(45000.0, 0.45 * min(sr_hz, 96000))  # common 96kHz resampled evaluation upper bound

        n_win = int(eff_dur // 10.0)
        for wi in range(n_win):
            t0, t1 = wi * 10.0, (wi + 1) * 10.0
            # Include contours overlapping [t0, t1] whose clipped duration >= 0.15 s and freq within [2000, f_max_eval]
            in_win = []
            n_boundary_clipped = 0
            n_out_of_band = 0
            for c in parsed.contours:
                if c.t1_s <= t0 or c.t0_s >= t1:
                    continue
                if c.t0_s < t0 or c.t1_s > t1:
                    n_boundary_clipped += 1
                t_arr = np.asarray(c.times_s, dtype=np.float64)
                f_arr = np.asarray(c.freqs_hz, dtype=np.float64)
                m = (t_arr >= t0) & (t_arr <= t1)
                if np.sum(m) < 2:
                    continue
                ct = t_arr[m]
                cf = f_arr[m]
                if float(ct[-1] - ct[0]) < 0.15:
                    continue
                if float(np.median(cf)) < 2000.0 or float(np.median(cf)) > f_max_eval:
                    n_out_of_band += 1
                    continue
                in_win.append((float(ct[0]), float(ct[-1])))

            n_c = len(in_win)
            if n_c == 0:
                dens = "0_no_annotated"
            elif n_c == 1:
                dens = "1_contour"
            elif n_c == 2:
                dens = "2_contours"
            else:
                dens = "3plus_contours"

            has_ov = any(
                min(in_win[i][1], in_win[j][1]) > max(in_win[i][0], in_win[j][0])
                for i in range(n_c) for j in range(i + 1, n_c)
            )
            ov_legacy = any(min(t1, lt1) > max(t0, lt0) for lt0, lt1 in legacy_by_rec.get(rid, []))
            if not ov_legacy:
                strictly_new_tuples.append((rid, t0, t1))

            win_rows.append({
                "window_id": f"{rid}__w{wi:03d}_{int(t0):04d}_{int(t1):04d}",
                "raw_recording_id": rid,
                "species": r["species"],
                "region": r["region"],
                "deployment_id": r["deployment_id"],
                "sr_hz": sr_hz,
                "t0_s": t0,
                "t1_s": t1,
                "window_dur_s": 10.0,
                "annotation_cutoff_s": round(eff_dur, 3),
                "n_gt_contours_eligible": n_c,
                "n_boundary_clipped_contours": n_boundary_clipped,
                "n_out_of_band_contours": n_out_of_band,
                "density_stratum": dens,
                "has_temporal_overlap": int(has_ov),
                "overlaps_legacy_10_window": int(ov_legacy),
                "eval_partition": "overlaps_legacy_10" if ov_legacy else "strictly_new_non_overlapping",
            })

    validate_no_window_time_overlap(legacy_10, strictly_new_tuples)
    w_fields = list(win_rows[0].keys())
    with open(os.path.join(DOCS, "GATE2E_1_C2_WINDOW_MANIFEST.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=w_fields)
        w.writeheader()
        w.writerows(win_rows)

    return {
        "shared_official_deployments_excluded_from_train": shared_official_deps,
        "c2_primary_train_events": len(selected_primary),
        "c2_primary_train_deployments": len(tr_primary_deps),
        "c2_eval_recordings": len(eval_recs),
        "c2_eval_deployments": len(eval_deps),
        "c2_total_10s_windows": len(win_rows),
        "c2_strictly_new_windows": len(strictly_new_tuples),
        "c2_overlaps_legacy_windows": len(win_rows) - len(strictly_new_tuples),
        "c2_density_counts": dict(Counter(x["density_stratum"] for x in win_rows)),
    }


def build_c1_balanced_pairing() -> dict:
    """Build balanced deployment-covering 3-fold pairings for SoCal and Palmyra."""
    ev_rows = list(csv.DictReader(open(os.path.join(DOCS, "GATE2E_DCLDE2011_EVENT_MANIFEST.csv"))))
    usable = [e for e in ev_rows if e["qc_stratum"] in ("CLEAN_HIGH_SNR_GE3DB", "STRESS_LOW_SNR_LT3DB", "STRESS_ECHOSOUNDER_ARTIFACT")]

    cohorts_spec = [
        ("SoCal_Tursiops_vs_Delphinus", "SoCal_Bight", "Tursiops_truncatus", "Delphinus_spp"),
        ("Palmyra_Tursiops_vs_Peponocephala", "Palmyra_Atoll", "Tursiops_truncatus", "Peponocephala_electra"),
    ]
    pair_rows = []
    summary = {}
    rng = np.random.default_rng(202612241)

    for cname, region, t_sp, i_sp in cohorts_spec:
        t_evs = [e for e in usable if e["region"] == region and e["species"] == t_sp]
        i_evs = [e for e in usable if e["region"] == region and e["species"] == i_sp]
        t_by_dep = defaultdict(list)
        i_by_dep = defaultdict(list)
        for e in t_evs:
            t_by_dep[e["deployment_id"]].append(e)
        for e in i_evs:
            i_by_dep[e["deployment_id"]].append(e)

        t_deps = sorted(t_by_dep.keys(), key=lambda d: d.split(":")[-1])
        i_deps = sorted(i_by_dep.keys(), key=lambda d: d.split(":")[-1])
        shared_deps = sorted(set(t_deps) & set(i_deps))

        # 3-fold group CV over target deployments (1 target dep per fold)
        # Partition interferer deployments across the 3 folds so EVERY interferer deployment
        # is in test in exactly 1 fold, AND shared deployment is placed in the SAME fold for both!
        n_folds = len(t_deps)  # 3 for both SoCal and Palmyra
        i_fold_assign: dict[str, int] = {}
        for sh in shared_deps:
            i_fold_assign[sh] = t_deps.index(sh)
        rem_i = [d for d in i_deps if d not in i_fold_assign]
        for idx, d in enumerate(rem_i):
            i_fold_assign[d] = idx % n_folds

        participating_t_deps = set()
        participating_i_deps = set()
        n_pairs_cohort = 0

        for f_i in range(n_folds):
            te_t_dep = t_deps[f_i]
            tr_t_deps = [d for d in t_deps if d != te_t_dep]
            te_i_deps = sorted([d for d, fa in i_fold_assign.items() if fa == f_i])
            tr_i_deps = sorted([d for d, fa in i_fold_assign.items() if fa != f_i])

            # Guarantee zero deployment overlap across train and test (including shared dates!)
            validate_disjoint_groups(
                sorted(set(tr_t_deps) | set(tr_i_deps)),
                sorted(set([te_t_dep]) | set(te_i_deps)),
                label=f"C1_{cname}_fold{f_i}",
            )

            # Balanced incomplete pairing: pair up to 3 events per test interferer deployment
            # cycling through test target events so EVERY test interferer deployment participates!
            t_pool = sorted(t_by_dep[te_t_dep], key=lambda x: x["event_id"])
            t_cursor = 0
            for i_dep in te_i_deps:
                i_pool = sorted(i_by_dep[i_dep], key=lambda x: x["event_id"])
                # Pick up to 2 events per interferer deployment (deterministic seeded)
                pick_n = min(2, len(i_pool))
                idxs = sorted(rng.choice(len(i_pool), size=pick_n, replace=False).tolist())
                for ii in idxs:
                    te = t_pool[t_cursor % len(t_pool)]
                    t_cursor += 1
                    ie = i_pool[ii]
                    participating_t_deps.add(te["deployment_id"])
                    participating_i_deps.add(ie["deployment_id"])
                    n_pairs_cohort += 1
                    pair_rows.append({
                        "cohort": cname,
                        "fold": f_i,
                        "pair_id": f"{cname}_f{f_i}_p{n_pairs_cohort:03d}",
                        "target_event_id": te["event_id"],
                        "target_deployment_id": te["deployment_id"],
                        "target_qc_stratum": te["qc_stratum"],
                        "target_pcm_sha256": te["pcm_sha256"],
                        "interf_event_id": ie["event_id"],
                        "interf_deployment_id": ie["deployment_id"],
                        "interf_qc_stratum": ie["qc_stratum"],
                        "interf_pcm_sha256": ie["pcm_sha256"],
                        "same_deployment_pair": int(te["deployment_id"] == ie["deployment_id"]),
                        "train_target_deployments": ";".join(tr_t_deps),
                        "train_interf_deployments": ";".join(tr_i_deps),
                    })

        summary[cname] = {
            "candidate_target_deployments": len(t_deps),
            "candidate_interf_deployments": len(i_deps),
            "participating_test_target_deployments": len(participating_t_deps),
            "participating_test_interf_deployments": len(participating_i_deps),
            "shared_deployments_isolated_in_same_fold": shared_deps,
            "total_balanced_pairs": n_pairs_cohort,
        }

    with open(os.path.join(DOCS, "GATE2E_1_C1_BALANCED_PAIRING_MANIFEST.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)
    return summary


def build_azores_background_manifest() -> dict:
    """Performance-blind extraction of lowest-energy 80 ms background segments in Azores clips + visual QC."""
    inv_p = os.path.join(DOCS, "RECONCILED_RECORDING_INVENTORY.csv")
    z_bn = zipfile.ZipFile(os.path.join(AZORES_DIR, "bottlenose_dolphin_Azores.zip"))
    z_rs = zipfile.ZipFile(os.path.join(AZORES_DIR, "rissos_dolphin_Azores.zip"))
    bn_map = {os.path.basename(n): n for n in z_bn.namelist() if n.endswith(".wav")}
    rs_map = {os.path.basename(n): n for n in z_rs.namelist() if n.endswith(".wav")}

    rows = []
    qc_examples = []
    for r in csv.DictReader(open(inv_p, encoding="utf-8")):
        if r["dataset_id"] != "AZORES_ZENODO_23927414":
            continue
        is_bn = r["species"] == "Bottlenose_Dolphin"
        zf = z_bn if is_bn else z_rs
        member = (bn_map if is_bn else rs_map)[f"{r['clip_id']}.wav"]
        with zf.open(member) as mf:
            wav, sr = sf.read(mf, dtype="float64", always_2d=True)
        x = wav[:, 0]
        sr = int(sr)
        win_n = int(0.080 * sr)  # 80 ms continuous background candidate
        hop_n = int(0.010 * sr)

        # Find contiguous 80 ms window with minimum whistle-band (3-24 kHz) energy (blind to separation!)
        sos_w = signal.butter(4, [3000.0, 24000.0], btype="bandpass", fs=sr, output="sos")
        sos_l = signal.butter(4, [200.0, 2000.0], btype="bandpass", fs=sr, output="sos")
        xw = signal.sosfiltfilt(sos_w, x)
        xl = signal.sosfiltfilt(sos_l, x)

        best_s0 = 0
        best_e = float("inf")
        for s0 in range(0, max(1, len(x) - win_n), hop_n):
            e_w = float(np.mean(xw[s0 : s0 + win_n] ** 2))
            if e_w < best_e:
                best_e = e_w
                best_s0 = s0

        full_w_e = float(np.mean(xw ** 2)) + 1e-12
        bg_l_e = float(np.mean(xl[best_s0 : best_s0 + win_n] ** 2)) + 1e-12
        whistle_attenuation_db = float(10.0 * np.log10((best_e + 1e-12) / full_w_e))
        whistle_to_low_db = float(10.0 * np.log10((best_e + 1e-12) / bg_l_e))
        # Flag potential residual whistle if whistle-band energy in candidate is within 6 dB of full clip
        suspected_residual = int(whistle_attenuation_db > -6.0)

        rows.append({
            "clip_id": r["clip_id"],
            "raw_recording_id": r["raw_recording_id"],
            "species": r["species"],
            "sr_hz": sr,
            "clip_len_samples": len(x),
            "min_energy_bg_s0": best_s0,
            "min_energy_bg_s1": best_s0 + win_n,
            "min_energy_bg_dur_s": round(win_n / sr, 4),
            "whistle_band_atten_vs_clip_db": round(whistle_attenuation_db, 3),
            "bg_whistle_to_lowband_db": round(whistle_to_low_db, 3),
            "suspected_residual_whistle_flag": suspected_residual,
            "pcm_sha256": r["pcm_sha256"],
        })
        if len(qc_examples) < 4 and ((is_bn and len(qc_examples) < 2) or (not is_bn and len(qc_examples) >= 2)):
            qc_examples.append((r["species"], r["clip_id"], x, sr, best_s0, best_s0 + win_n, whistle_attenuation_db))

    with open(os.path.join(DOCS, "GATE2E_1_AZORES_BACKGROUND_MANIFEST.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Visual spectrogram audit figure of 4 representative background extractions
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
    for ax, (sp, cid, x, sr, s0, s1, att) in zip(axes.flat, qc_examples):
        f, t, Z = signal.stft(x, fs=sr, nperseg=1024, noverlap=768)
        S_db = 20.0 * np.log10(np.abs(Z) + 1e-10)
        fm = f <= 30000.0
        ax.pcolormesh(t, f[fm] / 1000.0, S_db[fm], shading="auto", cmap="magma",
                      vmin=np.percentile(S_db[fm], 10), vmax=np.percentile(S_db[fm], 99.5))
        ax.axvspan(s0 / sr, s1 / sr, color="cyan", alpha=0.35, label="Min-energy 80ms BG")
        ax.axvspan(0, 0.04, color="lime", alpha=0.25, label="Legacy 40ms edge")
        ax.axvspan(len(x) / sr - 0.04, len(x) / sr, color="lime", alpha=0.25)
        ax.set_title(f"{sp}: {cid}\n(whistle-band atten = {att:+.1f} dB)", fontsize=9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Freq (kHz)")
        ax.legend(fontsize=7, loc="upper right")
    plt.savefig(os.path.join(FIGS, "fig_gate2e_1_azores_bg_qc.png"), dpi=150)
    plt.close(fig)

    return {
        "total_azores_clips": len(rows),
        "clean_bg_candidates_atten_le_minus6db": sum(1 for x in rows if x["suspected_residual_whistle_flag"] == 0),
        "suspected_residual_whistle_clips": sum(1 for x in rows if x["suspected_residual_whistle_flag"] == 1),
        "median_whistle_band_atten_db": round(float(np.median([x["whistle_band_atten_vs_clip_db"] for x in rows])), 3),
    }


def main() -> None:
    c2_sum = build_c2_manifests()
    c1_sum = build_c1_balanced_pairing()
    az_sum = build_azores_background_manifest()
    out = {"c2": c2_sum, "c1": c1_sum, "azores_bg": az_sum}
    with open(os.path.join(RESULTS, "gate2e_1_manifest_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
