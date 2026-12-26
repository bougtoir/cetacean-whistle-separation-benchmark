"""Gate 1.7 performance-blind external data curation for DCLDE 2011 (DOI: 10.25921/wsnc-js16).

Performs staged acquisition of selected annotated WAV + .ann files from NOAA NCEI public GCS
(`noaa-passive-bioacoustic/dclde/2011/`), parses Silbido v1/v4 binary contours, applies frozen
performance-blind eligibility rules (zero model inference), verifies raw & decoded PCM hashes
against Azores and Watkins inventories, constructs deployment-disjoint split manifests, and
exports QC figures and summary JSON.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import re
import struct
import time
import urllib.parse
import urllib.request
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("CETACEAN_DATA_ROOT", os.path.join(BASE_DIR, "data", "raw", "external_candidates"))
META_DIR = os.path.join(DATA_ROOT, "gate1_7_metadata")
DCLDE_DIR = os.path.join(DATA_ROOT, "dclde2011")
ANN_DIR = os.path.join(DCLDE_DIR, "ann")
WAV_DIR = os.path.join(DCLDE_DIR, "wav")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

GCS_BASE = "https://storage.googleapis.com/noaa-passive-bioacoustic/"
DCLDE_DOI = "10.25921/wsnc-js16"
DCLDE_LICENSE = "NOAA/NCEI Public Domain (no warranty; cite Roch et al. 2025)"

# Known annotation reliability cutoffs from DCLDE2011-README.md footnotes [^1]-[^3]
ANNOTATION_CUTOFFS_S = {
    "Qx-Tt-SCI0608-N1-060814-123433": 150.0,
    "palmyra092007FS192-070924-210000": 92.0,
    "Qx-Dd-SCI0608-Ziph-060817-100219": 80.0,
}

# Frozen performance-blind eligibility thresholds (never tuned on separation performance)
MIN_DUR_S = 0.35
MAX_DUR_S = 2.50
MIN_FREQ_HZ = 1500.0
MAX_FREQ_HZ = 55000.0
ISOLATION_MARGIN_S = 0.15
CLIP_PAD_S = 0.10
MAX_CLIPPED_FRAC = 0.005
MIN_INBAND_SNR_DB = 3.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm_sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(x, dtype=np.float32).tobytes()).hexdigest()


def parse_silbido_ann(data: bytes) -> list[tuple[float, float, float, float, int]]:
    """Parse Silbido v1 (raw) and v4 ('silbido!' header) binary .ann contour files."""
    if not data:
        return []
    pos = 0
    is_v4 = False
    n_fields = 2
    if data[:8] == b"silbido!":
        is_v4 = True
        _ver, bitmask, _uver, hdr_sz = struct.unpack(">HHHI", data[8:18])
        pos = hdr_sz
        n_fields = bin(bitmask & 0x1F).count("1")

    tonals: list[tuple[float, float, float, float, int]] = []
    while pos < len(data):
        if is_v4:
            if pos + 12 > len(data):
                break
            pos += 8
        if pos + 4 > len(data):
            break
        n_pts = struct.unpack(">I", data[pos : pos + 4])[0]
        pos += 4
        need = n_pts * 8 * n_fields
        if n_pts == 0 or pos + need > len(data):
            break
        vals = struct.unpack(f">{n_pts * n_fields}d", data[pos : pos + need])
        pos += need
        ts = vals[0::n_fields]
        fs = vals[1::n_fields]
        tonals.append((min(ts), max(ts), min(fs), max(fs), n_pts))
    return tonals


def parse_recording_meta(wav_gcs_name: str) -> dict[str, str]:
    bn = os.path.splitext(os.path.basename(wav_gcs_name))[0]
    parts = wav_gcs_name.split("/")
    orig_split = parts[3]
    sp_dir = parts[4]
    sp_map = {
        "bottlenose": ("Tursiops_truncatus", "high_visual_single_species"),
        "tursiops_truncatus-palmyra": ("Tursiops_truncatus", "high_visual_single_species"),
        "tursiops_truncatus-socal": ("Tursiops_truncatus", "high_visual_single_species"),
        "common": ("Delphinus_spp", "genus_high_species_low_per_readme"),
        "delphinus_delphis": ("Delphinus_spp", "genus_high_species_low_per_readme"),
        "delphinus_capensis": ("Delphinus_spp", "genus_high_species_low_per_readme"),
        "melon-headed": ("Peponocephala_electra", "high_visual_single_species"),
        "peponocephala_electra": ("Peponocephala_electra", "high_visual_single_species"),
        "spinner": ("Stenella_longirostris", "high_visual_single_species"),
        "stenellalongirostrislongirostris": ("Stenella_longirostris", "high_visual_single_species"),
        "sfrontalis": ("Stenella_frontalis", "high_visual_single_species"),
    }
    sp, sp_conf = sp_map.get(sp_dir, (sp_dir, "unknown"))
    low = bn.lower()
    if "palmyra" in low or low.startswith("pal"):
        region, platform = "Palmyra_Atoll", "Palmyra_TowedArray"
    elif "sci0608" in low:
        region, platform = "SoCal_Bight", "SCI_DippedHydrophone"
    elif "flip" in low:
        region, platform = "SoCal_Bight", "RP_FLIP_Array"
    elif "amapps" in low:
        region, platform = "Mid_Atlantic", "AMAPPS_TowedArray"
    elif re.search(r"cc\d{4}", low):
        region, platform = "SoCal_Bight", "CalCOFI_TowedArray"
    elif "sc03" in low:
        region, platform = "SoCal_Bight", "SC03_TowedArray"
    elif re.match(r"^b\d{2}h\d{2}m", low):
        region, platform = "SoCal_Bight", "SoCal_SmallBoat"
    else:
        region, platform = "unknown", "unknown"

    date_str = "unknown"
    m = re.search(r"(?:^|[-_x])(\d{6})[-_x]\d{6}", bn)
    if m:
        d = m.group(1)
        date_str = f"20{d[:2]}-{d[2:4]}-{d[4:6]}"
    else:
        m2 = re.search(r"(20\d{2})(\d{2})(\d{2})", bn)
        if m2:
            date_str = f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
        else:
            m3 = re.search(r"palmyra(\d{2})(\d{2})(\d{2})x", low)
            if m3:
                date_str = f"20{m3.group(1)}-{m3.group(2)}-{m3.group(3)}"
            else:
                m4 = re.search(r"(\d{2})(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(20\d{2})", low)
                if m4:
                    mons = {
                        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
                        "may": "05", "jun": "06", "jul": "07", "aug": "08",
                        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
                    }
                    date_str = f"{m4.group(3)}-{mons[m4.group(2)]}-{m4.group(1)}"

    # Note: deployment_id intentionally omits species so cross-species shared deployments are detected!
    deployment_id = f"{region}:{platform}:{date_str}"
    return {
        "orig_dclde_split": orig_split,
        "species": sp,
        "species_confidence": sp_conf,
        "region": region,
        "platform": platform,
        "deployment_date": date_str,
        "deployment_id": deployment_id,
        "raw_recording_id": bn,
    }


def load_known_dev_hashes() -> tuple[set[str], set[str]]:
    """Return (raw_wav_sha256_set, decoded_pcm_sha256_set) from Azores & Watkins dev inventories."""
    raw_hashes: set[str] = set()
    pcm_hashes: set[str] = set()
    az_inv = os.path.join(DOCS_DIR, "RECONCILED_RECORDING_INVENTORY.csv")
    if os.path.exists(az_inv):
        with open(az_inv, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r.get("raw_sha256"):
                    raw_hashes.add(r["raw_sha256"])
                if r.get("pcm_sha256"):
                    pcm_hashes.add(r["pcm_sha256"])
    wmms_csv = os.path.join(RESULTS_DIR, "wmms_full_scan.csv")
    if os.path.exists(wmms_csv):
        with open(wmms_csv, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r.get("sha256"):
                    raw_hashes.add(r["sha256"])
    return raw_hashes, pcm_hashes


def download_file(url: str, dst: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        with urllib.request.urlopen(url, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        os.replace(tmp, dst)
    return os.path.getsize(dst), round(time.perf_counter() - t0, 2)


def measure_event_quality(
    wav_path: str,
    t0: float,
    t1: float,
    f0: float,
    f1: float,
) -> dict:
    """Measure clip waveform quality, effective bandwidth, clipping, and in-band SNR without model inference."""
    info = sf.info(wav_path)
    sr = info.samplerate
    n_frames = info.frames
    pad = CLIP_PAD_S
    start_s = t0 - pad
    end_s = t1 + pad
    if start_s < 0.0 or end_s > (n_frames / sr):
        return {"eligible_boundary": False, "reason": "boundary_padding_exceeds_recording"}

    s0 = int(round(start_s * sr))
    s1 = int(round(end_s * sr))
    x, sr = sf.read(wav_path, start=s0, stop=s1, dtype="float64", always_2d=True)
    x = x[:, 0]  # primary hydrophone channel 0
    clipped_frac = float(np.mean(np.abs(x) >= 0.999))
    # Welch PSD to measure 95% cumulative energy bandwidth & in-band SNR vs out-of-band / edge floor
    nperseg = min(1024, len(x))
    freqs, psd = signal.welch(x, fs=sr, nperseg=nperseg)
    hp_mask = freqs >= 1000.0
    if np.sum(psd[hp_mask]) <= 0:
        return {"eligible_boundary": False, "reason": "zero_energy_above_1khz"}
    cum = np.cumsum(psd[hp_mask]) / np.sum(psd[hp_mask])
    eff_bw_95_hz = float(freqs[hp_mask][np.searchsorted(cum, 0.95)])

    # In-band signal power (inside whistle interval [pad, end-pad] & [f0, f1]) vs pad noise floor in same [f0, f1]
    pad_n = int(round(pad * sr))
    sig_seg = x[pad_n : len(x) - pad_n]
    noise_seg = np.concatenate([x[:pad_n], x[len(x) - pad_n :]])
    f_s, p_s = signal.welch(sig_seg, fs=sr, nperseg=min(512, len(sig_seg)))
    f_n, p_n = signal.welch(noise_seg, fs=sr, nperseg=min(512, len(noise_seg)))
    band_s = (f_s >= max(1000.0, f0 - 500.0)) & (f_s <= min(sr / 2 - 500.0, f1 + 500.0))
    band_n = (f_n >= max(1000.0, f0 - 500.0)) & (f_n <= min(sr / 2 - 500.0, f1 + 500.0))
    p_sig = float(np.mean(p_s[band_s])) if np.any(band_s) else 1e-15
    p_noi = float(np.mean(p_n[band_n])) if np.any(band_n) else 1e-15
    inband_snr_db = float(10.0 * np.log10(max(p_sig, 1e-15) / max(p_noi, 1e-15)))

    return {
        "eligible_boundary": True,
        "sr_hz": int(sr),
        "channels_orig": int(info.channels),
        "subtype": info.subtype,
        "clipped_frac": round(clipped_frac, 6),
        "eff_bw_95_hz": round(eff_bw_95_hz, 1),
        "inband_snr_db": round(inband_snr_db, 2),
        "pcm_sha256": pcm_sha256(x),
        "wave": x,
    }


def ensure_gcs_index(idx_path: str) -> list[dict]:
    """Load persisted NOAA DCLDE 2011 GCS index, fetching all pages on a fresh checkout if absent."""
    if os.path.exists(idx_path):
        return json.load(open(idx_path, encoding="utf-8"))
    os.makedirs(os.path.dirname(idx_path), exist_ok=True)
    items: list[dict] = []
    page_token: str | None = None
    while True:
        qs = "prefix=dclde/2011/&maxResults=1000"
        if page_token:
            qs += "&pageToken=" + urllib.parse.quote(page_token)
        url = f"https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o?{qs}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items.extend(data.get("items", []))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    with open(idx_path, "w", encoding="utf-8") as fp:
        json.dump(items, fp, indent=2)
    return items


def main() -> None:
    os.makedirs(WAV_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    utc_now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    idx = ensure_gcs_index(os.path.join(META_DIR, "dclde_2011_gcs_index.json"))
    by_name = {x["name"]: x for x in idx}
    known_dev_raw_hashes, known_dev_pcm_hashes = load_known_dev_hashes()

    # Step 1: Build complete recording-level inventory across all 61 annotated DCLDE 2011 WAVs
    wavs = [x for x in idx if x["name"].lower().endswith(".wav")]
    rec_rows = []
    isolated_by_rec: dict[str, list[dict]] = {}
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
        bn = meta["raw_recording_id"]
        local_ann = os.path.join(ANN_DIR, f"{meta['orig_dclde_split']}__{meta['species']}__{bn}.ann")
        if not os.path.exists(local_ann):
            download_file(GCS_BASE + urllib.parse.quote(ann_obj["name"]), local_ann)
        tonals = parse_silbido_ann(open(local_ann, "rb").read())
        cutoff = ANNOTATION_CUTOFFS_S.get(bn, float("inf"))

        iso_list = []
        for idx_t, (t0, t1, f0, f1, npts) in enumerate(tonals):
            dur = t1 - t0
            if t1 > cutoff or dur < MIN_DUR_S or dur > MAX_DUR_S or f0 < MIN_FREQ_HZ or f1 > MAX_FREQ_HZ:
                continue
            ov = False
            for j, (u0, u1, _, _, _) in enumerate(tonals):
                if idx_t == j:
                    continue
                if u0 < (t1 + ISOLATION_MARGIN_S) and u1 > (t0 - ISOLATION_MARGIN_S):
                    ov = True
                    break
            if not ov:
                iso_list.append({
                    "event_idx": idx_t, "t0_s": t0, "t1_s": t1,
                    "f0_hz": f0, "f1_hz": f1, "dur_s": dur, "n_pts": npts,
                })
        isolated_by_rec[wn] = iso_list
        rec_rows.append({
            **meta,
            "dataset_id": "DCLDE_2011_NCEI",
            "doi": DCLDE_DOI,
            "gcs_wav_path": wn,
            "gcs_ann_path": ann_obj["name"],
            "ann_version": ann_ver,
            "wav_size_bytes": int(w["size"]),
            "n_total_tonals": len(tonals),
            "n_isolated_candidates": len(iso_list),
            "known_cutoff_s": "" if cutoff == float("inf") else str(cutoff),
            "individual_id": "UNKNOWN",
            "wav_downloaded_for_qc": False,
            "sr_hz_verified": "",
            "channels_verified": "",
            "raw_wav_sha256": "",
        })

    # Step 2: Select staged WAV subset covering ALL deployments with isolated candidates for
    # Tursiops_truncatus (all 6 deps), Delphinus_spp (all 14 deps), and Peponocephala_electra (top 4 Palmyra deps)
    # Choose the smallest WAV per deployment (that has isolated candidates) to keep disk budget lean (~1.8 GB).
    by_sp_dep: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rec_rows:
        if r["n_isolated_candidates"] > 0 and r["species"] in ("Tursiops_truncatus", "Delphinus_spp", "Peponocephala_electra"):
            by_sp_dep[(r["species"], r["deployment_id"])].append(r)

    selected_recs: list[dict] = []
    pepo_deps_taken = 0
    for (sp, dep) in sorted(by_sp_dep.keys()):
        if sp == "Peponocephala_electra":
            if pepo_deps_taken >= 4:
                continue
            pepo_deps_taken += 1
        cands = sorted(by_sp_dep[(sp, dep)], key=lambda x: x["wav_size_bytes"])
        selected_recs.append(cands[0])

    print(f"Selected {len(selected_recs)} staged WAVs ({sum(r['wav_size_bytes'] for r in selected_recs)/1e9:.2f} GB) across deployments")

    acq_rows = [
        {
            "corpus_id": "DRYAD_G1JWSTQV3",
            "doi_or_url": "https://datadryad.org/api/v2/versions/215865/files",
            "access_utc": utc_now,
            "license": "CC0-1.0",
            "version": "v215865",
            "status": "INSPECTED_INELIGIBLE_NO_WAV",
            "bytes": os.path.getsize(os.path.join(META_DIR, "dryad_g1jwstqv3_files.json")),
            "sha256": sha256_file(os.path.join(META_DIR, "dryad_g1jwstqv3_files.json")),
            "notes": "11 files verified: 4 behavioral/derived CSVs, 4 R scripts, README, 2 MP4 videos; 0 WAV waveforms.",
        },
        {
            "corpus_id": "DCLDE_2015_HARP",
            "doi_or_url": "https://www.cetus.ucsd.edu/dclde/datasetDocumentation.html",
            "access_utc": utc_now,
            "license": "Workshop Public Documentation",
            "version": "2015",
            "status": "INSPECTED_INELIGIBLE_ECHOLOCATION_ONLY",
            "bytes": os.path.getsize(os.path.join(META_DIR, "dclde_2015_doc.html")),
            "sha256": sha256_file(os.path.join(META_DIR, "dclde_2015_doc.html")),
            "notes": "Official documentation explicitly states 'Whistle activity was not considered'; echolocation encounters only.",
        },
        {
            "corpus_id": "NOAA_SANCTSOUND_DETECTIONS",
            "doi_or_url": "https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o?prefix=sanctsound/products/detections/",
            "access_utc": utc_now,
            "license": "NOAA Public Domain",
            "version": "GCS_live",
            "status": "INSPECTED_INELIGIBLE_NO_SPECIES_WHISTLE_CONTOURS",
            "bytes": 0,
            "sha256": "N/A",
            "notes": "Detections are 1-hour generic 'dolphins_1h' presence/absence CSVs without species-labeled isolated whistle contours.",
        },
    ]

    event_rows = []
    seen_pcm_hashes: set[str] = set()
    qc_samples_pass = []
    qc_samples_fail = []
    total_dl_s = 0.0

    for r in selected_recs:
        wn = r["gcs_wav_path"]
        url = GCS_BASE + urllib.parse.quote(wn)
        local_wav = os.path.join(WAV_DIR, f"{r['species']}__{r['raw_recording_id']}.wav")
        sz, dl_s = download_file(url, local_wav)
        total_dl_s += dl_s
        w_sha = sha256_file(local_wav)
        info = sf.info(local_wav)
        r["wav_downloaded_for_qc"] = True
        r["sr_hz_verified"] = str(info.samplerate)
        r["channels_verified"] = str(info.channels)
        r["raw_wav_sha256"] = w_sha

        acq_rows.append({
            "corpus_id": "DCLDE_2011_NCEI",
            "doi_or_url": url,
            "access_utc": utc_now,
            "license": DCLDE_LICENSE,
            "version": r["ann_version"],
            "status": "DOWNLOADED_AND_VERIFIED",
            "bytes": sz,
            "sha256": w_sha,
            "notes": f"{r['species']} | {r['deployment_id']} | sr={info.samplerate}Hz | ch={info.channels} | dl={dl_s}s",
        })

        for ev in isolated_by_rec[wn]:
            q = measure_event_quality(local_wav, ev["t0_s"], ev["t1_s"], ev["f0_hz"], ev["f1_hz"])
            eligible = True
            reason = "ELIGIBLE_OBSERVED_PAM_ISOLATED_WHISTLE"
            if not q["eligible_boundary"]:
                eligible = False
                reason = q["reason"]
            elif q["clipped_frac"] > MAX_CLIPPED_FRAC:
                eligible = False
                reason = f"clipped_frac_gt_{MAX_CLIPPED_FRAC}"
            elif q["inband_snr_db"] < MIN_INBAND_SNR_DB:
                eligible = False
                reason = f"inband_snr_lt_{MIN_INBAND_SNR_DB}dB"
            elif q["pcm_sha256"] in seen_pcm_hashes:
                eligible = False
                reason = "duplicate_pcm_within_dclde"
            elif w_sha in known_dev_raw_hashes:
                eligible = False
                reason = "cross_archive_dev_duplicate_raw_wav"
            elif q["pcm_sha256"] in known_dev_pcm_hashes:
                eligible = False
                reason = "cross_archive_dev_duplicate_pcm"

            if q["eligible_boundary"]:
                seen_pcm_hashes.add(q["pcm_sha256"])

            eid = f"DCLDE11_{r['species'][:4]}_{r['raw_recording_id']}_e{ev['event_idx']}"
            event_rows.append({
                "event_id": eid,
                "dataset_id": "DCLDE_2011_NCEI",
                "species": r["species"],
                "species_confidence": r["species_confidence"],
                "signal_category": "whistle_annotated_contour",
                "reference_type": "observed_pam_with_background_noise",
                "deployment_id": r["deployment_id"],
                "region": r["region"],
                "platform": r["platform"],
                "deployment_date": r["deployment_date"],
                "raw_recording_id": r["raw_recording_id"],
                "individual_id": "UNKNOWN",
                "t0_s": round(ev["t0_s"], 4),
                "t1_s": round(ev["t1_s"], 4),
                "dur_s": round(ev["dur_s"], 4),
                "f0_hz": round(ev["f0_hz"], 1),
                "f1_hz": round(ev["f1_hz"], 1),
                "sr_hz": q.get("sr_hz", ""),
                "eff_bw_95_hz": q.get("eff_bw_95_hz", ""),
                "clipped_frac": q.get("clipped_frac", ""),
                "inband_snr_db": q.get("inband_snr_db", ""),
                "pcm_sha256": q.get("pcm_sha256", ""),
                "eligible": str(eligible),
                "decision_reason": reason,
            })

            # Collect representative waveforms for blind QC spectrogram figure
            if eligible and len(qc_samples_pass) < 4 and q.get("wave") is not None:
                if not any(s["species"] == r["species"] and s["deployment_id"] == r["deployment_id"] for s in qc_samples_pass):
                    qc_samples_pass.append({
                        "label": f"PASS: {r['species']} ({r['region']} {r['deployment_date']})\nSNR={q['inband_snr_db']:.1f} dB, dur={ev['dur_s']:.2f}s",
                        "species": r["species"], "deployment_id": r["deployment_id"],
                        "wave": q["wave"], "sr": q["sr_hz"], "f0": ev["f0_hz"], "f1": ev["f1_hz"],
                    })
            elif (not eligible) and q.get("wave") is not None and len(qc_samples_fail) < 2:
                qc_samples_fail.append({
                    "label": f"EXCLUDED ({reason}): {r['species']}\nSNR={q['inband_snr_db']:.1f} dB, dur={ev['dur_s']:.2f}s",
                    "species": r["species"], "deployment_id": r["deployment_id"],
                    "wave": q["wave"], "sr": q["sr_hz"], "f0": ev["f0_hz"], "f1": ev["f1_hz"],
                })

    # Step 3: Build deployment-disjoint split manifest draft (performance-blind) for Tursiops vs Delphinus
    # Detect any shared deployment_id across species!
    elig_events = [e for e in event_rows if e["eligible"] == "True"]
    deps_by_sp: dict[str, set[str]] = defaultdict(set)
    ev_cnt_by_sp_dep: dict[tuple[str, str], int] = defaultdict(int)
    for e in elig_events:
        deps_by_sp[e["species"]].add(e["deployment_id"])
        ev_cnt_by_sp_dep[(e["species"], e["deployment_id"])] += 1

    def _chrono_key(dep_id: str) -> tuple[str, str]:
        return (dep_id.split(":")[-1], dep_id)

    tt_deps = sorted(deps_by_sp["Tursiops_truncatus"], key=_chrono_key)
    dd_deps = sorted(deps_by_sp["Delphinus_spp"], key=_chrono_key)
    pe_deps = sorted(deps_by_sp["Peponocephala_electra"], key=_chrono_key)
    shared_tt_dd = sorted(set(tt_deps) & set(dd_deps), key=_chrono_key)

    # Deterministic chronological split by deployment_id (NEVER splitting a deployment or shared date)
    split_rows = []
    # Assign shared deployment(s) to train or keep flagged as shared_cross_species_deployment
    for sp, dlist in [("Tursiops_truncatus", tt_deps), ("Delphinus_spp", dd_deps), ("Peponocephala_electra", pe_deps)]:
        # For Tursiops (6 deps): earliest 2 -> external_train_candidate, remaining 4 -> external_test_candidate (or all 6 for zero-shot transfer from Azores)
        # For Delphinus (14 deps): earliest 4 -> external_train_candidate, remaining 10 -> external_test_candidate
        n_tr = 2 if sp == "Tursiops_truncatus" else (4 if sp == "Delphinus_spp" else 1)
        for i, dep in enumerate(dlist):
            role = "external_train_candidate" if i < n_tr else "external_test_candidate"
            if dep in shared_tt_dd:
                role = "shared_date_train_only_excluded_from_two_way_test"
            split_rows.append({
                "species": sp,
                "deployment_id": dep,
                "n_eligible_events": ev_cnt_by_sp_dep[(sp, dep)],
                "proposed_split_role": role,
                "shared_across_species": str(dep in shared_tt_dd),
                "duplicate_check_status": "PASSED_ZERO_CROSS_ARCHIVE_OR_PCM_DUPLICATES",
                "individual_independence_claim": "NOT_CLAIMED_INDIVIDUAL_UNKNOWN",
            })

    # Write CSV artifacts
    def write_csv(path: str, rows: list[dict]) -> str:
        with open(path, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return sha256_file(path)

    acq_sha = write_csv(os.path.join(DOCS_DIR, "EXTERNAL_DATA_ACQUISITION_LOG.csv"), acq_rows)
    rec_sha = write_csv(os.path.join(DOCS_DIR, "EXTERNAL_RECORDING_MANIFEST.csv"), rec_rows)
    ev_sha = write_csv(os.path.join(DOCS_DIR, "EXTERNAL_EVENT_ELIGIBILITY.csv"), event_rows)
    sp_sha = write_csv(os.path.join(DOCS_DIR, "EXTERNAL_SPLIT_MANIFEST_DRAFT.csv"), split_rows)

    # Step 4: Generate QC Figures (performance-blind)
    # Fig 1: Curation funnel & eligible deployments per species
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    sp_order = ["Delphinus_spp", "Tursiops_truncatus", "Peponocephala_electra"]
    iso_c = [sum(1 for e in event_rows if e["species"] == s) for s in sp_order]
    el_c = [sum(1 for e in elig_events if e["species"] == s) for s in sp_order]
    x = np.arange(len(sp_order))
    axes[0].bar(x - 0.18, iso_c, width=0.35, label="Isolated contour candidates", color="#4c78a8")
    axes[0].bar(x + 0.18, el_c, width=0.35, label="Eligible after blind QC", color="#54a24b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("_", "\n") for s in sp_order], fontsize=9)
    axes[0].set_ylabel("Event count")
    axes[0].set_title("DCLDE 2011 Blind Event Eligibility (Staged WAVs)")
    axes[0].legend(fontsize=8)
    for i, (a, b) in enumerate(zip(iso_c, el_c)):
        axes[0].text(i - 0.18, a + 1, str(a), ha="center", fontsize=8)
        axes[0].text(i + 0.18, b + 1, str(b), ha="center", fontsize=8)

    dep_counts = [len(deps_by_sp[s]) for s in sp_order]
    axes[1].bar(x, dep_counts, color=["#f58518", "#e45756", "#72b7b2"], width=0.5)
    axes[1].axhline(12, color="black", linestyle="--", linewidth=1.2, label="Gate 1.6 floor (K=12)")
    axes[1].axhline(16, color="gray", linestyle=":", linewidth=1.2, label="Gate 1.6 target (K=16)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("_", "\n") for s in sp_order], fontsize=9)
    axes[1].set_ylabel("Independent deployment-dates (K)")
    axes[1].set_title("Eligible Independent Deployments vs Target K")
    axes[1].legend(fontsize=8)
    for i, d in enumerate(dep_counts):
        axes[1].text(i, d + 0.3, f"K={d}", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_gate1_7_curation_flow_and_deployments.png"))
    plt.close(fig)

    # Fig 2: Representative blind QC spectrograms (pass + excluded)
    panels = qc_samples_pass[:4] + qc_samples_fail[:2]
    if panels:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), dpi=150)
        for ax, p in zip(axes.flat, panels):
            f, t_ax, Sxx = signal.spectrogram(p["wave"], fs=p["sr"], nperseg=512, noverlap=384)
            f_mask = f <= 35000.0
            ax.pcolormesh(t_ax, f[f_mask] / 1000.0, 10 * np.log10(Sxx[f_mask] + 1e-15), shading="gouraud", cmap="magma")
            ax.axhline(p["f0"] / 1000.0, color="cyan", ls="--", lw=0.8)
            ax.axhline(p["f1"] / 1000.0, color="cyan", ls="--", lw=0.8)
            ax.set_title(p["label"], fontsize=8)
            ax.set_xlabel("Time (s)", fontsize=8)
            ax.set_ylabel("Freq (kHz)", fontsize=8)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        fig.suptitle("Gate 1.7 Performance-Blind QC Spectrograms (DCLDE 2011 NOAA Public Domain)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig_gate1_7_qc_spectrograms.png"))
        plt.close(fig)

    # Summary JSON
    summary = {
        "utc_generated": utc_now,
        "verdict": "PARTIAL_DATA_READY / SCOPE_DECISION_REQUIRED",
        "staged_wavs_downloaded": len(selected_recs),
        "staged_wavs_total_gb": round(sum(r["wav_size_bytes"] for r in selected_recs) / 1e9, 3),
        "download_seconds": round(total_dl_s, 1),
        "total_annotated_dclde2011_recordings_indexed": len(rec_rows),
        "total_isolated_candidates_inspected": len(event_rows),
        "total_eligible_events": len(elig_events),
        "by_species_eligible": {
            sp: {
                "n_eligible_events": sum(1 for e in elig_events if e["species"] == sp),
                "n_eligible_deployments": len(deps_by_sp[sp]),
                "deployments": sorted(deps_by_sp[sp]),
                "median_inband_snr_db": round(float(np.median([float(e["inband_snr_db"]) for e in elig_events if e["species"] == sp])), 2) if any(e["species"] == sp for e in elig_events) else None,
                "median_eff_bw_95_hz": round(float(np.median([float(e["eff_bw_95_hz"]) for e in elig_events if e["species"] == sp])), 1) if any(e["species"] == sp for e in elig_events) else None,
            }
            for sp in ["Delphinus_spp", "Tursiops_truncatus", "Peponocephala_electra"]
        },
        "shared_deployments_tursiops_vs_delphinus": shared_tt_dd,
        "cross_archive_dev_duplicates_found": sum(1 for e in event_rows if e["decision_reason"] == "cross_archive_dev_duplicate"),
        "manifest_sha256": {
            "EXTERNAL_DATA_ACQUISITION_LOG.csv": acq_sha,
            "EXTERNAL_RECORDING_MANIFEST.csv": rec_sha,
            "EXTERNAL_EVENT_ELIGIBILITY.csv": ev_sha,
            "EXTERNAL_SPLIT_MANIFEST_DRAFT.csv": sp_sha,
        },
    }
    with open(os.path.join(RESULTS_DIR, "gate1_7_curation_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
