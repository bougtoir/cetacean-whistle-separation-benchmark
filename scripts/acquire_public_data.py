#!/usr/bin/env python3
"""Acquire and SHA-256-verify public audio datasets for Gate 2E / 2E.1 reproduction.

Datasets (neither redistributed in this repository):
1. Azores Dolphin Whistle Clips (Zenodo DOI: 10.5281/zenodo.23927414, CC-BY-4.0)
   - bottlenose_dolphin_Azores.zip (33,645,096 bytes)
   - rissos_dolphin_Azores.zip (11,310,486 bytes)
2. DCLDE 2011 Annotated Odontocete Whistles (NOAA NCEI DOI: 10.25921/wsnc-js16, Public Domain / US Govt)
   - 61 WAV recordings + 61 Silbido .ann files listed in docs/GATE2E_DCLDE2011_ACQUISITION_LOG.csv

Usage:
  # Full download from official public endpoints + SHA-256 verification:
  python3 scripts/acquire_public_data.py --download

  # Verify an existing local data directory (or symlink from a persistent cache):
  python3 scripts/acquire_public_data.py --verify-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import zipfile
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
AZORES_DIR = BASE_DIR / "data" / "raw" / "external"
DCLDE_DIR = BASE_DIR / "data" / "raw" / "external_candidates" / "dclde2011"
DCLDE_MANIFEST = BASE_DIR / "docs" / "GATE2E_DCLDE2011_RECORDING_MANIFEST.csv"
GCS_BASE = "https://storage.googleapis.com/noaa-passive-bioacoustic/"

AZORES_FILES = [
    {
        "name": "bottlenose_dolphin_Azores.zip",
        "url": "https://zenodo.org/api/records/23927414/files/bottlenose_dolphin_Azores.zip/content",
        "size_bytes": 33645096,
        "sha256": "e3e8bd975cab713a77949b9372adfed5fd457737037a6b554e607ee040575eeb",
        "extract_subdir": "bottlenose_dolphin_Azores",
    },
    {
        "name": "rissos_dolphin_Azores.zip",
        "url": "https://zenodo.org/api/records/23927414/files/rissos_dolphin_Azores.zip/content",
        "size_bytes": 11310486,
        "sha256": "4e29f2fa83b0aff09c15b9ea84d94ac71410f7622823fdc74c73294a1a8e2bf2",
        "extract_subdir": "rissos_dolphin_Azores",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with dest.open("wb") as fp:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    fp.write(chunk)


def verify_or_download_azores(do_download: bool) -> int:
    AZORES_DIR.mkdir(parents=True, exist_ok=True)
    verified = 0
    for item in AZORES_FILES:
        zp = AZORES_DIR / item["name"]
        if not zp.exists():
            if not do_download:
                raise FileNotFoundError(f"Missing Azores archive: {zp}")
            print(f"Downloading {item['name']} ...")
            download_file(item["url"], zp)
        obs = sha256_file(zp)
        if obs != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {zp}: expected {item['sha256']}, got {obs}")
        ex_dir = AZORES_DIR / item["extract_subdir"]
        if not ex_dir.exists() or not list(ex_dir.rglob("*.wav")):
            ex_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(ex_dir)
        verified += 1
    return verified


def verify_or_download_dclde(do_download: bool) -> tuple[int, int]:
    if not DCLDE_MANIFEST.exists():
        raise FileNotFoundError(f"Missing recording manifest: {DCLDE_MANIFEST}")
    wav_dir = DCLDE_DIR / "wav"
    ann_dir = DCLDE_DIR / "ann"
    wav_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    n_wav = 0
    n_ann = 0
    with DCLDE_MANIFEST.open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    for r in rows:
        split = r["orig_dclde_split"]
        sp = r["species"]
        rid = r["raw_recording_id"]
        wav_p = wav_dir / f"{sp}__{rid}.wav"
        ann_p = ann_dir / f"{split}__{sp}__{rid}.ann"
        for p, gcs_rel, exp_sha in [
            (wav_p, r["gcs_wav_path"], r["raw_wav_sha256"]),
            (ann_p, r["gcs_ann_path"], r["ann_sha256"]),
        ]:
            if not p.exists():
                if not do_download:
                    raise FileNotFoundError(f"Missing DCLDE file: {p}")
                print(f"Downloading {p.name} ...")
                download_file(GCS_BASE + gcs_rel.lstrip("/"), p)
            obs = sha256_file(p)
            if obs != exp_sha:
                raise RuntimeError(f"SHA-256 mismatch for {p}: expected {exp_sha}, got {obs}")
        n_wav += 1
        n_ann += 1
    return n_wav, n_ann


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="Download missing files from official endpoints")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing files without downloading")
    args = ap.parse_args()
    do_dl = bool(args.download and not args.verify_only)
    n_az = verify_or_download_azores(do_dl)
    n_wav, n_ann = verify_or_download_dclde(do_dl)
    print(f"Data verification PASS: Azores archives={n_az}/2, DCLDE 2011 WAVs={n_wav}/61, ANNs={n_ann}/61 (all SHA-256 verified).")


if __name__ == "__main__":
    main()
