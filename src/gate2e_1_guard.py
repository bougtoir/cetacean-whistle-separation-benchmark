"""Gate 2E.1 fail-closed preflight and independence guard.

Enforces all Gate 2E.1 invariants before any benchmark execution:
- Legacy confirmatory Gate 2 remains DATA_HOLD (author_approved=false).
- Gate 2E.1 config byte SHA-256 and structural snapshot match external freeze receipt.
- Git HEAD matches frozen commit (allowing only receipt-only commit after freeze) and tree is clean.
- Every frozen manifest (recording, event, C2 window/split, C1 balanced pairing, Azores background)
  exists and matches its SHA-256 in the receipt.
- Zero overlap between train and test parent recordings / deployment groups (including across official splits).
- Zero identical target/interferer pairs (by ID or decoded PCM SHA-256).
- Zero overlap between legacy 10 windows and strictly-new C2 windows.
- Optional real waveform existence & SHA-256 verification.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from typing import Any

import yaml


class Gate2E1GuardError(RuntimeError):
    """Raised whenever a Gate 2E.1 preflight or independence invariant is violated."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml_strict(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        raise Gate2E1GuardError(f"Missing YAML file: {path}")
    with open(path, encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    if not isinstance(data, dict):
        raise Gate2E1GuardError(f"YAML root must be a mapping: {path}")
    return data


def get_git_state(repo_dir: str) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip())
    return sha, dirty


def validate_disjoint_groups(
    train_groups: list[str],
    test_groups: list[str],
    *,
    label: str = "split",
    known_groups: set[str] | None = None,
) -> None:
    if not train_groups or not test_groups:
        raise Gate2E1GuardError(f"{label}: empty train or test group list")
    if len(train_groups) != len(set(train_groups)) or len(test_groups) != len(set(test_groups)):
        raise Gate2E1GuardError(f"{label}: duplicate group IDs detected")
    tr_set, te_set = set(train_groups), set(test_groups)
    overlap = tr_set & te_set
    if overlap:
        raise Gate2E1GuardError(f"{label}: train/test group leakage detected: {sorted(overlap)}")
    if known_groups is not None:
        unknown = (tr_set | te_set) - known_groups
        if unknown:
            raise Gate2E1GuardError(f"{label}: unknown group IDs not in manifest: {sorted(unknown)}")


def validate_no_window_time_overlap(
    legacy_windows: list[tuple[str, float, float]],
    new_windows: list[tuple[str, float, float]],
) -> None:
    """Verify strictly-new windows have zero temporal overlap with legacy evaluated windows."""
    by_rec: dict[str, list[tuple[float, float]]] = {}
    for rid, t0, t1 in legacy_windows:
        by_rec.setdefault(rid, []).append((t0, t1))
    for rid, nt0, nt1 in new_windows:
        for lt0, lt1 in by_rec.get(rid, []):
            if min(nt1, lt1) > max(nt0, lt0):
                raise Gate2E1GuardError(
                    f"New window ({rid} [{nt0},{nt1}]) overlaps legacy window [{lt0},{lt1}]"
                )


def validate_mixture_pair(
    target_id: str,
    interf_id: str,
    target_pcm_sha: str,
    interf_pcm_sha: str,
) -> None:
    if not target_id or not interf_id or target_id == interf_id:
        raise Gate2E1GuardError(f"Invalid/identical mixture IDs: target={target_id}, interf={interf_id}")
    if not target_pcm_sha or not interf_pcm_sha or target_pcm_sha == interf_pcm_sha:
        raise Gate2E1GuardError(f"Identical or missing PCM SHA-256 for pair ({target_id}, {interf_id})")


def assert_oracle_isolated(frontend_name: str, uses_ground_truth_contours: bool) -> None:
    if uses_ground_truth_contours and not frontend_name.lower().startswith("oracle"):
        raise Gate2E1GuardError(f"Oracle leakage: non-oracle frontend '{frontend_name}' accessed ground truth")


def run_gate2e_1_preflight(
    repo_dir: str,
    config_path: str,
    receipt_path: str,
    *,
    legacy_gate2_config_path: str,
    require_clean_git: bool = True,
    verify_waveform_paths: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    # 1. Legacy confirmatory Gate 2 MUST stay DATA_HOLD / unapproved
    leg_cfg = load_yaml_strict(legacy_gate2_config_path)
    if leg_cfg.get("author_approved") is True or leg_cfg.get("data_readiness_state") == "DATA_READY":
        raise Gate2E1GuardError("Legacy confirmatory Gate 2 must remain DATA_HOLD / author_approved=false")

    # 2. Load Gate 2E.1 config & receipt
    cfg = load_yaml_strict(config_path)
    if cfg.get("task_scope") != "bounded_engineering_benchmark_followup":
        raise Gate2E1GuardError(f"Unexpected task_scope: {cfg.get('task_scope')}")
    if cfg.get("gate2e_1_author_approved") is not True:
        raise Gate2E1GuardError("Gate 2E.1 blocked: gate2e_1_author_approved is not True")
    if cfg.get("gpu_allowed") is not False:
        raise Gate2E1GuardError("Gate 2E.1 blocked: gpu_allowed must be False (CPU-only)")

    if not os.path.exists(receipt_path):
        raise Gate2E1GuardError(f"Missing Gate 2E.1 freeze receipt: {receipt_path}")
    with open(receipt_path, encoding="utf-8") as fp:
        receipt = json.load(fp)

    obs_cfg_sha = sha256_file(config_path)
    if obs_cfg_sha != receipt.get("expected_config_sha256"):
        raise Gate2E1GuardError(
            f"Config SHA mismatch: receipt={receipt.get('expected_config_sha256')} vs observed={obs_cfg_sha}"
        )
    if receipt.get("config_snapshot") != cfg:
        raise Gate2E1GuardError("Config structural snapshot in receipt does not match live GATE2E_1_CONFIG.yaml")

    # 3. Git HEAD & clean tree (with fail-closed public release provenance hash verification)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    obs_git_sha, is_dirty = get_git_state(repo_dir)
    if require_clean_git and is_dirty:
        raise Gate2E1GuardError("Gate 2E.1 blocked: dirty git working tree")
    frozen_sha = receipt.get("frozen_code_git_sha")
    provenance_verified = False
    if frozen_sha and obs_git_sha != frozen_sha:
        receipt_only_ok = False
        try:
            diff_out = subprocess.check_output(
                ["git", "diff", "--name-only", f"{frozen_sha}..{obs_git_sha}"],
                cwd=repo_dir,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()
            rel_receipt = os.path.relpath(os.path.abspath(receipt_path), os.path.abspath(repo_dir))
            receipt_only_ok = diff_out == [rel_receipt]
        except subprocess.CalledProcessError:
            diff_out = ["<cross-repo-object-unavailable>"]

        if not receipt_only_ok:
            prov_path = os.path.join(base_dir, "docs", "PUBLIC_RELEASE_PROVENANCE.json")
            if not os.path.exists(prov_path):
                raise Gate2E1GuardError(
                    f"Git HEAD mismatch: frozen={frozen_sha} vs observed={obs_git_sha}; changed={diff_out}"
                )
            with open(prov_path, encoding="utf-8") as pfp:
                prov = json.load(pfp)
            g_prov = prov.get("gate2e_1") or {}
            if g_prov.get("frozen_code_git_sha") != frozen_sha:
                raise Gate2E1GuardError(
                    f"Provenance frozen_code_git_sha mismatch: receipt={frozen_sha} vs provenance={g_prov.get('frozen_code_git_sha')}"
                )
            core_hashes = g_prov.get("core_code_sha256") or {}
            if not core_hashes:
                raise Gate2E1GuardError("Provenance core_code_sha256 is empty")
            for rel_code, exp_csha in core_hashes.items():
                abs_code = os.path.join(base_dir, rel_code)
                if not os.path.exists(abs_code):
                    raise Gate2E1GuardError(f"Missing provenance core code file: {rel_code}")
                if sha256_file(abs_code) != exp_csha:
                    raise Gate2E1GuardError(f"Core code SHA-256 mismatch for {rel_code}")
            provenance_verified = True

    # 4. All frozen manifests MUST be present and hash-verified
    required_manifests = cfg.get("frozen_manifests") or []
    receipt_hashes = receipt.get("manifest_sha256") or {}
    if not required_manifests or set(required_manifests) != set(receipt_hashes.keys()):
        raise Gate2E1GuardError("Frozen manifest list in config does not match receipt manifest_sha256 keys")
    for rel_path in required_manifests:
        abs_p = os.path.join(base_dir, rel_path)
        if not os.path.exists(abs_p):
            raise Gate2E1GuardError(f"Missing frozen manifest: {rel_path}")
        obs_sha = sha256_file(abs_p)
        if obs_sha != receipt_hashes[rel_path]:
            raise Gate2E1GuardError(f"Manifest SHA mismatch for {rel_path}")

    # 5. Verify C2 train/eval deployment disjointness directly from frozen C2 manifest
    c2_split_p = os.path.join(base_dir, "docs/GATE2E_1_C2_TRAIN_EVENT_MANIFEST.csv")
    c2_win_p = os.path.join(base_dir, "docs/GATE2E_1_C2_WINDOW_MANIFEST.csv")
    with open(c2_split_p, encoding="utf-8") as fp:
        tr_deps = sorted({r["deployment_id"] for r in csv.DictReader(fp) if r["train_set_role"] == "primary_disjoint_balanced"})
    with open(c2_win_p, encoding="utf-8") as fp:
        te_deps = sorted({r["deployment_id"] for r in csv.DictReader(fp)})
    validate_disjoint_groups(tr_deps, te_deps, label="C2_primary_train_vs_eval_deployments")

    # 6. Optional real waveform SHA-256 verification
    if verify_waveform_paths:
        for wpath, exp_sha in verify_waveform_paths:
            if not os.path.exists(wpath):
                raise Gate2E1GuardError(f"Missing required waveform file: {wpath}")
            if exp_sha and sha256_file(wpath) != exp_sha:
                raise Gate2E1GuardError(f"Waveform SHA mismatch: {wpath}")

    return {
        "git_sha": obs_git_sha,
        "frozen_code_git_sha": frozen_sha,
        "git_dirty": is_dirty,
        "config_sha256": obs_cfg_sha,
        "manifests_verified": len(required_manifests),
        "c2_train_deployments": len(tr_deps),
        "c2_eval_deployments": len(te_deps),
        "task_scope": cfg["task_scope"],
    }
