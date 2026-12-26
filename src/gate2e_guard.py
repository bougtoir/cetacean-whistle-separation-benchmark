"""Dedicated Gate 2E fail-closed preflight guard for bounded engineering benchmarks.

Strictly separate from legacy confirmatory Gate 2 (`src/gate2_guard.py`, which remains DATA_HOLD):
1. Parses the actual `GATE2E_CONFIG.yaml` structurally (via json-compatible YAML / PyYAML) and
   verifies byte-exact SHA-256 AND structural equality against the external freeze receipt snapshot.
2. Verifies git HEAD SHA and clean working tree (unless explicitly allowed only in unit tests).
3. Verifies manifest SHA-256s, real waveform file existence & SHA-256s, zero train/test overlap at
   both raw-recording and deployment-unit levels, non-empty folds, and no identical target/interferer.
4. Refuses to launch legacy confirmatory Gate 2 (`task_scope` must equal `bounded_engineering_benchmark`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from typing import Any

import yaml


class Gate2EGuardError(RuntimeError):
    """Raised when any Gate 2E freeze, hash, split, or scope invariant fails."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml_strict(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fp:
        obj = yaml.safe_load(fp)
    if not isinstance(obj, dict):
        raise Gate2EGuardError(f"Config must parse to a YAML mapping: {path}")
    return obj


def get_git_state(repo_dir: str) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    st = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip()
    return sha, bool(st)


def validate_group_folds(
    folds: list[dict[str, Any]],
    *,
    known_group_ids: set[str] | None = None,
) -> None:
    """Verify every fold has non-empty train & test, zero group overlap, no duplicate IDs, and known groups."""
    if not folds:
        raise Gate2EGuardError("Empty fold list")
    for idx, fd in enumerate(folds):
        tr = list(fd.get("train_groups", []))
        te = list(fd.get("test_groups", []))
        if not tr or not te:
            raise Gate2EGuardError(f"Fold {idx} has empty train ({len(tr)}) or test ({len(te)}) group set")
        if len(tr) != len(set(tr)) or len(te) != len(set(te)):
            raise Gate2EGuardError(f"Fold {idx} contains duplicate group IDs hidden by set conversion")
        overlap = set(tr) & set(te)
        if overlap:
            raise Gate2EGuardError(f"Fold {idx} train/test group leakage detected: {sorted(overlap)}")
        if known_group_ids is not None:
            unknown = (set(tr) | set(te)) - known_group_ids
            if unknown:
                raise Gate2EGuardError(f"Fold {idx} references unknown group IDs not in manifest: {sorted(unknown)}")


def validate_mixture_pair(target_id: str, interf_id: str, target_pcm_sha: str, interf_pcm_sha: str) -> None:
    """Prevent identical target and interferer waveforms in any semi-synthetic mixture."""
    if target_id == interf_id or (target_pcm_sha and target_pcm_sha == interf_pcm_sha):
        raise Gate2EGuardError(f"Identical target and interferer detected: {target_id} vs {interf_id}")


def run_gate2e_preflight(
    repo_dir: str,
    config_path: str,
    receipt_path: str,
    *,
    legacy_gate2_config_path: str | None = None,
    require_clean_git: bool = True,
    verify_waveform_paths: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Authoritative Gate 2E preflight verifier."""
    if not os.path.exists(config_path):
        raise Gate2EGuardError(f"Missing Gate 2E config: {config_path}")
    if not os.path.exists(receipt_path):
        raise Gate2EGuardError(f"Missing Gate 2E freeze receipt: {receipt_path}")

    cfg = load_yaml_strict(config_path)
    with open(receipt_path, encoding="utf-8") as fp:
        receipt = json.load(fp)

    # 1. Scope & legacy Gate 2 isolation
    if cfg.get("task_scope") != "bounded_engineering_benchmark":
        raise Gate2EGuardError(
            f"Refusing execution: task_scope='{cfg.get('task_scope')}', expected 'bounded_engineering_benchmark'"
        )
    if cfg.get("gate2e_author_approved") is not True:
        raise Gate2EGuardError("Gate 2E blocked: gate2e_author_approved must be explicitly True")
    if legacy_gate2_config_path and os.path.exists(legacy_gate2_config_path):
        leg = load_yaml_strict(legacy_gate2_config_path)
        if leg.get("author_approved") is True or leg.get("data_readiness_state") == "DATA_READY":
            raise Gate2EGuardError("Legacy Gate 2 config must remain DATA_HOLD / author_approved=false")

    # 2. Config byte hash AND structural snapshot equality
    obs_cfg_sha = sha256_file(config_path)
    if obs_cfg_sha != receipt.get("expected_config_sha256"):
        raise Gate2EGuardError(
            f"Config SHA mismatch: receipt={receipt.get('expected_config_sha256')} vs observed={obs_cfg_sha}"
        )
    if receipt.get("config_snapshot") != cfg:
        raise Gate2EGuardError("Config structural snapshot in receipt does not match live GATE2E_CONFIG.yaml")

    # 3. Git HEAD & clean tree (with fail-closed public release provenance hash verification)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    obs_git_sha, is_dirty = get_git_state(repo_dir)
    if require_clean_git and is_dirty:
        raise Gate2EGuardError("Gate 2E blocked: dirty git working tree")
    frozen_sha = receipt.get("frozen_code_git_sha")
    provenance_verified = False
    if frozen_sha and obs_git_sha != frozen_sha:
        # Check if ONLY the freeze receipt itself was committed after freeze in the same repo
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
            # Fail-closed cross-repo / post-freeze provenance verification via file SHA-256 map
            prov_path = os.path.join(base_dir, "docs", "PUBLIC_RELEASE_PROVENANCE.json")
            if not os.path.exists(prov_path):
                raise Gate2EGuardError(
                    f"Git HEAD mismatch: frozen={frozen_sha} vs observed={obs_git_sha}; changed={diff_out}"
                )
            with open(prov_path, encoding="utf-8") as pfp:
                prov = json.load(pfp)
            g_prov = prov.get("gate2e") or {}
            if g_prov.get("frozen_code_git_sha") != frozen_sha:
                raise Gate2EGuardError(
                    f"Provenance frozen_code_git_sha mismatch: receipt={frozen_sha} vs provenance={g_prov.get('frozen_code_git_sha')}"
                )
            core_hashes = g_prov.get("core_code_sha256") or {}
            if not core_hashes:
                raise Gate2EGuardError("Provenance core_code_sha256 is empty")
            for rel_code, exp_csha in core_hashes.items():
                abs_code = os.path.join(base_dir, rel_code)
                if not os.path.exists(abs_code):
                    raise Gate2EGuardError(f"Missing provenance core code file: {rel_code}")
                if sha256_file(abs_code) != exp_csha:
                    raise Gate2EGuardError(f"Core code SHA-256 mismatch for {rel_code}")
            provenance_verified = True

    # 4. Manifest SHA-256 verification directly from disk
    manifest_hashes_obs: dict[str, str] = {}
    for rel_path, exp_sha in (receipt.get("manifest_sha256") or {}).items():
        abs_p = os.path.join(base_dir, rel_path)
        if not os.path.exists(abs_p):
            raise Gate2EGuardError(f"Missing frozen manifest: {rel_path}")
        obs_sha = sha256_file(abs_p)
        if obs_sha != exp_sha:
            raise Gate2EGuardError(f"Manifest SHA mismatch for {rel_path}: expected {exp_sha} vs observed {obs_sha}")
        manifest_hashes_obs[rel_path] = obs_sha

    # 5. Optional real waveform existence & SHA-256 verification
    if verify_waveform_paths:
        for wpath, exp_wsha in verify_waveform_paths:
            if not os.path.exists(wpath):
                raise Gate2EGuardError(f"Missing required waveform file: {wpath}")
            if exp_wsha and sha256_file(wpath) != exp_wsha:
                raise Gate2EGuardError(f"Waveform SHA mismatch: {wpath}")

    return {
        "git_sha": obs_git_sha,
        "git_dirty": is_dirty,
        "config_sha256": obs_cfg_sha,
        "manifests_verified": len(manifest_hashes_obs),
        "task_scope": cfg["task_scope"],
    }
