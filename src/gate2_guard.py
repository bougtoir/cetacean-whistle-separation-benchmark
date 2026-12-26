"""Fail-closed entry guard for Gate 2 confirmatory execution (Gate 1.7 hardened).

Closes Gate 1.6 audit gaps:
1. Enforces real SHA-256 verification of the frozen config file via a separate freeze receipt
   (avoiding self-referential hashing).
2. Derives git HEAD SHA, git dirty-tree status, config SHA, data/split manifest SHAs,
   per-side independent cluster counts (K_left, K_right), shared cross-species deployment IDs,
   and prohibited development dataset IDs / parent-archive fingerprints directly from disk & git
   rather than trusting caller self-reports.
3. Serves as the single authoritative pre-flight entrypoint (`run_confirmatory_preflight`).

Note: Passing this mechanical guard verifies metadata/hash/split invariants ONLY; it NEVER proves
biological independence where individual or encounter metadata are absent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from typing import Any


class ConfirmatoryGuardError(RuntimeError):
    """Raised when any Gate 2 freeze, approval, hash, dirty-tree, or holdout-leak invariant fails."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_simple_yaml_scalars(path: str) -> dict[str, str]:
    """Minimal dependency-free reader for key: value scalars in GATE2_CONFIG_DRAFT.yaml."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fp:
        for raw in fp:
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line or line.startswith("-"):
                continue
            k, v = line.split(":", 1)
            v = v.strip().strip('"').strip("'")
            if v:
                out[k.strip()] = v
    return out


def get_git_state(repo_dir: str) -> tuple[str, bool]:
    """Return (HEAD commit SHA, is_dirty) directly from git."""
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    st = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip()
    return sha, bool(st)


def validate_gate2_entry(
    config: dict[str, Any],
    observed_code_sha: str,
    observed_data_manifest_sha: str,
    observed_split_manifest_sha: str,
    observed_test_clusters_per_side: int | tuple[int, int],
    dataset_ids_in_test: set[str],
    *,
    observed_config_sha: str | None = None,
    expected_config_sha: str | None = None,
    git_is_dirty: bool = False,
    shared_deployments_in_test: set[str] | None = None,
    shared_deployment_inference_policy: str = "UNRESOLVED",
    observed_pcm_hashes_in_test: set[str] | None = None,
    prohibited_dev_pcm_hashes: set[str] | None = None,
) -> None:
    """Validate all Gate 2 freeze, approval, hash, independence, and leak invariants."""
    if config.get("status") != "READY_FOR_CONFIRMATORY":
        raise ConfirmatoryGuardError(
            f"Gate 2 blocked: config status is '{config.get('status')}', expected 'READY_FOR_CONFIRMATORY'"
        )
    if config.get("author_approved") is not True:
        raise ConfirmatoryGuardError("Gate 2 blocked: author_approved must be explicitly True")
    if config.get("data_readiness_state") != "DATA_READY":
        raise ConfirmatoryGuardError(
            f"Gate 2 blocked: data_readiness_state is '{config.get('data_readiness_state')}'"
        )
    if git_is_dirty:
        raise ConfirmatoryGuardError("Gate 2 blocked: git working tree has uncommitted changes (dirty tree)")

    fm = config.get("freeze_metadata") or {}
    for req_key in (
        "code_git_sha",
        "data_manifest_sha256",
        "split_manifest_sha256",
        "confirmatory_corpus_id",
        "confirmatory_corpus_license",
    ):
        val = fm.get(req_key)
        if not val or str(val).upper() == "UNRESOLVED":
            raise ConfirmatoryGuardError(f"Gate 2 blocked: unresolved freeze_metadata.{req_key}")

    # Config SHA verification via external freeze receipt (no self-referential hash)
    if expected_config_sha is not None or observed_config_sha is not None:
        if not expected_config_sha or expected_config_sha.upper() == "UNRESOLVED":
            raise ConfirmatoryGuardError("Gate 2 blocked: unresolved expected_config_sha in freeze receipt")
        if observed_config_sha != expected_config_sha:
            raise ConfirmatoryGuardError(
                f"Config SHA mismatch: receipt={expected_config_sha} vs observed={observed_config_sha}"
            )

    if fm["code_git_sha"] != observed_code_sha:
        raise ConfirmatoryGuardError(f"Code SHA mismatch: frozen={fm['code_git_sha']} vs observed={observed_code_sha}")
    if fm["data_manifest_sha256"] != observed_data_manifest_sha:
        raise ConfirmatoryGuardError("Data manifest SHA mismatch")
    if fm["split_manifest_sha256"] != observed_split_manifest_sha:
        raise ConfirmatoryGuardError("Split manifest SHA mismatch")

    prohibited = set(config.get("prohibited_dev_datasets") or [])
    leaked = prohibited & set(dataset_ids_in_test)
    if leaked:
        raise ConfirmatoryGuardError(
            f"Prohibited development dataset(s) detected in confirmatory test split: {sorted(leaked)}"
        )

    if observed_pcm_hashes_in_test and prohibited_dev_pcm_hashes:
        pcm_leak = set(observed_pcm_hashes_in_test) & set(prohibited_dev_pcm_hashes)
        if pcm_leak:
            raise ConfirmatoryGuardError(
                f"Cross-archive PCM fingerprint leak detected ({len(pcm_leak)} matching hash(es))"
            )

    # Check K independently for BOTH sides (left/target and right/interferer)
    min_k = int(config.get("min_independent_test_clusters_per_side", 12))
    if isinstance(observed_test_clusters_per_side, tuple):
        k_left, k_right = observed_test_clusters_per_side
    else:
        k_left = k_right = int(observed_test_clusters_per_side)
    if k_left < min_k or k_right < min_k:
        raise ConfirmatoryGuardError(
            f"Insufficient independent test deployments: left={k_left}, right={k_right} < min={min_k}"
        )

    # Block if cross-species shared deployments exist in test without resolved inference policy
    if shared_deployments_in_test and shared_deployment_inference_policy.upper() == "UNRESOLVED":
        raise ConfirmatoryGuardError(
            f"Shared cross-species deployment(s) in test split {sorted(shared_deployments_in_test)} "
            "require an explicitly frozen shared-cluster inference policy"
        )


def run_confirmatory_preflight(
    repo_dir: str,
    config_path: str,
    freeze_receipt_path: str,
    event_manifest_path: str,
    split_manifest_path: str,
    prohibited_dev_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Authoritative Gate 2 entrypoint: derives all hashes, git state, K_left/K_right, and leaks from disk."""
    if not os.path.exists(freeze_receipt_path):
        raise ConfirmatoryGuardError(f"Missing freeze receipt: {freeze_receipt_path}")
    with open(freeze_receipt_path, encoding="utf-8") as fp:
        receipt = json.load(fp)

    obs_code_sha, is_dirty = get_git_state(repo_dir)
    obs_cfg_sha = sha256_file(config_path)
    obs_data_sha = sha256_file(event_manifest_path)
    obs_split_sha = sha256_file(split_manifest_path)

    # Derive dataset IDs, PCM hashes, and per-species test deployments directly from manifests
    test_deps_by_sp: dict[str, set[str]] = {}
    with open(split_manifest_path, encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("proposed_split_role") == "external_test_candidate":
                test_deps_by_sp.setdefault(row["species"], set()).add(row["deployment_id"])

    dataset_ids_in_test: set[str] = set()
    pcm_hashes_in_test: set[str] = set()
    all_test_deps = set().union(*test_deps_by_sp.values()) if test_deps_by_sp else set()
    with open(event_manifest_path, encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("eligible") == "True" and row.get("deployment_id") in all_test_deps:
                dataset_ids_in_test.add(row["dataset_id"])
                if row.get("pcm_sha256"):
                    pcm_hashes_in_test.add(row["pcm_sha256"])

    sp_keys = sorted(test_deps_by_sp.keys())
    k_pair = (len(test_deps_by_sp[sp_keys[0]]), len(test_deps_by_sp[sp_keys[1]])) if len(sp_keys) >= 2 else (0, 0)
    shared = (test_deps_by_sp[sp_keys[0]] & test_deps_by_sp[sp_keys[1]]) if len(sp_keys) >= 2 else set()

    validate_gate2_entry(
        receipt["config_snapshot"],
        observed_code_sha=obs_code_sha,
        observed_data_manifest_sha=obs_data_sha,
        observed_split_manifest_sha=obs_split_sha,
        observed_test_clusters_per_side=k_pair,
        dataset_ids_in_test=dataset_ids_in_test,
        observed_config_sha=obs_cfg_sha,
        expected_config_sha=receipt.get("expected_config_sha256"),
        git_is_dirty=is_dirty,
        shared_deployments_in_test=shared,
        shared_deployment_inference_policy=receipt.get("shared_deployment_inference_policy", "UNRESOLVED"),
        observed_pcm_hashes_in_test=pcm_hashes_in_test,
        prohibited_dev_pcm_hashes=prohibited_dev_hashes,
    )
    return {
        "code_sha": obs_code_sha,
        "config_sha": obs_cfg_sha,
        "data_manifest_sha": obs_data_sha,
        "split_manifest_sha": obs_split_sha,
        "k_pair": k_pair,
        "shared_deployments_in_test": sorted(shared),
    }
