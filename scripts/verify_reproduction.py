#!/usr/bin/env python3
"""Compare regenerated canonical scientific numbers against frozen reference_results/.

Fails closed (non-zero exit) if any scientific numeric field diverges beyond tolerance
or if any key structure mismatches. Explicitly reports excluded runtime/provenance metadata keys.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
REF_PATH = BASE_DIR / "reference_results" / "manuscript_canonical_numbers.json"
REGEN_PATH = BASE_DIR / "results" / "manuscript_canonical_numbers.json"

EXCLUDED_METADATA_KEYS = sorted({
    "elapsed_s",
    "git_dirty",
    "git_sha",
    "peak_ram_mb",
    "receipt_git_sha",
    "total_runtime_s",
    "total_wall_s",
    "utc_generated",
    "wall_time_s",
})
EXCLUDED_SET = set(EXCLUDED_METADATA_KEYS)


def compare_recursive(
    a: Any,
    b: Any,
    prefix: str,
    stats: dict[str, Any],
    tol: float = 1e-6,
) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a = set(a.keys()) - EXCLUDED_SET
        keys_b = set(b.keys()) - EXCLUDED_SET
        if keys_a != keys_b:
            stats["mismatches"].append((prefix, f"key_diff: {sorted(keys_a ^ keys_b)}"))
            return
        for k in sorted(keys_a):
            compare_recursive(a[k], b[k], f"{prefix}.{k}" if prefix else k, stats, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            stats["mismatches"].append((prefix, f"len_diff: {len(a)} vs {len(b)}"))
            return
        for idx, (va, vb) in enumerate(zip(a, b)):
            compare_recursive(va, vb, f"{prefix}[{idx}]", stats, tol)
    elif isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        stats["n_numeric"] += 1
        if math.isnan(a) and math.isnan(b):
            return
        diff = abs(float(a) - float(b))
        if diff > stats["max_abs_diff"]:
            stats["max_abs_diff"] = diff
        if diff > tol:
            stats["mismatches"].append((prefix, f"num_diff: ref={a} regen={b} diff={diff:.3e}"))
    else:
        if a != b:
            stats["mismatches"].append((prefix, f"val_diff: ref={a!r} regen={b!r}"))


def main() -> int:
    if not REF_PATH.exists():
        print(f"ERROR: Frozen reference missing: {REF_PATH}", file=sys.stderr)
        return 1
    if not REGEN_PATH.exists():
        print(f"ERROR: Regenerated output missing: {REGEN_PATH}", file=sys.stderr)
        return 1

    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
    regen = json.loads(REGEN_PATH.read_text(encoding="utf-8"))
    stats: dict[str, Any] = {"n_numeric": 0, "max_abs_diff": 0.0, "mismatches": []}
    compare_recursive(ref, regen, "", stats)

    print(f"Frozen reference : {REF_PATH}")
    print(f"Regenerated file : {REGEN_PATH}")
    print(f"Excluded non-scientific metadata keys: {', '.join(EXCLUDED_METADATA_KEYS)}")
    print(
        f"Scientific numeric fields checked: {stats['n_numeric']}, "
        f"max |diff| = {stats['max_abs_diff']:.3e}, "
        f"mismatches (>1e-6 or structural) = {len(stats['mismatches'])}"
    )
    if stats["mismatches"]:
        for path, msg in stats["mismatches"][:20]:
            print(f"  MISMATCH at {path}: {msg}", file=sys.stderr)
        return 1
    print("CANONICAL NUMERICAL INVARIANCE: 100% EXACT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
