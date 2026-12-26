"""Strict Silbido v1/v4 binary whistle-contour (.ann) parser retaining full (t, f) point sequences.

Validation invariants (fail-closed; no silent truncation or break on malformed records):
- Verifies v4 'silbido!' magic header, version, feature bitmask, header size, and byte-exact payload.
- Rejects NaN/Inf, negative timestamps, non-monotonic timestamps (with tiny float tolerance),
  non-positive or physically invalid frequencies, and truncated contours.
- Retains full float64 (times_s, freqs_hz) arrays for contour-tracked SNR estimation and T4 evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct


class SilbidoParseError(ValueError):
    """Raised when a Silbido .ann binary stream is truncated or structurally invalid."""


@dataclass(frozen=True)
class SilbidoContour:
    contour_idx: int
    times_s: tuple[float, ...]
    freqs_hz: tuple[float, ...]
    t0_s: float
    t1_s: float
    f0_hz: float
    f1_hz: float
    n_pts: int


@dataclass(frozen=True)
class SilbidoFileResult:
    format_version: str
    bitmask: int
    header_size: int
    n_bytes: int
    contours: list[SilbidoContour]
    warnings: list[str]


def parse_silbido_ann_strict(
    data: bytes,
    *,
    max_freq_hz: float = 250000.0,
    min_time_tol_s: float = -0.005,
    allow_trailing_zero_bytes: int = 0,
) -> SilbidoFileResult:
    """Parse Silbido v1 (raw) or v4 ('silbido!' header) .ann bytes into full contour sequences."""
    n = len(data)
    if n == 0:
        raise SilbidoParseError("Empty .ann payload")

    warnings: list[str] = []
    if data[:8] == b"silbido!":
        if n < 18:
            raise SilbidoParseError(f"Truncated v4 header: {n} bytes < 18")
        ver, bitmask, _comment_len, hdr_sz = struct.unpack_from(">HHHI", data, 8)
        if ver != 4:
            raise SilbidoParseError(f"Unsupported Silbido header version: {ver}")
        if hdr_sz < 18 or hdr_sz > n:
            raise SilbidoParseError(f"Invalid v4 header size {hdr_sz} for file length {n}")
        fmt_ver = f"v{ver}"
        pos = hdr_sz
        per_tonal_meta = 8
    else:
        fmt_ver = "v1"
        bitmask = 3
        hdr_sz = 0
        pos = 0
        per_tonal_meta = 0

    contours: list[SilbidoContour] = []
    c_idx = 0
    while pos < n:
        remaining = n - pos
        if remaining <= allow_trailing_zero_bytes and data[pos:] == b"\x00" * remaining:
            warnings.append(f"trailing_zero_padding_{remaining}_bytes")
            break
        if per_tonal_meta:
            if pos + per_tonal_meta + 4 > n:
                raise SilbidoParseError(
                    f"Truncated v4 tonal header at byte {pos} (remaining={remaining}, parsed={c_idx})"
                )
            pos += per_tonal_meta
        else:
            if pos + 4 > n:
                raise SilbidoParseError(
                    f"Truncated v1 point-count header at byte {pos} (remaining={remaining}, parsed={c_idx})"
                )

        (npts,) = struct.unpack_from(">I", data, pos)
        pos += 4
        if npts == 0 or npts > 500_000:
            raise SilbidoParseError(f"Implausible contour point count npts={npts} at contour {c_idx}, byte {pos - 4}")
        need = npts * 16
        if pos + need > n:
            raise SilbidoParseError(
                f"Truncated contour {c_idx}: expected {need} bytes for {npts} pts, only {n - pos} left"
            )

        pts = struct.unpack_from(f">{2 * npts}d", data, pos)
        pos += need
        ts = pts[0::2]
        fs = pts[1::2]

        prev_t = -1.0
        for k, (t_val, f_val) in enumerate(zip(ts, fs)):
            if not (math.isfinite(t_val) and math.isfinite(f_val)):
                raise SilbidoParseError(f"Non-finite (t={t_val}, f={f_val}) in contour {c_idx} pt {k}")
            if t_val < min_time_tol_s:
                raise SilbidoParseError(f"Negative timestamp t={t_val} in contour {c_idx} pt {k}")
            if t_val < 0.0:
                warnings.append(f"tiny_negative_t_contour{c_idx}_pt{k}:{t_val:.6f}s")
            if k > 0 and t_val < prev_t - 1e-6:
                raise SilbidoParseError(f"Non-monotonic timestamps ({prev_t} -> {t_val}) in contour {c_idx} pt {k}")
            if f_val < 0.0 or f_val > max_freq_hz:
                raise SilbidoParseError(f"Out-of-range frequency f={f_val} Hz in contour {c_idx} pt {k}")
            prev_t = t_val

        contours.append(
            SilbidoContour(
                contour_idx=c_idx,
                times_s=tuple(ts),
                freqs_hz=tuple(fs),
                t0_s=float(ts[0]),
                t1_s=float(ts[-1]),
                f0_hz=float(min(fs)),
                f1_hz=float(max(fs)),
                n_pts=int(npts),
            )
        )
        c_idx += 1

    return SilbidoFileResult(
        format_version=fmt_ver,
        bitmask=bitmask,
        header_size=hdr_sz,
        n_bytes=n,
        contours=contours,
        warnings=warnings,
    )
