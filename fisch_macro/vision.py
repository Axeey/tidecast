"""NumPy-vectorized, skin-agnostic vision detection for Fisch minigame (classic + custom dark/colored rods), shake, and cast meter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from .config import ColorSpec, VisionColors


@dataclass(frozen=True)
class BarDetection:
    """Detection result from a single minigame ROI frame."""

    active: bool
    fish_x: Optional[float]
    bar_left: Optional[float]
    bar_right: Optional[float]
    bar_center: Optional[float]
    bar_width: float
    track_coverage: float
    track_left: Optional[float] = None
    track_right: Optional[float] = None
    track_width: float = 0.0
    bar_ratio: float = 0.0
    band_rows: Optional[Tuple[int, int]] = None  # Locked (r0, r1) inside ROI for 120 FPS tracking


@dataclass(frozen=True)
class ShakeDetection:
    """Detection result from the Shake ROI."""

    found: bool
    rel_x: int = 0
    rel_y: int = 0
    pixel_count: int = 0
    newly_appeared: bool = False


def color_mask_bgr(frame_bgr: np.ndarray, spec: ColorSpec) -> np.ndarray:
    """Return 2D boolean mask where pixels match spec within per-channel tolerance."""
    target = np.array(spec.bgr, dtype=np.int16)
    diff = np.abs(frame_bgr.astype(np.int16) - target)
    return np.all(diff <= spec.tolerance, axis=2)


def _largest_1d_run(
    bool_1d: np.ndarray,
    min_len: int = 1,
    max_gap: int = 0,
) -> Optional[Tuple[int, int]]:
    """
    Find (start_idx, end_idx_inclusive) of the widest contiguous True run,
    optionally bridging narrow False gaps up to `max_gap` pixels (e.g., when
    the fish indicator line cuts straight through the catch bar).
    """
    active_idx = np.where(bool_1d)[0]
    if active_idx.size == 0:
        return None

    best_len = 0
    best_span: Optional[Tuple[int, int]] = None

    start = int(active_idx[0])
    prev = start
    for idx in active_idx[1:]:
        idx_int = int(idx)
        if idx_int - prev <= max_gap + 1:
            prev = idx_int
        else:
            span_len = prev - start + 1
            if span_len >= min_len and span_len > best_len:
                best_len = span_len
                best_span = (start, prev)
            start = idx_int
            prev = idx_int

    span_len = prev - start + 1
    if span_len >= min_len and span_len > best_len:
        best_span = (start, prev)

    return best_span


def _strongest_column_cluster(
    col_counts: np.ndarray,
    min_col_hits: float,
    max_gap: int = 2,
    max_span_width: Optional[int] = None,
) -> Optional[Tuple[int, int, float]]:
    """
    Group columns with count >= min_col_hits allowing tiny gaps, returning
    (left, right, weighted_center) of the cluster with the highest total weight.
    """
    active_cols = np.where(col_counts >= min_col_hits)[0]
    if active_cols.size == 0:
        return None

    best_score = -1.0
    best_span: Optional[Tuple[int, int, float]] = None

    def _consider(s: int, e: int) -> None:
        nonlocal best_score, best_span
        if max_span_width is not None and (e - s + 1) > max_span_width:
            return
        total, center = _score_span(col_counts, s, e)
        if total > best_score:
            best_score = total
            best_span = (s, e, center)

    start = int(active_cols[0])
    prev = start
    for idx in active_cols[1:]:
        idx_int = int(idx)
        if idx_int - prev <= max_gap + 1:
            prev = idx_int
        else:
            _consider(start, prev)
            start = idx_int
            prev = idx_int

    _consider(start, prev)
    return best_span


def _score_span(col_counts: np.ndarray, start: int, end: int) -> Tuple[float, float]:
    weights = col_counts[start : end + 1].astype(np.float64)
    total = float(np.sum(weights))
    xs = np.arange(start, end + 1, dtype=np.float64)
    center = float(np.sum(xs * weights) / total) if total > 0 else (start + end) / 2.0
    return total, center


def _locate_horizontal_bar_band(
    bar_mask: np.ndarray,
    track_mask: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """
    For tall/wide zero-calibration ROIs, automatically locate the vertical row band
    [r0, r1] containing the horizontal Fisch minigame rail + white catch bar.
    """
    height, _ = bar_mask.shape
    row_bar_frac = np.mean(bar_mask, axis=1)
    row_track_frac = np.mean(track_mask, axis=1)
    row_combined = np.mean(bar_mask | track_mask, axis=1)

    candidate_rows = (
        (row_bar_frac >= 0.025)
        & (row_bar_frac <= 0.72)
        & (row_combined >= 0.25)
    )
    if not np.any(candidate_rows):
        candidate_rows = (row_track_frac >= 0.35) & (row_bar_frac <= 0.72)
        if not np.any(candidate_rows):
            return None

    idx = np.where(candidate_rows)[0]
    best_score = -1.0
    best_band: Optional[Tuple[int, int]] = None
    max_band_h = max(36, int(round(height * 0.55)))

    start = int(idx[0])
    prev = start
    for r in idx[1:]:
        r_int = int(r)
        if r_int - prev <= 2:
            prev = r_int
        else:
            band_h = prev - start + 1
            if 3 <= band_h <= max_band_h:
                score = float(np.sum(row_bar_frac[start : prev + 1] * 2.0 + row_combined[start : prev + 1]))
                if score > best_score:
                    best_score = score
                    best_band = (start, prev)
            start = r_int
            prev = r_int

    band_h = prev - start + 1
    if 3 <= band_h <= max_band_h:
        score = float(np.sum(row_bar_frac[start : prev + 1] * 2.0 + row_combined[start : prev + 1]))
        if score > best_score:
            best_band = (start, prev)

    return best_band


def _detect_fish_contrast_fallback(
    band_bgr: np.ndarray,
    rail_cols: np.ndarray,
    bar_left: Optional[float] = None,
    bar_right: Optional[float] = None,
) -> Optional[float]:
    """
    Lighting-invariant fallback for detecting the narrow vertical fish indicator
    on classic bright-bar rods when weather/shaders shift its exact RGB.
    Masks out the catch bar's left/right transition edges so bar borders aren't
    mistaken for the fish needle.
    """
    band_h, width, _ = band_bgr.shape
    if width < 16 or not np.any(rail_cols):
        return None

    lum = (
        0.114 * band_bgr[:, :, 0].astype(np.float32)
        + 0.587 * band_bgr[:, :, 1].astype(np.float32)
        + 0.299 * band_bgr[:, :, 2].astype(np.float32)
    )
    dark_mask = lum <= 122.0
    col_dark_frac = np.mean(dark_mask, axis=0)
    col_lum = np.mean(lum, axis=0)

    pad = 6
    padded_lum = np.pad(col_lum, (pad, pad), mode="edge")
    neighbor_lum = 0.5 * (padded_lum[:width] + padded_lum[2 * pad :])
    contrast = neighbor_lum - col_lum

    # Also measure vertical edge sharpness so flat dark track patches get zero score
    gx = np.mean(np.abs(np.diff(lum, axis=1)), axis=0)
    gx_full = np.pad(gx, (0, 1), mode="edge")

    needle_score = np.where(
        rail_cols & (col_dark_frac >= 0.42) & ((contrast >= 20.0) | (gx_full >= 18.0)),
        np.maximum(contrast, gx_full) * col_dark_frac,
        0.0,
    )

    # Mask the 2 thin outer borders of the white catch bar to prevent edge lock
    for edge_x in (bar_left, bar_right):
        if edge_x is not None:
            ex = int(round(edge_x))
            needle_score[max(0, ex - 2) : min(width, ex + 3)] = 0.0

    max_fish_w = max(14, int(round(width * 0.045)))
    cluster = _strongest_column_cluster(
        needle_score,
        min_col_hits=12.0,
        max_gap=2,
        max_span_width=max_fish_w,
    )
    return cluster[2] if cluster is not None else None


def _count_interior_wall_clusters(
    wall_cols_1d: np.ndarray,
    min_sep: int = 16,
) -> int:
    """Count distinct vertical wall clusters inside a candidate rectangle (hotbars have >= 4)."""
    idx = np.where(wall_cols_1d)[0]
    if idx.size == 0:
        return 0
    clusters = 1
    last = int(idx[0])
    for x in idx[1:]:
        xi = int(x)
        if xi - last >= min_sep:
            clusters += 1
            last = xi
        else:
            last = xi
    return clusters


def _detect_custom_skin_bar(
    frame_bgr: np.ndarray,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
) -> Optional[BarDetection]:
    """
    Fast, skin-agnostic structural detector for custom-skinned Fisch rods whose catch bar
    is dark, black, colored, or textured (e.g., Black Fairy Rod, custom guitar/sword
    skins, dark/neon/gold event bars) rather than standard bright white.

    Runs in ~2–4 ms when row-band locked.
    """
    full_h, w, _ = frame_bgr.shape
    if full_h < 16 or w < 80:
        return None

    # When locked_band is known, slice strictly to the local bar + above-pointer strip (4x faster)
    y_off = 0
    local_locked: Optional[Tuple[int, int]] = None
    if locked_band is not None:
        lr0, lr1 = locked_band
        if 0 <= lr0 < lr1 < full_h and (lr1 - lr0) >= 8:
            above_pad = max(20, int(round((lr1 - lr0) * 0.75)))
            y_off = max(0, lr0 - above_pad)
            y_end = min(full_h, lr1 + 6)
            frame_bgr = frame_bgr[y_off:y_end]
            local_locked = (lr0 - y_off, lr1 - y_off)

    h = frame_bgr.shape[0]
    if h < 14:
        return None

    # Fast integer luminance (4x faster than float32)
    gray = (
        frame_bgr[:, :, 0].astype(np.int16)
        + (frame_bgr[:, :, 1].astype(np.int16) << 1)
        + frame_bgr[:, :, 2].astype(np.int16)
    ) >> 2

    gy = np.abs(np.diff(gray, axis=0))  # (h-1, w)
    gx_full = np.abs(np.diff(gray, axis=1))  # (h, w-1)

    gx_strong = (gx_full >= 15).astype(np.int32)
    gx_csum = np.zeros((h + 1, w - 1), dtype=np.int32)
    np.cumsum(gx_strong, axis=0, out=gx_csum[1:])
    gx_val_csum = np.zeros((h + 1, w - 1), dtype=np.int32)
    np.cumsum(gx_full.astype(np.int32), axis=0, out=gx_val_csum[1:])

    pair_candidates: list[Tuple[int, int]] = []
    if local_locked is not None:
        pair_candidates.append(local_locked)
    else:
        row_edge_frac = np.mean(gy >= 18, axis=1)
        raw_order = np.argsort(row_edge_frac)[::-1]
        cand_rows: list[int] = []
        for r in raw_order:
            ri = int(r)
            if row_edge_frac[ri] < 0.12:
                break
            if all(abs(ri - prev) >= 2 for prev in cand_rows):
                cand_rows.append(ri)
                if len(cand_rows) >= 18:
                    break
        if len(cand_rows) < 2:
            return None
        cand_rows.sort()

        min_bh = max(10, int(round(h * 0.06))) if h > 80 else max(8, int(round(h * 0.28)))
        max_bh = min(68, max(min_bh + 6, int(round(h * 0.85))))
        for i, r0 in enumerate(cand_rows):
            for r1 in cand_rows[i + 1 :]:
                dh = r1 - r0
                if dh < min_bh:
                    continue
                if dh > max_bh:
                    break
                pair_candidates.append((r0, r1))

    if not pair_candidates:
        return None

    # Precompute 3-row max horizontal edge masks for only referenced rows
    unique_rows = {r for pair in pair_candidates for r in pair}
    row_masks = {
        r: (np.max(gy[max(0, r - 1) : min(h - 1, r + 2), :], axis=0) >= 15)
        for r in unique_rows
    }

    min_bw = max(24, int(round(w * 0.06)))
    max_bw = int(round(w * 0.74))
    fish_gap = max(16, int(round(w * 0.045)))

    best_score = 0.0
    best_geom: Optional[Tuple[int, int, int, int, float]] = None

    for r0, r1 in pair_candidates:
        dh = r1 - r0
        inset = min(6, max(3, dh // 5))
        in_top = gray[min(h - 1, r0 + inset)]
        out_top = gray[max(0, r0 - 3)]
        in_bot = gray[max(0, r1 - inset)]
        out_bot = gray[min(h - 1, r1 + 3)]
        framed_top = row_masks[r0] & (
            ((np.abs(gray[r0] - in_top) >= 8) & (np.abs(gray[r0] - out_top) >= 8))
            | (np.abs(gray[min(h - 1, r0 + 1)] - in_top) >= 8)
        )
        framed_bot = row_masks[r1] & (
            ((np.abs(gray[r1] - in_bot) >= 8) & (np.abs(gray[r1] - out_bot) >= 8))
            | (np.abs(gray[min(h - 1, r1 + 1)] - in_bot) >= 16)
            | (np.abs(gray[max(0, r1 - 1)] - in_bot) >= 8)
        )
        raw_both = row_masks[r0] & row_masks[r1]

        y_lo = r0 + 2
        y_hi = max(y_lo + 1, r1 - 1)
        band_rows = y_hi - y_lo
        if band_rows < 6:
            continue

        for both_mask, bonus in ((framed_top & framed_bot, 1.6), (raw_both, 1.0)):
            run = _largest_1d_run(both_mask, min_len=min_bw, max_gap=fish_gap)
            if run is None:
                continue

            x0, x1 = run
            run_w = x1 - x0 + 1
            if run_w > max_bw or run_w < dh * 1.4:
                continue

            l_start = max(0, x0 - 4)
            l_end = min(w - 1, x0 + 5)
            r_start = max(0, x1 - 4)
            r_end = min(w - 1, x1 + 5)
            if l_end <= l_start or r_end <= r_start:
                continue

            l_hits = gx_csum[y_hi, l_start:l_end] - gx_csum[y_lo, l_start:l_end]
            r_hits = gx_csum[y_hi, r_start:r_end] - gx_csum[y_lo, r_start:r_end]
            l_wall = float(np.max(l_hits)) / float(band_rows)
            r_wall = float(np.max(r_hits)) / float(band_rows)
            if l_wall < 0.62 or r_wall < 0.62:
                continue

            l_vals = gx_val_csum[y_hi, l_start:l_end] - gx_val_csum[y_lo, l_start:l_end]
            r_vals = gx_val_csum[y_hi, r_start:r_end] - gx_val_csum[y_lo, r_start:r_end]
            lx = l_start + int(np.argmax(l_vals))
            rx = r_start + int(np.argmax(r_vals))
            if rx - lx + 1 < max(min_bw, int(dh * 1.4)):
                continue

            inner_both = both_mask[lx : rx + 1]
            fill = float(np.mean(inner_both))
            if fill < 0.65:
                continue

            if rx - lx > 20:
                int_hits = gx_csum[y_hi, lx + 7 : rx - 6] - gx_csum[y_lo, lx + 7 : rx - 6]
                int_walls = int_hits >= int(band_rows * 0.62)
                if _count_interior_wall_clusters(int_walls, min_sep=18) >= 3:
                    continue

            score = bonus * (l_wall + r_wall) * fill * float(np.sqrt(rx - lx + 1))
            if score > best_score:
                best_score = score
                best_geom = (r0, r1, lx, rx, fill)

    if best_geom is None:
        return None

    r0, r1, bar_l, bar_r, border_fill = best_geom
    bar_w = float(bar_r - bar_l + 1)
    bar_c = 0.5 * (bar_l + bar_r)

    # Scan outward along the dark horizontal rail from bar_l/bar_r to find true playable track ends
    inner_margin = int(round(w * 0.12))
    band_mid = gray[min(h - 1, r0 + 4) : max(r0 + 5, r1 - 3), :]
    col_dark_rail = np.mean(band_mid <= 105, axis=0) >= 0.45 if band_mid.size else np.ones(w, dtype=bool)

    tl_idx = bar_l
    gap_l = 0
    for x in range(bar_l - 1, max(inner_margin - 1, -1), -1):
        if col_dark_rail[x]:
            tl_idx = x
            gap_l = 0
        else:
            gap_l += 1
            if gap_l > 16:
                break

    tr_idx = bar_r
    gap_r = 0
    max_rx = min(w - 1, w - 1 - inner_margin)
    for x in range(bar_r + 1, max_rx + 1):
        if col_dark_rail[x]:
            tr_idx = x
            gap_r = 0
        else:
            gap_r += 1
            if gap_r > 16:
                break

    track_l = float(min(bar_l, tl_idx))
    track_r = float(max(bar_r, tr_idx))
    # Guard: if dark background extended less than bar_w * 1.15, use safe inner track bounds
    if (track_r - track_l + 1.0) < max(bar_w * 1.15, w * 0.45):
        track_l = float(min(bar_l, inner_margin))
        track_r = float(max(bar_r, max_rx))
    track_w = max(bar_w, track_r - track_l + 1.0)
    bar_ratio = max(0.0, min(1.0, bar_w / max(1.0, track_w)))

    y_lo = r0 + 2
    y_hi = max(y_lo + 1, r1 - 1)
    gx_col = (gx_val_csum[y_hi] - gx_val_csum[y_lo]).astype(np.float32) / float(max(1, y_hi - y_lo))

    above_h = max(14, int(round((r1 - r0) * 0.75)))
    above_r0 = max(0, r0 - above_h)
    above_r1 = max(above_r0, r0 - 2)
    above_gx: Optional[np.ndarray] = None
    if above_r1 - above_r0 >= 4:
        above_gx = (gx_val_csum[above_r1] - gx_val_csum[above_r0]).astype(np.float32) / float(above_r1 - above_r0)
        score_x = gx_col + np.where(gx_col >= 6.0, 0.50 * above_gx, 0.0)
    else:
        score_x = gx_col.copy()

    # Smart wall masking: mask empty catch-bar side walls, BUT if the fish dagger/pointer
    # is protruding directly above a wall (above_gx >= 14), keep it unmasked so tracking
    # never drops the fish when it crosses the left/right border of the bar!
    for wx in (bar_l, bar_r):
        has_protrusion = (
            above_gx is not None
            and float(np.max(above_gx[max(0, wx - 6) : min(w - 1, wx + 7)])) >= 14.0
        )
        if not has_protrusion:
            score_x[max(0, wx - 4) : min(w - 1, wx + 5)] = 0.0

    # Mask outside playable track bounds so decorative guitar tips/headstocks never hijack fish_x
    mask_l = max(0, int(round(track_l)) - 4)
    mask_r = min(w - 1, int(round(track_r)) + 4)
    score_x[:mask_l] = 0.0
    score_x[mask_r:] = 0.0

    kernel = np.ones(7, dtype=np.float32) / 7.0
    smoothed = np.convolve(score_x, kernel, mode="same")

    # Gentle temporal continuity preference when previous fish_x is known
    if prev_fish_x is not None and smoothed.size > 0:
        xs_arr = np.arange(smoothed.size, dtype=np.float32)
        dist = np.abs(xs_arr - float(prev_fish_x))
        prox_weight = np.where(dist <= 95.0, 1.25, 1.0)
        weighted = smoothed * prox_weight
        best_idx = int(np.argmax(weighted))
        peak_val = float(smoothed[best_idx])
    else:
        best_idx = int(np.argmax(smoothed)) if smoothed.size else 0
        peak_val = float(smoothed[best_idx]) if smoothed.size else 0.0

    fish_x: Optional[float] = float(best_idx) if peak_val >= 13.5 else None

    band_dark_frac = float(np.mean(gray[r0 : r1 + 1, mask_l : max(mask_l + 1, mask_r)] <= 110))
    if fish_x is None and (band_dark_frac < 0.35 or border_fill < 0.75):
        return None

    return BarDetection(
        active=True,
        fish_x=fish_x,
        bar_left=float(bar_l),
        bar_right=float(bar_r),
        bar_center=bar_c,
        bar_width=bar_w,
        track_coverage=max(border_fill, band_dark_frac),
        track_left=track_l,
        track_right=track_r,
        track_width=track_w,
        bar_ratio=bar_ratio,
        band_rows=(r0 + y_off, r1 + y_off),
    )


def detect_minigame_bar(
    frame_bgr: np.ndarray,
    colors: VisionColors,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
) -> BarDetection:
    """
    Universal Fisch minigame bar detector supporting:
      1. Classic bright/white catch bars (all standard rods + lighting shifts)
      2. Custom dark/colored/textured rod skins (Black Fairy Rod, guitar/sword skins, etc.)

    Optionally accepts `locked_band=(r0, r1)` from the previous active frame for ultra-fast
    120 FPS tracking with zero vertical drift.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 1 or frame_bgr.shape[1] < 4:
        return BarDetection(
            active=False,
            fish_x=None,
            bar_left=None,
            bar_right=None,
            bar_center=None,
            bar_width=0.0,
            track_coverage=0.0,
        )

    height, width, _ = frame_bgr.shape

    # --- Stage 1: Classic / Bright Catch Bar Path ---
    # When locked_band is already known, scan only those rows first (3x faster at 120 FPS!)
    detected_band: Optional[Tuple[int, int]] = None
    if locked_band is not None and 0 <= locked_band[0] < locked_band[1] < height:
        r0, r1 = locked_band
        band_bgr = frame_bgr[r0 : r1 + 1]
        detected_band = (r0, r1)
        cmin = np.min(band_bgr, axis=2)
        cmax = np.max(band_bgr, axis=2)
        sat = cmax.astype(np.int16) - cmin.astype(np.int16)
        bar_mask = color_mask_bgr(band_bgr, colors.catch_bar) | ((cmin >= 205) & (sat <= 42))
        track_mask = color_mask_bgr(band_bgr, colors.bar_track) | (
            (cmax <= 105) & (cmin >= 12) & (sat <= 45)
        )
    else:
        cmin = np.min(frame_bgr, axis=2)
        cmax = np.max(frame_bgr, axis=2)
        sat = cmax.astype(np.int16) - cmin.astype(np.int16)

        bar_mask_full = color_mask_bgr(frame_bgr, colors.catch_bar) | ((cmin >= 205) & (sat <= 42))
        track_mask_full = color_mask_bgr(frame_bgr, colors.bar_track) | (
            (cmax <= 105) & (cmin >= 12) & (sat <= 45)
        )

        band_bgr = frame_bgr
        bar_mask = bar_mask_full
        track_mask = track_mask_full
        if height > 36:
            band = _locate_horizontal_bar_band(bar_mask_full, track_mask_full)
            if band is not None:
                r0, r1 = band
                band_bgr = frame_bgr[r0 : r1 + 1]
                bar_mask = bar_mask_full[r0 : r1 + 1]
                track_mask = track_mask_full[r0 : r1 + 1]
                detected_band = (r0, r1)

    band_h = band_bgr.shape[0]
    min_vertical_hits = max(1, int(round(band_h * 0.20)))

    # 1. Catch bar detection (wide contiguous white horizontal block, bridging fish overlap gap)
    bar_col_counts = np.sum(bar_mask, axis=0)
    bar_cols = bar_col_counts >= min_vertical_hits
    min_bar_width = max(4, int(round(width * 0.03)))
    fish_gap_bridge = max(8, int(round(width * 0.032)))
    bar_run = _largest_1d_run(bar_cols, min_len=min_bar_width, max_gap=fish_gap_bridge)

    bar_left: Optional[float] = None
    bar_right: Optional[float] = None
    bar_center: Optional[float] = None
    bar_width = 0.0
    if bar_run is not None:
        cand_w = float(bar_run[1] - bar_run[0] + 1)
        if cand_w <= width * 0.78:
            bar_left = float(bar_run[0])
            bar_right = float(bar_run[1])
            bar_center = (bar_left + bar_right) * 0.5
            bar_width = cand_w

    # 2. Track presence & exact rail span check
    track_cols = np.sum(track_mask, axis=0) >= max(1, int(round(band_h * 0.15)))
    rail_cols = track_cols | bar_cols
    track_coverage = float(np.mean(rail_cols))

    track_left: Optional[float] = None
    track_right: Optional[float] = None
    track_width = 0.0
    rail_gap = max(12, int(round(width * 0.04)))
    min_rail_w = max(24, int(round(width * 0.25)))
    rail_run = _largest_1d_run(rail_cols, min_len=min_rail_w, max_gap=rail_gap)
    if rail_run is not None:
        track_left = float(rail_run[0])
        track_right = float(rail_run[1])
        track_width = float(rail_run[1] - rail_run[0] + 1)

    bar_ratio = 0.0
    if bar_width > 0.0:
        denom = track_width if track_width >= bar_width else float(width)
        bar_ratio = max(0.0, min(1.0, bar_width / max(1.0, denom)))

    # 3. Fish marker detection (only run classic color match when a bright catch bar is present,
    #    so dark custom-skin rails like Black Fairy Rod cleanly fall through to Stage 2!)
    fish_x: Optional[float] = None
    if bar_center is not None:
        fish_mask = color_mask_bgr(band_bgr, colors.fish_marker)
        # Filter out flat dark track regions where fish_marker and bar_track RGB overlap
        fish_col_counts = np.sum(fish_mask, axis=0)
        fish_min_hits = max(1, int(round(band_h * 0.25)))
        max_fish_w = max(18, int(round(width * 0.06)))
        fish_cluster = _strongest_column_cluster(
            fish_col_counts,
            min_col_hits=fish_min_hits,
            max_gap=2,
            max_span_width=max_fish_w,
        )
        if fish_cluster is not None:
            fish_x = fish_cluster[2]
        else:
            fish_x = _detect_fish_contrast_fallback(band_bgr, rail_cols, bar_left, bar_right)

        active = (fish_x is not None) or (track_coverage >= 0.35)
        if active:
            return BarDetection(
                active=True,
                fish_x=fish_x,
                bar_left=bar_left,
                bar_right=bar_right,
                bar_center=bar_center,
                bar_width=bar_width,
                track_coverage=track_coverage,
                track_left=track_left,
                track_right=track_right,
                track_width=track_width,
                bar_ratio=bar_ratio,
                band_rows=detected_band,
            )

    # --- Stage 2: Universal Custom-Skin Framed Bar + Vertical Fish Needle ---
    custom_det = _detect_custom_skin_bar(frame_bgr, locked_band=locked_band, prev_fish_x=prev_fish_x)
    if custom_det is not None:
        return custom_det

    # If locked_band failed (e.g., bar moved or window resized), retry full Stage 2 scan once
    if locked_band is not None:
        custom_det = _detect_custom_skin_bar(frame_bgr, locked_band=None, prev_fish_x=prev_fish_x)
        if custom_det is not None:
            return custom_det

    return BarDetection(
        active=False,
        fish_x=None,
        bar_left=None,
        bar_right=None,
        bar_center=None,
        bar_width=0.0,
        track_coverage=track_coverage,
        track_left=track_left,
        track_right=track_right,
        track_width=track_width,
        bar_ratio=0.0,
    )


def _shake_white_mask(frame_bgr: np.ndarray, shake_color: ColorSpec) -> np.ndarray:
    """Return 2D boolean mask matching calibrated shake_color or bright-neutral Shake button fills."""
    cmin = np.min(frame_bgr, axis=2)
    cmax = np.max(frame_bgr, axis=2)
    sat = cmax.astype(np.int16) - cmin.astype(np.int16)
    return color_mask_bgr(frame_bgr, shake_color) | ((cmin >= 205) & (sat <= 34))


def shake_spot_white_pixels(
    frame_bgr: np.ndarray,
    shake_color: ColorSpec,
    rel_x: int,
    rel_y: int,
    radius: int = 34,
) -> int:
    """Count bright Shake-colored pixels inside a local window around (rel_x, rel_y)."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 4:
        return 0
    h, w = frame_bgr.shape[:2]
    y0 = max(0, int(rel_y) - radius)
    y1 = min(h, int(rel_y) + radius + 1)
    x0 = max(0, int(rel_x) - radius)
    x1 = min(w, int(rel_x) + radius + 1)
    if y1 <= y0 or x1 <= x0:
        return 0
    patch = frame_bgr[y0:y1, x0:x1]
    return int(np.count_nonzero(_shake_white_mask(patch, shake_color)))


def detect_shake_button(
    frame_bgr: np.ndarray,
    shake_color: ColorSpec,
    min_blob_pixels: int = 18,
    grid_cell: int = 24,
    exclude_points: Optional[list[Tuple[int, int]]] = None,
    exclude_radius: int = 38,
    prev_frame_bgr: Optional[np.ndarray] = None,
) -> ShakeDetection:
    """
    Locate the Fisch Shake UI button inside the Shake ROI.
    Uses calibrated shake_color plus shaded/night bright-neutral fallback, masks out
    blacklisted static spots (e.g. white avatars/rocks that didn't disappear when clicked),
    rejects giant uniform sky/cloud sheets, prioritizes compact button blobs with dark
    interior text ('Shake'), and gives a strong priority boost to newly-appeared buttons
    when `prev_frame_bgr` is supplied.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 4:
        return ShakeDetection(found=False)

    h, w = frame_bgr.shape[:2]
    cmax = np.max(frame_bgr, axis=2)

    # Calibrated color OR crisp bright-neutral button fill (tolerates night/cave/aurora shading)
    mask = _shake_white_mask(frame_bgr, shake_color)

    # Optional temporal-delta mask: pixels that newly became Shake-white since the previous frame
    new_mask: Optional[np.ndarray] = None
    if prev_frame_bgr is not None and prev_frame_bgr.shape == frame_bgr.shape:
        prev_white = _shake_white_mask(prev_frame_bgr, shake_color)
        new_mask = mask & (~prev_white)

    # Mask out previously blacklisted static background spots (avatars, rocks, HUD icons)
    if exclude_points:
        r2 = exclude_radius * exclude_radius
        for ex, ey in exclude_points:
            y0e = max(0, ey - exclude_radius)
            y1e = min(h, ey + exclude_radius + 1)
            x0e = max(0, ex - exclude_radius)
            x1e = min(w, ex + exclude_radius + 1)
            if y1e <= y0e or x1e <= x0e:
                continue
            yy, xx = np.ogrid[y0e:y1e, x0e:x1e]
            circle = (yy - ey) ** 2 + (xx - ex) ** 2 <= r2
            mask[y0e:y1e, x0e:x1e] &= ~circle
            if new_mask is not None:
                new_mask[y0e:y1e, x0e:x1e] &= ~circle

    total_hits = int(np.count_nonzero(mask))
    if total_hits < min_blob_pixels:
        return ShakeDetection(found=False, pixel_count=total_hits)

    if total_hits > int(h * w * 0.45):
        return ShakeDetection(found=False, pixel_count=total_hits)

    dark_mask = cmax <= 145
    cell = max(8, min(grid_cell, h, w))
    gh = (h + cell - 1) // cell
    gw = (w + cell - 1) // cell
    cell_area = float(cell * cell)

    pad_h = gh * cell - h
    pad_w = gw * cell - w
    padded_w = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    padded_d = np.pad(dark_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    grid_white = padded_w.reshape(gh, cell, gw, cell).sum(axis=(1, 3))
    grid_dark = padded_d.reshape(gh, cell, gw, cell).sum(axis=(1, 3))
    grid_new = None
    if new_mask is not None:
        padded_n = np.pad(new_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
        grid_new = padded_n.reshape(gh, cell, gw, cell).sum(axis=(1, 3))

    cand_ys, cand_xs = np.where(grid_white >= max(6, min_blob_pixels // 3))
    if cand_ys.size == 0:
        return ShakeDetection(found=False, pixel_count=total_hits)

    best_score = -1.0
    best_cell: Optional[Tuple[int, int]] = None
    best_newly = False

    for gy_i, gx_i in zip(cand_ys.tolist(), cand_xs.tolist()):
        ny0, ny1 = max(0, gy_i - 2), min(gh, gy_i + 3)
        nx0, nx1 = max(0, gx_i - 2), min(gw, gx_i + 3)
        n_cells = (ny1 - ny0) * (nx1 - nx0)
        n_white = float(np.sum(grid_white[ny0:ny1, nx0:nx1]))
        n_dark = float(np.sum(grid_dark[ny0:ny1, nx0:nx1]))
        if n_cells >= 16:
            n_area = n_cells * cell_area
            # Reject huge uniform white clouds/sky/snow sheets
            if (n_white / n_area) > 0.62 and (n_dark / n_area) < 0.018:
                continue

        ly0, ly1 = max(0, gy_i - 1), min(gh, gy_i + 2)
        lx0, lx1 = max(0, gx_i - 1), min(gw, gx_i + 2)
        loc_white = float(np.sum(grid_white[ly0:ly1, lx0:lx1]))
        loc_dark = float(np.sum(grid_dark[ly0:ly1, lx0:lx1]))
        loc_area = max(1.0, float((ly1 - ly0) * (lx1 - lx0)) * cell_area)

        if loc_white < min_blob_pixels:
            continue

        # Measure compactness and interior contrast inside the 3x3 cell window
        wy0, wy1 = max(0, ly0 * cell), min(h, ly1 * cell)
        wx0, wx1 = max(0, lx0 * cell), min(w, lx1 * cell)
        sub_w = mask[wy0:wy1, wx0:wx1]
        sub_ys, sub_xs = np.where(sub_w)
        if sub_ys.size < min_blob_pixels:
            continue
        bw = int(sub_xs.max() - sub_xs.min()) + 1
        bh = int(sub_ys.max() - sub_ys.min()) + 1
        bbox_area = float(max(1, bw * bh))
        fill_density = float(sub_ys.size) / bbox_area
        aspect = float(bw) / float(max(1, bh))

        # Reject ultra-thin lines / scattered speckles (fill < 15% or extreme aspect)
        if fill_density < 0.15 or aspect > 8.0 or aspect < 0.20:
            continue

        # Prefer compact pill/circle button shapes with dark "Shake" letters inside the white bounding box
        in_y0, in_y1 = wy0 + int(sub_ys.min()), wy0 + int(sub_ys.max()) + 1
        in_x0, in_x1 = wx0 + int(sub_xs.min()), wx0 + int(sub_xs.max()) + 1
        interior_dark = int(np.count_nonzero(dark_mask[in_y0:in_y1, in_x0:in_x1]))
        interior_dark_frac = float(interior_dark) / bbox_area

        capped_white = min(loc_white, cell_area * 5.0)
        text_bonus = 3.0 if (0.02 <= interior_dark_frac <= 0.45) else (1.4 if (0.01 <= loc_dark / loc_area <= 0.45) else 0.8)
        shape_bonus = 1.35 if (0.65 <= aspect <= 4.5 and fill_density >= 0.35) else 1.0
        is_newly = False
        motion_bonus = 1.0
        if grid_new is not None:
            loc_new = float(np.sum(grid_new[ly0:ly1, lx0:lx1]))
            if loc_new >= max(10.0, loc_white * 0.35):
                motion_bonus = 2.6
                is_newly = True
        score = capped_white * text_bonus * shape_bonus * motion_bonus
        if score > best_score:
            best_score = score
            best_cell = (gy_i, gx_i)
            best_newly = is_newly

    if best_cell is None:
        return ShakeDetection(found=False, pixel_count=total_hits)

    best_gy, best_gx = best_cell
    y0 = max(0, (best_gy - 1) * cell)
    y1 = min(h, (best_gy + 2) * cell)
    x0 = max(0, (best_gx - 1) * cell)
    x1 = min(w, (best_gx + 2) * cell)

    local_mask = mask[y0:y1, x0:x1]
    local_count = int(np.count_nonzero(local_mask))
    if local_count < min_blob_pixels:
        return ShakeDetection(found=False, pixel_count=local_count)

    ys, xs = np.where(local_mask)
    # Use bounding-box center blended with centroid so clicks always land squarely inside the button
    cx = 0.5 * (float(xs.min() + xs.max()) * 0.5 + float(np.mean(xs)))
    cy = 0.5 * (float(ys.min() + ys.max()) * 0.5 + float(np.mean(ys)))
    rel_x = int(round(x0 + cx))
    rel_y = int(round(y0 + cy))
    return ShakeDetection(
        found=True,
        rel_x=rel_x,
        rel_y=rel_y,
        pixel_count=local_count,
        newly_appeared=best_newly,
    )


def detect_cast_fill(frame_bgr: np.ndarray, fill_color: ColorSpec) -> Optional[float]:
    """
    Measure vertical fill fraction [0.0, 1.0] of the cast power bar (bottom-to-top).
    Returns None if no fill pixels are detected.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 2:
        return None

    mask = color_mask_bgr(frame_bgr, fill_color)
    row_hits = np.sum(mask, axis=1) >= max(1, int(round(frame_bgr.shape[1] * 0.25)))
    active_rows = np.where(row_hits)[0]
    if active_rows.size == 0:
        return None

    top_row = int(active_rows[0])
    height = frame_bgr.shape[0]
    fill_ratio = float(height - top_row) / float(height)
    return max(0.0, min(1.0, fill_ratio))
