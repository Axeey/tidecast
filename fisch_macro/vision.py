"""NumPy-vectorized, universal multi-rod vision detection for Fisch minigame (classic, dark framed, colored/neon/gradient/custom skins), shake, and cast meter."""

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
    bar_style: str = ""  # "classic", "custom", "colored", or ""


@dataclass(frozen=True)
class ShakeDetection:
    """Detection result from the Shake ROI."""

    found: bool
    rel_x: int = 0
    rel_y: int = 0
    pixel_count: int = 0
    newly_appeared: bool = False
    has_text_contrast: bool = False
    preexisting_static: bool = False
    bbox_w: int = 0
    bbox_h: int = 0


def color_mask_bgr(frame_bgr: np.ndarray, spec: ColorSpec) -> np.ndarray:
    """Return 2D boolean mask where pixels match spec within per-channel tolerance."""
    tol = int(spec.tolerance)
    b_lo, b_hi = max(0, spec.b - tol), min(255, spec.b + tol)
    g_lo, g_hi = max(0, spec.g - tol), min(255, spec.g + tol)
    r_lo, r_hi = max(0, spec.r - tol), min(255, spec.r + tol)
    b = frame_bgr[:, :, 0]
    g = frame_bgr[:, :, 1]
    r = frame_bgr[:, :, 2]
    return (b >= b_lo) & (b <= b_hi) & (g >= g_lo) & (g <= g_hi) & (r >= r_lo) & (r <= r_hi)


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

    if active_idx.size == 1:
        return (int(active_idx[0]), int(active_idx[0])) if min_len <= 1 else None

    breaks = np.where(np.diff(active_idx) > (max_gap + 1))[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = active_idx[0]
    if breaks.size > 0:
        ends[:-1] = active_idx[breaks]
        starts[1:] = active_idx[breaks + 1]
    ends[-1] = active_idx[-1]

    lens = ends - starts + 1
    best_i = int(np.argmax(lens))
    if int(lens[best_i]) < min_len:
        return None
    return (int(starts[best_i]), int(ends[best_i]))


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

    breaks = np.where(np.diff(active_cols) > (max_gap + 1))[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = active_cols[0]
    if breaks.size > 0:
        ends[:-1] = active_cols[breaks]
        starts[1:] = active_cols[breaks + 1]
    ends[-1] = active_cols[-1]

    for s, e in zip(starts.tolist(), ends.tolist()):
        _consider(s, e)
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
        & (row_bar_frac <= 0.75)
        & (row_combined >= 0.25)
        & (row_track_frac >= 0.16)
    )
    if not np.any(candidate_rows):
        candidate_rows = (row_track_frac >= 0.35) & (row_bar_frac >= 0.02) & (row_bar_frac <= 0.75)
        if not np.any(candidate_rows):
            return None

    idx = np.where(candidate_rows)[0]
    best_score = -1.0
    best_band: Optional[Tuple[int, int]] = None
    min_band_h = 6 if height > 60 else 3
    max_band_h = min(72, max(36, int(round(height * 0.52))))

    breaks = np.where(np.diff(idx) > 2)[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = idx[0]
    if breaks.size > 0:
        ends[:-1] = idx[breaks]
        starts[1:] = idx[breaks + 1]
    ends[-1] = idx[-1]

    for start, prev in zip(starts.tolist(), ends.tolist()):
        band_h = prev - start + 1
        if min_band_h <= band_h <= max_band_h:
            score = float(
                np.sum(
                    row_bar_frac[start : prev + 1] * 2.0
                    + row_track_frac[start : prev + 1] * 1.2
                    + row_combined[start : prev + 1]
                )
            )
            if score > best_score:
                best_score = score
                best_band = (start, prev)

    return best_band


def _detect_fish_contrast_fallback(
    band_bgr: np.ndarray,
    rail_cols: np.ndarray,
    bar_left: Optional[float] = None,
    bar_right: Optional[float] = None,
    prev_fish_x: Optional[float] = None,
) -> Optional[float]:
    """
    Lighting-invariant fallback for detecting the narrow vertical fish indicator
    on classic bright-bar rods when weather/shaders shift its exact RGB.
    Masks out the catch bar's left/right transition edges so bar borders aren't
    mistaken for the fish needle.
    """
    _, width, _ = band_bgr.shape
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
    # Two-sided minimum neighbor luminance: a dark fish needle is darker than BOTH left and right
    # neighbors, eliminating the one-sided white-bar halo at bar_left-5 / bar_right+5!
    neighbor_lum = np.minimum(padded_lum[:width], padded_lum[2 * pad :])
    contrast = neighbor_lum - col_lum

    gx = np.mean(np.abs(np.diff(lum, axis=1)), axis=0)
    gx_full = np.pad(gx, (0, 1), mode="edge")

    # Mask bar transition borders before combining gx_full so white-bar walls never trigger gx_full
    for edge_x in (bar_left, bar_right):
        if edge_x is not None:
            ex = int(round(edge_x))
            gx_full[max(0, ex - 3) : min(width, ex + 4)] = 0.0

    needle_score = np.where(
        rail_cols & (col_dark_frac >= 0.42) & ((contrast >= 16.0) | (gx_full >= 18.0)),
        np.maximum(contrast, gx_full) * col_dark_frac,
        0.0,
    )

    for edge_x in (bar_left, bar_right):
        if edge_x is not None:
            ex = int(round(edge_x))
            needle_score[max(0, ex - 2) : min(width, ex + 3)] = 0.0

    if prev_fish_x is not None:
        xs_arr = np.arange(width, dtype=np.float32)
        dist = np.abs(xs_arr - float(prev_fish_x))
        needle_score = needle_score * np.where(dist <= 95.0, 1.25, 1.0)

    max_fish_w = max(14, int(round(width * 0.045)))
    cluster = _strongest_column_cluster(
        needle_score,
        min_col_hits=10.0,
        max_gap=2,
        max_span_width=max_fish_w,
    )
    return cluster[2] if cluster is not None else None


def _count_interior_wall_clusters(
    wall_cols_1d: np.ndarray,
    min_sep: int = 16,
) -> int:
    """Count distinct vertical wall clusters inside a candidate rectangle (hotbars have >= 3)."""
    idx = np.where(wall_cols_1d)[0]
    if idx.size == 0:
        return 0
    return 1 + int(np.count_nonzero(np.diff(idx) >= min_sep))


def _sliding_max_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Vectorized 1D sliding maximum over [i - radius .. i + radius] in O(W) without np.pad overhead."""
    n = arr.shape[0]
    if n == 0 or radius <= 0:
        return arr
    out = arr.copy()
    for d in range(1, min(radius, n - 1) + 1):
        np.maximum(out[d:], arr[:-d], out=out[d:])
        np.maximum(out[:-d], arr[d:], out=out[:-d])
    return out


def _is_hotbar_row_band(both_e: np.ndarray, dh: int, w: int) -> bool:
    """
    Detect repeated square-ish bordered boxes in the same row band (Roblox 3–10 slot hotbars).
    A single narrow catch bar (e.g. Tryhard 3%) has at most 1 box-sized segment, whereas a hotbar
    has >= 3 distinct bordered segments of width ~ [0.55*dh .. 1.70*dh] separated by gaps.
    """
    idx = np.where(both_e)[0]
    if idx.size < max(36, dh * 2):
        return False

    breaks = np.where(np.diff(idx) > 3)[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = idx[0]
    if breaks.size > 0:
        ends[:-1] = idx[breaks]
        starts[1:] = idx[breaks + 1]
    ends[-1] = idx[-1]

    lens = ends - starts + 1
    lo_box = max(16, int(round(dh * 0.55)))
    hi_box = min(int(round(w * 0.14)), max(lo_box + 8, int(round(dh * 1.70))))
    box_count = int(np.count_nonzero((lens >= lo_box) & (lens <= hi_box)))
    return box_count >= 3


def _find_wall_peaks(
    wall_frac: np.ndarray,
    wall_str: np.ndarray,
    min_frac: float = 0.38,
    min_str: float = 11.0,
    merge_gap: int = 6,
    max_peaks: int = 12,
) -> list[Tuple[int, float, float]]:
    """
    Cluster columns with strong vertical edges inside a candidate band, returning
    [(peak_x, best_frac, best_str), ...] sorted ascending by peak_x.
    """
    active = np.where((wall_frac >= min_frac) & (wall_str >= min_str))[0]
    if active.size == 0:
        return []

    breaks = np.where(np.diff(active) > merge_gap)[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    if breaks.size > 0:
        ends[:-1] = breaks + 1
        starts[1:] = breaks + 1
    ends[-1] = active.size

    peaks: list[Tuple[int, float, float]] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        cols = active[s:e]
        scores = wall_str[cols] * (0.5 + wall_frac[cols])
        bi = int(np.argmax(scores))
        px = int(cols[bi])
        peaks.append((px, float(np.max(wall_frac[cols])), float(wall_str[px])))

    if len(peaks) > max_peaks:
        peaks.sort(key=lambda item: item[1] * item[2], reverse=True)
        peaks = sorted(peaks[:max_peaks], key=lambda item: item[0])
    return peaks


def _max3(arr: np.ndarray) -> np.ndarray:
    """Fast SIMD max across last axis of a 3-channel array (15-18x faster than np.max(axis=-1))."""
    return np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])


def _min3(arr: np.ndarray) -> np.ndarray:
    """Fast SIMD min across last axis of a 3-channel array (15-18x faster than np.min(axis=-1))."""
    return np.minimum(np.minimum(arr[..., 0], arr[..., 1]), arr[..., 2])


def _max3_absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast SIMD max per-channel absolute difference across last axis of 3-channel int16/float32 arrays."""
    d = np.abs(a - b)
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])


def _detect_chromatic_bar_candidates(
    col_bgr: np.ndarray,
    col_gray: np.ndarray,
    w: int,
    min_bw: int,
    max_bw: int,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[list[Tuple[int, int, float]], np.ndarray]:
    """
    Fast O(W) detector for colored / neon / glowing / gradient / rainbow / pastel / gold / dimmed
    catch bars using pre-averaged 1D column BGR & luminance profiles.
    Returns ([(lx, rx, fill_frac), ...], distinct_col_mask).
    """
    if w < 40:
        return [], np.zeros(w, dtype=bool)

    cmax = _max3(col_bgr)
    cmin = _min3(col_bgr)
    col_sat = cmax - cmin

    if prev_track_bounds is not None:
        m_l = max(0, int(round(prev_track_bounds[0])))
        m_r = min(w, int(round(prev_track_bounds[1])) + 1)
    else:
        m_l = int(round(w * 0.10))
        m_r = max(m_l + 8, int(round(w * 0.90)))

    inner_gray = col_gray[m_l:m_r]
    inner_bgr = col_bgr[m_l:m_r]
    if inner_gray.size < 12:
        return [], np.zeros(w, dtype=bool)

    q25 = float(np.partition(inner_gray, inner_gray.size // 4)[inner_gray.size // 4])
    bg_sel = inner_gray <= (q25 + 12.0)
    bg_bgr = np.mean(inner_bgr[bg_sel], axis=0) if np.any(bg_sel) else np.mean(inner_bgr, axis=0)
    bg_sat = float(max(bg_bgr[0], bg_bgr[1], bg_bgr[2]) - min(bg_bgr[0], bg_bgr[1], bg_bgr[2]))
    bg_gray = float((bg_bgr[0] + 2.0 * bg_bgr[1] + bg_bgr[2]) * 0.25)

    col_dist = _max3_absdiff(col_bgr, bg_bgr)
    sat_mask = (col_sat >= max(46.0, bg_sat + 24.0)) & (col_dist >= 28.0) & (cmax >= 70.0)
    dist_mask = (col_dist >= 42.0) & (np.abs(col_gray - bg_gray) >= 24.0)

    valid_span = np.zeros(w, dtype=bool)
    valid_span[max(0, m_l - 8) : min(w, m_r + 8)] = True
    distinct_mask = (sat_mask | dist_mask) & valid_span

    fish_bridge = max(10, int(round(w * 0.032)))
    out: list[Tuple[int, int, float]] = []
    seen: set[Tuple[int, int]] = set()
    for mask in (sat_mask & valid_span, distinct_mask):
        run = _largest_1d_run(mask, min_len=min_bw, max_gap=fish_bridge)
        if run is None:
            continue
        x0, x1 = run
        bw = x1 - x0 + 1
        if bw > max_bw:
            continue
        fill = float(np.mean(mask[x0 : x1 + 1]))
        if fill < 0.62:
            continue
        key = (x0, x1)
        if key not in seen:
            seen.add(key)
            out.append((x0, x1, fill))
    return out, distinct_mask


def _detect_universal_bar(
    frame_bgr: np.ndarray,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
    prev_bar_center: Optional[float] = None,
    prev_bar_width: Optional[float] = None,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
    static_ignore_cols: Optional[np.ndarray] = None,
) -> Optional[BarDetection]:
    """
    Universal, skin-agnostic structural + chromatic detector supporting EVERY Fisch rod style:
      - Dark/black/charcoal framed custom skins (Black Fairy, Darkheart, Wingripper, Duskwire, etc.)
      - Colored/neon/glowing/gradient/rainbow/gold bars (Noiseform, Polaris, Astraeus, Tryhard,
        Sanguine, Fabulous, Pinion's Aria, Rainbow Cluster, Blade of Glorp, Gold Mastery, etc.)
      - Dimmed classic bars (e.g. Dreambreaker darkened screen phase)

    Uses wall-pair-first geometry with interior region-split & continuation rejection, single-wall
    occluded-wall reconstruction, SIMD RGB max-channel gradients, lazy locked slicing (~2–4 ms/frame),
    vertical shake jitter tolerance (±6px), progress-bar disambiguation, and above+below fish
    protrusion tracking.
    """
    full_h, w, _ = frame_bgr.shape
    if full_h < 16 or w < 80:
        return None

    y_off = 0
    local_locked: Optional[Tuple[int, int]] = None
    if locked_band is not None:
        lr0, lr1 = locked_band
        if 0 <= lr0 < lr1 < full_h and (lr1 - lr0) >= 8:
            locked_dh = lr1 - lr0
            above_pad = max(28, int(round(locked_dh * 0.85)))
            below_pad = max(26, int(round(locked_dh * 0.72)))
            y_off = max(0, lr0 - above_pad)
            y_end = min(full_h, lr1 + below_pad)
            frame_sub = frame_bgr[y_off:y_end]
            local_locked = (lr0 - y_off, lr1 - y_off)
        else:
            frame_sub = frame_bgr
    else:
        frame_sub = frame_bgr

    h = frame_sub.shape[0]
    if h < 14:
        return None

    b16 = frame_sub.astype(np.int16)

    # SIMD max per-channel RGB gradients detect colored/neon/rainbow borders even at equal luminance
    gy_rgb = _max3_absdiff(b16[1:], b16[:-1])
    gx_rgb = _max3_absdiff(b16[:, 1:], b16[:, :-1])

    gx_csum: Optional[np.ndarray] = None
    gx_val_csum: Optional[np.ndarray] = None
    gy_val_csum: Optional[np.ndarray] = None
    b16_csum: Optional[np.ndarray] = None

    def _ensure_csums() -> None:
        nonlocal gx_csum, gx_val_csum, gy_val_csum, b16_csum
        if gx_csum is not None:
            return
        gx_strong = (gx_rgb >= 14).astype(np.int32)
        gx_csum = np.zeros((h + 1, w - 1), dtype=np.int32)
        np.cumsum(gx_strong, axis=0, out=gx_csum[1:])
        gx_val_csum = np.zeros((h + 1, w - 1), dtype=np.int32)
        np.cumsum(gx_rgb.astype(np.int32), axis=0, out=gx_val_csum[1:])
        gy_val_csum = np.zeros((h, w), dtype=np.int32)
        np.cumsum(gy_rgb.astype(np.int32), axis=0, out=gy_val_csum[1:])
        b16_csum = np.zeros((h + 1, w, 3), dtype=np.int32)
        np.cumsum(b16.astype(np.int32), axis=0, out=b16_csum[1:])

    min_bw = max(14, int(round(w * 0.025)))
    max_bw = int(round(w * 0.78))

    prog_row_flags: Optional[np.ndarray] = None
    if local_locked is None and h > 90:
        row_ef_18 = np.mean(gy_rgb >= 18, axis=1)
        prog_row_flags = row_ef_18 >= 0.20

    primary_pairs: list[Tuple[int, int]] = []
    jitter_pairs: list[Tuple[int, int]] = []
    if local_locked is not None:
        lr0, lr1 = local_locked
        primary_pairs.append((lr0, lr1))
        for dy in (-1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6):
            nr0 = lr0 + dy
            nr1 = lr1 + dy
            if 2 <= nr0 and nr1 <= h - 3:
                jitter_pairs.append((nr0, nr1))
        for ddh in (-1, 1):
            nr1 = lr1 + ddh
            if 2 <= lr0 and nr1 <= h - 3 and (nr1 - lr0) >= 8:
                jitter_pairs.append((lr0, nr1))
    else:
        edge_hi = (gy_rgb >= 14).astype(np.int32)
        run_k = max(14, int(round(w * 0.024)))
        row_edge_frac = np.mean(edge_hi, axis=1)
        if w > run_k + 2:
            ec = np.zeros((h - 1, w + 1), dtype=np.int32)
            np.cumsum(edge_hi, axis=1, out=ec[:, 1:])
            row_max_local = np.max(ec[:, run_k:] - ec[:, :-run_k], axis=1).astype(np.float32) / float(run_k)
        else:
            row_max_local = row_edge_frac.astype(np.float32)

        row_rank_score = np.where(
            (row_max_local >= 0.62) & (row_edge_frac >= 0.022),
            row_max_local + 1.45 * np.minimum(row_edge_frac, 0.52),
            0.0,
        )
        raw_order = np.argsort(row_rank_score)[::-1]
        cand_rows: list[int] = []
        for r in raw_order:
            ri = int(r)
            if row_rank_score[ri] <= 0.0:
                break
            if all(abs(ri - prev) >= 2 for prev in cand_rows):
                cand_rows.append(ri)
                if len(cand_rows) >= 22:
                    break
        if len(cand_rows) < 2:
            return None
        cand_rows.sort()

        if h >= 120:
            min_bh = max(16, int(round(h * 0.075)))
        elif h > 80:
            min_bh = max(12, int(round(h * 0.06)))
        else:
            min_bh = max(8, int(round(h * 0.24)))
        max_bh = min(72, max(min_bh + 6, int(round(h * 0.85))))
        for i, r0 in enumerate(cand_rows):
            for r1 in cand_rows[i + 1 :]:
                dh = r1 - r0
                if dh < min_bh:
                    continue
                if dh > max_bh:
                    break
                primary_pairs.append((r0, r1))

    if not primary_pairs:
        return None
    if local_locked is None:
        _ensure_csums()

    row_mask_cache: dict[int, np.ndarray] = {}
    row_gx_cache: dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_row_mask(r: int) -> np.ndarray:
        cached = row_mask_cache.get(r)
        if cached is not None:
            return cached
        sl = gy_rgb[max(0, r - 1) : min(h - 1, r + 2), :]
        if sl.shape[0] == 3:
            m = np.maximum(np.maximum(sl[0], sl[1]), sl[2]) >= 12
        elif sl.shape[0] == 2:
            m = np.maximum(sl[0], sl[1]) >= 12
        else:
            m = sl[0] >= 12
        row_mask_cache[r] = m
        return m

    def _get_row_gx_csums(r: int) -> Tuple[np.ndarray, np.ndarray]:
        cached = row_gx_cache.get(r)
        if cached is not None:
            return cached
        lo = max(0, r - 1)
        hi = min(h, r + 2)
        sl = gx_rgb[lo:hi, :]
        n_rows = sl.shape[0]
        val_cs = np.zeros((n_rows, w), dtype=np.int32)
        np.cumsum(sl.astype(np.int32), axis=1, out=val_cs[:, 1:])
        hi_cs = np.zeros((n_rows, w), dtype=np.int32)
        np.cumsum((sl >= 16).astype(np.int32), axis=1, out=hi_cs[:, 1:])
        res = (val_cs, hi_cs)
        row_gx_cache[r] = res
        return res

    def _has_progress_bar_below(r1: int) -> bool:
        if prog_row_flags is None or (r1 + 52) >= h:
            return False
        sub = prog_row_flags[r1 + 14 : min(h - 1, r1 + 72)]
        hits = np.where(sub)[0]
        if hits.size < 2:
            return False
        span = int(hits[-1] - hits[0])
        return 6 <= span <= 36

    # Best candidate tuple + cached band stats for zero-duplicate fish tracking
    best_cand: Optional[Tuple[float, int, int, int, int, float, float, float, float, float, bool, bool]] = None
    best_band_stats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    max_wall_peaks = 12 if local_locked is not None else 10

    def _eval_pairs(pairs: list[Tuple[int, int]]) -> None:
        nonlocal best_cand, best_band_stats
        use_csums = gx_csum is not None
        for r0, r1 in pairs:
            dh = r1 - r0
            y_lo = r0 + 2
            y_hi = max(y_lo + 1, r1 - 1)
            band_rows = y_hi - y_lo
            if band_rows < 6:
                continue

            top_e = _get_row_mask(r0)
            bot_e = _get_row_mask(r1)
            both_e = top_e & bot_e
            if int(np.count_nonzero(both_e)) < min_bw // 2:
                continue

            if _is_hotbar_row_band(both_e, dh, w):
                continue

            inset = min(6, max(3, dh // 5))
            in_top_b = b16[min(h - 1, r0 + inset)]
            out_top_b = b16[max(0, r0 - 3)]
            in_bot_b = b16[max(0, r1 - inset)]
            out_bot_b = b16[min(h - 1, r1 + 3)]

            # SIMD ridge checks (15x faster than np.max(axis=1)!)
            r0p = min(h - 1, r0 + 1)
            r1m = max(0, r1 - 1)
            top_ridge = (
                (_max3_absdiff(b16[r0], in_top_b) >= 8) & (_max3_absdiff(b16[r0], out_top_b) >= 8)
            ) | (
                (_max3_absdiff(b16[r0p], in_top_b) >= 8) & (_max3_absdiff(b16[r0p], out_top_b) >= 8)
            )
            bot_ridge = (
                (_max3_absdiff(b16[r1], in_bot_b) >= 8) & (_max3_absdiff(b16[r1], out_bot_b) >= 8)
            ) | (
                (_max3_absdiff(b16[r1m], in_bot_b) >= 8) & (_max3_absdiff(b16[r1m], out_bot_b) >= 8)
            )
            ridge_e = (top_e & top_ridge) & (bot_e & bot_ridge)

            both_csum = np.empty(w + 1, dtype=np.int32)
            both_csum[0] = 0
            np.cumsum(both_e, out=both_csum[1:])
            top_csum = np.empty(w + 1, dtype=np.int32)
            top_csum[0] = 0
            np.cumsum(top_e, out=top_csum[1:])
            bot_csum = np.empty(w + 1, dtype=np.int32)
            bot_csum[0] = 0
            np.cumsum(bot_e, out=bot_csum[1:])
            ridge_csum = np.empty(w + 1, dtype=np.int32)
            ridge_csum[0] = 0
            np.cumsum(ridge_e, out=ridge_csum[1:])

            inv_br = 1.0 / float(band_rows)
            in_gy_lo = min(h - 2, r0 + max(3, dh // 6))
            in_gy_hi = max(in_gy_lo + 1, r1 - max(3, dh // 6))
            ab_h = min(24, max(12, int(round(dh * 0.62))))
            ab_r0 = max(0, r0 - ab_h)
            ab_r1 = max(ab_r0, r0 - 2)
            bl_h = min(22, max(12, int(round(dh * 0.55))))
            bl_r0 = min(h - 1, r1 + 2)
            bl_r1 = min(h, r1 + bl_h)

            if use_csums:
                wall_frac = (gx_csum[y_hi] - gx_csum[y_lo]).astype(np.float32) * inv_br
                wall_str = (gx_val_csum[y_hi] - gx_val_csum[y_lo]).astype(np.float32) * inv_br
                band_col_bgr = (b16_csum[y_hi] - b16_csum[y_lo]).astype(np.float32) * inv_br
                col_int_gy = (gy_val_csum[in_gy_hi] - gy_val_csum[in_gy_lo]).astype(np.float32) / float(
                    max(1, in_gy_hi - in_gy_lo)
                )
                ab_str = (
                    (gx_val_csum[ab_r1] - gx_val_csum[ab_r0]).astype(np.float32) / float(ab_r1 - ab_r0)
                    if ab_r1 - ab_r0 >= 4
                    else np.zeros(w - 1, dtype=np.float32)
                )
                bl_str = (
                    (gx_val_csum[bl_r1] - gx_val_csum[bl_r0]).astype(np.float32) / float(bl_r1 - bl_r0)
                    if bl_r1 - bl_r0 >= 4
                    else np.zeros(w - 1, dtype=np.float32)
                )
            else:
                gx_slice = gx_rgb[y_lo:y_hi]
                wall_frac = np.sum(gx_slice >= 14, axis=0, dtype=np.int32).astype(np.float32) * inv_br
                wall_str = np.sum(gx_slice, axis=0, dtype=np.int32).astype(np.float32) * inv_br
                band_col_bgr = np.sum(b16[y_lo:y_hi], axis=0, dtype=np.int32).astype(np.float32) * inv_br
                col_int_gy = np.sum(gy_rgb[in_gy_lo:in_gy_hi], axis=0, dtype=np.int32).astype(np.float32) / float(
                    max(1, in_gy_hi - in_gy_lo)
                )
                ab_str = (
                    np.sum(gx_rgb[ab_r0:ab_r1], axis=0, dtype=np.int32).astype(np.float32) / float(ab_r1 - ab_r0)
                    if ab_r1 - ab_r0 >= 4
                    else np.zeros(w - 1, dtype=np.float32)
                )
                bl_str = (
                    np.sum(gx_rgb[bl_r0:bl_r1], axis=0, dtype=np.int32).astype(np.float32) / float(bl_r1 - bl_r0)
                    if bl_r1 - bl_r0 >= 4
                    else np.zeros(w - 1, dtype=np.float32)
                )

            band_col_gray = (
                band_col_bgr[:, 0] + 2.0 * band_col_bgr[:, 1] + band_col_bgr[:, 2]
            ) * 0.25
            bgr_xcsum = np.zeros((w + 1, 3), dtype=np.float32)
            np.cumsum(band_col_bgr, axis=0, out=bgr_xcsum[1:])
            int_gy_xcsum = np.zeros(w + 1, dtype=np.float32)
            np.cumsum(col_int_gy, out=int_gy_xcsum[1:])
            gx_xcsum = np.zeros(w, dtype=np.float32)
            np.cumsum(wall_str, out=gx_xcsum[1:])

            wall_frac_m3 = _sliding_max_1d(wall_frac, 3)
            protr_max_4 = _sliding_max_1d(np.maximum(ab_str, bl_str), 4)
            protr_max_8 = _sliding_max_1d(protr_max_4, 4)

            walls = _find_wall_peaks(
                wall_frac, wall_str, min_frac=0.38, min_str=11.0, merge_gap=6, max_peaks=max_wall_peaks
            )
            chrom_runs, distinct_mask = _detect_chromatic_bar_candidates(
                band_col_bgr, band_col_gray, w, min_bw, max_bw, prev_track_bounds
            )
            dist_csum = np.empty(w + 1, dtype=np.int32)
            dist_csum[0] = 0
            np.cumsum(distinct_mask, out=dist_csum[1:])

            cand_pairs: list[Tuple[int, int, str, float]] = []
            seen_pairs: set[Tuple[int, int]] = set()

            def _add_pair(lx_: int, rx_: int, tag: str, cfill: float = 0.0) -> None:
                if lx_ < 0 or rx_ >= w - 1 or rx_ <= lx_:
                    return
                bw_ = rx_ - lx_ + 1
                if bw_ < min_bw or bw_ > max_bw:
                    return
                key = (lx_, rx_)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    cand_pairs.append((lx_, rx_, tag, cfill))

            for i in range(len(walls)):
                wi = walls[i][0]
                for j in range(i + 1, len(walls)):
                    wj = walls[j][0]
                    bw_ = wj - wi + 1
                    if bw_ < min_bw:
                        continue
                    if bw_ > max_bw:
                        break
                    _add_pair(wi, wj, "dual", 0.0)

            if prev_bar_width is not None and min_bw <= prev_bar_width <= max_bw:
                pw = int(round(prev_bar_width))
                for wx, wf, _ in walls:
                    if wf >= 0.45:
                        _add_pair(wx, wx + pw - 1, "single", 0.0)
                        _add_pair(wx - pw + 1, wx, "single", 0.0)
                if prev_bar_center is not None:
                    pl = int(round(prev_bar_center - pw * 0.5))
                    pr = pl + pw - 1
                    _add_pair(pl, pr, "prev", 0.0)

            wall_xs = [item[0] for item in walls]
            for cx0, cx1, cfill in chrom_runs:
                sl, sr = cx0, cx1
                for wx in wall_xs:
                    if abs(wx - cx0) <= 6:
                        sl = wx
                        break
                for wx in wall_xs:
                    if abs(wx - cx1) <= 6:
                        sr = wx
                        break
                _add_pair(sl, sr, "chrom", cfill)

            if not cand_pairs:
                continue

            has_prog = _has_progress_bar_below(r1)
            strong_wall_xs = [wx for wx, wf, _ in walls if wf >= 0.48]
            hi_wall_xs = [wx for wx, wf, _ in walls if wf >= 0.58]

            # Reject icons sitting inside a row of >=3 Roblox hotbar boxes (full or bottom-clipped):
            # the enclosing hotbar slot walls continue solidly above r0 or below r1 with no progress bar below.
            if local_locked is None and not has_prog and h > 80:
                strict_ws = [wx for wx, wf, ws in walls if wf >= 0.80 and ws >= 20.0]
                if len(strict_ws) >= 6:
                    ab_slice = gx_rgb[max(0, r0 - 6) : max(1, r0 - 1)] if r0 >= 4 else None
                    bl_slice = gx_rgb[min(h, r1 + 2) : min(h, r1 + 7)] if (r1 + 4) < h else None
                    cont_ab = 0
                    cont_bl = 0
                    for wx in strict_ws:
                        c0 = max(0, wx - 1)
                        c1 = min(w - 1, wx + 2)
                        if ab_slice is not None and ab_slice.shape[0] >= 3:
                            if float(np.mean(np.max(ab_slice[:, c0:c1], axis=1) >= 14)) >= 0.60:
                                cont_ab += 1
                        if bl_slice is not None and bl_slice.shape[0] >= 3:
                            if float(np.mean(np.max(bl_slice[:, c0:c1], axis=1) >= 14)) >= 0.60:
                                cont_bl += 1
                    if cont_ab >= 6 or cont_bl >= 6:
                        continue

            if h > 80:
                if dh <= 15:
                    height_factor = 0.30
                elif dh <= 18:
                    height_factor = 0.56
                else:
                    height_factor = 1.0
            else:
                height_factor = 1.0
            prog_bonus = 1.55 if has_prog else 1.0
            width_cap = 140
            top_gx_val_cs, top_gx_hi_cs = _get_row_gx_csums(r0)
            bot_gx_val_cs, bot_gx_hi_cs = _get_row_gx_csums(r1)

            for lx, rx, tag, cfill in cand_pairs:
                bw = rx - lx + 1
                if bw < max(14, int(round(dh * 0.72))):
                    continue

                l_w = float(wall_frac_m3[lx])
                r_w = float(wall_frac_m3[rx])
                min_w = l_w if l_w < r_w else r_w
                max_w = r_w if l_w < r_w else l_w

                inv_bw = 1.0 / float(bw)
                both_fill = float(both_csum[rx + 1] - both_csum[lx]) * inv_bw
                ridge_fill = float(ridge_csum[rx + 1] - ridge_csum[lx]) * inv_bw
                top_fill = float(top_csum[rx + 1] - top_csum[lx]) * inv_bw
                bot_fill = float(bot_csum[rx + 1] - bot_csum[lx]) * inv_bw
                dist_fill = float(dist_csum[rx + 1] - dist_csum[lx]) * inv_bw
                eff_cfill = cfill if cfill > dist_fill else dist_fill

                if bw > 22 and hi_wall_xs:
                    int_cnt = 0
                    last_ix = -999
                    lo_ix = lx + 7
                    hi_ix = rx - 6
                    for wx in hi_wall_xs:
                        if wx < lo_ix:
                            continue
                        if wx > hi_ix:
                            break
                        if int_cnt == 0 or (wx - last_ix) >= 16:
                            int_cnt += 1
                            last_ix = wx
                            if int_cnt >= 3:
                                break
                    if int_cnt >= 3:
                        continue

                min_both_req = 0.44 if bw < 72 else 0.52
                if tag == "dual":
                    if min_w < 0.42:
                        continue
                    if both_fill < min_both_req and not (
                        top_fill >= 0.65 and bot_fill >= 0.65 and both_fill >= 0.40
                    ):
                        continue
                elif tag == "single":
                    if max_w < 0.55 or both_fill < 0.52:
                        continue
                    weak_x = lx if l_w < r_w else rx
                    if min_w < 0.25 and float(protr_max_8[weak_x]) < 12.0 and ridge_fill < 0.55:
                        continue
                elif tag == "prev":
                    if max_w < 0.35 or (both_fill < 0.50 and ridge_fill < 0.45):
                        continue
                else:  # "chrom"
                    if eff_cfill < 0.62 or max_w < 0.38:
                        continue
                    if both_fill < 0.36 and not (top_fill >= 0.58 and bot_fill >= 0.58):
                        continue
                    if min_w < 0.18 and eff_cfill < 0.85:
                        continue

                # Reject boxes whose top or bottom "border" is actually fragmented floating text
                # (e.g. "Makes fish 50% bigger...", "You just caught...", "Press (G) To Open").
                # Solid horizontal bar borders have tiny horizontal gradient gx along r0/r1 even
                # on rainbow gradients or when a fish indicator crosses the border.
                bx_a = min(w - 2, lx + 2)
                bx_b = max(bx_a + 1, min(w - 1, rx - 1))
                b_len = float(bx_b - bx_a)
                if b_len >= 12.0:
                    inv_bl = 1.0 / b_len
                    top_min_gx = float(np.min(top_gx_val_cs[:, bx_b] - top_gx_val_cs[:, bx_a])) * inv_bl
                    top_min_hi = int(np.min(top_gx_hi_cs[:, bx_b] - top_gx_hi_cs[:, bx_a]))
                    if top_min_gx >= 8.5 and max(0, top_min_hi - 5) * inv_bl >= 0.10:
                        continue
                    bot_min_gx = float(np.min(bot_gx_val_cs[:, bx_b] - bot_gx_val_cs[:, bx_a])) * inv_bl
                    bot_min_hi = int(np.min(bot_gx_hi_cs[:, bx_b] - bot_gx_hi_cs[:, bx_a]))
                    if bot_min_gx >= 8.5 and max(0, bot_min_hi - 5) * inv_bl >= 0.10:
                        continue

                bar_c = 0.5 * (lx + rx)
                in_a = lx + 2
                in_b = rx - 1 if rx - 1 > in_a else in_a + 1
                in_bgr = (bgr_xcsum[in_b] - bgr_xcsum[in_a]) / float(in_b - in_a)
                ib0, ib1, ib2 = float(in_bgr[0]), float(in_bgr[1]), float(in_bgr[2])
                in_sat = max(ib0, ib1, ib2) - min(ib0, ib1, ib2)
                int_gy_in = float(int_gy_xcsum[in_b] - int_gy_xcsum[in_a]) / float(in_b - in_a)
                gx_a = min(w - 2, lx + 3)
                gx_b = max(gx_a + 1, min(w - 1, rx - 2))
                int_gx_in = float(gx_xcsum[gx_b] - gx_xcsum[gx_a]) / float(gx_b - gx_a)

                # Reject 2D pixelated UI text, catch banners, sunburst rays, and hotbar item clutter
                # (real catch bars — even with fish dagger/center emblem/rainbow gradient — have clean interiors!)
                if int_gy_in >= 9.0 and int_gx_in >= 9.0:
                    continue

                split_penalty = 1.0
                if bw > 44:
                    matches_prev_w = (
                        prev_bar_width is not None
                        and prev_bar_width > 10.0
                        and abs(bw - prev_bar_width) / prev_bar_width <= 0.16
                    )
                    if not matches_prev_w:
                        for wx in strong_wall_xs:
                            if wx <= lx + 16 or wx >= rx - 16:
                                continue
                            la = max(lx + 2, wx - 28)
                            lb_ = wx - 11
                            ra = wx + 12
                            rb = min(rx - 1, wx + 29)
                            if (lb_ - la) < 5 or (rb - ra) < 5:
                                continue
                            l_rgb = (bgr_xcsum[lb_] - bgr_xcsum[la]) / float(lb_ - la)
                            r_rgb = (bgr_xcsum[rb] - bgr_xcsum[ra]) / float(rb - ra)
                            rgb_step = max(
                                abs(float(l_rgb[0] - r_rgb[0])),
                                abs(float(l_rgb[1] - r_rgb[1])),
                                abs(float(l_rgb[2] - r_rgb[2])),
                            )
                            l_rdg = float(ridge_csum[lb_] - ridge_csum[la]) / float(lb_ - la)
                            r_rdg = float(ridge_csum[rb] - ridge_csum[ra]) / float(rb - ra)
                            l_dst = float(dist_csum[lb_] - dist_csum[la]) / float(lb_ - la)
                            r_dst = float(dist_csum[rb] - dist_csum[ra]) / float(rb - ra)
                            if (
                                rgb_step >= 48.0
                                or abs(l_rdg - r_rdg) >= 0.42
                                or abs(l_dst - r_dst) >= 0.50
                            ):
                                split_penalty *= 0.16
                                break

                l_protr = float(protr_max_4[lx])
                r_protr = float(protr_max_4[rx])

                # Continuation penalty (applies to ALL tags so a poisoned prev_bar_width cannot stay stuck
                # on a half-bar split by a center cross emblem or fish dagger!). Checks both near window
                # and far window (jumping cleanly past a ~24px cross/dagger).
                cont_penalty = 1.0
                if lx >= 26:
                    ca, cb = lx - 24, lx - 10
                    c_dst = float(dist_csum[cb] - dist_csum[ca]) / float(cb - ca)
                    c_rdg = float(ridge_csum[cb] - ridge_csum[ca]) / float(cb - ca)
                    near_hit = (eff_cfill >= 0.65 and c_dst >= 0.72) or (ridge_fill >= 0.65 and c_rdg >= 0.72)
                    far_hit = False
                    if not near_hit and lx >= 62:
                        fa, fb = lx - 58, lx - 22
                        f_both = float(both_csum[fb] - both_csum[fa]) / float(fb - fa)
                        f_rdg = float(ridge_csum[fb] - ridge_csum[fa]) / float(fb - fa)
                        f_dst = float(dist_csum[fb] - dist_csum[fa]) / float(fb - fa)
                        f_gy = float(int_gy_xcsum[fb] - int_gy_xcsum[fa]) / float(fb - fa)
                        f_rgb = (bgr_xcsum[fb] - bgr_xcsum[fa]) / float(fb - fa)
                        f_rgb_diff = max(
                            abs(ib0 - float(f_rgb[0])),
                            abs(ib1 - float(f_rgb[1])),
                            abs(ib2 - float(f_rgb[2])),
                        )
                        if (
                            f_both >= 0.72
                            and f_rgb_diff <= 18.0
                            and abs(f_gy - int_gy_in) <= 4.5
                            and (f_rdg >= 0.45 or l_protr >= 12.0 or (eff_cfill >= 0.65 and f_dst >= 0.72))
                        ):
                            far_hit = True
                    if near_hit or far_hit:
                        cont_penalty *= 0.14 if far_hit else 0.25

                if rx <= w - 27:
                    ca, cb = rx + 11, rx + 25
                    c_dst = float(dist_csum[cb] - dist_csum[ca]) / float(cb - ca)
                    c_rdg = float(ridge_csum[cb] - ridge_csum[ca]) / float(cb - ca)
                    near_hit = (eff_cfill >= 0.65 and c_dst >= 0.72) or (ridge_fill >= 0.65 and c_rdg >= 0.72)
                    far_hit = False
                    if not near_hit and rx <= w - 63:
                        fa, fb = rx + 22, rx + 58
                        f_both = float(both_csum[fb] - both_csum[fa]) / float(fb - fa)
                        f_rdg = float(ridge_csum[fb] - ridge_csum[fa]) / float(fb - fa)
                        f_dst = float(dist_csum[fb] - dist_csum[fa]) / float(fb - fa)
                        f_gy = float(int_gy_xcsum[fb] - int_gy_xcsum[fa]) / float(fb - fa)
                        f_rgb = (bgr_xcsum[fb] - bgr_xcsum[fa]) / float(fb - fa)
                        f_rgb_diff = max(
                            abs(ib0 - float(f_rgb[0])),
                            abs(ib1 - float(f_rgb[1])),
                            abs(ib2 - float(f_rgb[2])),
                        )
                        if (
                            f_both >= 0.72
                            and f_rgb_diff <= 18.0
                            and abs(f_gy - int_gy_in) <= 4.5
                            and (f_rdg >= 0.45 or r_protr >= 12.0 or (eff_cfill >= 0.65 and f_dst >= 0.72))
                        ):
                            far_hit = True
                    if near_hit or far_hit:
                        cont_penalty *= 0.14 if far_hit else 0.25

                out_s0 = 0.0
                out_s1 = 0.0
                out_s2 = 0.0
                out_cnt = 0
                out_gy_sum = 0.0
                if lx >= 16:
                    oa, ob = max(0, lx - 72), max(1, lx - 8)
                    if ob > oa:
                        d_bgr = bgr_xcsum[ob] - bgr_xcsum[oa]
                        out_s0 += float(d_bgr[0])
                        out_s1 += float(d_bgr[1])
                        out_s2 += float(d_bgr[2])
                        out_gy_sum += float(int_gy_xcsum[ob] - int_gy_xcsum[oa])
                        out_cnt += ob - oa
                if rx <= w - 17:
                    oa, ob = min(w - 1, rx + 9), min(w, rx + 73)
                    if ob > oa:
                        d_bgr = bgr_xcsum[ob] - bgr_xcsum[oa]
                        out_s0 += float(d_bgr[0])
                        out_s1 += float(d_bgr[1])
                        out_s2 += float(d_bgr[2])
                        out_gy_sum += float(int_gy_xcsum[ob] - int_gy_xcsum[oa])
                        out_cnt += ob - oa
                if out_cnt > 0:
                    inv_oc = 1.0 / float(out_cnt)
                    rgb_contrast = max(
                        abs(ib0 - out_s0 * inv_oc),
                        abs(ib1 - out_s1 * inv_oc),
                        abs(ib2 - out_s2 * inv_oc),
                    )
                    int_gy_out = out_gy_sum * inv_oc
                else:
                    rgb_contrast = 0.0
                    int_gy_out = 0.0

                smooth_bonus = 1.28 if (int_gy_out >= int_gy_in + 4.5 and int_gy_in <= 10.0) else 1.0

                if ridge_fill < 0.25 and rgb_contrast < 18.0 and smooth_bonus <= 1.0 and eff_cfill < 0.62:
                    continue

                # A real catch bar terminates at r0/r1 (at most ONE wall can have a fish crossing it).
                # If BOTH walls continue strongly outside [r0..r1], this is a tall avatar/pillar sliced by a belt!
                if local_locked is None and l_protr >= 26.0 and r_protr >= 26.0:
                    continue
                bounded_bonus = 1.0
                if l_protr < 16.0 and r_protr < 16.0:
                    bounded_bonus = 1.15
                elif l_protr > 28.0 and r_protr > 28.0 and tag == "dual":
                    bounded_bonus = 0.78

                border_quality = max(both_fill, 0.5 * (top_fill + bot_fill) * 0.92)
                cohesion_bonus = 1.0 + 0.95 * ridge_fill + 0.95 * eff_cfill
                chrom_bonus = 1.0 + min(0.50, (rgb_contrast / 120.0) + (0.20 if in_sat >= 45.0 else 0.0))
                if tag == "chrom":
                    wall_term = max(0.90, l_w + r_w) * (0.90 + 0.35 * eff_cfill)
                elif tag == "single":
                    wall_term = (max_w + max(min_w, 0.55)) * 0.90
                elif tag == "prev":
                    wall_term = (l_w + r_w + 0.40) * 0.72
                else:
                    wall_term = l_w + r_w

                width_factor = (min(bw, width_cap)) ** 0.5

                temp_bonus = 1.0
                if prev_track_bounds is not None:
                    ptl, ptr = prev_track_bounds
                    if lx < ptl - 22.0 or rx > ptr + 22.0:
                        temp_bonus *= 0.45
                if prev_bar_width is not None and prev_bar_width > 10.0:
                    w_err = abs(bw - prev_bar_width) / prev_bar_width
                    if w_err <= 0.14:
                        temp_bonus *= 1.35
                    elif w_err <= 0.28:
                        temp_bonus *= 1.08
                    elif w_err > 0.55:
                        temp_bonus *= 0.70
                if prev_bar_center is not None:
                    c_err = abs(bar_c - prev_bar_center)
                    if c_err <= max(115.0, w * 0.18):
                        temp_bonus *= 1.22
                    elif c_err > max(260.0, w * 0.42):
                        temp_bonus *= 0.80

                score = (
                    wall_term
                    * border_quality
                    * cohesion_bonus
                    * chrom_bonus
                    * smooth_bonus
                    * bounded_bonus
                    * prog_bonus
                    * height_factor
                    * temp_bonus
                    * split_penalty
                    * cont_penalty
                    * width_factor
                )

                is_colored = (tag == "chrom") or (in_sat >= 48.0 and eff_cfill >= 0.65)
                if best_cand is None or score > best_cand[0]:
                    best_cand = (
                        score,
                        r0,
                        r1,
                        lx,
                        rx,
                        both_fill,
                        ridge_fill,
                        min_w,
                        rgb_contrast,
                        eff_cfill,
                        is_colored,
                        has_prog,
                    )
                    best_band_stats = (wall_str, ab_str, bl_str, band_col_bgr, col_int_gy)

    _eval_pairs(primary_pairs)
    if local_locked is not None and jitter_pairs:
        need_jitter = (
            best_cand is None
            or best_cand[5] < 0.70
            or best_cand[7] < 0.50
        )
        if need_jitter:
            _ensure_csums()
            _eval_pairs(jitter_pairs)

    if best_cand is None or best_band_stats is None:
        return None

    (
        _,
        r0,
        r1,
        bar_l,
        bar_r,
        border_fill,
        ridge_fill,
        min_wall,
        rgb_contrast,
        color_fill,
        is_colored,
        has_prog,
    ) = best_cand
    gx_col, above_gx, below_gx, band_col_rgb, col_int_gy_best = best_band_stats

    bar_w = float(bar_r - bar_l + 1)
    bar_c = 0.5 * (bar_l + bar_r)

    # --- Playable Track Bounds Estimation (SIMD _max3 -> 0.1ms!) ---
    inner_margin = int(round(w * 0.11))
    max_rx = min(w - 1, w - 1 - inner_margin)
    band_mid_bgr = frame_sub[min(h - 1, r0 + 4) : max(r0 + 5, r1 - 3), :]
    if band_mid_bgr.size:
        col_dark_rail = np.mean(_max3(band_mid_bgr) <= 96, axis=0) >= 0.45
    else:
        col_dark_rail = np.ones(w, dtype=bool)
    top_e_best = _get_row_mask(r0)
    bot_e_best = _get_row_mask(r1)
    bg_diff_col = np.zeros(w, dtype=np.float32)
    has_bg_ctx = False
    if r0 >= 5:
        ab_bg = np.mean(b16[max(0, r0 - 12) : r0 - 3], axis=0)
        bg_diff_col = np.maximum(bg_diff_col, np.max(np.abs(band_col_rgb - ab_bg), axis=1))
        has_bg_ctx = True
    if r1 + 6 <= h:
        bl_bg = np.mean(b16[r1 + 4 : min(h, r1 + 13)], axis=0)
        bg_diff_col = np.maximum(bg_diff_col, np.max(np.abs(band_col_rgb - bl_bg), axis=1))
        has_bg_ctx = True
    if has_bg_ctx:
        col_rail = (top_e_best & bot_e_best) | (
            col_dark_rail
            & (
                top_e_best
                | bot_e_best
                | (bg_diff_col >= 12.0)
                | ((col_int_gy_best >= 3.5) & (bg_diff_col >= 5.0))
                | (col_int_gy_best >= 8.0)
            )
        )
    else:
        col_rail = col_dark_rail | (top_e_best & bot_e_best)

    tl_idx = bar_l
    gap_l = 0
    scan_min_x = min(bar_l, inner_margin)
    for x in range(bar_l - 1, max(scan_min_x - 1, -1), -1):
        if col_rail[x]:
            tl_idx = x
            gap_l = 0
        else:
            gap_l += 1
            if gap_l > 16:
                break

    tr_idx = bar_r
    gap_r = 0
    scan_max_x = max(bar_r, max_rx)
    for x in range(bar_r + 1, min(w, scan_max_x + 1)):
        if col_rail[x]:
            tr_idx = x
            gap_r = 0
        else:
            gap_r += 1
            if gap_r > 16:
                break

    track_l = float(min(bar_l, tl_idx))
    track_r = float(max(bar_r, tr_idx))
    if (track_r - track_l + 1.0) < max(bar_w * 1.15, w * 0.45):
        track_l = float(min(bar_l, inner_margin))
        track_r = float(max(bar_r, max_rx))

    if prev_track_bounds is not None:
        ptl, ptr = prev_track_bounds
        if abs(track_l - ptl) <= 45.0:
            track_l = min(float(bar_l), 0.20 * track_l + 0.80 * ptl)
        else:
            track_l = min(float(bar_l), ptl)
        if abs(track_r - ptr) <= 45.0:
            track_r = max(float(bar_r), 0.20 * track_r + 0.80 * ptr)
        else:
            track_r = max(float(bar_r), ptr)

    track_w = max(bar_w, track_r - track_l + 1.0)
    bar_ratio = max(0.0, min(1.0, bar_w / max(1.0, track_w)))

    # Unlocked rail-presence guard: reject isolated floating boxes/avatars on uniform dark night ocean
    # that have NO horizontal track rail borders, NO guitar-string texture, and NO track-vs-ocean contrast!
    if local_locked is None and not has_prog and h > 80:
        tl_i = max(0, int(round(track_l)) + 2)
        tr_i = min(w, int(round(track_r)) - 2)
        out_mask = np.zeros(w, dtype=bool)
        if bar_l - 8 > tl_i:
            out_mask[tl_i : bar_l - 8] = True
        if tr_i > bar_r + 9:
            out_mask[bar_r + 9 : tr_i] = True
        if int(np.count_nonzero(out_mask)) >= 24:
            rail_edge_frac = float(np.mean((top_e_best | bot_e_best)[out_mask]))
            out_gy_mean = float(np.mean(gy_rgb[min(h - 2, r0 + 4) : max(r0 + 5, r1 - 3), out_mask]))
            if rail_edge_frac < 0.14 and out_gy_mean < 3.5:
                # Check if outside-bar rail rows differ from background above/below
                rail_rgb = np.mean(band_col_rgb[out_mask], axis=0)
                bg_diff = 0.0
                if r0 >= 10:
                    bg_ab = np.mean(b16[max(0, r0 - 12) : r0 - 4, out_mask], axis=(0, 1))
                    bg_diff = max(bg_diff, float(np.max(np.abs(rail_rgb - bg_ab))))
                if r1 + 10 < h:
                    bg_bl = np.mean(b16[r1 + 5 : min(h, r1 + 13), out_mask], axis=(0, 1))
                    bg_diff = max(bg_diff, float(np.max(np.abs(rail_rgb - bg_bl))))
                if bg_diff < 12.0:
                    return None

    # --- Universal Fish Indicator Tracking (two-sided track-clamped anomaly -> zero track-edge bleed!) ---
    pad_a = 10
    tl_clamp = max(0, int(round(track_l)) + 2)
    tr_clamp = min(w - 1, int(round(track_r)) - 2)
    clamped_rgb = band_col_rgb.copy()
    if tr_clamp > tl_clamp + 8:
        clamped_rgb[:tl_clamp] = band_col_rgb[tl_clamp]
        clamped_rgb[tr_clamp + 1 :] = band_col_rgb[tr_clamp]
    padded_rgb = np.pad(clamped_rgb, ((pad_a, pad_a), (0, 0)), mode="edge")
    # Signed two-sided bump anomaly: a real fish is brighter than BOTH left & right OR darker than
    # BOTH left & right in at least one channel — strictly 0.0 on linear gradients & step edges!
    # Gating on nearby vertical edge (gx_near >= 5.5) also rejects smooth curved rainbow crests.
    left_rgb = padded_rgb[:w]
    right_rgb = padded_rgb[2 * pad_a :]
    hi_bump = np.maximum(0.0, clamped_rgb - np.maximum(left_rgb, right_rgb))
    lo_bump = np.maximum(0.0, np.minimum(left_rgb, right_rgb) - clamped_rgb)
    local_anom = _max3(np.maximum(hi_bump, lo_bump))[: w - 1]
    gx_near = _sliding_max_1d(gx_col, 6)
    local_anom = np.where(gx_near >= 5.5, local_anom, 0.0)
    for wx in (bar_l, bar_r, int(round(track_l)), int(round(track_r))):
        local_anom[max(0, wx - (pad_a + 2)) : min(w - 1, wx + (pad_a + 3))] = 0.0

    protr_bonus = np.where(gx_col >= 5.5, 0.42 * below_gx + 0.30 * above_gx, 0.0)
    score_x = gx_col + 0.72 * local_anom + protr_bonus

    # Smart wall masking: suppress empty bar walls, BUT keep fish signal when crossing ONE wall!
    wall_cross: list[Tuple[int, bool]] = []
    for wx in (bar_l, bar_r):
        ab_peak = float(np.max(above_gx[max(0, wx - 6) : min(w - 1, wx + 7)]))
        bl_peak = float(np.max(below_gx[max(0, wx - 6) : min(w - 1, wx + 7)]))
        max_protr = max(ab_peak, bl_peak)
        near_prev = prev_fish_x is not None and abs(float(prev_fish_x) - float(wx)) <= 24.0
        wall_cross.append((wx, (max_protr >= 18.0) or (near_prev and max_protr >= 11.0)))

    # If BOTH walls protrude simultaneously, it is not a single fish crossing one wall — keep masked
    # unless prev_fish_x specifically pins one side.
    if wall_cross[0][1] and wall_cross[1][1]:
        if prev_fish_x is not None:
            d0 = abs(float(prev_fish_x) - float(bar_l))
            d1 = abs(float(prev_fish_x) - float(bar_r))
            wall_cross = [(bar_l, d0 <= 24.0 and d0 < d1), (bar_r, d1 <= 24.0 and d1 <= d0)]
        else:
            wall_cross = [(bar_l, False), (bar_r, False)]

    for wx, is_crossing in wall_cross:
        if not is_crossing:
            score_x[max(0, wx - 5) : min(w - 1, wx + 6)] = 0.0
        else:
            s0 = max(0, wx - 5)
            s1 = min(w - 1, wx + 6)
            score_x[s0:s1] = 0.55 * below_gx[s0:s1] + 0.45 * above_gx[s0:s1] + 0.35 * gx_col[s0:s1]

    # Mask outside playable track bounds & suppress outer track end walls so they never hijack fish_x
    mask_l = max(0, int(round(track_l)) + 6)
    mask_r = min(w - 1, int(round(track_r)) - 6)
    if mask_r > mask_l + 16:
        score_x[:mask_l] = 0.0
        score_x[mask_r:] = 0.0

    # Suppress 2-frame verified static track scenery (end-caps / decorative dividers)
    if static_ignore_cols is not None and static_ignore_cols.ndim == 1 and static_ignore_cols.size >= score_x.size:
        score_x[static_ignore_cols[: score_x.size]] = 0.0

    # Sharper 5-tap box filter preserves thin 5-10px fish needles while smoothing dagger noise
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smoothed = np.convolve(score_x, kernel, mode="same")

    if prev_fish_x is not None and smoothed.size > 0:
        xs_arr = np.arange(smoothed.size, dtype=np.float32)
        dist = np.abs(xs_arr - float(prev_fish_x))
        prox_weight = np.where(dist <= 95.0, 1.32, np.where(dist <= 165.0, 1.12, 1.0))
        best_idx = int(np.argmax(smoothed * prox_weight))
        peak_val = float(smoothed[best_idx])
    else:
        best_idx = int(np.argmax(smoothed)) if smoothed.size else 0
        peak_val = float(smoothed[best_idx]) if smoothed.size else 0.0

    if peak_val >= 9.5:
        fish_x: Optional[float] = float(best_idx)
    elif peak_val >= 6.5 and best_idx < local_anom.size and float(local_anom[best_idx]) >= 6.0:
        # Subtle low-contrast fish needle on a clean flat track (e.g. dark fish on dark colored-bar track)
        track_seg = smoothed[mask_l:mask_r] if mask_r > mask_l + 8 else smoothed
        k75 = (track_seg.size * 3) // 4
        bg_p75 = float(np.partition(track_seg, k75)[k75]) if track_seg.size > 0 else 99.0
        fish_x = float(best_idx) if bg_p75 <= 1.5 else None
    else:
        fish_x = None

    band_slice = frame_sub[r0 : r1 + 1, mask_l : max(mask_l + 1, mask_r)]
    band_dark_frac = float(np.mean(_max3(band_slice) <= 115)) if band_slice.size else 0.0
    if fish_x is None:
        if locked_band is not None:
            if border_fill < 0.62 and color_fill < 0.68:
                return None
        else:
            if full_h >= 100 and (r1 - r0) < 16:
                return None
            has_bar_evidence = (
                (border_fill >= 0.75 and min_wall >= 0.60 and (band_dark_frac >= 0.35 or rgb_contrast >= 36.0))
                or (has_prog and border_fill >= 0.68 and min_wall >= 0.55)
                or (is_colored and color_fill >= 0.76 and border_fill >= 0.58)
            )
            if not has_bar_evidence:
                return None

    style = "colored" if is_colored else "custom"
    return BarDetection(
        active=True,
        fish_x=fish_x,
        bar_left=float(bar_l),
        bar_right=float(bar_r),
        bar_center=bar_c,
        bar_width=bar_w,
        track_coverage=max(border_fill, band_dark_frac, color_fill),
        track_left=track_l,
        track_right=track_r,
        track_width=track_w,
        bar_ratio=bar_ratio,
        band_rows=(r0 + y_off, r1 + y_off),
        bar_style=style,
    )


def _detect_custom_skin_bar(
    frame_bgr: np.ndarray,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
    prev_bar_center: Optional[float] = None,
    prev_bar_width: Optional[float] = None,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
) -> Optional[BarDetection]:
    """Backward-compatible entry point forwarding to `_detect_universal_bar`."""
    return _detect_universal_bar(
        frame_bgr,
        locked_band=locked_band,
        prev_fish_x=prev_fish_x,
        prev_bar_center=prev_bar_center,
        prev_bar_width=prev_bar_width,
        prev_track_bounds=prev_track_bounds,
    )


def _detect_classic_bright_bar(
    frame_bgr: np.ndarray,
    colors: VisionColors,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[BarDetection], float, float, Optional[float], Optional[float], float]:
    """
    Stage 1 detector for classic bright/white catch bars (standard rods + lighting shifts).
    Includes anti-hijack validation so white avatars, snow, particles, or glints over dark
    custom skins (like Black Fairy Rod) never steal detection from Stage 2.

    Returns (detection_or_none, confidence, track_coverage, track_left, track_right, track_width).
    """
    height, width, _ = frame_bgr.shape
    detected_band: Optional[Tuple[int, int]] = None
    full_height_calibrated = False

    if locked_band is not None and 0 <= locked_band[0] < locked_band[1] < height:
        r0, r1 = locked_band
        band_bgr = frame_bgr[r0 : r1 + 1]
        detected_band = (r0, r1)
        cmin = _min3(band_bgr)
        cmax = _max3(band_bgr)
        sat = cmax.astype(np.int16) - cmin.astype(np.int16)
        bar_mask = color_mask_bgr(band_bgr, colors.catch_bar) | ((cmin >= 205) & (sat <= 42))
        track_mask = color_mask_bgr(band_bgr, colors.bar_track) | (
            (cmax <= 105) & (cmin >= 12) & (sat <= 45)
        )
    else:
        cmin = _min3(frame_bgr)
        cmax = _max3(frame_bgr)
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
            elif height > 60:
                # Only allow full-ROI fallback when the bright bar fills >=72% of frame height
                # (tight calibrated strip); reject floating white avatars/clouds on dark ocean!
                if float(np.mean(np.any(bar_mask_full, axis=1))) < 0.72:
                    return None, 0.0, 0.0, None, None, 0.0
                full_height_calibrated = True

    band_h = band_bgr.shape[0]
    min_vertical_hits = max(1, int(round(band_h * 0.25)))

    # 1. Catch bar detection (wide contiguous white horizontal block, bridging fish overlap gap)
    bar_col_counts = np.sum(bar_mask, axis=0)
    bar_cols = bar_col_counts >= min_vertical_hits
    min_bar_width = max(4, int(round(width * 0.028)))
    fish_gap_bridge = max(8, int(round(width * 0.032)))
    bar_run = _largest_1d_run(bar_cols, min_len=min_bar_width, max_gap=fish_gap_bridge)

    bar_left: Optional[float] = None
    bar_right: Optional[float] = None
    bar_center: Optional[float] = None
    bar_width = 0.0
    solid_fill = 0.0
    if bar_run is not None:
        cand_w = float(bar_run[1] - bar_run[0] + 1)
        if cand_w <= width * 0.78:
            # Verify solid interior white density (rejects scattered particles/sparkles!)
            sub_bm = bar_mask[:, bar_run[0] : bar_run[1] + 1]
            if band_h >= 6:
                sub_inner = sub_bm[1 : band_h - 1, :]
                solid_fill = float(np.mean(sub_inner))
            else:
                solid_fill = float(np.mean(sub_bm))
            # Allow a narrow fish line cutting through the bar (up to ~14px),
            # but reject fragmented dashed white HUD text ("You just caught...", "Press (G)...")
            sub_cols = bar_cols[bar_run[0] : bar_run[1] + 1]
            n_white_segs = (
                int(np.count_nonzero((~sub_cols[:-1]) & sub_cols[1:])) + (1 if sub_cols[0] else 0)
                if sub_cols.size > 1
                else (1 if sub_cols.size and sub_cols[0] else 0)
            )
            fish_forgive = min(0.35, 14.0 / max(1.0, cand_w))
            if (solid_fill + fish_forgive * 0.5) >= 0.48 and not (
                n_white_segs >= 6 and solid_fill < 0.78
            ):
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

    if prev_track_bounds is not None and track_left is not None and track_right is not None:
        ptl, ptr = prev_track_bounds
        if abs(track_left - ptl) <= 35.0:
            track_left = 0.25 * track_left + 0.75 * ptl
        if abs(track_right - ptr) <= 35.0:
            track_right = 0.25 * track_right + 0.75 * ptr
        track_width = max(bar_width, track_right - track_left + 1.0)

    # Anti-hijack validation on tall zero-calibration ROIs (height > 60)
    if bar_center is not None and height > 60:
        bx0 = int(round(bar_left))
        bx1 = int(round(bar_right))
        # Must sit embedded inside a continuous dark rail (rejects white avatar shirts floating above track!)
        if (
            track_left is None
            or track_right is None
            or track_width < max(bar_width * 1.12, width * 0.28)
            or bar_left < track_left - 4.0
            or bar_right > track_right + 4.0
        ):
            bar_center = None
        elif detected_band is not None:
            r0, r1 = detected_band
            band_span_h = r1 - r0 + 1
            if band_span_h < 6:
                bar_center = None
            else:
                # Reject slices of huge vertical white avatars/clouds that continue solidly above/below band
                outside_white = []
                if r0 >= 6:
                    patch_ab = frame_bgr[max(0, r0 - 6) : r0 - 1, bx0 : bx1 + 1]
                    cmin_a = _min3(patch_ab)
                    sat_a = _max3(patch_ab).astype(np.int16) - cmin_a.astype(np.int16)
                    outside_white.append(float(np.mean((cmin_a >= 205) & (sat_a <= 42))))
                if r1 + 6 < height:
                    patch_bl = frame_bgr[r1 + 2 : min(height, r1 + 7), bx0 : bx1 + 1]
                    cmin_b = _min3(patch_bl)
                    sat_b = _max3(patch_bl).astype(np.int16) - cmin_b.astype(np.int16)
                    outside_white.append(float(np.mean((cmin_b >= 205) & (sat_b <= 42))))
                if outside_white and max(outside_white) >= 0.62:
                    bar_center = None

            # Verify dark track outside [bar_left..bar_right] is an actual bounded horizontal rail
            # (not dark nighttime ocean matching track_mask or repeated Roblox hotbar boxes!)
            if bar_center is not None and not full_height_calibrated:
                has_top_ctx = r0 >= 4
                has_bot_ctx = (r1 + 4) < height
                if has_top_ctx or has_bot_ctx:
                    in_r0 = r0 + 1 if band_span_h >= 8 else r0
                    in_r1 = r1 - 1 if band_span_h >= 8 else r1
                    band_col_bgr = np.mean(frame_bgr[in_r0 : in_r1 + 1].astype(np.float32), axis=0)

                    top_ok = np.ones(width, dtype=bool)
                    if has_top_ctx:
                        ab_y0 = max(0, r0 - 8)
                        ab_y1 = max(ab_y0 + 1, r0 - 2)
                        above_col_bgr = np.mean(frame_bgr[ab_y0:ab_y1].astype(np.float32), axis=0)
                        top_diff = _max3_absdiff(band_col_bgr, above_col_bgr)
                        patch_t = frame_bgr[max(0, r0 - 2) : min(height, r0 + 3)].astype(np.float32)
                        top_grad = (
                            np.max(_max3_absdiff(patch_t[1:], patch_t[:-1]), axis=0)
                            if patch_t.shape[0] >= 2
                            else np.zeros(width, dtype=np.float32)
                        )
                        top_ok = (top_diff >= 9.0) | (top_grad >= 14.0)

                    bot_ok = np.ones(width, dtype=bool)
                    if has_bot_ctx:
                        bl_y0 = min(height - 1, r1 + 3)
                        bl_y1 = min(height, r1 + 9)
                        below_col_bgr = np.mean(frame_bgr[bl_y0:bl_y1].astype(np.float32), axis=0)
                        bot_diff = _max3_absdiff(band_col_bgr, below_col_bgr)
                        patch_b = frame_bgr[max(0, r1 - 2) : min(height, r1 + 3)].astype(np.float32)
                        bot_grad = (
                            np.max(_max3_absdiff(patch_b[1:], patch_b[:-1]), axis=0)
                            if patch_b.shape[0] >= 2
                            else np.zeros(width, dtype=np.float32)
                        )
                        bot_ok = (bot_diff >= 9.0) | (bot_grad >= 14.0)

                    bar_excl = np.zeros(width, dtype=bool)
                    bar_excl[max(0, bx0 - 6) : min(width, bx1 + 7)] = True
                    bordered_rail = track_cols & top_ok & bot_ok & (~bar_excl)
                    verified_rail_cols = bordered_rail | bar_cols

                    # Reject repeated square Roblox hotbar slots (e.g. Lullaby white icon in slot 1)
                    if _is_hotbar_row_band(verified_rail_cols, band_span_h, width):
                        bar_center = None
                    else:
                        # Tight gap bridges a fish needle (<=12px) without bridging hotbar slot gaps
                        verified_gap = min(14, max(8, int(round(width * 0.012))))
                        min_verified_w = max(int(round(bar_width * 1.12)), int(round(width * 0.28)))
                        v_run = _largest_1d_run(
                            verified_rail_cols, min_len=min_verified_w, max_gap=verified_gap
                        )
                        if (
                            v_run is None
                            or bar_left < v_run[0] - 4.0
                            or bar_right > v_run[1] + 4.0
                        ):
                            bar_center = None
                        else:
                            rail_outside_px = int(
                                np.count_nonzero(bordered_rail[v_run[0] : v_run[1] + 1])
                            )
                            if rail_outside_px < max(14, int(round(width * 0.05))):
                                bar_center = None
                            else:
                                # Reject multi-slot touching hotbars (6+ full-height vertical dividers)
                                band_f32 = frame_bgr[in_r0 : in_r1 + 1].astype(np.float32)
                                if band_f32.shape[0] >= 4 and band_f32.shape[1] >= 4:
                                    gx_b = _max3_absdiff(band_f32[:, 1:], band_f32[:, :-1])
                                    wall_c = np.mean(gx_b >= 16.0, axis=0) >= 0.60
                                    sub_wall = wall_c[v_run[0] : min(wall_c.size, v_run[1] + 1)]
                                    if _count_interior_wall_clusters(sub_wall, min_sep=20) >= 7:
                                        bar_center = None
                                if bar_center is not None:
                                    new_tl = float(v_run[0])
                                    new_tr = float(v_run[1])
                                    if prev_track_bounds is not None:
                                        ptl, ptr = prev_track_bounds
                                        if abs(new_tl - ptl) <= 35.0:
                                            new_tl = 0.25 * new_tl + 0.75 * ptl
                                        if abs(new_tr - ptr) <= 35.0:
                                            new_tr = 0.25 * new_tr + 0.75 * ptr
                                    track_left = new_tl
                                    track_right = new_tr
                                    track_width = max(bar_width, track_right - track_left + 1.0)
                                    rail_cols = np.zeros(width, dtype=bool)
                                    rail_cols[v_run[0] : v_run[1] + 1] = True
                                    track_coverage = float(np.mean(verified_rail_cols))

    bar_ratio = 0.0
    if bar_center is not None and bar_width > 0.0:
        denom = track_width if track_width >= bar_width else float(width)
        bar_ratio = max(0.0, min(1.0, bar_width / max(1.0, denom)))

    # 3. Fish marker detection
    fish_x: Optional[float] = None
    if bar_center is not None:
        fish_mask = color_mask_bgr(band_bgr, colors.fish_marker)
        if track_left is not None and track_right is not None:
            rail_valid = np.zeros(width, dtype=bool)
            rail_valid[max(0, int(track_left) - 2) : min(width, int(track_right) + 3)] = True
            fish_mask = fish_mask & rail_valid[None, :]
        fish_col_counts = np.sum(fish_mask, axis=0)
        fish_min_hits = max(1, int(round(band_h * 0.25)))
        max_fish_w = max(18, int(round(width * 0.06)))
        if prev_fish_x is not None:
            xs_arr = np.arange(width, dtype=np.float32)
            prox = np.where(np.abs(xs_arr - float(prev_fish_x)) <= 95.0, 1.25, 1.0)
            fish_cluster = _strongest_column_cluster(
                fish_col_counts.astype(np.float32) * prox,
                min_col_hits=float(fish_min_hits),
                max_gap=2,
                max_span_width=max_fish_w,
            )
        else:
            fish_cluster = _strongest_column_cluster(
                fish_col_counts,
                min_col_hits=fish_min_hits,
                max_gap=2,
                max_span_width=max_fish_w,
            )
        if fish_cluster is not None:
            fish_x = fish_cluster[2]
        else:
            fish_x = _detect_fish_contrast_fallback(
                band_bgr, rail_cols, bar_left, bar_right, prev_fish_x=prev_fish_x
            )

        if full_height_calibrated:
            active = fish_x is not None
        else:
            active = (fish_x is not None) or (track_coverage >= 0.35 and solid_fill >= 0.65)
        if active:
            conf = solid_fill * (1.25 if fish_x is not None else 0.80) * (1.15 if bar_width >= width * 0.075 else 0.82)
            det = BarDetection(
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
                bar_style="classic",
            )
            return det, conf, track_coverage, track_left, track_right, track_width

    return None, 0.0, track_coverage, track_left, track_right, track_width


def detect_minigame_bar(
    frame_bgr: np.ndarray,
    colors: VisionColors,
    locked_band: Optional[Tuple[int, int]] = None,
    prev_fish_x: Optional[float] = None,
    prev_bar_center: Optional[float] = None,
    prev_bar_width: Optional[float] = None,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
    locked_style: Optional[str] = None,
    static_ignore_cols: Optional[np.ndarray] = None,
) -> BarDetection:
    """
    Universal Fisch minigame bar detector supporting ALL rod styles:
      1. Classic bright/white catch bars (all standard rods + lighting/shader shifts)
      2. Custom dark/black/charcoal framed skins (Black Fairy, Darkheart, Wingripper, Duskwire, etc.)
      3. Colored/neon/glowing/gradient/rainbow/gold skins (Noiseform, Polaris, Astraeus, Tryhard,
         Sanguine, Fabulous, Pinion's Aria, Rainbow Cluster, Blade of Glorp, Gold Mastery, etc.)

    Accepts optional temporal continuity hints from the previous active frame (`locked_band`,
    `prev_fish_x`, `prev_bar_center`, `prev_bar_width`, `prev_track_bounds`, `locked_style`,
    `static_ignore_cols`) for fast (~2–4 ms) 120 FPS tracking with zero mid-reel dropouts.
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

    def _accept_unlocked_fallback(cand: Optional[BarDetection]) -> Optional[BarDetection]:
        if cand is None or locked_band is None or cand.band_rows is None:
            return cand
        old_dh = max(1, locked_band[1] - locked_band[0])
        new_dh = max(1, cand.band_rows[1] - cand.band_rows[0])
        if abs(new_dh - old_dh) > max(8, int(round(old_dh * 0.25))):
            return None
        dy = abs(cand.band_rows[0] - locked_band[0])
        if dy > 16 and prev_bar_width is not None and prev_bar_width > 6.0:
            w_diff = abs(cand.bar_width - prev_bar_width) / prev_bar_width
            if w_diff > 0.45:
                return None
        if dy > 45:
            if prev_bar_width is None or prev_bar_width <= 6.0:
                return None
            w_diff = abs(cand.bar_width - prev_bar_width) / prev_bar_width
            if w_diff > 0.30 or dy > 80:
                return None
        return cand

    def _is_suspicious_locked(cand: BarDetection) -> bool:
        if locked_band is None:
            return False
        if prev_bar_width is not None and prev_bar_width > 12.0:
            if abs(cand.bar_width - prev_bar_width) / prev_bar_width > 0.25:
                return True
        if prev_bar_center is not None and cand.bar_center is not None:
            if abs(cand.bar_center - prev_bar_center) > 160.0 and cand.track_coverage < 0.90:
                return True
        return False

    def _prefer_unlocked_alt(locked_det: BarDetection, alt: Optional[BarDetection]) -> BarDetection:
        if alt is None or prev_bar_width is None or prev_bar_width <= 12.0:
            return locked_det
        l_werr = abs(locked_det.bar_width - prev_bar_width) / prev_bar_width
        a_werr = abs(alt.bar_width - prev_bar_width) / prev_bar_width
        if a_werr <= 0.18 and a_werr < l_werr * 0.60:
            return alt
        if (
            prev_bar_center is not None
            and locked_det.bar_center is not None
            and alt.bar_center is not None
        ):
            l_cerr = abs(locked_det.bar_center - prev_bar_center)
            a_cerr = abs(alt.bar_center - prev_bar_center)
            if a_werr <= 0.20 and a_cerr < l_cerr * 0.45 and l_cerr > 140.0:
                return alt
        return locked_det

    # Fast-path dispatch when already locked onto a custom/colored rod mid-reel:
    # Run universal structural/chromatic detector FIRST so white sparkles/QTE flashes NEVER hijack Stage 1!
    if locked_style in ("custom", "colored"):
        uni_det = _detect_universal_bar(
            frame_bgr,
            locked_band=locked_band,
            prev_fish_x=prev_fish_x,
            prev_bar_center=prev_bar_center,
            prev_bar_width=prev_bar_width,
            prev_track_bounds=prev_track_bounds,
            static_ignore_cols=static_ignore_cols,
        )
        if uni_det is not None:
            if _is_suspicious_locked(uni_det):
                alt_det = _accept_unlocked_fallback(
                    _detect_universal_bar(
                        frame_bgr,
                        locked_band=None,
                        prev_fish_x=prev_fish_x,
                        prev_bar_center=prev_bar_center,
                        prev_bar_width=prev_bar_width,
                        prev_track_bounds=prev_track_bounds,
                        static_ignore_cols=static_ignore_cols,
                    )
                )
                return _prefer_unlocked_alt(uni_det, alt_det)
            return uni_det
        if locked_band is not None:
            uni_det = _accept_unlocked_fallback(
                _detect_universal_bar(
                    frame_bgr,
                    locked_band=None,
                    prev_fish_x=prev_fish_x,
                    prev_bar_center=prev_bar_center,
                    prev_bar_width=prev_bar_width,
                    prev_track_bounds=prev_track_bounds,
                    static_ignore_cols=static_ignore_cols,
                )
            )
            if uni_det is not None:
                return uni_det

    # --- Stage 1: Classic Bright Catch Bar Path ---
    classic_det, classic_conf, track_coverage, track_left, track_right, track_width = (
        _detect_classic_bright_bar(
            frame_bgr,
            colors,
            locked_band=locked_band,
            prev_fish_x=prev_fish_x,
            prev_track_bounds=prev_track_bounds,
        )
    )
    if classic_det is not None:
        # High-confidence classic white bar returns immediately (120 FPS fast path)
        if locked_style == "classic" or classic_conf >= 0.88 or frame_bgr.shape[0] <= 60:
            return classic_det
        # Ambiguous small/weak bright patch on a tall ROI (e.g. glint or white particle on Black Fairy):
        # Cross-check Stage 2; prefer Stage 2 if it finds a clearly larger/cleaner custom bar!
        uni_check = _detect_universal_bar(
            frame_bgr,
            locked_band=locked_band,
            prev_fish_x=prev_fish_x,
            prev_bar_center=prev_bar_center,
            prev_bar_width=prev_bar_width,
            prev_track_bounds=prev_track_bounds,
            static_ignore_cols=static_ignore_cols,
        )
        if uni_check is not None and (
            uni_check.bar_width >= classic_det.bar_width * 1.45
            or (uni_check.fish_x is not None and classic_det.fish_x is None)
        ):
            return uni_check
        return classic_det

    # If locked Stage 1 missed (e.g. vertical shake or Dreambreaker dim phase), retry Stage 1 unlocked
    if locked_band is not None and locked_style == "classic":
        classic_retry, _, _, _, _, _ = _detect_classic_bright_bar(
            frame_bgr,
            colors,
            locked_band=None,
            prev_fish_x=prev_fish_x,
            prev_track_bounds=prev_track_bounds,
        )
        classic_retry = _accept_unlocked_fallback(classic_retry)
        if classic_retry is not None:
            return classic_retry

    # --- Stage 2: Universal Custom / Dark Framed / Colored / Neon / Gradient Bar ---
    if locked_style not in ("custom", "colored"):
        uni_det = _detect_universal_bar(
            frame_bgr,
            locked_band=locked_band,
            prev_fish_x=prev_fish_x,
            prev_bar_center=prev_bar_center,
            prev_bar_width=prev_bar_width,
            prev_track_bounds=prev_track_bounds,
            static_ignore_cols=static_ignore_cols,
        )
        if uni_det is not None:
            return uni_det

        if locked_band is not None:
            uni_det = _accept_unlocked_fallback(
                _detect_universal_bar(
                    frame_bgr,
                    locked_band=None,
                    prev_fish_x=prev_fish_x,
                    prev_bar_center=prev_bar_center,
                    prev_bar_width=prev_bar_width,
                    prev_track_bounds=prev_track_bounds,
                    static_ignore_cols=static_ignore_cols,
                )
            )
            if uni_det is not None:
                return uni_det

    # --- Stage 3: Locked-Strip Fixed-Width Edge-Template Dropout Recovery (Tideline-inspired) ---
    if (
        locked_band is not None
        and prev_bar_width is not None
        and prev_bar_width >= 16.0
        and prev_bar_center is not None
    ):
        tpl_det = _track_bar_edge_template(
            frame_bgr,
            locked_band=locked_band,
            bar_width=prev_bar_width,
            prev_bar_center=prev_bar_center,
            prev_fish_x=prev_fish_x,
            prev_track_bounds=prev_track_bounds,
            static_ignore_cols=static_ignore_cols,
        )
        if tpl_det is not None:
            return tpl_det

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
    baseline_frame_bgr: Optional[np.ndarray] = None,
) -> ShakeDetection:
    """
    Locate the Fisch Shake UI button inside the Shake ROI.
    Uses calibrated shake_color plus shaded/night bright-neutral fallback, masks out
    blacklisted static spots (e.g. white avatars/rocks that didn't disappear when clicked),
    rejects giant uniform sky/cloud sheets, prioritizes compact button blobs with dark
    interior text ('Shake'), and gives a strong priority boost to newly-appeared buttons
    relative to `prev_frame_bgr` and/or pre-cast `baseline_frame_bgr`.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 4:
        return ShakeDetection(found=False)

    h, w = frame_bgr.shape[:2]
    cmax = _max3(frame_bgr)

    # Calibrated color OR crisp bright-neutral button fill (tolerates night/cave/aurora shading)
    mask = _shake_white_mask(frame_bgr, shake_color)

    # Optional temporal-delta mask: pixels that newly became Shake-white since the previous frame
    new_mask: Optional[np.ndarray] = None
    if prev_frame_bgr is not None and prev_frame_bgr.shape == frame_bgr.shape:
        prev_white = _shake_white_mask(prev_frame_bgr, shake_color)
        new_mask = mask & (~prev_white)

    # Optional pre-cast baseline mask: separates brand-new post-cast UI from preexisting white scenery
    base_white: Optional[np.ndarray] = None
    if baseline_frame_bgr is not None and baseline_frame_bgr.shape == frame_bgr.shape:
        base_white = _shake_white_mask(baseline_frame_bgr, shake_color)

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
    best_has_text = False
    best_preexisting = False
    best_bw = 0
    best_bh = 0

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
        has_text = 0.015 <= interior_dark_frac <= 0.48

        capped_white = min(loc_white, cell_area * 5.0)
        text_bonus = 3.5 if has_text else (1.35 if (0.01 <= loc_dark / loc_area <= 0.45) else 0.70)
        shape_bonus = 1.35 if (0.65 <= aspect <= 4.5 and fill_density >= 0.35) else 1.0
        is_newly = False
        motion_bonus = 1.0
        if grid_new is not None:
            loc_new = float(np.sum(grid_new[ly0:ly1, lx0:lx1]))
            if loc_new >= max(10.0, loc_white * 0.35):
                motion_bonus = 2.6
                is_newly = True
        if base_white is not None:
            sub_base = base_white[wy0:wy1, wx0:wx1]
            base_new_px = int(np.count_nonzero(sub_w & (~sub_base)))
            base_new_frac = float(base_new_px) / float(max(1, sub_ys.size))
            if base_new_frac >= 0.45:
                motion_bonus = max(motion_bonus, 4.5)
                is_newly = True
        is_preexisting = base_white is not None and not is_newly
        score = capped_white * text_bonus * shape_bonus * motion_bonus
        if score > best_score:
            best_score = score
            best_cell = (gy_i, gx_i)
            best_newly = is_newly
            best_has_text = has_text
            best_preexisting = is_preexisting
            best_bw = bw
            best_bh = bh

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
        has_text_contrast=best_has_text,
        preexisting_static=best_preexisting,
        bbox_w=best_bw,
        bbox_h=best_bh,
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


def compute_static_scenery_mask(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    band_rows: Tuple[int, int],
    bar_left: float,
    bar_right: float,
    edge_thresh: float = 16.0,
) -> Optional[np.ndarray]:
    """
    2-frame verified static scenery column mask (upgraded from Tideline's `fixed_columns`).
    Identifies permanent vertical track end-caps / decorative frame pillars strictly outside
    the initial catch bar that remain pixel-identical across two frames, then dilates ±3px
    so static track scenery never hijacks `fish_x` during reeling.
    """
    if (
        frame_a_bgr.ndim != 3
        or frame_b_bgr.shape != frame_a_bgr.shape
        or frame_a_bgr.shape[1] < 40
    ):
        return None
    h, w, _ = frame_a_bgr.shape
    r0, r1 = int(band_rows[0]), int(band_rows[1])
    if r0 < 0 or r1 >= h or (r1 - r0) < 6:
        return None

    in_r0 = r0 + 2 if (r1 - r0) >= 10 else r0
    in_r1 = r1 - 1 if (r1 - r0) >= 10 else r1 + 1
    a16 = frame_a_bgr[in_r0:in_r1].astype(np.int16)
    b16 = frame_b_bgr[in_r0:in_r1].astype(np.int16)
    if a16.shape[0] < 4 or a16.shape[1] < 16:
        return None

    gx_a = np.median(_max3_absdiff(a16[:, 1:], a16[:, :-1]), axis=0)
    gx_b = np.median(_max3_absdiff(b16[:, 1:], b16[:, :-1]), axis=0)
    # Require both frames to exhibit the strong vertical edge AND stay temporally stable
    # (prevents masking a moving fish that happens to sit outside the bar on frame 0!)
    col_motion = np.mean(_max3_absdiff(a16[:, :-1], b16[:, :-1]), axis=0)
    strong = (gx_a >= edge_thresh) & (gx_b >= edge_thresh) & (col_motion <= 6.5)

    # Never mask inside or immediately adjacent to the initial catch bar
    xs = np.arange(strong.size, dtype=np.float32)
    far_from_bar = (xs < (float(bar_left) - 14.0)) | (xs > (float(bar_right) + 14.0))
    strong &= far_from_bar

    if not np.any(strong):
        return None

    out = np.zeros(w, dtype=bool)
    out[: strong.size] = strong
    dilated = out.copy()
    for k in (1, 2, 3):
        dilated[k:] |= out[:-k]
        dilated[:-k] |= out[k:]
    return dilated


def _track_bar_edge_template(
    frame_bgr: np.ndarray,
    locked_band: Tuple[int, int],
    bar_width: float,
    prev_bar_center: float,
    prev_fish_x: Optional[float] = None,
    prev_track_bounds: Optional[Tuple[float, float]] = None,
    static_ignore_cols: Optional[np.ndarray] = None,
    edge_thresh: float = 10.0,
) -> Optional[BarDetection]:
    """
    Tideline-inspired locked-strip fixed-width edge-template dropout recovery (Stage 3).
    Runs ONLY when Stage 1 & Stage 2 return None mid-reel (e.g., transient VFX dimming on a
    faint custom skin), sliding a width-locked box along `locked_band` to score
    `top_bot_edge_cover + left_wall + right_wall`.
    """
    h, w, _ = frame_bgr.shape
    bw = int(round(bar_width))
    r0, r1 = int(locked_band[0]), int(locked_band[1])
    if bw < 16 or w <= bw + 4 or r0 < 0 or r1 >= h or (r1 - r0) < 8:
        return None

    y0 = max(0, r0 - 3)
    y1 = min(h, r1 + 4)
    strip = frame_bgr[y0:y1].astype(np.int16)
    sh = strip.shape[0]
    if sh < 10:
        return None

    gy = _max3_absdiff(strip[2:], strip[:-2])
    gx = _max3_absdiff(strip[:, 2:], strip[:, :-2])
    gy_full = np.zeros((sh, w), dtype=np.int16)
    gx_full = np.zeros((sh, w), dtype=np.int16)
    gy_full[1:-1, :] = gy
    gx_full[:, 1:-1] = gx

    top_rel = r0 - y0
    bot_rel = r1 - y0
    t_lo, t_hi = max(0, top_rel - 2), min(sh, top_rel + 3)
    b_lo, b_hi = max(0, bot_rel - 2), min(sh, bot_rel + 3)
    if t_hi <= t_lo or b_hi <= b_lo:
        return None

    flat = (np.max(gy_full[t_lo:t_hi], axis=0) > edge_thresh) & (
        np.max(gy_full[b_lo:b_hi], axis=0) > edge_thresh
    )
    csum = np.zeros(w + 1, dtype=np.int32)
    np.cumsum(flat, out=csum[1:])
    cover = (csum[bw:] - csum[:-bw]).astype(np.float32) / float(bw)

    in_lo = min(sh - 1, top_rel + 2)
    in_hi = max(in_lo + 1, min(sh, bot_rel - 1))
    side = np.mean(gx_full[in_lo:in_hi] > edge_thresh, axis=0).astype(np.float32)
    wide = _sliding_max_1d(side, 2)

    n = min(cover.size, w - bw)
    if n <= 0:
        return None

    score = cover[:n] + wide[:n] + wide[bw : bw + n]

    # Restrict search within realistic motion radius around prev_bar_center (prevents post-catch teleports)
    max_shift = max(135.0, bar_width * 1.35)
    xs_left = np.arange(n, dtype=np.float32)
    cand_centers = xs_left + float(bw) * 0.5
    valid = np.abs(cand_centers - float(prev_bar_center)) <= max_shift
    if not np.any(valid):
        return None

    masked_score = np.where(valid, score, -1.0)
    left = int(np.argmax(masked_score))
    best_score = float(masked_score[left])
    best_cover = float(cover[left])
    if best_score < 1.85 or best_cover < 0.58:
        return None

    right = left + bw - 1
    bar_c = left + float(bw) * 0.5

    # Track bounds
    if prev_track_bounds is not None:
        tl, tr = float(prev_track_bounds[0]), float(prev_track_bounds[1])
    else:
        tl, tr = float(w) * 0.11, float(w) * 0.89
    tw = max(bar_width, tr - tl + 1.0)

    # Fish marker via median vertical edge outside ±7px of bar edges and static_ignore_cols
    mark = np.median(gx_full[in_lo:in_hi], axis=0).astype(np.float32)
    for edge_x in (left, right):
        mark[max(0, edge_x - 7) : min(w, edge_x + 8)] = 0.0
    ml = max(0, int(round(tl)) + 6)
    mr = min(w, int(round(tr)) - 6)
    if mr > ml + 16:
        mark[:ml] = 0.0
        mark[mr:] = 0.0
    if static_ignore_cols is not None and static_ignore_cols.size >= w:
        mark[static_ignore_cols[:w]] = 0.0

    if prev_fish_x is not None:
        xs_f = np.arange(w, dtype=np.float32)
        prox = np.where(np.abs(xs_f - float(prev_fish_x)) <= 95.0, 1.25, 1.0)
        peak_idx = int(np.argmax(mark * prox))
    else:
        peak_idx = int(np.argmax(mark))

    fish_x: Optional[float] = None
    if float(mark[peak_idx]) >= max(14.0, edge_thresh * 1.6):
        lo = max(0, peak_idx - 12)
        near = mark[lo : min(w, peak_idx + 13)]
        cols = lo + np.flatnonzero(near > float(near.max()) * 0.45)
        if cols.size > 0:
            fish_x = float(cols[0] + cols[-1]) * 0.5

    return BarDetection(
        active=True,
        fish_x=fish_x,
        bar_left=float(left),
        bar_right=float(right),
        bar_center=bar_c,
        bar_width=float(bw),
        track_coverage=best_cover,
        track_left=tl,
        track_right=tr,
        track_width=tw,
        bar_ratio=max(0.0, min(1.0, float(bw) / max(1.0, tw))),
        band_rows=(r0, r1),
        bar_style="custom",
    )


def detect_progress_bar_fill(
    frame_bgr: np.ndarray,
    band_rows: Optional[Tuple[int, int]],
    track_left: Optional[float] = None,
    track_right: Optional[float] = None,
) -> Optional[float]:
    """
    Auto-detect Fisch's horizontal catch progress bar directly below `band_rows` inside `reel_roi`
    and return its left-to-right fill ratio in [0.0, 1.0], or None if no progress bar is visible.
    Supports both classic bright-white and real glossy/green/tinted Fisch progress bars.
    """
    if frame_bgr.ndim != 3 or band_rows is None:
        return None
    h, w, _ = frame_bgr.shape
    r1 = int(band_rows[1])
    scan_y0 = r1 + 8
    scan_y1 = min(h - 2, r1 + 78)
    if scan_y1 - scan_y0 < 12 or w < 80:
        return None

    tl = int(round(track_left)) if track_left is not None else int(round(w * 0.14))
    tr = int(round(track_right)) if track_right is not None else int(round(w * 0.86))
    tl = max(0, min(w - 20, tl))
    tr = max(tl + 20, min(w, tr))
    span_w = tr - tl
    if span_w < 60:
        return None

    sub = frame_bgr[scan_y0:scan_y1, tl:tr].astype(np.int16)
    sh, sw, _ = sub.shape
    if sh < 12 or sw < 60:
        return None

    # Stride-2 vertical gradient captures anti-aliased Roblox UI box borders cleanly
    gy = _max3_absdiff(sub[2:], sub[:-2])
    row_ef = np.mean(gy >= 14, axis=1)
    edge_rows = np.where(row_ef >= 0.24)[0]
    if edge_rows.size < 2:
        return None

    # Find the outer horizontal progress bar container (height 8..28px, centered under track)
    best_pair: Optional[Tuple[int, int, int, int, float]] = None
    best_score = -1.0
    for i in range(edge_rows.size):
        pr0 = int(edge_rows[i])
        top_m = gy[pr0] >= 12
        for j in range(i + 1, edge_rows.size):
            pr1 = int(edge_rows[j])
            dh = pr1 - pr0
            if dh < 8:
                continue
            if dh > 28:
                break
            both_m = top_m & (gy[pr1] >= 12)
            run = _largest_1d_run(both_m, min_len=max(40, int(round(sw * 0.36))), max_gap=12)
            if run is None:
                continue
            rx0, rx1 = run
            rw = rx1 - rx0 + 1
            cov = float(np.mean(both_m[rx0 : rx1 + 1]))
            if cov < 0.58:
                continue
            mid_err = abs(0.5 * (rx0 + rx1) - 0.5 * sw) / float(sw)
            if mid_err > 0.14:
                continue
            # Prefer full outer progress bar frame over thin inner gloss highlight bands
            sc = float(rw) * cov * (1.2 - mid_err) * (1.0 + 0.04 * min(dh, 22))
            if sc > best_score:
                best_score = sc
                best_pair = (pr0 + 1, pr1 + 1, rx0, rx1, cov)

    if best_pair is None:
        return None

    pr0, pr1, rx0, rx1, _ = best_pair
    dh = pr1 - pr0
    pad_y = max(3, dh // 5) if dh >= 10 else 2
    in_y0 = pr0 + pad_y
    in_y1 = pr1 - pad_y + 1
    in_x0 = rx0 + 3
    in_x1 = rx1 - 2
    if in_y1 <= in_y0 or in_x1 - in_x0 < 24:
        return None

    bar_patch = frame_bgr[scan_y0 + in_y0 : scan_y0 + in_y1, tl + in_x0 : tl + in_x1]
    cmax = _max3(bar_patch).astype(np.float32)
    cmin = np.minimum(np.minimum(bar_patch[:, :, 0], bar_patch[:, :, 1]), bar_patch[:, :, 2]).astype(np.float32)
    col_peak = np.max(cmax, axis=0)
    col_sat = np.max(cmax - cmin, axis=0)
    bar_w = col_peak.size

    # Filled columns have either bright peak (white/gloss highlight >=118) or saturated fill (sat>=28 & peak>=65);
    # unfilled rail is dark neutral grey (peak <= 95, sat <= 15).
    filled_cols = (col_peak >= 118.0) | ((col_sat >= 28.0) & (col_peak >= 65.0))
    if not np.any(filled_cols):
        if float(np.mean(col_peak <= 105.0)) >= 0.70:
            return 0.0
        return None

    # Require filled region to anchor near the left edge (within first 14% of progress bar)
    first_idx = int(np.argmax(filled_cols))
    if first_idx > max(12, int(round(bar_w * 0.14))):
        return None

    fill_run = _largest_1d_run(filled_cols, min_len=2, max_gap=8)
    if fill_run is None or fill_run[0] > max(12, int(round(bar_w * 0.14))):
        return 0.0
    return max(0.0, min(1.0, float(fill_run[1] + 1) / float(bar_w)))


@dataclass
class RodIdentification:
    """Visual rod & bar-style classification captured by Test Detection (100% external screen-vision)."""

    detected: bool
    rod_name: str
    rod_mode: str = "Auto"
    recommended_profile: str = "Auto-Detect Rod"
    recommended_tracking: str = "Auto"
    bar_style: str = ""
    bar_ratio: float = 0.0
    bar_width_px: float = 0.0
    track_width_px: float = 0.0
    est_control: Optional[float] = None
    bar_rgb: Optional[Tuple[int, int, int]] = None
    fish_rgb: Optional[Tuple[int, int, int]] = None
    progress_pct: Optional[float] = None
    confidence: str = "Low"
    summary: str = ""
    details: str = ""
    png_path: str = ""


def identify_rod_from_capture(
    frame_bgr: np.ndarray,
    det: BarDetection,
    *,
    progress: Optional[float] = None,
    rhythm_active: bool = False,
    lullaby_active: bool = False,
    vinyl_active: bool = False,
    zodiac_active: bool = False,
    has_center_emblem_hint: Optional[bool] = None,
) -> RodIdentification:
    """
    Classify the equipped Fisch rod / bar style purely from the captured minigame bar
    (and upper watchband minigame cues), computing bar width %, estimated Fisch Control stat,
    sampled RGB colors, and recommended profile/mode.
    """
    if rhythm_active:
        return RodIdentification(
            detected=True,
            rod_name="Tranquility Rod",
            rod_mode="Tranquility",
            recommended_profile="Tranquility Rod (4K Rhythm)",
            recommended_tracking="Auto",
            bar_style="rhythm_4k",
            progress_pct=progress,
            confidence="High",
            summary="Detected: Tranquility Rod (4K Rhythm Highway)",
            details="4-lane vertical rhythm highway detected · Mode: Tranquility (D/F/J/K)",
        )

    if not det.active or det.bar_left is None or det.bar_right is None:
        return RodIdentification(
            detected=False,
            rod_name="No Rod Bar Detected",
            rod_mode="Auto",
            recommended_profile="Auto-Detect Rod",
            recommended_tracking="Auto",
            confidence="Low",
            summary="No rod minigame bar visible during capture",
            details="Switch into Roblox and start reeling a fish before the 5s countdown finishes.",
        )

    h, w = frame_bgr.shape[:2]
    r0, r1 = det.band_rows if det.band_rows is not None else (0, max(1, h - 1))
    r0 = max(0, min(h - 2, int(r0)))
    r1 = max(r0 + 2, min(h - 1, int(r1)))
    bl = max(0, min(w - 2, int(round(det.bar_left))))
    br = max(bl + 2, min(w - 1, int(round(det.bar_right))))

    # Sample bar interior away from outer borders
    py0 = min(r1 - 1, r0 + 3) if (r1 - r0) >= 10 else r0 + 1
    py1 = max(py0 + 1, r1 - 2) if (r1 - r0) >= 10 else r1
    px0 = min(br - 1, bl + 4) if (br - bl) >= 12 else bl + 1
    px1 = max(px0 + 1, br - 3) if (br - bl) >= 12 else br
    patch = frame_bgr[py0:py1, px0:px1]

    bar_rgb: Optional[Tuple[int, int, int]] = None
    med_luma = 128.0
    med_sat = 0.0
    side_med_luma = 128.0
    center_emblem = False

    if patch.size >= 9:
        flat_bgr = patch.reshape(-1, 3)
        med_bgr = np.median(flat_bgr, axis=0)
        br_r, br_g, br_b = int(round(float(med_bgr[2]))), int(round(float(med_bgr[1]))), int(round(float(med_bgr[0])))
        bar_rgb = (br_r, br_g, br_b)
        med_luma = 0.299 * br_r + 0.587 * br_g + 0.114 * br_b
        med_sat = float(max(br_r, br_g, br_b) - min(br_r, br_g, br_b))

        # Check for Black Fairy's permanent bright center cross emblem on dark matte bars
        pw = patch.shape[1]
        if pw >= 36:
            c0, c1 = int(round(pw * 0.42)), int(round(pw * 0.58))
            l_end = max(1, int(round(pw * 0.30)))
            r_start = min(pw - 1, int(round(pw * 0.70)))
            mid_strip = patch[:, c0:c1]
            side_strip = np.concatenate([patch[:, :l_end], patch[:, r_start:]], axis=1)
            side_med_luma = float(np.median(side_strip)) if side_strip.size else med_luma
            mid_max = float(mid_strip.max()) if mid_strip.size else 0.0
            mid_bright_cols = int(np.sum(mid_strip.max(axis=(0, 2)) >= 165)) if mid_strip.size else 0
            # Treat center spike as permanent emblem when fish is away OR emblem spans >=10px wide (cross arms)
            fish_away_from_center = (
                det.fish_x is None
                or det.bar_center is None
                or abs(det.fish_x - det.bar_center) >= max(14.0, det.bar_width * 0.14)
            )
            wide_center_cross = mid_bright_cols >= 10 and mid_max >= 200.0 and side_med_luma <= 60.0
            if (
                (fish_away_from_center or wide_center_cross)
                and side_med_luma <= 85.0
                and mid_max >= max(160.0, side_med_luma + 105.0)
            ):
                center_emblem = True

    if has_center_emblem_hint is True:
        center_emblem = True

    # Sample fish marker RGB if detected
    fish_rgb: Optional[Tuple[int, int, int]] = None
    if det.fish_x is not None:
        fx = max(1, min(w - 2, int(round(det.fish_x))))
        fpatch = frame_bgr[py0:py1, max(0, fx - 1) : min(w, fx + 2)]
        if fpatch.size >= 3:
            fmed = np.median(fpatch.reshape(-1, 3), axis=0)
            fish_rgb = (int(round(float(fmed[2]))), int(round(float(fmed[1]))), int(round(float(fmed[0]))))

    # Fisch base bar width is ~30% at Control 0.0 (+0.1 Control ~= +10% bar width)
    ratio = max(0.0, min(1.0, float(det.bar_ratio)))
    est_ctrl: Optional[float] = round(ratio - 0.30, 2) if ratio > 0.0 else None
    pct = int(round(ratio * 100.0))

    if ratio > 0.0 and ratio < 0.145:
        width_tier = "Narrow"
        rec_track = "Predict"
        tier_profile = "Tryhard Rod (Predict)"
    elif ratio >= 0.275:
        width_tier = "Wide"
        rec_track = "Spam"
        tier_profile = "Onirifalx (Spam / High-Control)"
    else:
        width_tier = "Balanced"
        rec_track = "Hybrid"
        tier_profile = "Auto-Detect Rod"

    # Classify exact rod / bar style
    rod_mode = "Auto"
    rec_profile = "Auto-Detect Rod"
    confidence = "Medium"
    extra_tip = ""

    if lullaby_active:
        rod_name = "Lullaby Rod"
        rod_mode = "Lullaby"
        rec_profile = "Lullaby Rod (Metronome)"
        confidence = "High"
        extra_tip = " · Metronome detected (tip: Space reel input frees M1)"
    elif vinyl_active:
        rod_name = "Record Breaker"
        rod_mode = "Record Breaker"
        rec_profile = "Record Breaker (Vinyl QTE)"
        confidence = "High"
        extra_tip = " · Spinning vinyl QTE detected"
    elif zodiac_active:
        rod_name = "Stellarwave Melody"
        rod_mode = "Stellarwave"
        rec_profile = "Stellarwave Melody (Zodiac)"
        confidence = "High"
        extra_tip = " · Zodiac Wheel icons detected"
    elif det.bar_style == "custom" and side_med_luma <= 85.0 and med_sat <= 38.0 and center_emblem:
        rod_name = "Black Fairy Rod"
        rod_mode = "Black Fairy"
        rec_profile = "Black Fairy (Soul Judgement)"
        confidence = "High"
        extra_tip = " · Dark guitar bar + center emblem"
    elif det.bar_style == "classic" or (med_luma >= 175.0 and med_sat <= 36.0):
        rod_name = f"{width_tier} Classic Rod"
        rod_mode = "Auto"
        rec_profile = tier_profile if width_tier != "Balanced" else "Auto-Detect Rod"
        confidence = "High"
    else:
        # Colored / themed custom skin bar
        r, g, b = bar_rgb if bar_rgb is not None else (120, 120, 120)
        if med_luma <= 85.0 and med_sat <= 38.0:
            style_label = "Dark Framed Custom Rod"
        elif r >= 160 and g >= 120 and b <= 115 and (r - b) >= 45:
            style_label = "Gold / Solar Custom Rod"
        elif r >= 130 and (r - g) >= 36 and (r - b) >= 36:
            style_label = "Crimson Custom Rod"
        elif r >= 95 and b >= 110 and ((r + b) * 0.5 - g) >= 20:
            style_label = "Violet / Astral Custom Rod"
        elif b >= 120 and ((b - r) >= 24 or (g >= 140 and b >= 140)):
            style_label = "Cyan / Frost Custom Rod"
        elif g >= 110 and (g - r) >= 20 and (g - b) >= 16:
            style_label = "Emerald Custom Rod"
        else:
            style_label = f"{width_tier} Custom Rod"
        rod_name = style_label
        rod_mode = "Auto"
        rec_profile = "Auto-Detect Rod"
        confidence = "Medium"

    ctrl_str = f"Control {est_ctrl:+.2f}" if est_ctrl is not None else "Control —"
    prog_str = f" · Prog {int(round(progress * 100))}%" if progress is not None else ""
    rgb_str = f" · #{bar_rgb[0]:02X}{bar_rgb[1]:02X}{bar_rgb[2]:02X}" if bar_rgb is not None else ""

    summary = f"Detected: {rod_name} ({pct}% bar · {ctrl_str})"
    details = (
        f"Bar {det.bar_width:.0f}px / {det.track_width:.0f}px ({pct}% · {width_tier}) · "
        f"{ctrl_str} · Auto → {rec_track}{rgb_str}{prog_str}{extra_tip}"
    )

    return RodIdentification(
        detected=True,
        rod_name=rod_name,
        rod_mode=rod_mode,
        recommended_profile=rec_profile,
        recommended_tracking=rec_track,
        bar_style=det.bar_style or "bar",
        bar_ratio=ratio,
        bar_width_px=float(det.bar_width),
        track_width_px=float(det.track_width),
        est_control=est_ctrl,
        bar_rgb=bar_rgb,
        fish_rgb=fish_rgb,
        progress_pct=progress,
        confidence=confidence,
        summary=summary,
        details=details,
    )


def render_detection_diagnostic(
    frame_bgr: np.ndarray,
    det: BarDetection,
    out_path: str,
    progress: Optional[float] = None,
    rhythm_active: bool = False,
    rod_label: str = "",
) -> str:
    """
    Save an annotated diagnostic PNG showing exactly what tidecast.'s vision locked onto:
      - Bright green box around detected catch bar [bar_left..bar_right]
      - Bright cyan vertical crosshair on fish_x
      - Purple vertical markers on track_left / track_right
      - Status header strip with detected rod name, bar ratio, fish position, and progress %
    Inspired by Tideline's `debug_capture` tool.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 4:
        raise ValueError("Invalid diagnostic frame")

    h, w, _ = frame_bgr.shape
    header_h = 34
    # Convert BGR -> RGB canvas with dark status banner on top
    canvas = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    canvas[:header_h, :] = (16, 22, 34)
    canvas[header_h:, :] = frame_bgr[:, :, ::-1]

    def _hline(y: int, x0: int, x1: int, rgb: Tuple[int, int, int], thick: int = 2) -> None:
        for dy in range(thick):
            yy = header_h + y + dy
            if header_h <= yy < h + header_h:
                canvas[yy, max(0, x0) : min(w, x1 + 1)] = rgb

    def _vline(x: int, y0: int, y1: int, rgb: Tuple[int, int, int], thick: int = 2) -> None:
        for dx in range(thick):
            xx = x + dx
            if 0 <= xx < w:
                canvas[header_h + max(0, y0) : header_h + min(h, y1 + 1), xx] = rgb

    if det.active:
        r0, r1 = det.band_rows if det.band_rows is not None else (0, h - 1)
        if det.track_left is not None and det.track_right is not None:
            tl, tr = int(round(det.track_left)), int(round(det.track_right))
            _vline(tl, max(0, r0 - 8), min(h - 1, r1 + 8), (167, 139, 250), thick=2)
            _vline(tr, max(0, r0 - 8), min(h - 1, r1 + 8), (167, 139, 250), thick=2)
            _hline(r0, tl, tr, (167, 139, 250), thick=1)
            _hline(r1, tl, tr, (167, 139, 250), thick=1)
        if det.bar_left is not None and det.bar_right is not None:
            bl, br = int(round(det.bar_left)), int(round(det.bar_right))
            _hline(r0, bl, br, (52, 211, 153), thick=2)
            _hline(r1, bl, br, (52, 211, 153), thick=2)
            _vline(bl, r0, r1, (52, 211, 153), thick=2)
            _vline(br, r0, r1, (52, 211, 153), thick=2)
        if det.fish_x is not None:
            fx = int(round(det.fish_x))
            _vline(fx, max(0, r0 - 14), min(h - 1, r1 + 14), (56, 189, 248), thick=2)

    tag_prefix = f"LOCKED [{rod_label}]" if rod_label else f"LOCKED [{det.bar_style or 'bar'}]"
    status_txt = (
        f"{tag_prefix}  bar={det.bar_ratio * 100:.0f}% ({det.bar_width:.0f}px)"
        f"  fish={'%.0fpx' % det.fish_x if det.fish_x is not None else 'none'}"
        f"  track={det.track_width:.0f}px"
        + (f"  prog={progress * 100:.0f}%" if progress is not None else "")
        if det.active
        else ("RHYTHM 4K HIGHWAY DETECTED" if rhythm_active else "NO MINIGAME BAR DETECTED")
    )

    try:
        from PIL import Image, ImageDraw

        img = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(img)
        txt_col = (52, 211, 153) if (det.active or rhythm_active) else (248, 113, 113)
        draw.text((12, 10), status_txt, fill=txt_col)
        img.save(out_path, format="PNG")
    except Exception:
        # Pure-stdlib PNG writer fallback if Pillow is absent
        import struct
        import zlib

        ih, iw = canvas.shape[:2]
        raw = b"".join(b"\x00" + canvas[y].tobytes() for y in range(ih))

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return (
                struct.pack("!I", len(payload))
                + tag
                + payload
                + struct.pack("!I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack("!IIBBBBB", iw, ih, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 6))
            + _chunk(b"IEND", b"")
        )
        with open(out_path, "wb") as fh:
            fh.write(png)

    return status_txt

