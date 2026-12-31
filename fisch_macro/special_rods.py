"""External screen-vision solvers for all Fisch special rod minigames (pure NumPy, zero memory access).

Covers every special-minigame rod archetype in Roblox Fisch:
  - Lullaby Rod: Metronome pendulum + stationary beat-zone tracker & zero-miss rising-edge M1 gate
  - Tranquility Rod: 4-lane vertical rhythm highway detector & chord/hold-note solver (Downscroll & Upscroll)
  - Black Fairy & MiguRod: Center-timing horizontal QTE gauge solver (Soul Judgement / Retaliatory Counterattack)
  - Record Breaker: Polar radial vinyl QTE solver (spinning needle + stationary notch alignment)
  - Oppressor: Glowing projectile landing-zone intercept + parry + bounce parry
  - Noiseform: 3-zone temporal warning-flash tracker & beam intercept
  - Pinion's Aria / Nevermoor / Halibut Harpoon: Downward-moving note/icicle/harpoon interceptor
  - Remembrance: Dual-fish white-vs-dark peak tracker (maximize white coverage while dodging dark fish)
  - D.R.E.D.: Dual entangled fish midpoint coverage solver
  - Stellarwave Melody: Self-template NCC Zodiac icon matcher + quick click
  - Maelstrom / Lemonade Serenade / Acidgrinder: Charge-release pulse helper
  - xorcist / Dutchman's Rod: Timed Special Action Key spend helper
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import CustomActionTrigger, Rect, SpecialRodParams
from .vision import BarDetection, color_mask_bgr


# ---------------------------------------------------------------------------
# Key parsing & lightweight data models
# ---------------------------------------------------------------------------

def parse_rhythm_keys(spec: str) -> Tuple[str, str, str, str]:
    """Parse 4-lane rhythm key spec such as 'd,f,j,k', 'z,x,,,.', or 'left,down,up,right'."""
    default = ("d", "f", "j", "k")
    raw = (spec or "").strip().lower()
    if not raw:
        return default
    # Handle literal comma key inside comma-separated list (e.g. "z,x,,,.")
    normalized = raw.replace(",,,", ",comma,")
    parts: List[str] = []
    for tok in normalized.split(","):
        t = tok.strip()
        if not t:
            continue
        if t == "comma":
            t = ","
        elif t == "period":
            t = "."
        parts.append(t)
    if len(parts) < 4:
        return default
    return (parts[0], parts[1], parts[2], parts[3])


@dataclass(frozen=True)
class FishPeak:
    """Candidate fish indicator peak along the horizontal reeling track."""

    x: float  # in reel_rect coordinates
    score: float
    mean_luma: float
    mean_sat: float


@dataclass(frozen=True)
class MetronomeState:
    """Frame-by-frame readout of the Lullaby Rod metronome above the reeling bar."""

    active: bool
    beat_zones: Tuple[Tuple[float, float], ...] = ()
    pendulum_x: Optional[float] = None
    pendulum_vx: float = 0.0
    on_beat: bool = False
    zone_index: int = -1
    approaching_beat: bool = False


@dataclass(frozen=True)
class RhythmHighway:
    """Detected 4-lane vertical rhythm highway (Tranquility Rod)."""

    active: bool
    lane_centers: Tuple[int, int, int, int] = (0, 0, 0, 0)
    lane_width: int = 0
    receptor_y: int = 0
    highway_top: int = 0
    highway_bottom: int = 0
    confidence: float = 0.0


@dataclass(frozen=True)
class RhythmStep:
    """Per-frame 4-lane output for Tranquility Rod."""

    active: bool
    desired_down: Tuple[bool, bool, bool, bool] = (False, False, False, False)
    notes_hit: int = 0
    status_badge: str = ""


@dataclass(frozen=True)
class PreControlResult:
    """Special-rod decisions computed BEFORE PredictivePDController.update()."""

    target_fish_x: Optional[float] = None  # reel_rect X override (None = use standard det.fish_x)
    fire_special_key: bool = False
    fire_lullaby_click: bool = False  # Independent M1 beat click when Reel Input == Space
    click_screen_pos: Optional[Tuple[int, int]] = None
    status_badge: str = ""
    log_event: str = ""


@dataclass(frozen=True)
class PostControlResult:
    """Special-rod hold overrides computed AFTER PredictivePDController.update()."""

    hold_left_mouse: bool
    overridden: bool = False
    status_badge: str = ""
    log_event: str = ""


# ---------------------------------------------------------------------------
# Fast NumPy helpers
# ---------------------------------------------------------------------------

def _bgr_to_luma_sat(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return float32 (luma, chroma_sat) in [0, 255]."""
    b = frame_bgr[:, :, 0].astype(np.float32)
    g = frame_bgr[:, :, 1].astype(np.float32)
    r = frame_bgr[:, :, 2].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = cmax - cmin
    return luma, sat


def _box_mean_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """O(N) 1D moving average with reflect-clamped edges."""
    n = arr.shape[0]
    if n == 0 or radius <= 0:
        return arr.astype(np.float32, copy=True)
    r = min(radius, max(1, n - 1))
    padded = np.pad(arr.astype(np.float32), (r, r), mode="edge")
    csum = np.empty(padded.shape[0] + 1, dtype=np.float32)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    win = float(2 * r + 1)
    return (csum[2 * r + 1 :] - csum[:-2 * r - 1]) / win


def _extract_runs(mask_1d: np.ndarray, min_len: int = 2, max_gap: int = 1) -> List[Tuple[int, int]]:
    """Return list of (start, end_inclusive) True runs bridging gaps <= max_gap."""
    idx = np.where(mask_1d)[0]
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > (max_gap + 1))[0]
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = idx[0]
    if breaks.size > 0:
        ends[:-1] = idx[breaks]
        starts[1:] = idx[breaks + 1]
    ends[-1] = idx[-1]
    out: List[Tuple[int, int]] = []
    for s, e in zip(starts, ends):
        if int(e - s + 1) >= min_len:
            out.append((int(s), int(e)))
    return out


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# 1. Multi-Fish Peak Extraction (Remembrance & D.R.E.D.)
# ---------------------------------------------------------------------------

def extract_multi_fish_peaks(
    frame_bgr: np.ndarray,
    det: BarDetection,
    max_peaks: int = 4,
) -> List[FishPeak]:
    """
    Detect multiple vertical fish markers along the horizontal reeling track while
    suppressing the catch-bar's own left/right walls and rail ends.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    if w < 30 or h < 6:
        return []

    if det.band_rows is not None:
        r0 = max(0, min(h - 1, det.band_rows[0]))
        r1 = max(r0, min(h - 1, det.band_rows[1]))
    else:
        r0, r1 = 0, h - 1

    if det.track_left is not None and det.track_right is not None and det.track_width > 20.0:
        t0 = max(0, int(round(det.track_left)))
        t1 = min(w - 1, int(round(det.track_right)))
    else:
        t0, t1 = 0, w - 1

    tw = t1 - t0 + 1
    if tw < 24:
        return []

    strip = frame_bgr[r0 : r1 + 1, t0 : t1 + 1]
    luma, sat = _bgr_to_luma_sat(strip)
    col_luma = luma.mean(axis=0)
    col_sat = sat.mean(axis=0)

    # Local outer neighborhood background (exclude inner 5px fish width so fish doesn't bias bg)
    outer_r = max(8, min(18, tw // 28))
    inner_r = 2
    outer_avg = _box_mean_1d(col_luma, outer_r)
    inner_avg = _box_mean_1d(col_luma, inner_r)
    outer_w = float(2 * outer_r + 1)
    inner_w = float(2 * inner_r + 1)
    bg_luma = (outer_avg * outer_w - inner_avg * inner_w) / max(1.0, outer_w - inner_w)

    diff_1d = np.abs(col_luma - bg_luma)
    # Horizontal gradient spike across vertical fish edges
    gx = np.abs(np.diff(luma, axis=1)).mean(axis=0)
    col_gx = np.zeros(tw, dtype=np.float32)
    col_gx[:-1] = np.maximum(col_gx[:-1], gx)
    col_gx[1:] = np.maximum(col_gx[1:], gx)

    # Vertical coherence: real fish line spans most of the bar height
    sign_diff = np.sign(col_luma - bg_luma)[None, :]
    row_match = ((luma - bg_luma[None, :]) * sign_diff) >= 14.0
    v_coh = row_match.mean(axis=0)

    score = (diff_1d + 0.45 * col_gx) * (0.35 + 0.65 * v_coh)

    # Suppress outermost rail margins and the catch bar's own left/right border walls
    margin = max(4, int(round(tw * 0.012)))
    score[:margin] = 0.0
    score[-margin:] = 0.0
    wall_pad = max(5, int(round(tw * 0.012)))
    for wall_abs in (det.bar_left, det.bar_right):
        if wall_abs is not None:
            wx = int(round(wall_abs - t0))
            lo = max(0, wx - wall_pad)
            hi = min(tw, wx + wall_pad + 1)
            score[lo:hi] = 0.0

    # Greedy 1D NMS
    nms_rad = max(11, int(round(tw * 0.024)))
    work = score.copy()
    peaks: List[FishPeak] = []
    for _ in range(max_peaks):
        idx = int(np.argmax(work))
        best = float(work[idx])
        if best < 15.0:
            break
        # Refine sub-pixel centroid in ±2px window
        c0 = max(0, idx - 2)
        c1 = min(tw, idx + 3)
        weights = np.maximum(0.0, score[c0:c1])
        wsum = float(weights.sum())
        if wsum > 1e-6:
            cx = float(np.sum(np.arange(c0, c1, dtype=np.float32) * weights) / wsum)
        else:
            cx = float(idx)
        ml = float(col_luma[c0:c1].mean())
        ms = float(col_sat[c0:c1].mean())
        peaks.append(FishPeak(x=float(t0) + cx, score=best, mean_luma=ml, mean_sat=ms))
        work[max(0, idx - nms_rad) : min(tw, idx + nms_rad + 1)] = 0.0

    return peaks


class RemembranceTargetSolver:
    """
    Remembrance Rod: White fish grants progress + speed; Dark fish drains progress
    and actively chases the bar in Departed mode.
    Keeps the bright white fish inside the bar while offsetting bar center away from the dark fish.
    """

    def __init__(self) -> None:
        self._last_white_x: Optional[float] = None

    def step(self, frame_bgr: np.ndarray, det: BarDetection) -> Tuple[Optional[float], str]:
        peaks = extract_multi_fish_peaks(frame_bgr, det, max_peaks=4)
        if not peaks:
            return None, "Remembrance · Tracking"

        # Identify white fish (brightest low-saturation peak)
        white_candidates = [p for p in peaks if p.mean_luma >= 150.0]
        if white_candidates:
            # Prefer highest brightness; break ties by continuity
            white = max(
                white_candidates,
                key=lambda p: p.mean_luma + 0.35 * p.score - (
                    0.15 * abs(p.x - self._last_white_x) if self._last_white_x is not None else 0.0
                ),
            )
        else:
            white = max(peaks, key=lambda p: p.mean_luma)

        self._last_white_x = white.x

        # Identify dark fish (significantly darker peak distinct from white fish)
        dark_candidates = [
            p
            for p in peaks
            if abs(p.x - white.x) >= 12.0
            and p.mean_luma <= 125.0
            and (white.mean_luma - p.mean_luma) >= 40.0
        ]
        if not dark_candidates:
            return white.x, "Remembrance · White Lock"

        # Pick dark fish closest to bar / white fish
        bar_c = det.bar_center if det.bar_center is not None else white.x
        dark = min(dark_candidates, key=lambda p: abs(p.x - bar_c))

        half_bar = max(12.0, det.bar_width * 0.5)
        safe_inner = max(5.0, half_bar * 0.16)
        dodge_clear = half_bar + max(7.0, half_bar * 0.14)
        dist = dark.x - white.x

        target = white.x
        dodging = False
        if 0.0 < dist <= dodge_clear:
            # Dark fish is on the right -> shift bar left without dropping white fish out the right edge
            min_target = white.x - (half_bar - safe_inner)
            avoid_target = dark.x - dodge_clear
            target = max(min_target, min(white.x, avoid_target))
            dodging = abs(target - white.x) >= 2.0
        elif -dodge_clear <= dist < 0.0:
            # Dark fish is on the left -> shift bar right without dropping white fish out the left edge
            max_target = white.x + (half_bar - safe_inner)
            avoid_target = dark.x + dodge_clear
            target = min(max_target, max(white.x, avoid_target))
            dodging = abs(target - white.x) >= 2.0

        t_lo = (det.track_left + 4.0) if det.track_left is not None else 4.0
        t_hi = (det.track_right - 4.0) if det.track_right is not None else float(frame_bgr.shape[1] - 4)
        target = max(t_lo, min(t_hi, target))
        badge = "Remembrance · Dodging Dark" if dodging else "Remembrance · White Lock"
        return target, badge


class DREDTargetSolver:
    """
    D.R.E.D. Rod: Two entangled fish on the track. Covering both simultaneously grants
    1.2x progress + periodic lock + OVERDRIVE (+30%).
    """

    def __init__(self) -> None:
        self._last_single_x: Optional[float] = None

    def step(self, frame_bgr: np.ndarray, det: BarDetection) -> Tuple[Optional[float], str]:
        peaks = extract_multi_fish_peaks(frame_bgr, det, max_peaks=3)
        if len(peaks) < 2:
            if peaks:
                self._last_single_x = peaks[0].x
                return peaks[0].x, "D.R.E.D. · Single Lock"
            return None, "D.R.E.D."

        p1, p2 = peaks[0], peaks[1]
        if p2.score < 0.42 * p1.score:
            self._last_single_x = p1.x
            return p1.x, "D.R.E.D. · Single Lock"

        bar_w = max(20.0, det.bar_width)
        dist = abs(p1.x - p2.x)
        if dist <= bar_w * 0.84:
            mid = 0.5 * (p1.x + p2.x)
            self._last_single_x = mid
            return mid, "D.R.E.D. · Dual Lock"

        # Too far apart for simultaneous coverage -> stay smoothly locked on the closer fish
        anchor = self._last_single_x if self._last_single_x is not None else (det.bar_center or p1.x)
        chosen = p1 if abs(p1.x - anchor) <= abs(p2.x - anchor) else p2
        self._last_single_x = chosen.x
        return chosen.x, "D.R.E.D. · Split Track"


# ---------------------------------------------------------------------------
# 2. Lullaby Rod Metronome Tracker & Zero-Miss Beat Gate
# ---------------------------------------------------------------------------

class LullabyMetronomeTracker:
    """
    Tracks Lullaby Rod's metronome UI above the reeling bar:
      - Stationary bright white beat sections (1-4 zones)
      - Swinging pendulum arm (motion relative to rolling EMA background)
      - Lead-compensated on-beat prediction so rising-edge M1 clicks never miss.
    """

    def __init__(self, lead_s: float = 0.018) -> None:
        self._lead_s = lead_s
        self._bg_luma: Optional[np.ndarray] = None
        self._prev_luma: Optional[np.ndarray] = None
        self._frames: int = 0
        self._band_rows: Optional[Tuple[int, int]] = None
        self._beat_zones: List[Tuple[float, float]] = []
        self._pendulum_x: Optional[float] = None
        self._pendulum_vx: float = 0.0
        self._pendulum_hits: int = 0
        # Tideline-inspired dual-patch rolling-median fallback (left/right outer lit zones)
        self._patch_hist: List[List[np.ndarray]] = [[], []]
        self._patch_over: List[bool] = [False, False]
        self._patch_accum_s: float = 0.0
        self._elapsed_s: float = 0.0

    def reset(self) -> None:
        self._bg_luma = None
        self._prev_luma = None
        self._frames = 0
        self._band_rows = None
        self._beat_zones.clear()
        self._pendulum_x = None
        self._pendulum_vx = 0.0
        self._pendulum_hits = 0
        self._patch_hist = [[], []]
        self._patch_over = [False, False]
        self._patch_accum_s = 0.0
        self._elapsed_s = 0.0

    def _update_dual_patch_fallback(
        self,
        upper_bgr: np.ndarray,
        dt: float,
        bar_height: Optional[int],
    ) -> Optional[MetronomeState]:
        """
        Tideline-inspired dual-patch rolling-median detector for Lullaby's left/right outer
        lit beat blocks at (center ± 3.2*bar_h, bottom - 0.45*bar_h). Activates only as a
        fallback when primary white-block + pendulum segmentation hasn't locked.
        """
        h, w = upper_bgr.shape[:2]
        tall = max(14, min(64, int(bar_height) if bar_height is not None and bar_height > 0 else int(round(h * 0.22))))
        size = max(4, int(round(0.6 * tall)))
        half = size // 2
        cy = max(half, min(h - half - 1, h - max(6, int(round(0.45 * tall)))))
        cx_mid = w * 0.5

        self._patch_accum_s += dt
        sample_now = self._patch_accum_s >= 0.075
        if sample_now:
            self._patch_accum_s = 0.0

        triggered_idx = -1
        for i, side in enumerate((-1.0, 1.0)):
            cx = int(round(cx_mid + side * 3.2 * tall))
            x0 = max(0, min(w - size, cx - half))
            y0 = max(0, min(h - size, cy - half))
            patch = upper_bgr[y0 : y0 + size, x0 : x0 + size].astype(np.int16)
            hist = self._patch_hist[i]
            if len(hist) >= 8 and hist[0].shape == patch.shape:
                usual = np.median(np.stack(hist, axis=0), axis=0)
                diff_max = np.max(np.abs(patch - usual), axis=2)
                changed = float(np.mean(diff_max > 50.0))
                if changed > 0.20 and not self._patch_over[i]:
                    self._patch_over[i] = True
                    triggered_idx = 10 + i
                elif changed < 0.08:
                    self._patch_over[i] = False
            if sample_now:
                if hist and hist[0].shape != patch.shape:
                    hist.clear()
                hist.append(patch)
                if len(hist) > 30:
                    del hist[:-30]

        if triggered_idx >= 0:
            return MetronomeState(
                active=True,
                on_beat=True,
                zone_index=triggered_idx,
            )
        if len(self._patch_hist[0]) >= 8:
            return MetronomeState(
                active=True,
                on_beat=any(self._patch_over),
                zone_index=10 if self._patch_over[0] else (11 if self._patch_over[1] else -1),
            )
        return None

    def update(
        self,
        upper_bgr: np.ndarray,
        dt: float,
        bar_height: Optional[int] = None,
    ) -> MetronomeState:
        if upper_bgr is None or upper_bgr.size == 0:
            return MetronomeState(active=False)
        h, w = upper_bgr.shape[:2]
        if w < 60 or h < 18:
            return MetronomeState(active=False)

        dt = max(1e-3, min(dt, 0.12))
        self._elapsed_s += dt
        luma, sat = _bgr_to_luma_sat(upper_bgr)
        self._frames += 1

        # Always feed the lightweight dual-patch fallback history so it's warm if primary misses
        patch_state = self._update_dual_patch_fallback(upper_bgr, dt, bar_height)

        if self._bg_luma is None or self._bg_luma.shape != luma.shape:
            self._bg_luma = luma.copy()
            self._prev_luma = luma.copy()
            return MetronomeState(active=False)

        # Update slow background EMA (stationary beat squares stay bright; moving pendulum averages out)
        alpha = 0.25 if self._frames <= 4 else 0.07
        self._bg_luma = alpha * luma + (1.0 - alpha) * self._bg_luma

        # 1. Detect stationary bright white beat blocks
        white_mask = (self._bg_luma >= 195.0) & (sat <= 68.0)
        row_white_frac = white_mask.mean(axis=1)
        # Valid metronome rows have compact white squares (not blank, not huge bright sky > 52%)
        cand_rows = (row_white_frac >= 0.025) & (row_white_frac <= 0.52)
        row_runs = _extract_runs(cand_rows, min_len=max(4, int(h * 0.03)), max_gap=2)

        best_band: Optional[Tuple[int, int]] = None
        best_zones: List[Tuple[float, float]] = []
        best_band_score = 0.0
        min_zw = max(5, int(round(w * 0.012)))
        max_zw = max(min_zw + 6, int(round(w * 0.16)))

        for ry0, ry1 in row_runs:
            rh = ry1 - ry0 + 1
            if rh > int(h * 0.48):
                continue
            col_frac = white_mask[ry0 : ry1 + 1, :].mean(axis=0)
            z_runs = _extract_runs(col_frac >= 0.45, min_len=min_zw, max_gap=3)
            valid_z = [(float(s), float(e)) for s, e in z_runs if min_zw <= (e - s + 1) <= max_zw]
            if 1 <= len(valid_z) <= 6:
                # Favor bands with clean solid rectangular blocks near horizontal center
                band_score = float(len(valid_z)) * 20.0 + float(rh) * 0.6
                if self._band_rows is not None:
                    prev_mid = 0.5 * (self._band_rows[0] + self._band_rows[1])
                    cur_mid = 0.5 * (ry0 + ry1)
                    if abs(cur_mid - prev_mid) <= 12.0:
                        band_score += 25.0
                if band_score > best_band_score:
                    best_band_score = band_score
                    best_band = (ry0, ry1)
                    best_zones = valid_z

        if best_band is not None and best_zones:
            self._band_rows = best_band
            # Keep beat zones stable even if the pendulum briefly masks a slice of a block
            if not self._beat_zones or len(best_zones) >= len(self._beat_zones):
                self._beat_zones = best_zones
            else:
                # Merge overlapping updates without dropping stationary zones mid-sweep
                merged = list(best_zones)
                for ox0, ox1 in self._beat_zones:
                    if not any(not (nx1 < ox0 - 4 or nx0 > ox1 + 4) for nx0, nx1 in merged):
                        # Verify old zone is still mostly white in bg
                        x0i, x1i = max(0, int(ox0)), min(w, int(ox1) + 1)
                        if white_mask[best_band[0] : best_band[1] + 1, x0i:x1i].mean() >= 0.30:
                            merged.append((ox0, ox1))
                merged.sort(key=lambda z: z[0])
                self._beat_zones = merged

        if self._band_rows is None or not self._beat_zones:
            self._prev_luma = luma.copy()
            if patch_state is not None and self._elapsed_s >= 0.75:
                return patch_state
            return MetronomeState(active=False)

        # 2. Track swinging pendulum via temporal motion inside & slightly around the metronome band
        my0 = max(0, self._band_rows[0] - 10)
        my1 = min(h - 1, self._band_rows[1] + 10)
        diff_bg = np.abs(luma[my0 : my1 + 1, :] - self._bg_luma[my0 : my1 + 1, :])
        diff_prev = np.abs(luma[my0 : my1 + 1, :] - self._prev_luma[my0 : my1 + 1, :])
        motion = 0.65 * diff_bg + 0.35 * diff_prev
        self._prev_luma = luma.copy()

        # Vertical coherence filters out speckles: pendulum arm spans multiple rows
        v_hit = (motion >= 14.0).mean(axis=0)
        col_energy = motion.mean(axis=0) * (0.25 + 0.75 * v_hit)

        # Restrict search around the metronome's horizontal span (beat zones ± 25% of width)
        span_lo = max(0, int(self._beat_zones[0][0] - w * 0.28))
        span_hi = min(w - 1, int(self._beat_zones[-1][1] + w * 0.28))
        sub = col_energy[span_lo : span_hi + 1]
        if sub.size < 10:
            return MetronomeState(active=False)

        best_i = int(np.argmax(sub))
        peak_val = float(sub[best_i])
        if peak_val >= 11.0:
            p0 = max(0, best_i - 3)
            p1 = min(sub.size, best_i + 4)
            wts = np.maximum(0.0, sub[p0:p1])
            wsum = float(wts.sum())
            px = float(span_lo) + (
                float(np.sum(np.arange(p0, p1, dtype=np.float32) * wts) / wsum)
                if wsum > 1e-6
                else float(best_i)
            )
            if self._pendulum_x is not None:
                dx = px - self._pendulum_x
                if abs(dx) <= w * 0.30:
                    raw_vx = max(-w * 4.0, min(w * 4.0, dx / dt))
                    self._pendulum_vx = 0.50 * raw_vx + 0.50 * self._pendulum_vx
                    self._pendulum_x = px
                    self._pendulum_hits += 1
                else:
                    # Reject 1-frame outlier jump
                    self._pendulum_x = max(0.0, min(float(w - 1), self._pendulum_x + self._pendulum_vx * dt))
            else:
                self._pendulum_x = px
                self._pendulum_hits = 1
        elif self._pendulum_x is not None:
            # Coast briefly across low-contrast frames
            self._pendulum_x = max(0.0, min(float(w - 1), self._pendulum_x + self._pendulum_vx * dt))

        if self._pendulum_x is None or self._pendulum_hits < 2:
            if patch_state is not None and patch_state.on_beat and self._elapsed_s >= 0.75:
                return patch_state
            return MetronomeState(
                active=False,
                beat_zones=tuple(self._beat_zones),
                pendulum_x=self._pendulum_x,
                pendulum_vx=self._pendulum_vx,
            )

        pred_x = self._pendulum_x + self._pendulum_vx * self._lead_s
        lookahead_x = self._pendulum_x + self._pendulum_vx * 0.065
        on_beat = False
        zone_idx = -1
        approaching = False

        for zi, (z0, z1) in enumerate(self._beat_zones):
            zw = max(2.0, z1 - z0)
            inset = min(2.0, zw * 0.12)
            lo = z0 + inset
            hi = z1 - inset
            # Require predicted position strictly inside the beat block (and current position very close or inside)
            if lo <= pred_x <= hi and (z0 - 8.0) <= self._pendulum_x <= (z1 + 8.0):
                on_beat = True
                zone_idx = zi
                break
            if not (z0 <= self._pendulum_x <= z1) and (lo <= lookahead_x <= hi):
                approaching = True

        return MetronomeState(
            active=True,
            beat_zones=tuple(self._beat_zones),
            pendulum_x=self._pendulum_x,
            pendulum_vx=self._pendulum_vx,
            on_beat=on_beat,
            zone_index=zone_idx,
            approaching_beat=approaching,
        )


class LullabyBeatGate:
    """
    Zero-miss M1 rising-edge gate for Lullaby Rod.

    In Fisch, Lullaby Rod counts ONLY a rising edge (`mouse_down`) off-beat as a miss.
    Holding M1 across beats or releasing M1 off-beat NEVER counts as a miss.
    """

    def __init__(self, strict_zero_miss: bool = True, auto_tap_beats: bool = True) -> None:
        self.strict_zero_miss = strict_zero_miss
        self.auto_tap_beats = auto_tap_beats
        self.beats_hit: int = 0
        self._in_beat_clicked: bool = False
        self._last_zone_idx: int = -1
        self._last_dir: int = 0
        self._pre_beat_release_cooldown: float = 0.0

    def decide(
        self,
        pd_want_hold: bool,
        currently_holding: bool,
        metro: MetronomeState,
        error_px: float,
        bar_width: float,
        dt: float,
    ) -> PostControlResult:
        if self._pre_beat_release_cooldown > 0.0:
            self._pre_beat_release_cooldown = max(0.0, self._pre_beat_release_cooldown - dt)

        if not metro.active:
            return PostControlResult(
                hold_left_mouse=pd_want_hold,
                overridden=False,
                status_badge="Lullaby · Scanning Metronome",
            )

        # Reset fresh-beat latch whenever pendulum exits a beat zone or changes swing direction
        cur_dir = 1 if metro.pendulum_vx > 12.0 else (-1 if metro.pendulum_vx < -12.0 else self._last_dir)
        if not metro.on_beat:
            self._in_beat_clicked = False
        elif metro.zone_index != self._last_zone_idx or (cur_dir != 0 and cur_dir != self._last_dir):
            self._in_beat_clicked = False
        self._last_zone_idx = metro.zone_index
        if cur_dir != 0:
            self._last_dir = cur_dir

        fresh_beat = metro.on_beat and not self._in_beat_clicked
        bw = max(30.0, bar_width)

        # Case 1: Already holding M1 (holding & releasing are both 100% miss-free)
        if currently_holding:
            # Optional proactive beat-tap prep: briefly release right before an approaching beat
            # when fish is comfortably centered inside the wide 55% bar so we can tap the fresh beat!
            if (
                self.auto_tap_beats
                and metro.approaching_beat
                and self._pre_beat_release_cooldown <= 0.0
                and abs(error_px) <= bw * 0.24
            ):
                self._pre_beat_release_cooldown = 0.22
                return PostControlResult(
                    hold_left_mouse=False,
                    overridden=True,
                    status_badge=f"Lullaby · Prep Beat ({self.beats_hit} hits)",
                )
            if pd_want_hold:
                return PostControlResult(
                    hold_left_mouse=True,
                    overridden=False,
                    status_badge=f"Lullaby · Hold ({self.beats_hit} hits)",
                )
            # PD wants to release -> safe! Only avoid tiny premature flickers when fish is right of center
            if error_px > -bw * 0.06 and not metro.approaching_beat:
                return PostControlResult(
                    hold_left_mouse=True,
                    overridden=True,
                    status_badge=f"Lullaby · Hold ({self.beats_hit} hits)",
                )
            return PostControlResult(
                hold_left_mouse=False,
                overridden=False,
                status_badge=f"Lullaby · Drift ({self.beats_hit} hits)",
            )

        # Case 2: Currently NOT holding M1 -> initiating True is a RISING EDGE!
        if pd_want_hold:
            if metro.on_beat:
                self._in_beat_clicked = True
                self.beats_hit += 1
                return PostControlResult(
                    hold_left_mouse=True,
                    overridden=False,
                    status_badge=f"Lullaby · Beat #{self.beats_hit}",
                    log_event=f"Lullaby beat #{self.beats_hit} hit" if self.beats_hit <= 3 or self.beats_hit % 5 == 0 else "",
                )
            # Off-beat rising edge -> MUST BLOCK in strict mode!
            if self.strict_zero_miss or error_px < bw * 0.48:
                return PostControlResult(
                    hold_left_mouse=False,
                    overridden=True,
                    status_badge=f"Lullaby · Wait Beat ({self.beats_hit} hits)",
                )
            return PostControlResult(
                hold_left_mouse=True,
                overridden=False,
                status_badge=f"Lullaby · Rescue ({self.beats_hit} hits)",
            )

        # Case 3: Not holding & PD wants False -> tap a fresh beat for free buff/progress if safe!
        if self.auto_tap_beats and fresh_beat and error_px > -bw * 0.34:
            self._in_beat_clicked = True
            self.beats_hit += 1
            return PostControlResult(
                hold_left_mouse=True,
                overridden=True,
                status_badge=f"Lullaby · Tap Beat #{self.beats_hit}",
                log_event=f"Lullaby beat #{self.beats_hit} tapped" if self.beats_hit <= 3 or self.beats_hit % 5 == 0 else "",
            )

        return PostControlResult(
            hold_left_mouse=False,
            overridden=False,
            status_badge=f"Lullaby · Sync ({self.beats_hit} hits)",
        )


# ---------------------------------------------------------------------------
# 3. Center-Timing Horizontal QTE Solver (Black Fairy Soul Judgement & MiguRod)
# ---------------------------------------------------------------------------

class CenterTimingQTESolver:
    """
    Detects horizontal center-hit timing QTE gauges above the reeling bar:
      - Black Fairy Rod: Soul Judgement knife gauge (+55% progress + 4s stun)
      - MiguRod: Retaliatory Counterattack QTE (+20% progress)

    Requires BOTH a compact centered horizontal gauge AND >=3 velocity-consistent
    frames of a narrow sliding cursor approaching horizontal center (zero false fires).
    """

    def __init__(self, lead_s: float = 0.022, cooldown_s: float = 1.2) -> None:
        self._lead_s = lead_s
        self._cooldown_s = cooldown_s
        self._cooldown_rem: float = 0.0
        self._prev_luma: Optional[np.ndarray] = None
        self._bg_luma: Optional[np.ndarray] = None
        self._cursor_x: Optional[float] = None
        self._cursor_vx: float = 0.0
        self._consistent_frames: int = 0
        self._last_sign: int = 0
        self.hits: int = 0

    def reset(self) -> None:
        self._cooldown_rem = 0.0
        self._prev_luma = None
        self._bg_luma = None
        self._cursor_x = None
        self._cursor_vx = 0.0
        self._consistent_frames = 0
        self._last_sign = 0

    def update(self, upper_bgr: np.ndarray, dt: float) -> Tuple[bool, str]:
        if upper_bgr is None or upper_bgr.size == 0:
            return False, ""
        dt = max(1e-3, min(dt, 0.12))
        if self._cooldown_rem > 0.0:
            self._cooldown_rem = max(0.0, self._cooldown_rem - dt)

        h, w = upper_bgr.shape[:2]
        if w < 80 or h < 20:
            return False, ""

        luma, _ = _bgr_to_luma_sat(upper_bgr)
        if self._prev_luma is None or self._prev_luma.shape != luma.shape:
            self._prev_luma = luma.copy()
            self._bg_luma = luma.copy()
            return False, ""

        self._bg_luma = 0.10 * luma + 0.90 * self._bg_luma
        fdiff = np.abs(luma - self._prev_luma)
        self._prev_luma = luma.copy()

        # Locate compact centered horizontal QTE gauge via crisp top/bottom horizontal edges
        gy = np.abs(np.diff(luma, axis=0))  # (h-1, w)
        row_edge = gy.mean(axis=1)
        # Find best pair of strong horizontal edge rows separated by 6..44px
        min_gh = max(6, int(round(h * 0.05)))
        max_gh = min(h - 2, max(20, int(round(h * 0.36))))

        # Require a single sharp high-motion vertical indicator somewhere in the frame first (O(HW) fast exit!)
        if float(fdiff.max()) < 28.0:
            self._consistent_frames = 0
            return False, ""

        # Candidate rows with crisp horizontal borders OR active vertical-cursor motion
        row_motion_max = fdiff.max(axis=1)
        active_rows = row_motion_max >= 24.0
        motion_runs = _extract_runs(active_rows, min_len=min_gh, max_gap=2)
        if not motion_runs:
            self._consistent_frames = 0
            return False, ""

        best_gauge: Optional[Tuple[int, int, int, int]] = None  # (r0, r1, g0, g1)
        best_g_score = 0.0
        mid_w = w * 0.5
        for ry0, ry1 in motion_runs:
            rh = ry1 - ry0 + 1
            if rh < min_gh or rh > max_gh:
                continue
            # Check horizontal border span directly at top & bottom of this motion band
            top_r = max(0, ry0 - 2)
            bot_r = min(h - 2, ry1 + 1)
            edge_profile = np.maximum(
                gy[max(0, top_r - 1) : min(h - 1, top_r + 3), :].max(axis=0),
                gy[max(0, bot_r - 2) : min(h - 1, bot_r + 2), :].max(axis=0),
            )
            # Also accept dark/framed gauge interior contrasting against ambient background
            band_runs = _extract_runs(edge_profile >= 18.0, min_len=int(w * 0.14), max_gap=6)
            for gx0, gx1 in band_runs:
                gw = gx1 - gx0 + 1
                if gw < int(w * 0.14) or gw > int(w * 0.72):
                    continue
                gcx = 0.5 * (gx0 + gx1)
                if abs(gcx - mid_w) > w * 0.22:
                    continue
                g_score = float(edge_profile[gx0 : gx1 + 1].mean()) + 0.5 * float(
                    fdiff[ry0 : ry1 + 1, gx0 : gx1 + 1].max()
                )
                if g_score > best_g_score:
                    best_g_score = g_score
                    best_gauge = (ry0, ry1, gx0, gx1)

        if best_gauge is None:
            self._consistent_frames = 0
            return False, ""

        ry0, ry1, gx0, gx1 = best_gauge
        gw = float(gx1 - gx0 + 1)
        center_x = 0.5 * (gx0 + gx1)

        # Track the narrow moving vertical cursor inside the gauge
        sub_m = fdiff[ry0 : ry1 + 1, gx0 : gx1 + 1]
        v_hit = (sub_m >= 22.0).mean(axis=0)
        col_m = sub_m.mean(axis=0) * (0.2 + 0.8 * v_hit)

        # Reject wide full-screen flashes (cursor must be narrow <= 18% of gauge width)
        hot_cols = int(np.sum(col_m >= max(10.0, float(col_m.max()) * 0.45)))
        if hot_cols == 0 or hot_cols > max(12, int(gw * 0.20)):
            self._consistent_frames = 0
            return False, ""

        peak_i = int(np.argmax(col_m))
        if float(col_m[peak_i]) < 12.0:
            self._consistent_frames = 0
            return False, ""

        p0 = max(0, peak_i - 2)
        p1 = min(col_m.size, peak_i + 3)
        wts = np.maximum(0.0, col_m[p0:p1])
        cx_local = float(np.sum(np.arange(p0, p1, dtype=np.float32) * wts) / max(1e-6, float(wts.sum())))
        cur_x = float(gx0) + cx_local

        if self._cursor_x is not None:
            dx = cur_x - self._cursor_x
            raw_vx = dx / dt
            if gw * 0.14 <= abs(raw_vx) <= gw * 4.5:
                sign = 1 if raw_vx > 0 else -1
                if sign == self._last_sign:
                    self._consistent_frames += 1
                    self._cursor_vx = 0.55 * raw_vx + 0.45 * self._cursor_vx
                else:
                    self._consistent_frames = 1
                    self._cursor_vx = raw_vx
                    self._last_sign = sign
            else:
                self._consistent_frames = 0
        else:
            self._consistent_frames = 1
            self._cursor_vx = 0.0
        self._cursor_x = cur_x

        if self._cooldown_rem > 0.0 or self._consistent_frames < 3:
            return False, "QTE · Tracking" if self._consistent_frames >= 2 else ""

        pred_x = cur_x + self._cursor_vx * self._lead_s
        err_now = cur_x - center_x
        err_pred = pred_x - center_x
        tol = max(4.5, gw * 0.055)
        approaching = (err_now * self._cursor_vx) <= 0.0 or abs(err_now) <= tol
        crossed = (err_now * err_pred) <= 0.0 and abs(err_now) <= gw * 0.18

        if approaching and (abs(err_pred) <= tol or crossed):
            self.hits += 1
            self._cooldown_rem = self._cooldown_s
            self._consistent_frames = 0
            return True, f"QTE HIT #{self.hits}"

        return False, "QTE · Armed"


# ---------------------------------------------------------------------------
# 4. Radial Vinyl QTE Solver (Record Breaker)
# ---------------------------------------------------------------------------

class RadialVinylQTESolver:
    """
    Record Breaker spinning vinyl QTE solver:
      - Locates the circular vinyl ring in the upper ROI
      - Samples 72 angular bins around the rim
      - Identifies the stationary bright/chromatic target notch vs rotating needle
      - Fires Special Action Key with lead compensation on notch alignment.
    """

    N_BINS = 72

    def __init__(self, lead_s: float = 0.024, cooldown_s: float = 1.6) -> None:
        self._lead_s = lead_s
        self._cooldown_s = cooldown_s
        self._cooldown_rem: float = 0.0
        self._ring_geom: Optional[Tuple[float, float, float]] = None  # (cx, cy, radius)
        self._bg_luma_ring: Optional[np.ndarray] = None
        self._bg_sat_ring: Optional[np.ndarray] = None
        self._prev_luma_ring: Optional[np.ndarray] = None
        self._needle_angle: Optional[float] = None
        self._omega: float = 0.0
        self._consistent_frames: int = 0
        self._angles = np.linspace(0.0, 2.0 * math.pi, self.N_BINS, endpoint=False, dtype=np.float32)
        self._cos_a = np.cos(self._angles)
        self._sin_a = np.sin(self._angles)
        self.hits: int = 0

    def reset(self) -> None:
        self._cooldown_rem = 0.0
        self._ring_geom = None
        self._bg_luma_ring = None
        self._bg_sat_ring = None
        self._prev_luma_ring = None
        self._needle_angle = None
        self._omega = 0.0
        self._consistent_frames = 0

    def _find_vinyl_circle(self, luma: np.ndarray, sat: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Locate dark vinyl disc or bright circular rim near upper-center."""
        h, w = luma.shape
        # Check dark disc mask (vinyl interior is typically very dark charcoal/black)
        dark = (luma <= 70.0) & (sat <= 55.0)
        ys, xs = np.where(dark)
        if ys.size >= 200:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if 28 <= bw <= int(w * 0.65) and 28 <= bh <= int(h * 0.96):
                aspect = max(bw, bh) / max(1, min(bw, bh))
                if aspect <= 1.35:
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1)
                    rad = 0.25 * (bw + bh)
                    # Verify circularity (pixels inside disc vs corners of bbox)
                    fill = ys.size / float(bw * bh)
                    if 0.45 <= fill <= 0.92 and rad >= 16.0:
                        return (cx, cy, rad)
        return None

    def _sample_ring(
        self, luma: np.ndarray, sat: np.ndarray, cx: float, cy: float, radius: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = luma.shape
        r_fracs = (0.72, 0.84, 0.95)
        ring_l = np.zeros(self.N_BINS, dtype=np.float32)
        ring_s = np.zeros(self.N_BINS, dtype=np.float32)
        for rf in r_fracs:
            rr = radius * rf
            xs = np.clip(np.round(cx + rr * self._cos_a).astype(np.int32), 0, w - 1)
            ys = np.clip(np.round(cy + rr * self._sin_a).astype(np.int32), 0, h - 1)
            ring_l += luma[ys, xs]
            ring_s += sat[ys, xs]
        inv = 1.0 / len(r_fracs)
        return ring_l * inv, ring_s * inv

    def update(self, upper_bgr: np.ndarray, dt: float) -> Tuple[bool, str]:
        if upper_bgr is None or upper_bgr.size == 0:
            return False, ""
        dt = max(1e-3, min(dt, 0.12))
        if self._cooldown_rem > 0.0:
            self._cooldown_rem = max(0.0, self._cooldown_rem - dt)

        h, w = upper_bgr.shape[:2]
        if w < 60 or h < 40:
            return False, ""

        luma, sat = _bgr_to_luma_sat(upper_bgr)
        geom = self._find_vinyl_circle(luma, sat)
        if geom is None:
            if self._ring_geom is None:
                return False, ""
            self._consistent_frames = 0
            self._ring_geom = None
            return False, ""

        if self._ring_geom is None or abs(geom[2] - self._ring_geom[2]) > 8.0:
            self._ring_geom = geom
            self._bg_luma_ring = None
            self._prev_luma_ring = None
            self._needle_angle = None
            self._consistent_frames = 0

        cx, cy, rad = self._ring_geom
        cur_l, cur_s = self._sample_ring(luma, sat, cx, cy, rad)
        if self._bg_luma_ring is None:
            self._bg_luma_ring = cur_l.copy()
            self._bg_sat_ring = cur_s.copy()
            self._prev_luma_ring = cur_l.copy()
            return False, "Vinyl · Locking"

        self._bg_luma_ring = 0.09 * cur_l + 0.91 * self._bg_luma_ring
        self._bg_sat_ring = 0.09 * cur_s + 0.91 * self._bg_sat_ring

        # Stationary target notch: circular centroid of peak chromatic/bright stationary rim arc
        notch_score = (self._bg_sat_ring - float(np.median(self._bg_sat_ring))) + 0.65 * (
            self._bg_luma_ring - float(np.median(self._bg_luma_ring))
        )
        max_ns = float(notch_score.max())
        if max_ns < 22.0:
            self._prev_luma_ring = cur_l.copy()
            return False, ""
        notch_mask = notch_score >= max(16.0, max_ns * 0.65)
        nw = np.where(notch_mask, np.maximum(0.0, notch_score), 0.0)
        target_angle = math.atan2(float(np.sum(nw * self._sin_a)), float(np.sum(nw * self._cos_a))) % (
            2.0 * math.pi
        )

        # Moving needle: strongest temporal motion bin along the ring
        motion = 0.65 * np.abs(cur_l - self._bg_luma_ring) + 0.35 * np.abs(cur_l - self._prev_luma_ring)
        self._prev_luma_ring = cur_l.copy()
        n_idx = int(np.argmax(motion))
        if float(motion[n_idx]) < 14.0:
            return False, "Vinyl · Armed"

        # Circular sub-bin refinement
        n_prev = (n_idx - 1) % self.N_BINS
        n_next = (n_idx + 1) % self.N_BINS
        w_sum = float(motion[n_prev] + motion[n_idx] + motion[n_next])
        step_rad = 2.0 * math.pi / self.N_BINS
        delta_bin = float(motion[n_next] - motion[n_prev]) / max(1e-6, w_sum)
        needle_angle = (float(self._angles[n_idx]) + delta_bin * step_rad) % (2.0 * math.pi)

        if self._needle_angle is not None:
            dtheta = _wrap_pi(needle_angle - self._needle_angle)
            raw_omega = dtheta / dt
            if 0.6 <= abs(raw_omega) <= 18.0:
                if self._consistent_frames == 0 or (raw_omega * self._omega) > 0:
                    self._consistent_frames += 1
                    self._omega = 0.50 * raw_omega + 0.50 * self._omega if self._consistent_frames > 1 else raw_omega
                else:
                    self._consistent_frames = 1
                    self._omega = raw_omega
            else:
                self._consistent_frames = max(0, self._consistent_frames - 1)
        self._needle_angle = needle_angle

        if self._cooldown_rem > 0.0 or self._consistent_frames < 2:
            return False, "Vinyl · Spinning"

        pred_angle = needle_angle + self._omega * self._lead_s
        d_now = _wrap_pi(target_angle - needle_angle)
        d_pred = _wrap_pi(target_angle - pred_angle)
        approaching = (d_now * self._omega) >= 0.0 or abs(d_now) <= 0.18
        crossed = (d_now * d_pred) <= 0.0 and abs(d_now) <= 0.60

        if approaching and (abs(d_pred) <= 0.16 or crossed):
            self.hits += 1
            self._cooldown_rem = self._cooldown_s
            self._consistent_frames = 0
            return True, f"Vinyl CRIT #{self.hits}"

        return False, "Vinyl · Armed"


# ---------------------------------------------------------------------------
# 5. Track-Zone Intercept / Parry / Dodge Solver (Oppressor, Noiseform, MiguRod)
# ---------------------------------------------------------------------------

class TrackZoneInterceptSolver:
    """
    Detects glowing target/warning zones directly along the horizontal reeling track:
      - Oppressor: glowing projectile landing zone -> steer bar onto zone + fire parry (handles bounce!)
      - Noiseform: 3 zones with temporal warning flashes -> steer bar onto winning beam zone
      - MiguRod: warning '!' slash zone -> nudge bar clear of slash center while keeping fish inside
    """

    def __init__(self, mode: str) -> None:
        self.mode = mode  # "Oppressor", "Noiseform", or "MiguRod"
        self._bg_luma: Optional[np.ndarray] = None
        self._bg_sat: Optional[np.ndarray] = None
        self._prev_luma: Optional[np.ndarray] = None
        self._flash_energy: Optional[np.ndarray] = None
        self._track_left: Optional[int] = None
        self._track_right: Optional[int] = None
        self._latched_zone_x: Optional[float] = None
        self._latch_ttl: float = 0.0
        self._parry_cooldown: float = 0.0
        self.parries: int = 0

    def reset(self) -> None:
        self._bg_luma = None
        self._bg_sat = None
        self._prev_luma = None
        self._flash_energy = None
        self._track_left = None
        self._track_right = None
        self._latched_zone_x = None
        self._latch_ttl = 0.0
        self._parry_cooldown = 0.0

    def step(
        self, frame_bgr: np.ndarray, det: BarDetection, dt: float
    ) -> Tuple[Optional[float], bool, str]:
        """Return (override_target_x, fire_special_key, status_badge)."""
        if frame_bgr is None or frame_bgr.size == 0 or not det.active:
            return None, False, ""
        dt = max(1e-3, min(dt, 0.12))
        if self._parry_cooldown > 0.0:
            self._parry_cooldown = max(0.0, self._parry_cooldown - dt)
        if self._latch_ttl > 0.0:
            self._latch_ttl = max(0.0, self._latch_ttl - dt)
            if self._latch_ttl <= 0.0:
                self._latched_zone_x = None

        h, w = frame_bgr.shape[:2]
        if det.band_rows is not None:
            r0, r1 = max(0, det.band_rows[0]), min(h - 1, det.band_rows[1])
        else:
            r0, r1 = 0, h - 1
        cur_t0 = max(0, int(round(det.track_left))) if det.track_left is not None else 0
        cur_t1 = min(w - 1, int(round(det.track_right))) if det.track_right is not None else w - 1
        # Keep the widest valid track span observed during this catch so a bright glowing landing
        # zone cutting across the track never truncates its own search window!
        if self._track_left is None or self._track_right is None:
            self._track_left, self._track_right = cur_t0, cur_t1
        else:
            self._track_left = min(self._track_left, cur_t0)
            self._track_right = max(self._track_right, cur_t1)
        t0, t1 = self._track_left, self._track_right
        tw = t1 - t0 + 1
        if tw < 40:
            return None, False, ""

        # Compute full-width column profiles so 1px track_left/track_right jitter never resets EMA
        strip = frame_bgr[r0 : r1 + 1, :]
        luma, sat = _bgr_to_luma_sat(strip)
        col_l = luma.mean(axis=0)
        col_s = sat.mean(axis=0)

        if self._bg_luma is None or self._bg_luma.shape[0] != w:
            self._bg_luma = col_l.copy()
            self._bg_sat = col_s.copy()
            self._prev_luma = col_l.copy()
            self._flash_energy = np.zeros(w, dtype=np.float32)
            return None, False, f"{self.mode} · Ready"

        # Active track mask: 1 inside [t0..t1], 0 outside track & on the moving bar/fish
        mask = np.zeros(w, dtype=np.float32)
        mask[t0 : t1 + 1] = 1.0
        if det.bar_left is not None and det.bar_right is not None:
            b0 = max(0, int(round(det.bar_left)) - 6)
            b1 = min(w, int(round(det.bar_right)) + 7)
            mask[b0:b1] = 0.0
        if det.fish_x is not None:
            fx = int(round(det.fish_x))
            mask[max(0, fx - 6) : min(w, fx + 7)] = 0.0

        # Update background only outside moving bar/fish
        upd = 0.08 * mask
        self._bg_luma = upd * col_l + (1.0 - upd) * self._bg_luma
        self._bg_sat = upd * col_s + (1.0 - upd) * self._bg_sat

        pos_flash = np.maximum(0.0, col_l - self._prev_luma) * mask
        self._prev_luma = col_l.copy()
        surge = (
            np.maximum(0.0, col_l - self._bg_luma) + 0.85 * np.maximum(0.0, col_s - self._bg_sat)
        ) * mask

        if self.mode == "Noiseform":
            decay = 0.88 ** (dt * 60.0)
            self._flash_energy = self._flash_energy * decay + pos_flash
            smooth_e = _box_mean_1d(self._flash_energy[t0 : t1 + 1], max(6, int(tw * 0.04)))
            peak_i = int(np.argmax(smooth_e))
            if float(smooth_e[peak_i]) >= 22.0:
                self._latched_zone_x = float(t0 + peak_i)
                self._latch_ttl = 1.15
            if self._latched_zone_x is not None:
                return self._latched_zone_x, False, "Noiseform · Beam Intercept"
            return None, False, "Noiseform · Watching 3 Zones"

        if self.mode == "Oppressor":
            smooth_s = _box_mean_1d(surge[t0 : t1 + 1], max(5, int(tw * 0.03)))
            peak_i = int(np.argmax(smooth_s))
            if float(smooth_s[peak_i]) >= 26.0:
                self._latched_zone_x = float(t0 + peak_i)
                self._latch_ttl = 1.10

            if self._latched_zone_x is not None:
                bar_c = det.bar_center if det.bar_center is not None else self._latched_zone_x
                tol = max(12.0, det.bar_width * 0.42)
                if abs(bar_c - self._latched_zone_x) <= tol and self._parry_cooldown <= 0.0:
                    self.parries += 1
                    self._parry_cooldown = 0.45  # Fast enough to catch the 2nd bounce parry!
                    self._latched_zone_x = None
                    self._latch_ttl = 0.0
                    return None, True, f"Oppressor · PARRY #{self.parries}"
                return self._latched_zone_x, False, "Oppressor · Moving to Parry"
            return None, False, f"Oppressor · Ready ({self.parries} parries)"

        if self.mode == "MiguRod":
            smooth_s = _box_mean_1d((surge + pos_flash)[t0 : t1 + 1], max(4, int(tw * 0.02)))
            peak_i = int(np.argmax(smooth_s))
            if float(smooth_s[peak_i]) >= 32.0:
                self._latched_zone_x = float(t0 + peak_i)
                self._latch_ttl = 0.55
            if self._latched_zone_x is not None and det.bar_center is not None:
                half_b = max(12.0, det.bar_width * 0.5)
                if abs(self._latched_zone_x - det.bar_center) <= half_b + 6.0:
                    fish_x = det.fish_x if det.fish_x is not None else det.bar_center
                    shift_dir = -1.0 if self._latched_zone_x >= det.bar_center else 1.0
                    dodge_x = self._latched_zone_x + shift_dir * (half_b + 10.0)
                    lo = fish_x - half_b * 0.78
                    hi = fish_x + half_b * 0.78
                    target = max(float(t0 + 4), min(float(t1 - 4), max(lo, min(hi, dodge_x))))
                    return target, False, "MiguRod · Slash Dodge"
            return None, False, "MiguRod · Ready"

        return None, False, ""


# ---------------------------------------------------------------------------
# 6. Falling Object Interceptor (Pinion's Aria, Nevermoor, Halibut Harpoon)
# ---------------------------------------------------------------------------

class FallingObjectInterceptor:
    """
    Scans the watchband directly above the horizontal track for downward-moving
    notes (Pinion's Aria), icicles (Nevermoor), or harpoon markers (Halibut Harpoon)
    and biases bar target_x to intercept them cleanly.
    """

    def __init__(self) -> None:
        self._bg_luma: Optional[np.ndarray] = None
        self._prev_luma: Optional[np.ndarray] = None
        self._tracks: List[Tuple[float, float, float, int]] = []  # (x, y, vy, age)
        self._intercept_x: Optional[float] = None
        self._intercept_ttl: float = 0.0
        self.catches: int = 0

    def reset(self) -> None:
        self._bg_luma = None
        self._prev_luma = None
        self._tracks.clear()
        self._intercept_x = None
        self._intercept_ttl = 0.0

    def step(
        self, upper_bgr: np.ndarray, det: BarDetection, dt: float
    ) -> Tuple[Optional[float], str]:
        if upper_bgr is None or upper_bgr.size == 0 or not det.active:
            return None, ""
        dt = max(1e-3, min(dt, 0.12))
        if self._intercept_ttl > 0.0:
            self._intercept_ttl = max(0.0, self._intercept_ttl - dt)
            if self._intercept_ttl <= 0.0:
                self._intercept_x = None

        h, w = upper_bgr.shape[:2]
        if w < 60 or h < 20:
            return None, ""

        luma, sat = _bgr_to_luma_sat(upper_bgr)
        if self._bg_luma is None or self._bg_luma.shape != luma.shape:
            self._bg_luma = luma.copy()
            self._prev_luma = luma.copy()
            return None, "Intercept · Watching"

        self._bg_luma = 0.09 * luma + 0.91 * self._bg_luma
        fg = (np.abs(luma - self._bg_luma) >= 28.0) & (np.abs(luma - self._prev_luma) >= 10.0)
        self._prev_luma = luma.copy()

        # Restrict horizontally to track span
        t0 = max(0, int(round(det.track_left))) if det.track_left is not None else 0
        t1 = min(w - 1, int(round(det.track_right))) if det.track_right is not None else w - 1
        sub_fg = fg[:, t0 : t1 + 1]
        if int(sub_fg.sum()) < 10:
            if self._intercept_x is not None:
                return self._blend_target(self._intercept_x, det), "Intercept · Catching"
            return None, f"Intercept · Watching ({self.catches} caught)"

        # Extract up to 4 bright/moving blob centroids via column projection + vertical centroid
        col_cnt = sub_fg.sum(axis=0)
        x_runs = _extract_runs(col_cnt >= 2, min_len=3, max_gap=3)
        detections: List[Tuple[float, float]] = []
        for s, e in x_runs:
            bw = e - s + 1
            if bw > int((t1 - t0 + 1) * 0.14):
                continue
            ys, xs = np.where(sub_fg[:, s : e + 1])
            if ys.size >= 8:
                detections.append((float(t0 + s) + float(xs.mean()), float(ys.mean())))
        detections = detections[:6]

        # Match to previous frame tracks requiring downward motion (dy > 0)
        new_tracks: List[Tuple[float, float, float, int]] = []
        for dx_c, dy_c in detections:
            matched = False
            for ox, oy, ovy, oage in self._tracks:
                dy = dy_c - oy
                if abs(dx_c - ox) <= 18.0 and 0.5 <= dy <= h * 0.35:
                    raw_vy = dy / dt
                    vy = 0.55 * raw_vy + 0.45 * ovy if oage > 0 else raw_vy
                    new_tracks.append((dx_c, dy_c, vy, oage + 1))
                    matched = True
                    break
            if not matched:
                new_tracks.append((dx_c, dy_c, 0.0, 0))
        self._tracks = new_tracks

        # Select confirmed downward-moving object closest to landing
        falling = [t for t in self._tracks if t[3] >= 2 and t[2] >= 22.0]
        if falling:
            soonest = min(falling, key=lambda t: (h - t[1]) / max(25.0, t[2]))
            obj_x, obj_y, obj_vy, _ = soonest
            ttl = (h - obj_y) / max(25.0, obj_vy)
            if ttl <= 0.85:
                if self._intercept_x is None or abs(obj_x - self._intercept_x) > 25.0:
                    self.catches += 1
                self._intercept_x = obj_x
                self._intercept_ttl = min(0.55, max(0.18, ttl + 0.08))

        if self._intercept_x is not None:
            return self._blend_target(self._intercept_x, det), f"Intercept · Drop #{self.catches}"
        return None, f"Intercept · Watching ({self.catches})"

    @staticmethod
    def _blend_target(obj_x: float, det: BarDetection) -> float:
        fish_x = det.fish_x
        if fish_x is None:
            return obj_x
        bar_w = max(24.0, det.bar_width)
        if abs(obj_x - fish_x) <= bar_w * 0.84:
            # Cover BOTH fish and falling object simultaneously!
            return 0.5 * (obj_x + fish_x)
        return obj_x


# ---------------------------------------------------------------------------
# 7. Zodiac Wheel Self-Template Matcher (Stellarwave Melody)
# ---------------------------------------------------------------------------

class ZodiacWheelSolver:
    """
    Stellarwave Melody Zodiac Wheel solver:
      - Locates the row of Zodiac sign slots above the bar (prompt row) and clickable
        randomized Zodiac sign slots along/below the bar.
      - Isolates the currently highlighted prompt icon.
      - Uses Normalized Cross-Correlation (NCC) to find the exact matching randomized icon
        and returns its screen-space click coordinates.
    """

    def __init__(self, cooldown_s: float = 0.45) -> None:
        self._cooldown_s = cooldown_s
        self._cooldown_rem: float = 0.0
        self._last_prompt_idx: int = -1
        self.clicks: int = 0

    def reset(self) -> None:
        self._cooldown_rem = 0.0
        self._last_prompt_idx = -1

    @staticmethod
    def _extract_icon_row(
        luma: np.ndarray, sat: np.ndarray
    ) -> Optional[Tuple[int, int, List[Tuple[int, int]]]]:
        """Find a horizontal strip of >=4 evenly-spaced icon cells."""
        h, w = luma.shape
        if h < 14 or w < 80:
            return None
        # Icon pixels differ significantly from the row median background
        row_med = np.median(luma, axis=1, keepdims=True)
        fg = (np.abs(luma - row_med) >= 20.0) | (sat >= 40.0)
        row_act = fg.mean(axis=1)
        row_runs = _extract_runs((row_act >= 0.05) & (row_act <= 0.85), min_len=8, max_gap=2)

        best: Optional[Tuple[int, int, List[Tuple[int, int]]]] = None
        best_count = 0
        for ry0, ry1 in row_runs:
            # Trim outer 1-icon glow halos so sibling unhighlighted icons retain strong vertical density
            sub_ra = row_act[ry0 : ry1 + 1]
            peak_ra = float(sub_ra.max())
            core_idx = np.where(sub_ra >= max(0.06, peak_ra * 0.45))[0]
            if core_idx.size >= 8:
                ry0_c = ry0 + int(core_idx[0])
                ry1_c = ry0 + int(core_idx[-1])
            else:
                ry0_c, ry1_c = ry0, ry1
            rh = ry1_c - ry0_c + 1
            if rh < 8 or rh > int(h * 0.55):
                continue
            col_act = fg[ry0_c : ry1_c + 1, :].mean(axis=0)
            min_cw = max(6, int(rh * 0.32))
            cells = _extract_runs(col_act >= 0.12, min_len=min_cw, max_gap=2)
            valid = [c for c in cells if min_cw <= (c[1] - c[0] + 1) <= int(rh * 2.2)]
            if len(valid) >= 4 and len(valid) > best_count:
                best_count = len(valid)
                best = (ry0_c, ry1_c, valid)
        return best

    @staticmethod
    def _norm_patch(patch: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        """Nearest-neighbor resize to (out_h, out_w) and normalize to zero-mean unit L2."""
        ph, pw = patch.shape
        ys = np.clip(np.linspace(0, ph - 1, out_h).astype(np.int32), 0, ph - 1)
        xs = np.clip(np.linspace(0, pw - 1, out_w).astype(np.int32), 0, pw - 1)
        resized = patch[np.ix_(ys, xs)].astype(np.float32)
        resized -= float(resized.mean())
        norm = float(np.linalg.norm(resized))
        if norm < 1e-4:
            return np.zeros((out_h, out_w), dtype=np.float32)
        return resized / norm

    def step(
        self,
        upper_bgr: np.ndarray,
        upper_rect: Rect,
        reel_bgr: np.ndarray,
        reel_rect: Rect,
        dt: float,
    ) -> Tuple[Optional[Tuple[int, int]], str]:
        if upper_bgr is None or reel_bgr is None or upper_bgr.size == 0 or reel_bgr.size == 0:
            return None, ""
        dt = max(1e-3, min(dt, 0.12))
        if self._cooldown_rem > 0.0:
            self._cooldown_rem = max(0.0, self._cooldown_rem - dt)
            return None, f"Zodiac · {self.clicks} matched"

        u_luma, u_sat = _bgr_to_luma_sat(upper_bgr)
        r_luma, r_sat = _bgr_to_luma_sat(reel_bgr)

        prompt_row = self._extract_icon_row(u_luma, u_sat)
        choice_row = self._extract_icon_row(r_luma, r_sat)
        if prompt_row is None or choice_row is None:
            return None, f"Zodiac · Scanning ({self.clicks})"

        py0, py1, p_cells = prompt_row
        cy0, cy1, c_cells = choice_row

        # Identify the currently active highlighted prompt icon (strongest brightness/saturation boost)
        energies = np.array(
            [
                float(u_luma[py0 : py1 + 1, x0 : x1 + 1].mean())
                + 0.7 * float(u_sat[py0 : py1 + 1, x0 : x1 + 1].mean())
                for x0, x1 in p_cells
            ],
            dtype=np.float32,
        )
        med_e = float(np.median(energies))
        std_e = max(6.0, float(np.std(energies)))
        active_i = int(np.argmax(energies))
        z_score = (float(energies[active_i]) - med_e) / std_e
        if z_score < 1.35:
            return None, f"Zodiac · Waiting ({self.clicks})"

        px0, px1 = p_cells[active_i]
        # Crop central glyph region sized cleanly to the median sibling cell width so outer glow border is excluded
        med_pw = int(round(float(np.median([x1 - x0 + 1 for x0, x1 in p_cells]))))
        pcx = 0.5 * (px0 + px1)
        gx0 = max(px0, int(round(pcx - med_pw * 0.5)))
        gx1 = min(px1, int(round(pcx + med_pw * 0.5)))
        pad_x = max(1, (gx1 - gx0 + 1) // 8)
        pad_y = max(1, (py1 - py0 + 1) // 8)
        tpl_raw = u_luma[py0 + pad_y : py1 - pad_y + 1, gx0 + pad_x : gx1 - pad_x + 1]
        if tpl_raw.size < 16:
            return None, ""
        tpl = self._norm_patch(tpl_raw, 16, 16)

        # Match against every randomized clickable slot via NCC
        scores: List[float] = []
        for cx0, cx1 in c_cells:
            cpad_x = max(1, (cx1 - cx0 + 1) // 8)
            cpad_y = max(1, (cy1 - cy0 + 1) // 8)
            cand_raw = r_luma[cy0 + cpad_y : cy1 - cpad_y + 1, cx0 + cpad_x : cx1 - cpad_x + 1]
            if cand_raw.size < 16:
                scores.append(-1.0)
                continue
            cand = self._norm_patch(cand_raw, 16, 16)
            scores.append(float(np.sum(tpl * cand)))

        if len(scores) < 2:
            return None, ""
        order = np.argsort(scores)[::-1]
        best_j = int(order[0])
        second_j = int(order[1])
        best_ncc = scores[best_j]
        margin = best_ncc - scores[second_j]

        if best_ncc >= 0.55 and margin >= 0.08:
            if active_i == self._last_prompt_idx:
                return None, f"Zodiac · Matched ({self.clicks})"
            self._last_prompt_idx = active_i
            self._cooldown_rem = self._cooldown_s
            self.clicks += 1
            cx0, cx1 = c_cells[best_j]
            abs_x = reel_rect.left + int(round(0.5 * (cx0 + cx1)))
            abs_y = reel_rect.top + int(round(0.5 * (cy0 + cy1)))
            return (abs_x, abs_y), f"Zodiac · Match #{self.clicks}"

        return None, f"Zodiac · Scanning ({self.clicks})"


# ---------------------------------------------------------------------------
# 8. Tranquility Rod 4-Lane Vertical Rhythm Highway & Solver
# ---------------------------------------------------------------------------

def detect_rhythm_highway(
    frame_bgr: np.ndarray,
    upscroll: bool = False,
) -> RhythmHighway:
    """
    Detect Tranquility Rod's 4-lane vertical rhythm highway inside `rhythm_roi`.

    Verifies BOTH:
      1. 4 evenly-spaced horizontal receptors aligned at the bottom (Downscroll) or top (Upscroll)
      2. A structured vertical 4-lane highway corridor extending across >= 50% of the ROI height
         with crisp left/right highway boundaries (0% false positives on ocean/menus).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return RhythmHighway(active=False)
    h, w = frame_bgr.shape[:2]
    if w < 100 or h < 120:
        return RhythmHighway(active=False)

    luma, sat = _bgr_to_luma_sat(frame_bgr)

    # Receptor search region: bottom 34% for Downscroll, top 34% for Upscroll
    if upscroll:
        ry_start, ry_end = int(h * 0.03), int(h * 0.36)
        corr_start, corr_end = int(h * 0.34), int(h * 0.90)
    else:
        ry_start, ry_end = int(h * 0.64), int(h * 0.97)
        corr_start, corr_end = int(h * 0.10), int(h * 0.66)

    rec_luma = luma[ry_start:ry_end, :]
    rec_sat = sat[ry_start:ry_end, :]
    # Compare each column against its own vertical corridor baseline so daytime/nighttime
    # ocean outside the 4-lane highway cancels cleanly to zero, isolating ONLY the 4 receptors!
    col_base_l = np.percentile(luma[corr_start:corr_end, :], 30, axis=0, keepdims=True)
    col_base_s = np.percentile(sat[corr_start:corr_end, :], 30, axis=0, keepdims=True)
    rec_fg = ((rec_luma - col_base_l) >= 32.0) | ((rec_sat - col_base_s) >= 48.0)

    row_frac = rec_fg.mean(axis=1)
    min_rh = max(8, int(round(h * 0.022)))
    max_rh = max(min_rh + 12, int(round(h * 0.16)))
    row_runs = _extract_runs((row_frac >= 0.025) & (row_frac <= 0.85), min_len=min_rh, max_gap=3)

    # Expand any tall merged run (e.g. a bright note/hold tail touching a receptor) into
    # clean sliding receptor-height slices so all 4 receptors remain visible even under heavy streams!
    win_h = max(14, int(round(h * 0.052)))
    cand_bands: List[Tuple[int, int]] = []
    for y0, y1 in row_runs:
        rh = y1 - y0 + 1
        if min_rh <= rh <= max_rh:
            cand_bands.append((y0, y1))
        if rh > int(win_h * 1.25):
            stride = max(4, win_h // 4)
            for sy in range(y0, max(y0 + 1, y1 - win_h + 2), stride):
                ey = min(y1, sy + win_h - 1)
                if (ey - sy + 1) >= min_rh:
                    cand_bands.append((sy, ey))

    best_hw: Optional[RhythmHighway] = None
    best_conf = 0.0

    for local_y0, local_y1 in cand_bands:
        rh = local_y1 - local_y0 + 1
        if rh < min_rh or rh > max_rh:
            continue
        col_frac = rec_fg[local_y0 : local_y1 + 1, :].mean(axis=0)
        # Try clean threshold first, then slightly tighter if adjacent receptors almost touch
        cells: List[Tuple[int, int]] = []
        min_cell_w = max(8, int(w * 0.032))
        for thr in (0.24, 0.38, 0.52):
            raw_cells = _extract_runs(col_frac >= thr, min_len=min_cell_w, max_gap=2)
            # Filter out tiny artifacts or huge bars
            filt = [c for c in raw_cells if min_cell_w <= (c[1] - c[0] + 1) <= int(w * 0.25)]
            if len(filt) == 4:
                cells = filt
                break
        if len(cells) != 4:
            continue

        centers = [int(round(0.5 * (c0 + c1))) for c0, c1 in cells]
        spacings = [centers[1] - centers[0], centers[2] - centers[1], centers[3] - centers[2]]
        min_sp, max_sp = min(spacings), max(spacings)
        if min_sp < max(16, int(w * 0.05)) or max_sp > int(w * 0.28):
            continue
        if (max_sp / float(min_sp)) > 1.26:
            continue

        lane_w = int(round(sum(spacings) / 3.0))
        hw_left = max(0, centers[0] - lane_w // 2)
        hw_right = min(w - 1, centers[3] + lane_w // 2)
        hw_mid = 0.5 * (hw_left + hw_right)
        if abs(hw_mid - w * 0.5) > w * 0.25:
            continue

        # Anti-false-positive check: verify vertical highway structure along corridor
        # Real rhythm highway has either darker lane interior than outer screen OR crisp vertical borders/dividers
        corr = luma[corr_start:corr_end, :]
        inner_luma = float(np.percentile(corr[:, hw_left : hw_right + 1], 35))
        outer_cols: List[np.ndarray] = []
        if hw_left >= 12:
            outer_cols.append(corr[:, max(0, hw_left - 24) : max(1, hw_left - 4)])
        if w - 1 - hw_right >= 12:
            outer_cols.append(corr[:, min(w - 2, hw_right + 5) : min(w, hw_right + 25)])

        outer_contrast = 0.0
        if outer_cols:
            outer_med = float(np.median(np.concatenate(outer_cols, axis=1)))
            outer_contrast = abs(outer_med - inner_luma)

        # Check crisp vertical edges AND vertical continuity along outer highway walls & lane dividers
        gx = np.abs(np.diff(corr, axis=1))
        border_xs = [
            max(0, min(w - 2, hw_left)),
            max(0, min(w - 2, hw_right - 1)),
            max(0, min(w - 2, (centers[0] + centers[1]) // 2)),
            max(0, min(w - 2, (centers[1] + centers[2]) // 2)),
            max(0, min(w - 2, (centers[2] + centers[3]) // 2)),
        ]
        border_strength = 0.0
        border_covs: List[float] = []
        for bx in border_xs:
            lo_b = max(0, bx - 4)
            hi_b = min(w - 1, bx + 5)
            col_max = gx[:, lo_b:hi_b].max(axis=1)
            border_strength += float(col_max.mean())
            border_covs.append(float((col_max >= 12.0).mean()))
        border_strength /= float(len(border_xs))

        # A real 4-lane rhythm highway has continuous straight outer left/right vertical walls
        # spanning the corridor (unlike scattered HUD/hotbar icons over ocean/boats).
        if min(border_covs[0], border_covs[1]) < 0.45:
            continue
        if outer_contrast < 10.0 and border_strength < 10.0:
            continue

        uniformity = 1.0 - (max_sp - min_sp) / float(max(1, max_sp))
        conf = min(1.0, 0.40 * uniformity + 0.30 * min(1.0, outer_contrast / 35.0) + 0.30 * min(1.0, border_strength / 25.0))
        if conf > best_conf and conf >= 0.42:
            best_conf = conf
            rec_y = ry_start + (local_y0 + local_y1) // 2
            hw_top = max(0, int(h * 0.04))
            hw_bot = min(h - 1, int(h * 0.96))
            best_hw = RhythmHighway(
                active=True,
                lane_centers=(centers[0], centers[1], centers[2], centers[3]),
                lane_width=lane_w,
                receptor_y=rec_y,
                highway_top=hw_top,
                highway_bottom=hw_bot,
                confidence=conf,
            )

    return best_hw if best_hw is not None else RhythmHighway(active=False)


class TranquilityRhythmSolver:
    """
    120-200Hz 4-lane rhythm note & hold-tail solver for Tranquility Rod.

    Uses per-frame 30th-percentile RGB baseline inside each lane (drift-free even over
    semi-transparent oceans), online scroll-speed estimation, lead-compensated receptor
    hit bands, simultaneous multi-key chord support, and sustained hold-note tracking.
    """

    def __init__(self, upscroll: bool = False, lead_ms: int = 38) -> None:
        self.upscroll = upscroll
        self.lead_s = max(0.0, min(0.14, lead_ms / 1000.0))
        self._highway: Optional[RhythmHighway] = None
        self._lane_down: List[bool] = [False, False, False, False]
        self._hold_elapsed: List[float] = [0.0, 0.0, 0.0, 0.0]
        self._release_cd: List[float] = [0.0, 0.0, 0.0, 0.0]
        self._prev_profiles: Optional[List[np.ndarray]] = None
        self._scroll_vy: float = 0.0  # px/s (positive magnitude along scroll direction)
        self._recheck_frames: int = 0
        self.notes_hit: int = 0

    def reset(self, highway: Optional[RhythmHighway] = None) -> None:
        self._highway = highway if (highway is not None and highway.active) else None
        self._lane_down = [False, False, False, False]
        self._hold_elapsed = [0.0, 0.0, 0.0, 0.0]
        self._release_cd = [0.0, 0.0, 0.0, 0.0]
        self._prev_profiles = None
        self._scroll_vy = 0.0
        self._recheck_frames = 0
        self.notes_hit = 0

    @staticmethod
    def _highway_still_present(frame_bgr: np.ndarray, hw: RhythmHighway) -> bool:
        """Fast check that the locked 4-lane corridor dividers & outer contrast still exist."""
        h, w = frame_bgr.shape[:2]
        hw_l = max(0, hw.lane_centers[0] - hw.lane_width // 2)
        hw_r = min(w - 1, hw.lane_centers[3] + hw.lane_width // 2)
        if hw_r - hw_l < 40:
            return False
        luma, _ = _bgr_to_luma_sat(frame_bgr[int(h * 0.15) : int(h * 0.85), :])
        gx = np.abs(np.diff(luma, axis=1))
        border_xs = [
            max(0, min(w - 2, hw_l)),
            max(0, min(w - 2, hw_r - 1)),
            max(0, min(w - 2, (hw.lane_centers[0] + hw.lane_centers[1]) // 2)),
            max(0, min(w - 2, (hw.lane_centers[1] + hw.lane_centers[2]) // 2)),
            max(0, min(w - 2, (hw.lane_centers[2] + hw.lane_centers[3]) // 2)),
        ]
        b_str = sum(float(gx[:, max(0, bx - 3) : min(w - 1, bx + 4)].max(axis=1).mean()) for bx in border_xs) / 5.0
        return b_str >= 12.0

    def step(self, frame_bgr: np.ndarray, dt: float) -> RhythmStep:
        if frame_bgr is None or frame_bgr.size == 0:
            return RhythmStep(active=False)
        dt = max(1e-3, min(dt, 0.12))
        h, w = frame_bgr.shape[:2]

        # Lock or periodically re-verify the 4-lane highway so catch completion is detected promptly
        self._recheck_frames += 1
        if self._highway is None or not self._highway.active:
            probe = detect_rhythm_highway(frame_bgr, upscroll=self.upscroll)
            if probe.active:
                self._highway = probe
            else:
                self._highway = None
                self._lane_down = [False, False, False, False]
                return RhythmStep(active=False, notes_hit=self.notes_hit)
        elif self._recheck_frames % 6 == 0:
            probe = detect_rhythm_highway(frame_bgr, upscroll=self.upscroll)
            if probe.active:
                self._highway = probe
            elif not self._highway_still_present(frame_bgr, self._highway):
                self._highway = None
                self._lane_down = [False, False, False, False]
                return RhythmStep(active=False, notes_hit=self.notes_hit)

        hw = self._highway
        hw_h = max(40, hw.highway_bottom - hw.highway_top)
        if self._scroll_vy <= 1.0:
            self._scroll_vy = hw_h * 0.65

        # Extract per-lane 1D note-energy profiles along the highway
        half_col = max(3, int(round(hw.lane_width * 0.28)))
        profiles: List[np.ndarray] = []
        frame_f = frame_bgr.astype(np.float32)

        # Region strictly upstream of receptor (exclude receptor graphic itself when computing baseline!)
        rec_pad = max(10, int(round(hw.lane_width * 0.36)))
        if self.upscroll:
            y0_lane = min(h - 2, hw.receptor_y + rec_pad)
            y1_lane = min(h, hw.highway_bottom)
        else:
            y0_lane = max(0, hw.highway_top)
            y1_lane = max(y0_lane + 12, hw.receptor_y - rec_pad)

        for lc in hw.lane_centers:
            x0 = max(0, lc - half_col)
            x1 = min(w, lc + half_col + 1)
            lane_rgb = frame_f[y0_lane:y1_lane, x0:x1, :]  # (L, cw, 3)
            if lane_rgb.shape[0] < 10:
                profiles.append(np.zeros(1, dtype=np.float32))
                continue
            # Per-frame 25th-percentile BGR inside the lane = exact live empty-track background!
            bg_bgr = np.percentile(lane_rgb, 25, axis=(0, 1))
            diff = np.abs(lane_rgb - bg_bgr[None, None, :]).max(axis=2)  # (L, cw)
            profiles.append(diff.mean(axis=1))

        # Estimate scroll speed via 1D shift correlation when notes are moving in any lane
        if self._prev_profiles is not None and len(profiles[0]) >= 24:
            max_shift = max(4, min(28, int(round(hw_h * 0.08))))
            best_shift = 0
            best_corr = 0.0
            for prev_p, cur_p in zip(self._prev_profiles, profiles):
                if prev_p.shape != cur_p.shape or float(cur_p.max()) < 34.0 or float(prev_p.max()) < 34.0:
                    continue
                for sh in range(1, max_shift + 1):
                    if self.upscroll:
                        c = float(np.dot(prev_p[sh:], cur_p[:-sh]))
                    else:
                        c = float(np.dot(prev_p[:-sh], cur_p[sh:]))
                    if c > best_corr:
                        best_corr = c
                        best_shift = sh
            if best_shift >= 1 and best_corr > 2500.0:
                raw_vy = best_shift / dt
                if hw_h * 0.18 <= raw_vy <= hw_h * 2.8:
                    self._scroll_vy = 0.25 * raw_vy + 0.75 * self._scroll_vy
        self._prev_profiles = [p.copy() for p in profiles]

        # Lead-compensated hit window just upstream of the receptor line
        lead_px = int(round(self._scroll_vy * self.lead_s))
        band_half = max(6, int(round(hw.lane_width * 0.24)))

        for i in range(4):
            if self._release_cd[i] > 0.0:
                self._release_cd[i] = max(0.0, self._release_cd[i] - dt)

            prof = profiles[i]
            n = prof.shape[0]
            if n < 8:
                self._lane_down[i] = False
                continue

            if self.upscroll:
                # Index 0 is closest to receptor_y + rec_pad; upstream extends toward larger index
                hit_c = max(0, min(n - 1, lead_px))
            else:
                # Index n-1 is closest to receptor_y - rec_pad; upstream extends toward smaller index
                hit_c = max(0, min(n - 1, (n - 1) - lead_px))

            b0 = max(0, hit_c - band_half)
            b1 = min(n, hit_c + band_half + 1)
            band = prof[b0:b1]
            peak_e = float(band.max()) if band.size else 0.0
            mean_e = float(band.mean()) if band.size else 0.0

            if not self._lane_down[i]:
                if peak_e >= 36.0 and self._release_cd[i] <= 0.0:
                    self._lane_down[i] = True
                    self._hold_elapsed[i] = 0.0
                    self.notes_hit += 1
            else:
                self._hold_elapsed[i] += dt
                # Minimum tap hold ensures Roblox reliably registers crisp taps;
                # sustained energy inside the band keeps the key held cleanly for hold/long notes!
                if self._hold_elapsed[i] >= 3.2:
                    self._lane_down[i] = False
                    self._release_cd[i] = 0.03
                elif self._hold_elapsed[i] >= 0.026 and mean_e < 20.0 and peak_e < 28.0:
                    self._lane_down[i] = False
                    self._release_cd[i] = 0.025

        desired = (
            self._lane_down[0],
            self._lane_down[1],
            self._lane_down[2],
            self._lane_down[3],
        )
        return RhythmStep(
            active=True,
            desired_down=desired,
            notes_hit=self.notes_hit,
            status_badge=f"Tranquility 4K · {self.notes_hit} hits",
        )


# ---------------------------------------------------------------------------
# 9. Unified Coordinator (instantiated per catch inside MacroEngine._stage_reel)
# ---------------------------------------------------------------------------

class CustomTriggerRunner:
    """
    Edge-triggered Spot + Color action runner (inspired by Tideline's Action Triggers, upgraded
    with normalized window coordinates so triggers stay aligned if Roblox moves/resizes).
    """

    def __init__(self, triggers: List[CustomActionTrigger]) -> None:
        self._triggers: List[Tuple[int, CustomActionTrigger]] = [
            (idx, t) for idx, t in enumerate(triggers or []) if t.configured
        ]
        self._armed: dict[int, bool] = {idx: True for idx, _ in self._triggers}
        self.fires: int = 0

    def has_configured(self) -> bool:
        return bool(self._triggers)

    def reset(self) -> None:
        self._armed = {idx: True for idx, _ in self._triggers}
        self.fires = 0

    def step(self, capturer, win_rect: Rect) -> List[Tuple[str, str]]:
        """
        Check each configured 7x7 spot against its target color.
        Returns [(key_or_click, label), ...] for every trigger that newly activated on this frame.
        """
        if not self._triggers:
            return []
        fired: List[Tuple[str, str]] = []
        for idx, trig in self._triggers:
            px = win_rect.left + int(round(trig.x * win_rect.width))
            py = win_rect.top + int(round(trig.y * win_rect.height))
            patch_rect = Rect(left=px - 3, top=py - 3, width=7, height=7)
            try:
                patch = capturer.grab(patch_rect)
            except Exception:
                continue
            if patch is None or patch.ndim != 3 or patch.size == 0:
                continue
            seen = int(np.count_nonzero(color_mask_bgr(patch, trig.color_spec))) >= 6
            if seen and self._armed.get(idx, True):
                label = trig.name.strip() or f"Trigger #{idx + 1}"
                fired.append((trig.key.strip().lower(), label))
                self.fires += 1
            self._armed[idx] = not seen
        return fired


class SpecialRodCoordinator:
    """
    Coordinates all special-rod screen-vision solvers for a single catch without
    adding overhead when no special minigame is needed.
    """

    _UPPER_CAPTURE_MODES = frozenset(
        {
            "Lullaby",
            "Black Fairy",
            "Record Breaker",
            "Pinion / Nevermoor",
            "Stellarwave",
            "MiguRod",
        }
    )

    def __init__(
        self,
        params: SpecialRodParams,
        win_rect: Rect,
        reel_rect: Rect,
        reel_input: str = "Mouse",
    ) -> None:
        self.params = params
        self.win_rect = win_rect
        self.reel_rect = reel_rect
        self.mode = params.rod_mode
        self.reel_input = "Space" if str(reel_input).strip().lower() == "space" else "Mouse"
        self._frame_idx: int = 0
        self._latched_upper_rect: Optional[Rect] = None

        # Lazy / mode-specific solvers
        self._lullaby_tracker: Optional[LullabyMetronomeTracker] = None
        self._lullaby_gate: Optional[LullabyBeatGate] = None
        self._lullaby_state: MetronomeState = MetronomeState(active=False)
        self._lullaby_space_zone: int = -1
        self._lullaby_space_latched: bool = False
        self._lullaby_space_hits: int = 0
        self._center_qte: Optional[CenterTimingQTESolver] = None
        self._vinyl_qte: Optional[RadialVinylQTESolver] = None
        self._zone_solver: Optional[TrackZoneInterceptSolver] = None
        self._falling_solver: Optional[FallingObjectInterceptor] = None
        self._remembrance_solver: Optional[RemembranceTargetSolver] = None
        self._dred_solver: Optional[DREDTargetSolver] = None
        self._zodiac_solver: Optional[ZodiacWheelSolver] = None
        self._custom_triggers = CustomTriggerRunner(params.custom_triggers)

        # Charge-release & active-ability timers
        self._continuous_hold_s: float = 0.0
        self._charge_release_rem_s: float = 0.0
        self._charge_pulses: int = 0
        self._active_ability_timer_s: float = 0.0
        self._active_ability_fires: int = 0

        if self.mode == "Lullaby":
            self._lullaby_tracker = LullabyMetronomeTracker()
            self._lullaby_gate = LullabyBeatGate(
                strict_zero_miss=params.lullaby_strict_zero_miss,
                auto_tap_beats=params.lullaby_auto_tap_beats,
            )
        elif self.mode in ("Black Fairy", "MiguRod") or (self.mode == "Auto" and params.auto_qte_assist):
            self._center_qte = CenterTimingQTESolver()
        if self.mode == "Record Breaker":
            self._vinyl_qte = RadialVinylQTESolver()
        if self.mode in ("Oppressor", "Noiseform", "MiguRod"):
            self._zone_solver = TrackZoneInterceptSolver(self.mode)
        if self.mode == "Pinion / Nevermoor":
            self._falling_solver = FallingObjectInterceptor()
        if self.mode == "Remembrance":
            self._remembrance_solver = RemembranceTargetSolver()
        if self.mode == "D.R.E.D.":
            self._dred_solver = DREDTargetSolver()
        if self.mode == "Stellarwave":
            self._zodiac_solver = ZodiacWheelSolver()

    def has_custom_triggers(self) -> bool:
        return self._custom_triggers.has_configured()

    def check_custom_triggers(self, capturer, win_rect: Rect) -> List[Tuple[str, str]]:
        return self._custom_triggers.step(capturer, win_rect)

    def needs_upper_capture(self) -> bool:
        """Whether this frame should grab the upper watchband directly above `reel_rect`."""
        if self.mode in self._UPPER_CAPTURE_MODES:
            return True
        if self.mode == "Auto" and self.params.auto_qte_assist:
            # Sample every 2nd frame in Auto mode for < 0.5ms average overhead
            return (self._frame_idx % 2) == 0
        return False

    def compute_upper_rect(self, band_rows: Optional[Tuple[int, int]] = None) -> Rect:
        """
        Compute screen-space watchband directly above the active reeling bar (clamped inside window).
        Latches geometry once anchored to `band_rows` so temporal differencing stays pixel-aligned.
        """
        win = self.win_rect
        reel = self.reel_rect
        h_frac = 0.25 if self.mode in ("Record Breaker", "Pinion / Nevermoor", "Stellarwave") else 0.21
        up_h = max(48, int(round(win.height * h_frac)))

        if band_rows is not None and band_rows[0] > 4:
            anchor_bottom = reel.top + max(4, band_rows[0] - 4)
        else:
            anchor_bottom = reel.top + int(round(reel.height * 0.45))

        bottom = max(win.top + 36, min(win.bottom, anchor_bottom))
        top = max(win.top, bottom - up_h)
        actual_h = max(32, bottom - top)
        cand = Rect(left=reel.left, top=top, width=reel.width, height=actual_h)

        if self._latched_upper_rect is None:
            if band_rows is not None:
                self._latched_upper_rect = cand
            return cand

        # Keep latched rect unless the bar jumped vertically > 14px (e.g. Silly Fun Happy / window move)
        if abs(cand.bottom - self._latched_upper_rect.bottom) > 14 or cand.width != self._latched_upper_rect.width:
            self._latched_upper_rect = cand
        return self._latched_upper_rect

    def pre_control(
        self,
        reel_bgr: np.ndarray,
        upper_bgr: Optional[np.ndarray],
        upper_rect: Optional[Rect],
        det: BarDetection,
        dt: float,
    ) -> PreControlResult:
        """Run special-rod vision solvers before PD control computes hold_left_mouse."""
        self._frame_idx += 1
        target_x: Optional[float] = None
        fire_key = False
        fire_lullaby_click = False
        click_pos: Optional[Tuple[int, int]] = None
        badge = ""
        log_event = ""

        # 1. Lullaby metronome tracking
        if self._lullaby_tracker is not None and upper_bgr is not None:
            bh_hint = (
                (det.band_rows[1] - det.band_rows[0] + 1)
                if det.band_rows is not None
                else None
            )
            self._lullaby_state = self._lullaby_tracker.update(upper_bgr, dt, bar_height=bh_hint)
            if self.reel_input == "Space":
                # In Space-steering mode, steer bar freely via Space and click M1 independently on beats!
                if self._lullaby_state.active:
                    if not self._lullaby_state.on_beat:
                        self._lullaby_space_latched = False
                    else:
                        if (
                            not self._lullaby_space_latched
                            or self._lullaby_state.zone_index != self._lullaby_space_zone
                        ):
                            self._lullaby_space_latched = True
                            self._lullaby_space_zone = self._lullaby_state.zone_index
                            self._lullaby_space_hits += 1
                            fire_lullaby_click = True
                    badge = f"Lullaby Space · {self._lullaby_space_hits} beats"
                else:
                    badge = "Lullaby Space · Scanning"

        # 2. Multi-fish target solvers (Remembrance / D.R.E.D.)
        if self._remembrance_solver is not None:
            target_x, badge = self._remembrance_solver.step(reel_bgr, det)
        elif self._dred_solver is not None:
            target_x, badge = self._dred_solver.step(reel_bgr, det)

        # 3. Track-zone intercept / parry / slash dodge (Oppressor / Noiseform / MiguRod)
        if self._zone_solver is not None:
            z_target, z_fire, z_badge = self._zone_solver.step(reel_bgr, det, dt)
            if z_target is not None:
                target_x = z_target
            if z_fire:
                fire_key = True
                log_event = z_badge
            if z_badge:
                badge = z_badge

        # 4. Falling-object interceptor (Pinion's Aria / Nevermoor / Halibut Harpoon)
        if self._falling_solver is not None and upper_bgr is not None:
            f_target, f_badge = self._falling_solver.step(upper_bgr, det, dt)
            if f_target is not None:
                target_x = f_target
            if f_badge:
                badge = f_badge

        # 5. Center-timing horizontal QTE (Black Fairy Soul Judgement / MiguRod / Auto QTE Assist)
        if self._center_qte is not None and upper_bgr is not None:
            q_dt = dt * 2.0 if (self.mode == "Auto" and self.params.auto_qte_assist) else dt
            q_fire, q_badge = self._center_qte.update(upper_bgr, q_dt)
            if q_fire:
                fire_key = True
                label = "Soul Judgement HIT" if self.mode == "Black Fairy" else f"Special {q_badge}"
                log_event = label
                badge = label
            elif q_badge and not badge:
                badge = q_badge

        # 6. Radial spinning vinyl QTE (Record Breaker)
        if self._vinyl_qte is not None and upper_bgr is not None:
            v_fire, v_badge = self._vinyl_qte.update(upper_bgr, dt)
            if v_fire:
                fire_key = True
                log_event = v_badge
            if v_badge:
                badge = v_badge

        # 7. Zodiac Wheel click matcher (Stellarwave Melody)
        if self._zodiac_solver is not None and upper_bgr is not None and upper_rect is not None:
            c_pos, c_badge = self._zodiac_solver.step(
                upper_bgr, upper_rect, reel_bgr, self.reel_rect, dt
            )
            if c_pos is not None:
                click_pos = c_pos
                log_event = c_badge
            if c_badge:
                badge = c_badge

        # 8. Charge / Active mode periodic Special Action trigger (xorcist / Dutchman's Rod)
        if self.mode == "Charge / Active":
            self._active_ability_timer_s += dt
            interval_s = max(0.5, self.params.active_ability_interval_ms / 1000.0)
            if (
                self._active_ability_timer_s >= interval_s
                and det.fish_x is not None
                and det.bar_center is not None
                and abs(det.fish_x - det.bar_center) <= max(14.0, det.bar_width * 0.45)
            ):
                self._active_ability_timer_s = 0.0
                self._active_ability_fires += 1
                fire_key = True
                badge = f"Active Ability #{self._active_ability_fires}"

        if self.mode == "Silly Fun Happy" and not badge:
            badge = "Bossfight · Unlocked Tracker"
        elif self.mode == "Castbound / Oath" and not badge:
            badge = "Perfect Catch Lock"
        elif self.mode == "Dreambreaker" and not badge:
            badge = "Dreambreaker · Invert Watch"

        return PreControlResult(
            target_fish_x=target_x,
            fire_special_key=fire_key,
            fire_lullaby_click=fire_lullaby_click,
            click_screen_pos=click_pos,
            status_badge=badge,
            log_event=log_event,
        )

    def post_control(
        self,
        pd_want_hold: bool,
        currently_holding: bool,
        error_px: float,
        bar_width: float,
        dt: float,
        auto_inverted: bool = False,
    ) -> PostControlResult:
        """Apply post-PD gates (Lullaby zero-miss beat gate, Charge-release pulse, inversion badge)."""
        # 1. Lullaby zero-miss metronome beat gate (Mouse steering mode; Space mode steers freely!)
        if self._lullaby_gate is not None:
            if self.reel_input == "Space":
                return PostControlResult(
                    hold_left_mouse=pd_want_hold,
                    overridden=False,
                    status_badge=f"Lullaby Space · {self._lullaby_space_hits} beats",
                )
            return self._lullaby_gate.decide(
                pd_want_hold=pd_want_hold,
                currently_holding=currently_holding,
                metro=self._lullaby_state,
                error_px=error_px,
                bar_width=bar_width,
                dt=dt,
            )

        # 2. Maelstrom / Lemonade / Acidgrinder charge-release pulse
        if self.mode == "Charge / Active":
            if self._charge_release_rem_s > 0.0:
                self._charge_release_rem_s = max(0.0, self._charge_release_rem_s - dt)
                return PostControlResult(
                    hold_left_mouse=False,
                    overridden=True,
                    status_badge=f"Charge Release #{self._charge_pulses}",
                )
            if pd_want_hold and currently_holding:
                self._continuous_hold_s += dt
                thresh_s = max(0.5, self.params.charge_release_interval_ms / 1000.0)
                if self._continuous_hold_s >= thresh_s and abs(error_px) <= max(10.0, bar_width * 0.25):
                    self._continuous_hold_s = 0.0
                    self._charge_release_rem_s = 0.055
                    self._charge_pulses += 1
                    return PostControlResult(
                        hold_left_mouse=False,
                        overridden=True,
                        status_badge=f"Charge Release #{self._charge_pulses}",
                        log_event=f"Charge release pulse #{self._charge_pulses}",
                    )
            else:
                self._continuous_hold_s = 0.0

        badge = "INVERTED · Auto-Flipped" if auto_inverted else ""
        return PostControlResult(
            hold_left_mouse=pd_want_hold,
            overridden=False,
            status_badge=badge,
        )
