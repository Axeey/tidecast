"""Threaded Finite State Machine engine with Auto-Equip, Auto-Camera, Anti-AFK, Auto-Totem & Webhooks."""

from __future__ import annotations

from collections import deque
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Tuple
import numpy as np

from .capture import Capturer
from .config import MacroConfig, Rect, is_safe_roblox_server_url
from .controller import ControlDecision, PredictivePDController
from .input_driver import InputDriver
from .special_rods import (
    LullabyMetronomeTracker,
    RadialVinylQTESolver,
    RhythmHighway,
    SpecialRodCoordinator,
    TranquilityRhythmSolver,
    ZodiacWheelSolver,
    detect_rhythm_highway,
    parse_rhythm_keys,
)
from .vision import (
    BarDetection,
    RodIdentification,
    compute_static_scenery_mask,
    detect_cast_fill,
    detect_minigame_bar,
    detect_progress_bar_fill,
    detect_shake_button,
    identify_rod_from_capture,
    render_detection_diagnostic,
    shake_spot_white_pixels,
)
from .webhook import DiscordWebhookNotifier


class MacroState(str, Enum):
    IDLE = "IDLE"
    PAUSED = "PAUSED"
    WAITING_FOCUS = "WAITING_FOCUS"
    SETUP = "SETUP"
    CASTING = "CASTING"
    SHAKING = "SHAKING"
    REELING = "REELING"
    TOTEM = "TOTEM"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Thread-safe snapshot consumed by the GUI dashboard and live overlay."""

    state: MacroState
    running: bool
    paused: bool
    mouse_down: bool
    window_rect: Optional[Rect]
    reel_rect: Optional[Rect]
    shake_rect: Optional[Rect]
    detection: Optional[BarDetection]
    decision: Optional[ControlDecision]
    fps: float
    catches: int
    lost: int
    attempts: int
    timeouts: int
    streak: int
    catches_per_hour: float
    success_rate: float
    avg_reel_s: float
    uptime_s: float
    recent_reel_times: Tuple[float, ...]
    last_event: str
    detected_rod: str = ""
    shake_clicks: int = 0
    shake_blocked: int = 0
    shake_method: str = ""
    special_status: str = ""
    progress_pct: Optional[float] = None
    test_banner: str = ""


class MacroEngine:
    """
    Runs the full fishing state machine in a background thread:
      SETUP (Auto-Equip + Auto-Camera) -> CASTING -> SHAKING -> REELING -> COOLDOWN
    Plus scheduled Anti-AFK micro-nudges, Auto-Totem cycles, timeout recovery, and Discord webhooks.
    """

    def __init__(
        self,
        config: MacroConfig,
        capturer: Capturer,
        input_driver: InputDriver,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._config = config
        self._capturer = capturer
        self._input = input_driver
        self._on_log = on_log
        self._webhook = DiscordWebhookNotifier(config.webhook)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._controller = PredictivePDController(config.pd)
        self._state = MacroState.IDLE
        self._started_at: float = 0.0
        self._catches: int = 0
        self._lost: int = 0
        self._attempts: int = 0
        self._timeouts: int = 0
        self._consecutive_timeouts: int = 0
        self._streak: int = 0
        self._fps: float = 0.0
        self._last_event: str = "Ready"
        self._detected_rod: str = ""
        self._special_status: str = ""
        self._next_reel_is_rhythm: bool = False
        self._seed_rhythm_highway: Optional[RhythmHighway] = None
        self._reel_durations: deque[float] = deque(maxlen=24)

        self._last_afk_at: float = 0.0
        self._last_totem_at: float = 0.0
        self._totem_last_fired: dict[str, float] = {}
        self._last_sovereign_at: float = 0.0
        self._last_aquarium_catch: int = 0
        self._last_sell_catch: int = 0
        self._last_appraise_catch: int = 0

        self._window_rect: Optional[Rect] = None
        self._reel_rect: Optional[Rect] = None
        self._shake_rect: Optional[Rect] = None
        self._last_detection: Optional[BarDetection] = None
        self._last_decision: Optional[ControlDecision] = None
        self._ui_nav_active: bool = False
        self._shake_clicks: int = 0
        self._shake_blocked: int = 0
        self._shake_method: str = ""
        self._pre_cast_shake_frame: Optional[np.ndarray] = None
        self._session_blocked_spots: list[tuple[int, int]] = []
        self._progress_pct: Optional[float] = None
        self._test_banner: str = ""
        self._window_missing_since: Optional[float] = None
        self._reconnect_launcher: Optional[Callable[[str], None]] = None

    def update_config(self, config: MacroConfig) -> None:
        with self._lock:
            self._config = config
            self._controller.params = config.pd
            self._webhook.params = config.webhook

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def start(self) -> None:
        with self._lock:
            if self.is_running():
                return
            self._stop_event.clear()
            self._pause_event.clear()
            now = time.monotonic()
            self._started_at = now
            self._last_afk_at = now
            self._last_totem_at = now
            self._totem_last_fired.clear()
            self._last_sovereign_at = now
            self._last_aquarium_catch = 0
            self._last_sell_catch = 0
            self._last_appraise_catch = 0
            self._catches = 0
            self._lost = 0
            self._attempts = 0
            self._timeouts = 0
            self._consecutive_timeouts = 0
            self._streak = 0
            self._shake_clicks = 0
            self._shake_blocked = 0
            self._shake_method = ""
            self._pre_cast_shake_frame = None
            self._session_blocked_spots.clear()
            self._progress_pct = None
            self._window_missing_since = None
            self._special_status = ""
            self._next_reel_is_rhythm = False
            self._seed_rhythm_highway = None
            self._reel_durations.clear()
            self._controller.reset()
            self._set_state(MacroState.SETUP, "Macro started")
            self._thread = threading.Thread(
                target=self._run_loop, name="tidecastEngine", daemon=True
            )
            self._thread.start()

        if self._config.webhook.notify_on_start_stop:
            self._webhook.send_embed_async(
                title="Session Started",
                description=f"Profile: **{self._config.active_profile}**",
                color=0xA78BFA,
            )

    def stop(self) -> None:
        was_running = self.is_running()
        self._stop_event.set()
        self._pause_event.clear()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._safe_release_all()
        with self._lock:
            snap_catches = self._catches
            snap_uptime = (time.monotonic() - self._started_at) if self._started_at > 0 else 0.0
            self._shake_clicks = 0
            self._shake_blocked = 0
            self._shake_method = ""
            self._pre_cast_shake_frame = None
            self._session_blocked_spots.clear()
            self._progress_pct = None
            self._window_missing_since = None
            self._special_status = ""
            self._next_reel_is_rhythm = False
            self._seed_rhythm_highway = None
            self._set_state(MacroState.IDLE, "Macro stopped")

        if was_running and self._config.webhook.notify_on_start_stop:
            self._webhook.send_embed_async(
                title="Session Stopped",
                description=f"Completed **{snap_catches}** catches in `{int(snap_uptime // 60)}m {int(snap_uptime % 60)}s`.",
                color=0x64748B,
            )

    def toggle_start(self) -> bool:
        if self.is_running():
            self.stop()
            return False
        self.start()
        return True

    def toggle_pause(self) -> bool:
        if not self.is_running():
            return False
        if self._pause_event.is_set():
            self._pause_event.clear()
            self._log("Macro resumed")
            return False
        self._pause_event.set()
        self._safe_release_all()
        with self._lock:
            self._set_state(MacroState.PAUSED, "Macro paused")
        return True

    def reset_stats(self) -> None:
        """Reset live session catch counters and timer without stopping the app."""
        with self._lock:
            now = time.monotonic()
            self._started_at = now if self.is_running() else 0.0
            self._catches = 0
            self._lost = 0
            self._attempts = 0
            self._timeouts = 0
            self._consecutive_timeouts = 0
            self._streak = 0
            self._last_aquarium_catch = 0
            self._last_sell_catch = 0
            self._last_appraise_catch = 0
            self._reel_durations.clear()
        self._log("Session stats reset")

    def set_test_banner(self, message: str) -> None:
        """Set or clear a live Test Detection status banner shown on the floating in-game HUD."""
        with self._lock:
            self._test_banner = str(message or "").strip()

    def run_rod_detection_test(
        self,
        out_path: str,
        *,
        scan_frames: int = 10,
        sample_interval_s: float = 0.065,
    ) -> Tuple[BarDetection, RodIdentification, str]:
        """
        Capture a short burst of live frames from Roblox's reel, upper watchband & rhythm ROIs,
        lock onto the cleanest minigame bar frame, identify the equipped rod / bar style /
        estimated Control stat, save an annotated diagnostic PNG, and return (det, rod_id, out_path).
        """
        cfg = self._config
        win_rect = self._resolve_window_and_rois() or self._capturer.get_primary_screen_rect()
        reel_rect = cfg.reel_roi.to_rect(win_rect)
        rhythm_rect = cfg.rhythm_roi.to_rect(win_rect)

        n_frames = max(1, int(scan_frames))
        dt = max(0.016, float(sample_interval_s)) if sample_interval_s > 0.0 else (1.0 / 60.0)

        lullaby_tracker = LullabyMetronomeTracker()
        vinyl_solver = RadialVinylQTESolver()
        zodiac_solver = ZodiacWheelSolver()

        best_score = -1.0
        best_frame: Optional[np.ndarray] = None
        best_det = BarDetection(
            active=False,
            fish_x=None,
            bar_left=None,
            bar_right=None,
            bar_center=None,
            bar_width=0.0,
            track_coverage=0.0,
        )
        last_frame: Optional[np.ndarray] = None

        prev_bw: Optional[float] = None
        prev_bc: Optional[float] = None
        prev_fx: Optional[float] = None
        prev_tb: Optional[Tuple[float, float]] = None
        locked_band: Optional[Tuple[int, int]] = None

        lullaby_hits = 0
        lullaby_pend_xs: list[float] = []
        vinyl_hits = 0
        zodiac_hits = 0
        rhythm_hits = 0
        center_emblem_hits = 0

        for idx in range(n_frames):
            reel_frame = self._capturer.grab(reel_rect)
            last_frame = reel_frame
            det = detect_minigame_bar(
                reel_frame,
                cfg.colors,
                prev_bar_width=prev_bw,
                prev_bar_center=prev_bc,
                prev_fish_x=prev_fx,
                prev_track_bounds=prev_tb,
                locked_band=locked_band,
            )

            if det.active:
                prev_bw = det.bar_width
                prev_bc = det.bar_center
                prev_fx = det.fish_x
                if det.track_left is not None and det.track_right is not None:
                    prev_tb = (det.track_left, det.track_right)
                if det.band_rows is not None:
                    locked_band = det.band_rows

                # Score frame quality (prefer full unsplit bar with fish detected & away from center emblem)
                sc = float(det.bar_width) * (0.6 + 0.4 * float(det.track_coverage))
                if det.fish_x is not None:
                    sc += 45.0
                    if det.bar_center is not None and abs(det.fish_x - det.bar_center) >= max(14.0, det.bar_width * 0.14):
                        sc += 25.0
                if sc > best_score:
                    best_score = sc
                    best_frame = reel_frame.copy()
                    best_det = det

                # Quick check for Black Fairy permanent center cross emblem across burst frames
                if det.bar_style == "custom" and det.band_rows and det.bar_left is not None and det.bar_right is not None:
                    probe = identify_rod_from_capture(reel_frame, det)
                    if probe.rod_mode == "Black Fairy":
                        center_emblem_hits += 1

                # Inspect upper watchband above the bar for special minigame signatures (Lullaby / Vinyl / Zodiac)
                if n_frames >= 2:
                    h_up = max(48, int(round(win_rect.height * 0.22)))
                    anchor_b = (
                        reel_rect.top + max(4, det.band_rows[0] - 4)
                        if (det.band_rows is not None and det.band_rows[0] > 4)
                        else reel_rect.top + int(round(reel_rect.height * 0.45))
                    )
                    up_bot = max(win_rect.top + 36, min(win_rect.bottom, anchor_b))
                    up_top = max(win_rect.top, up_bot - h_up)
                    up_rect = Rect(left=reel_rect.left, top=up_top, width=reel_rect.width, height=max(32, up_bot - up_top))
                    try:
                        upper_bgr = self._capturer.grab(up_rect)
                        bh_hint = (det.band_rows[1] - det.band_rows[0] + 1) if det.band_rows else None
                        mst = lullaby_tracker.update(upper_bgr, dt, bar_height=bh_hint)
                        if mst.active and len(mst.beat_zones) >= 2 and mst.pendulum_x is not None:
                            lullaby_hits += 1
                            lullaby_pend_xs.append(float(mst.pendulum_x))
                        vinyl_solver.update(upper_bgr, dt)
                        if getattr(vinyl_solver, "_ring_geom", None) is not None:
                            vinyl_hits += 1
                        z_pos, _ = zodiac_solver.step(upper_bgr, up_rect, reel_frame, reel_rect, dt)
                        if z_pos is not None:
                            zodiac_hits += 1
                    except Exception:
                        pass
            else:
                try:
                    hw = detect_rhythm_highway(
                        self._capturer.grab(rhythm_rect),
                        upscroll=cfg.special_rods.rhythm_upscroll,
                    )
                    if hw.active:
                        rhythm_hits += 1
                except Exception:
                    pass

            if idx + 1 < n_frames and sample_interval_s > 0.0:
                time.sleep(sample_interval_s)

        chosen_frame = best_frame if best_frame is not None else last_frame
        if chosen_frame is None:
            chosen_frame = self._capturer.grab(reel_rect)

        prog = (
            detect_progress_bar_fill(
                chosen_frame, best_det.band_rows, best_det.track_left, best_det.track_right
            )
            if best_det.active
            else None
        )
        rhythm_active = (not best_det.active) and (rhythm_hits >= 1)
        pend_sweep = (max(lullaby_pend_xs) - min(lullaby_pend_xs)) if len(lullaby_pend_xs) >= 2 else 0.0
        lullaby_active = (
            center_emblem_hits == 0
            and best_det.bar_style != "custom"
            and lullaby_hits >= (2 if n_frames >= 4 else 1)
            and pend_sweep >= 35.0
        )
        vinyl_active = vinyl_hits >= (3 if n_frames >= 5 else 2)
        zodiac_active = zodiac_hits >= 1

        rod_id = identify_rod_from_capture(
            chosen_frame,
            best_det,
            progress=prog,
            rhythm_active=rhythm_active,
            lullaby_active=lullaby_active,
            vinyl_active=vinyl_active,
            zodiac_active=zodiac_active,
            has_center_emblem_hint=(center_emblem_hits >= 1),
        )
        rod_id.png_path = out_path

        diag_line = render_detection_diagnostic(
            chosen_frame,
            best_det,
            out_path=out_path,
            progress=prog,
            rhythm_active=rhythm_active,
            rod_label=rod_id.rod_name if rod_id.detected else "",
        )

        with self._lock:
            self._last_detection = best_det
            if rod_id.detected:
                pct_str = f" ({int(round(rod_id.bar_ratio * 100))}%)" if rod_id.bar_ratio > 0 else ""
                self._detected_rod = f"{rod_id.rod_name}{pct_str}"

        self._log(f"Rod test: {rod_id.summary} [{diag_line}]")
        return best_det, rod_id, out_path

    def run_detection_test(self, out_path: str) -> Tuple[BarDetection, str, str]:
        """
        Capture a single diagnostic snapshot and return (detection, status_line, out_path).
        """
        det, rod_id, saved = self.run_rod_detection_test(
            out_path, scan_frames=1, sample_interval_s=0.0
        )
        if det.active:
            line = (
                f"LOCKED [{rod_id.rod_name}]  bar={det.bar_ratio * 100:.0f}% ({det.bar_width:.0f}px)"
                f"  fish={'%.0fpx' % det.fish_x if det.fish_x is not None else 'none'}"
                f"  track={det.track_width:.0f}px"
                + (f"  prog={rod_id.progress_pct * 100:.0f}%" if rod_id.progress_pct is not None else "")
            )
        else:
            line = rod_id.summary
        return det, line, saved

    def snapshot(self) -> TelemetrySnapshot:
        with self._lock:
            running = self.is_running()
            uptime = (time.monotonic() - self._started_at) if running and self._started_at > 0 else 0.0
            cph = (self._catches / (uptime / 3600.0)) if uptime >= 5.0 else 0.0
            finished = self._catches + self._lost
            rate = (self._catches / finished * 100.0) if finished > 0 else 0.0
            avg_reel = (
                sum(self._reel_durations) / len(self._reel_durations)
                if self._reel_durations
                else 0.0
            )
            return TelemetrySnapshot(
                state=self._state,
                running=running,
                paused=self._pause_event.is_set(),
                mouse_down=self._input.mouse_is_down,
                window_rect=self._window_rect,
                reel_rect=self._reel_rect,
                shake_rect=self._shake_rect,
                detection=self._last_detection,
                decision=self._last_decision,
                fps=self._fps,
                catches=self._catches,
                lost=self._lost,
                attempts=self._attempts,
                timeouts=self._timeouts,
                streak=self._streak,
                catches_per_hour=cph,
                success_rate=rate,
                avg_reel_s=avg_reel,
                uptime_s=uptime,
                recent_reel_times=tuple(self._reel_durations),
                last_event=self._last_event,
                detected_rod=self._detected_rod,
                shake_clicks=self._shake_clicks,
                shake_blocked=self._shake_blocked,
                shake_method=self._shake_method,
                special_status=self._special_status,
                progress_pct=self._progress_pct,
                test_banner=self._test_banner,
            )

    def _log(self, msg: str) -> None:
        with self._lock:
            self._last_event = msg
        if self._on_log is not None:
            try:
                self._on_log(msg)
            except Exception:
                pass

    def _set_state(self, state: MacroState, reason: Optional[str] = None) -> None:
        self._state = state
        if reason:
            self._log(reason)

    def _safe_release_all(self) -> None:
        try:
            self._input.release_all()
        except Exception:
            pass
        if self._ui_nav_active:
            try:
                self._input.tap_key(self._config.shake.ui_nav_key)
            except Exception:
                pass
            self._ui_nav_active = False

    def _sleep_interruptible(self, seconds: float) -> bool:
        end = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < end:
            if self._stop_event.is_set() or self._pause_event.is_set():
                return False
            if self._check_corner_failsafe():
                return False
            time.sleep(min(0.015, max(0.0, end - time.monotonic())))
        return not (self._stop_event.is_set() or self._pause_event.is_set())

    def _check_corner_failsafe(self) -> bool:
        """Instantly stop the macro if the user slams the cursor to the top-left corner (<=4, <=4)."""
        if not self._config.utilities.corner_failsafe_enabled:
            return False
        try:
            cx, cy = self._input.get_cursor_pos()
            if cx <= 4 and cy <= 4:
                self._stop_event.set()
                self._safe_release_all()
                self._log("Corner panic failsafe triggered (top-left) — stopped immediately.")
                return True
        except Exception:
            pass
        return False

    def _resolve_window_and_rois(self) -> Optional[Rect]:
        cfg = self._config
        win_rect = self._input.get_window_rect(cfg.window_title)
        if win_rect is None:
            win_rect = self._capturer.get_primary_screen_rect()
        with self._lock:
            self._window_rect = win_rect
            self._reel_rect = cfg.reel_roi.to_rect(win_rect)
            self._shake_rect = cfg.shake_roi.to_rect(win_rect)
        return win_rect

    def _maybe_auto_reconnect(self) -> None:
        """Rejoin a configured Roblox private server URL if Roblox closes for > reconnect_after_s."""
        cfg = self._config
        url = str(cfg.utilities.private_server_url or "").strip()
        if not is_safe_roblox_server_url(url):
            self._window_missing_since = None
            return
        try:
            still_open = self._input.is_window_open(cfg.window_title)
        except Exception:
            still_open = True
        if still_open:
            self._window_missing_since = None
            return
        now = time.monotonic()
        if self._window_missing_since is None:
            self._window_missing_since = now
            return
        wait_s = (
            max(0.05, float(cfg.utilities.reconnect_after_s))
            if self._reconnect_launcher is not None
            else max(5.0, float(cfg.utilities.reconnect_after_s))
        )
        if (now - self._window_missing_since) >= wait_s:
            self._window_missing_since = None
            self._log("Roblox closed — launching private server reconnect link")
            self._webhook.send_embed_async(
                title="Auto-Reconnect Triggered",
                description="Roblox window closed — launching your private server link.",
                color=0x38BDF8,
            )
            try:
                if self._reconnect_launcher is not None:
                    self._reconnect_launcher(url)
                elif sys.platform == "win32" and hasattr(os, "startfile"):
                    os.startfile(url)
            except Exception as exc:
                self._log(f"Reconnect launch failed: {exc}")
                return
            self._sleep_interruptible(0.1 if self._reconnect_launcher is not None else 45.0)

    def _check_focus_and_pause(self) -> bool:
        if self._stop_event.is_set() or self._check_corner_failsafe():
            return False

        if self._pause_event.is_set():
            self._safe_release_all()
            with self._lock:
                self._state = MacroState.PAUSED
            time.sleep(0.05)
            return False

        cfg = self._config
        if cfg.require_window_focus and not self._input.is_window_focused(cfg.window_title):
            if self._state != MacroState.WAITING_FOCUS:
                self._safe_release_all()
                with self._lock:
                    self._set_state(
                        MacroState.WAITING_FOCUS,
                        f"Waiting for '{cfg.window_title}' window focus...",
                    )
            self._maybe_auto_reconnect()
            time.sleep(0.1)
            return False

        self._window_missing_since = None
        return True

    def _run_startup_setup(self) -> bool:
        """Optionally equip the fishing rod and align camera zoom once at session start."""
        util = self._config.utilities
        if not util.auto_equip_rod and not util.auto_camera_setup:
            return True

        with self._lock:
            self._set_state(MacroState.SETUP, "Running startup setup (rod / camera)")

        if util.auto_equip_rod and util.rod_slot_key.strip():
            self._input.tap_key(util.rod_slot_key.strip())
            if not self._sleep_interruptible(0.18):
                return False

        if util.auto_camera_setup and util.camera_zoom_steps > 0:
            self._input.scroll_wheel(util.camera_zoom_steps)
            if not self._sleep_interruptible(0.15):
                return False

        return True

    @staticmethod
    def _parse_totem_schedule(schedule_str: str, fallback_slot: str, fallback_min: int) -> list[tuple[str, int]]:
        """Parse multi-totem schedule like '2:15, 3:20' or '2:15; 3:20' into [(slot, minutes), ...]."""
        entries: list[tuple[str, int]] = []
        normalized = (schedule_str or "").replace(";", ",")
        for token in normalized.split(","):
            part = token.strip()
            if not part:
                continue
            if ":" in part:
                slot, mins_s = part.split(":", 1)
                slot = slot.strip()
                try:
                    mins = max(1, int(mins_s.strip()))
                except ValueError:
                    mins = max(1, fallback_min)
                if slot:
                    entries.append((slot, mins))
            else:
                entries.append((part, max(1, fallback_min)))
        if not entries and fallback_slot.strip():
            entries.append((fallback_slot.strip(), max(1, fallback_min)))
        return entries

    def _safe_tap_key(self, key_name: str) -> None:
        cleaned = (key_name or "").strip()
        if not cleaned:
            return
        try:
            self._input.tap_key(cleaned)
        except Exception as exc:
            self._log(f"Skipped unsupported key '{cleaned}': {exc}")

    def _fire_special_action(self, key_name: str) -> None:
        """Fire Fisch's Special Action Keybind (Shift / F / Ctrl / Alt / Space / Right Click)."""
        cleaned = (key_name or "shift").strip().lower()
        if not cleaned:
            cleaned = "shift"
        try:
            self._input.tap_key(cleaned, hold_s=0.024)
        except Exception as exc:
            self._log(f"Skipped unsupported special action '{cleaned}': {exc}")

    def _rel_click(self, win_rect: Rect, rx: float, ry: float) -> None:
        abs_x = int(round(win_rect.left + max(0.0, min(1.0, rx)) * win_rect.width))
        abs_y = int(round(win_rect.top + max(0.0, min(1.0, ry)) * win_rect.height))
        self._input.click_at(abs_x, abs_y)

    def _move_neutral(self, win_rect: Rect) -> None:
        nx = win_rect.left + int(round(win_rect.width * 0.50))
        ny = win_rect.top + int(round(win_rect.height * 0.38))
        self._input.move_to(nx, ny)

    def _re_equip_rod(self) -> bool:
        slot = self._config.utilities.rod_slot_key.strip()
        if slot:
            self._safe_tap_key(slot)
            return self._sleep_interruptible(0.2)
        return True

    def _maybe_run_scheduled_utilities(self, win_rect: Optional[Rect] = None) -> bool:
        """
        Run scheduled side automations between casts:
          - Anti-AFK pulse
          - Multi-Totem independent cooldowns
          - Sovereign Recharge timer
          - Auto Aquarium (every N catches)
          - Automatic Sell (every N catches)
          - Auto Appraise (every N catches)
        """
        util = self._config.utilities
        now = time.monotonic()
        wrect = win_rect or self._window_rect or Rect(0, 0, 1920, 1080)

        # 1. Anti-AFK micro-nudge
        if util.anti_afk_enabled and util.anti_afk_interval_min > 0:
            if (now - self._last_afk_at) >= util.anti_afk_interval_min * 60.0:
                self._last_afk_at = now
                self._input.nudge_mouse(2, 0)
                self._log("Anti-AFK guard pulse sent")

        # 2. Multi-Totem Scheduler (supports all equipped totems with independent cooldowns)
        if util.auto_totem_enabled:
            schedule = self._parse_totem_schedule(
                util.totem_schedule, util.totem_slot_key, util.totem_interval_min
            )
            used_any = False
            for slot, interval_min in schedule:
                last_t = self._totem_last_fired.get(slot, self._last_totem_at)
                if (now - last_t) >= interval_min * 60.0:
                    self._totem_last_fired[slot] = now
                    used_any = True
                    with self._lock:
                        self._set_state(MacroState.TOTEM, f"Auto-Totem: activating slot {slot}")
                    self._safe_tap_key(slot)
                    if not self._sleep_interruptible(0.22):
                        return False
                    self._input.mouse_down()
                    time.sleep(0.06)
                    self._input.mouse_up()
                    if not self._sleep_interruptible(0.32):
                        return False
            if used_any:
                if not self._re_equip_rod():
                    return False

        # 3. Sovereign Recharge
        if util.sovereign_enabled and util.sovereign_interval_min > 0 and util.sovereign_slot_key.strip():
            if (now - self._last_sovereign_at) >= util.sovereign_interval_min * 60.0:
                self._last_sovereign_at = now
                with self._lock:
                    self._set_state(MacroState.TOTEM, f"Sovereign Recharge: slot {util.sovereign_slot_key}")
                self._safe_tap_key(util.sovereign_slot_key)
                if not self._sleep_interruptible(0.22):
                    return False
                self._input.mouse_down()
                hold_ok = self._sleep_interruptible(max(0.1, util.sovereign_hold_ms / 1000.0))
                self._input.mouse_up()
                if not hold_ok or not self._sleep_interruptible(0.25):
                    return False
                if not self._re_equip_rod():
                    return False

        # 4. Auto Aquarium (every N catches)
        if (
            util.auto_aquarium_enabled
            and util.aquarium_every_n_catches > 0
            and self._catches > 0
            and (self._catches - self._last_aquarium_catch) >= util.aquarium_every_n_catches
        ):
            self._last_aquarium_catch = self._catches
            with self._lock:
                self._set_state(MacroState.TOTEM, f"Auto Aquarium (catch #{self._catches})")
            if util.aquarium_open_key.strip():
                self._safe_tap_key(util.aquarium_open_key)
                if not self._sleep_interruptible(0.35):
                    return False
            self._rel_click(wrect, util.aquarium_click_x, util.aquarium_click_y)
            if not self._sleep_interruptible(0.35):
                return False
            if util.aquarium_open_key.strip():
                self._safe_tap_key("esc")
                if not self._sleep_interruptible(0.2):
                    return False
            self._move_neutral(wrect)

        # 5. Automatic Sell (Sell Anywhere every N catches)
        if (
            util.auto_sell_enabled
            and util.auto_sell_every_n_catches > 0
            and self._catches > 0
            and (self._catches - self._last_sell_catch) >= util.auto_sell_every_n_catches
        ):
            self._last_sell_catch = self._catches
            with self._lock:
                self._set_state(MacroState.TOTEM, f"Automatic Sell (catch #{self._catches})")
            if util.sell_open_key.strip():
                self._safe_tap_key(util.sell_open_key)
                if not self._sleep_interruptible(0.4):
                    return False
            self._rel_click(wrect, util.sell_click_x, util.sell_click_y)
            if not self._sleep_interruptible(0.35):
                return False
            self._safe_tap_key("esc")
            if not self._sleep_interruptible(0.2):
                return False
            self._move_neutral(wrect)

        # 6. Auto Appraise (every N catches)
        if (
            util.auto_appraise_enabled
            and util.appraise_every_n_catches > 0
            and self._catches > 0
            and (self._catches - self._last_appraise_catch) >= util.appraise_every_n_catches
        ):
            self._last_appraise_catch = self._catches
            with self._lock:
                self._set_state(MacroState.TOTEM, f"Auto Appraise (catch #{self._catches})")
            if util.appraise_interact_key.strip():
                self._safe_tap_key(util.appraise_interact_key)
                if not self._sleep_interruptible(0.35):
                    return False
            self._rel_click(wrect, util.appraise_click_x, util.appraise_click_y)
            if not self._sleep_interruptible(0.35):
                return False
            self._move_neutral(wrect)

        return True

    def _handle_timeout_recovery(self) -> None:
        self._consecutive_timeouts += 1
        util = self._config.utilities
        if util.recovery_after_timeouts > 0 and self._consecutive_timeouts >= util.recovery_after_timeouts:
            self._log(
                f"{self._consecutive_timeouts} consecutive timeouts — re-equipping rod slot {util.rod_slot_key}"
            )
            if util.rod_slot_key.strip():
                self._input.tap_key(util.rod_slot_key.strip())
                time.sleep(0.15)
            if self._config.webhook.notify_on_timeout_alert:
                self._webhook.send_embed_async(
                    title="Timeout Recovery Triggered",
                    description=(
                        f"Hit **{self._consecutive_timeouts}** consecutive timeouts. "
                        f"Re-equipped slot `{util.rod_slot_key}` and continuing."
                    ),
                    color=0xF59E0B,
                    fields=[
                        ("Total Catches", str(self._catches), True),
                        ("Total Timeouts", str(self._timeouts), True),
                    ],
                )
            self._consecutive_timeouts = 0

    def _run_loop(self) -> None:
        setup_done = False
        try:
            # Automatically focus Roblox once when Start is clicked (zero manual Alt-Tab)
            cfg = self._config
            if cfg.require_window_focus and not self._input.is_window_focused(cfg.window_title):
                if self._input.focus_window(cfg.window_title):
                    self._log(f"Auto-focused '{cfg.window_title}' window")
                    self._sleep_interruptible(0.22)

            while not self._stop_event.is_set():
                if not self._check_focus_and_pause():
                    continue

                win_rect = self._resolve_window_and_rois()
                if win_rect is None:
                    time.sleep(0.1)
                    continue

                if not setup_done:
                    if not self._run_startup_setup():
                        continue
                    setup_done = True

                if not self._maybe_run_scheduled_utilities(win_rect):
                    continue

                # 1 & 2. CASTING + SHAKING vs passive Reel-only watch
                if self._config.session_mode == "Reel only":
                    got_bite = self._stage_wait_for_bar(win_rect)
                    if not got_bite:
                        continue
                else:
                    if not self._stage_cast(win_rect):
                        continue
                    got_bite = self._stage_shake(win_rect)
                    if not got_bite:
                        continue

                # 3. REELING
                reel_started = time.monotonic()
                caught = self._stage_reel(win_rect)
                reel_elapsed = max(0.1, time.monotonic() - reel_started)

                # 4. COOLDOWN & STATS
                if self._stop_event.is_set():
                    break
                milestone_hit = False
                with self._lock:
                    if caught:
                        self._catches += 1
                        self._streak += 1
                        self._consecutive_timeouts = 0
                        self._reel_durations.append(reel_elapsed)
                        every_n = self._config.webhook.notify_every_n_catches
                        if every_n > 0 and self._catches % every_n == 0:
                            milestone_hit = True
                    else:
                        self._streak = 0
                    self._set_state(
                        MacroState.COOLDOWN,
                        f"Caught #{self._catches} in {reel_elapsed:.1f}s"
                        if caught
                        else "Cycle reset",
                    )
                    self._last_detection = None
                    self._last_decision = None

                if milestone_hit:
                    snap = self.snapshot()
                    self._webhook.send_embed_async(
                        title=f"Catch Milestone — {snap.catches} Catches!",
                        description=f"Active Profile: **{self._config.active_profile}**",
                        color=0xA78BFA,
                        fields=[
                            ("Catches / Hr", f"{snap.catches_per_hour:.1f}", True),
                            ("Success Rate", f"{snap.success_rate:.0f}%", True),
                            ("Avg Reel", f"{snap.avg_reel_s:.1f}s", True),
                        ],
                    )

                self._sleep_interruptible(self._config.timing.cooldown_ms / 1000.0)
        except Exception as exc:
            self._log(f"Engine error: {exc}")
        finally:
            self._safe_release_all()
            self._capturer.close()
            with self._lock:
                self._state = MacroState.IDLE

    def _stage_wait_for_bar(self, win_rect: Rect) -> bool:
        """Passive watcher for 'Reel only' mode: waits for manual cast/shake until minigame appears."""
        cfg = self._config
        reel_rect = cfg.reel_roi.to_rect(win_rect)
        rhythm_rect = cfg.rhythm_roi.to_rect(win_rect)
        with self._lock:
            self._set_state(MacroState.SHAKING, "Reel-only mode: waiting for minigame bar")

        confirm_count = 0
        rhythm_confirm = 0
        probe_tick = 0
        need_confirm = max(1, cfg.timing.bar_appear_confirm_frames)

        while not self._stop_event.is_set():
            if not self._check_focus_and_pause():
                return False
            if self._config.session_mode != "Reel only":
                return False

            rod_mode = self._config.special_rods.rod_mode
            watch_rhythm = (rod_mode == "Tranquility") or (
                rod_mode == "Auto" and self._config.special_rods.auto_rhythm_detect
            )

            frame = self._capturer.grab(reel_rect)
            det = detect_minigame_bar(frame, cfg.colors)
            with self._lock:
                self._last_detection = det

            if det.active:
                confirm_count += 1
                rhythm_confirm = 0
                if confirm_count >= need_confirm:
                    with self._lock:
                        self._attempts += 1
                        self._next_reel_is_rhythm = False
                        self._seed_rhythm_highway = None
                    self._log("Minigame bar detected (manual cast) — engaging PD tracker")
                    return True
            else:
                confirm_count = 0
                if watch_rhythm and (rod_mode == "Tranquility" or (probe_tick % 2 == 0)):
                    r_frame = self._capturer.grab(rhythm_rect)
                    hw = detect_rhythm_highway(
                        r_frame, upscroll=self._config.special_rods.rhythm_upscroll
                    )
                    if hw.active:
                        rhythm_confirm += 1
                        if rhythm_confirm >= need_confirm:
                            with self._lock:
                                self._attempts += 1
                                self._next_reel_is_rhythm = True
                                self._seed_rhythm_highway = hw
                            self._log("Tranquility 4-lane rhythm detected — engaging 4K solver")
                            return True
                    else:
                        rhythm_confirm = 0
            probe_tick += 1
            time.sleep(0.015)

        return False

    def _stage_cast(self, win_rect: Rect) -> bool:
        cfg = self._config
        with self._lock:
            self._attempts += 1
            self._set_state(MacroState.CASTING, f"Casting (#{self._attempts})")

        jitter = (
            random.randint(-cfg.cast.jitter_ms, cfg.cast.jitter_ms)
            if cfg.cast.jitter_ms > 0
            else 0
        )
        hold_s = max(0.08, (cfg.cast.hold_ms + jitter) / 1000.0)
        cast_rect = cfg.cast_roi.to_rect(win_rect)

        # Position cursor over neutral upper-center play area (away from topbar/chat/hotbar/taskbar)
        neutral_x = win_rect.left + int(round(win_rect.width * 0.50))
        neutral_y = win_rect.top + int(round(win_rect.height * 0.38))
        self._input.move_to(neutral_x, neutral_y)
        if not self._sleep_interruptible(0.03):
            return False

        # Snapshot pre-cast Shake ROI so _stage_shake separates brand-new Shake buttons from
        # preexisting white scenery (avatars, clouds, HUD, Lullaby glow) and avoids misclick cast-cancels.
        try:
            pre_shake = self._capturer.grab(cfg.shake_roi.to_rect(win_rect))
            self._pre_cast_shake_frame = pre_shake.copy() if pre_shake is not None else None
        except Exception:
            self._pre_cast_shake_frame = None

        self._input.mouse_down()
        start = time.monotonic()
        try:
            while time.monotonic() - start < hold_s:
                if self._stop_event.is_set() or self._pause_event.is_set():
                    return False
                if cfg.require_window_focus and not self._input.is_window_focused(cfg.window_title):
                    return False

                if cfg.cast.use_visual_meter:
                    frame = self._capturer.grab(cast_rect)
                    fill = detect_cast_fill(frame, cfg.colors.cast_meter_fill)
                    if fill is not None and fill >= cfg.cast.meter_release_ratio:
                        self._log(f"Perfect cast meter hit {fill:.0%}, releasing")
                        break
                time.sleep(0.01)
        finally:
            self._input.mouse_up()

        return self._sleep_interruptible(cfg.cast.post_cast_delay_ms / 1000.0)

    def _stage_shake(self, win_rect: Rect) -> bool:
        cfg = self._config
        reel_rect = cfg.reel_roi.to_rect(win_rect)
        shake_rect = cfg.shake_roi.to_rect(win_rect)
        rhythm_rect = cfg.rhythm_roi.to_rect(win_rect)

        mode = cfg.shake.mode.strip().lower()
        nav_only = mode == "navigation"
        auto_mode = mode == "auto"

        blocked_spots: list[tuple[int, int]] = list(self._session_blocked_spots)
        pre_cast_frame = self._pre_cast_shake_frame

        with self._lock:
            self._shake_clicks = 0
            self._shake_blocked = len(blocked_spots)
            self._shake_method = "UI Nav" if nav_only else "Vision"
            self._set_state(MacroState.SHAKING, f"Shaking ({mode} mode)")

        start = time.monotonic()
        last_click_at = 0.0
        last_nav_at = 0.0
        nav_started_at = 0.0
        nav_resync_count = 0
        last_visual_hit = start
        shakes_clicked = 0
        pending_click: Optional[tuple[int, int, int]] = None  # (rel_x, rel_y, initial_white_px)
        pending_retries = 0
        prev_shake_frame = None
        confirm_count = 0
        rhythm_confirm = 0
        probe_tick = 0
        need_confirm = max(1, cfg.timing.bar_appear_confirm_frames)

        def _enable_ui_nav(now_t: float) -> None:
            nonlocal nav_started_at, nav_resync_count
            if not self._ui_nav_active:
                self._safe_tap_key(cfg.shake.ui_nav_key)
                self._ui_nav_active = True
                nav_started_at = now_t
                nav_resync_count = 0
                with self._lock:
                    self._shake_method = "UI Nav"
                time.sleep(0.055)

        def _pulse_ui_nav(now_t: float) -> None:
            nonlocal last_nav_at, nav_started_at, nav_resync_count
            # If UI Nav ran 3.5s without a bite, re-toggle to rescue focus stuck on topbar/hotbar
            if self._ui_nav_active and nav_resync_count < 2 and (now_t - nav_started_at) >= 3.5:
                nav_resync_count += 1
                nav_started_at = now_t
                self._safe_tap_key(cfg.shake.ui_nav_key)
                time.sleep(0.075)
                self._safe_tap_key(cfg.shake.ui_nav_key)
                time.sleep(0.055)
                if nav_resync_count == 2:
                    self._input.tap_key("up")
                    time.sleep(0.03)
            if now_t - last_nav_at >= cfg.shake.nav_delay_ms / 1000.0:
                self._input.tap_key("down")
                time.sleep(0.035)
                self._input.tap_key("enter")
                last_nav_at = time.monotonic()

        def _blacklist_spot(spot: tuple[int, int]) -> None:
            if len(blocked_spots) < 16:
                blocked_spots.append(spot)
                if len(self._session_blocked_spots) < 16:
                    self._session_blocked_spots.append(spot)
                with self._lock:
                    self._shake_blocked = len(blocked_spots)

        def _is_safe_live_shake(sdet, live_scene: bool) -> bool:
            if not sdet.found:
                return False
            if not live_scene:
                return True
            # On live Roblox frames, clicking anywhere outside the real Shake button cancels
            # the cast by default in Fisch. Only click brand-new compact UI buttons that carry
            # dark interior text/stroke ("Shake") — never static avatars or pure-white bobbers!
            return (
                sdet.newly_appeared
                and sdet.has_text_contrast
                and sdet.bbox_w >= 28
                and sdet.bbox_h >= 14
            )

        def _click_shake(frame_bgr, rel_x: int, rel_y: int, newly: bool, now_t: float) -> None:
            nonlocal pending_click, pending_retries, last_click_at, last_visual_hit
            if self._ui_nav_active:
                self._safe_tap_key(cfg.shake.ui_nav_key)
                self._ui_nav_active = False
            abs_x = shake_rect.left + rel_x
            abs_y = shake_rect.top + rel_y
            self._input.click_at(abs_x, abs_y)
            patch_w = shake_spot_white_pixels(frame_bgr, cfg.colors.shake_button, rel_x, rel_y)
            pending_click = (rel_x, rel_y, max(1, patch_w))
            pending_retries = 0
            if newly:
                last_visual_hit = now_t
            with self._lock:
                self._shake_method = "Vision"
            last_click_at = time.monotonic()

        try:
            while time.monotonic() - start < cfg.shake.timeout_s:
                if not self._check_focus_and_pause():
                    return False

                rod_mode = self._config.special_rods.rod_mode
                watch_rhythm = (rod_mode == "Tranquility") or (
                    rod_mode == "Auto" and self._config.special_rods.auto_rhythm_detect
                )

                reel_frame = self._capturer.grab(reel_rect)
                det = detect_minigame_bar(reel_frame, cfg.colors)
                with self._lock:
                    self._last_detection = det

                if det.active:
                    confirm_count += 1
                    rhythm_confirm = 0
                    if confirm_count >= need_confirm:
                        with self._lock:
                            self._next_reel_is_rhythm = False
                            self._seed_rhythm_highway = None
                        self._log("Bite detected — entering adaptive PD reel tracker")
                        return True
                    time.sleep(0.01)
                    continue
                else:
                    confirm_count = 0

                if watch_rhythm and (rod_mode == "Tranquility" or (probe_tick % 2 == 0)):
                    r_frame = self._capturer.grab(rhythm_rect)
                    hw = detect_rhythm_highway(
                        r_frame, upscroll=self._config.special_rods.rhythm_upscroll
                    )
                    if hw.active:
                        rhythm_confirm += 1
                        if rhythm_confirm >= need_confirm:
                            with self._lock:
                                self._next_reel_is_rhythm = True
                                self._seed_rhythm_highway = hw
                            self._log("Tranquility 4-lane rhythm highway detected — engaging 4K solver")
                            return True
                        time.sleep(0.01)
                        continue
                    else:
                        rhythm_confirm = 0
                probe_tick += 1

                now = time.monotonic()
                if nav_only:
                    # Wait briefly after cast before enabling UI Nav so the Shake button exists
                    if (now - start) >= 0.22:
                        _enable_ui_nav(now)
                        _pulse_ui_nav(now)
                else:
                    # Both "click" and "auto" modes scan visually and click the Shake button directly
                    # (once UI Nav backup takes over in "auto" mode, let it finish the cast cleanly)
                    if (not self._ui_nav_active) and (
                        now - last_click_at >= cfg.shake.click_delay_ms / 1000.0
                    ):
                        shake_frame = self._capturer.grab(shake_rect)
                        live_scene = (
                            pre_cast_frame is not None
                            and pre_cast_frame.shape == shake_frame.shape
                            and not np.array_equal(pre_cast_frame, shake_frame)
                        )
                        handled_this_tick = False

                        # 1. Verify whether the previously clicked spot actually vanished (real Shake)
                        #    or stayed static (avatar/rock/HUD element -> blacklist immediately!)
                        if pending_click is not None:
                            px, py, init_w = pending_click
                            cur_w = shake_spot_white_pixels(shake_frame, cfg.colors.shake_button, px, py)
                            if cur_w < max(10, int(init_w * 0.45)):
                                # Confirmed: clicking this spot made the Shake button disappear!
                                shakes_clicked += 1
                                last_visual_hit = now
                                pending_click = None
                                pending_retries = 0
                                with self._lock:
                                    self._shake_clicks = shakes_clicked
                                    self._shake_method = "Vision"
                            else:
                                # Still bright at (px, py). First check if a brand-new Shake button
                                # already popped up somewhere else on this frame!
                                probe = detect_shake_button(
                                    shake_frame,
                                    cfg.colors.shake_button,
                                    min_blob_pixels=cfg.shake.min_blob_pixels,
                                    exclude_points=blocked_spots + [(px, py)],
                                    prev_frame_bgr=prev_shake_frame,
                                    baseline_frame_bgr=pre_cast_frame,
                                )
                                if _is_safe_live_shake(probe, live_scene) and probe.newly_appeared:
                                    _blacklist_spot((px, py))
                                    pending_click = None
                                    pending_retries = 0
                                    _click_shake(shake_frame, probe.rel_x, probe.rel_y, True, now)
                                    handled_this_tick = True
                                elif pending_retries == 0 and not live_scene:
                                    # Static mock retry; on live Roblox never retry an unvanished click
                                    # so we never risk triggering Fisch's misclick cast-cancel rule.
                                    self._input.click_at(shake_rect.left + px, shake_rect.top + py)
                                    pending_retries = 1
                                    last_click_at = time.monotonic()
                                    handled_this_tick = True
                                else:
                                    # Persisted -> static object, blacklist persistently & scan same frame!
                                    _blacklist_spot((px, py))
                                    pending_click = None
                                    pending_retries = 0

                        # 2. Scan current frame (pre-cast baseline + motion delta + static blacklist)
                        if not handled_this_tick:
                            shake_det = detect_shake_button(
                                shake_frame,
                                cfg.colors.shake_button,
                                min_blob_pixels=cfg.shake.min_blob_pixels,
                                exclude_points=blocked_spots if blocked_spots else None,
                                prev_frame_bgr=prev_shake_frame,
                                baseline_frame_bgr=pre_cast_frame,
                            )
                            if _is_safe_live_shake(shake_det, live_scene):
                                _click_shake(
                                    shake_frame,
                                    shake_det.rel_x,
                                    shake_det.rel_y,
                                    shake_det.newly_appeared,
                                    now,
                                )

                        prev_shake_frame = shake_frame

                    # In "auto" mode, if no confirmed vanishing Shake hit occurred for 0.65s,
                    # engage UI Navigation (\ -> Down -> Enter), which can NEVER misclick-cancel a cast.
                    if auto_mode and (now - start) >= 0.25 and (now - last_visual_hit) >= 0.65:
                        _enable_ui_nav(now)
                        _pulse_ui_nav(now)

                time.sleep(0.015)

            with self._lock:
                self._timeouts += 1
                self._lost += 1
                self._streak = 0
            self._log("Shake timeout — recasting")
            self._handle_timeout_recovery()
            return False
        finally:
            if self._ui_nav_active:
                self._safe_tap_key(cfg.shake.ui_nav_key)
                self._ui_nav_active = False
            with self._lock:
                self._shake_method = ""

    def _stage_reel_rhythm(self, win_rect: Rect) -> bool:
        """Dedicated 120-200Hz 4-lane vertical rhythm stage for Tranquility Rod."""
        cfg = self._config
        rhythm_rect = cfg.rhythm_roi.to_rect(win_rect)
        keys = parse_rhythm_keys(cfg.special_rods.rhythm_keys)
        solver = TranquilityRhythmSolver(
            upscroll=cfg.special_rods.rhythm_upscroll,
            lead_ms=cfg.special_rods.rhythm_lead_ms,
        )
        with self._lock:
            solver.reset(self._seed_rhythm_highway)
            key_label = " ".join(k.upper() for k in keys)
            self._detected_rod = f"Tranquility 4K ({key_label})"
            self._special_status = "Tranquility 4K · 0 hits"
            self._set_state(MacroState.REELING, f"Tranquility 4-lane rhythm active ({key_label})")

        target_dt = 1.0 / max(60, cfg.timing.reel_fps)
        start = time.monotonic()
        prev_time = start
        last_seen = start
        prev_down = [False, False, False, False]
        frames = 0
        fps_window_start = start

        try:
            while time.monotonic() - start < cfg.timing.reel_timeout_s:
                if not self._check_focus_and_pause():
                    return False

                loop_start = time.monotonic()
                dt = loop_start - prev_time
                prev_time = loop_start

                frame = self._capturer.grab(rhythm_rect)
                step = solver.step(frame, dt)

                if step.active:
                    last_seen = loop_start
                    for i in range(4):
                        want = step.desired_down[i]
                        if want != prev_down[i]:
                            self._input.set_key(keys[i], want)
                            prev_down[i] = want
                    with self._lock:
                        self._special_status = step.status_badge
                else:
                    for i in range(4):
                        if prev_down[i]:
                            self._input.set_key(keys[i], False)
                            prev_down[i] = False
                    lost_ms = (loop_start - last_seen) * 1000.0
                    if lost_ms >= cfg.timing.bar_lost_timeout_ms:
                        self._log(f"Tranquility rhythm completed ({solver.notes_hit} notes hit)")
                        return True

                frames += 1
                elapsed_fps = loop_start - fps_window_start
                if elapsed_fps >= 0.4:
                    with self._lock:
                        self._fps = frames / elapsed_fps
                    frames = 0
                    fps_window_start = loop_start

                spent = time.monotonic() - loop_start
                sleep_s = target_dt - spent
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)

            with self._lock:
                self._timeouts += 1
                self._lost += 1
            self._log("Tranquility rhythm timeout reached")
            self._handle_timeout_recovery()
            return False
        finally:
            self._input.release_all()
            with self._lock:
                self._next_reel_is_rhythm = False
                self._seed_rhythm_highway = None
                self._special_status = ""

    def _stage_reel(self, win_rect: Rect) -> bool:
        if self._next_reel_is_rhythm:
            return self._stage_reel_rhythm(win_rect)

        cfg = self._config
        reel_rect = cfg.reel_roi.to_rect(win_rect)
        self._controller.reset()

        rod_mode = cfg.special_rods.rod_mode
        is_silly = rod_mode == "Silly Fun Happy"
        perfect_catch = rod_mode == "Castbound / Oath"
        use_space = str(cfg.pd.reel_input).strip().lower() == "space"
        allow_auto_invert = (cfg.special_rods.auto_invert_detect or rod_mode == "Dreambreaker") and (
            rod_mode != "Lullaby"
        )
        coord = SpecialRodCoordinator(
            cfg.special_rods, win_rect, reel_rect, reel_input=cfg.pd.reel_input
        )

        steering_held = False

        def _steer(hold: bool) -> None:
            nonlocal steering_held
            if use_space:
                if hold != steering_held:
                    self._input.set_key("space", hold)
                    steering_held = hold
            else:
                self._input.set_mouse_left(hold)
                steering_held = hold

        # Seed initial temporal lock from bite-confirmation frame when geometry matches
        locked_band: Optional[Tuple[int, int]] = None
        prev_fish_x: Optional[float] = None
        prev_bar_center: Optional[float] = None
        prev_bar_width: Optional[float] = None
        prev_track_bounds: Optional[Tuple[float, float]] = None
        locked_style: Optional[str] = None
        scenery_frame_0: Optional[np.ndarray] = None
        scenery_band_0: Optional[Tuple[int, int]] = None
        static_ignore_cols: Optional[np.ndarray] = None
        progress_samples = 0
        last_progress = 0.0
        peak_progress = 0.0
        active_frames = 0
        with self._lock:
            seed = self._last_detection
            if seed is not None and seed.active:
                if (
                    not is_silly
                    and seed.band_rows is not None
                    and 0 <= seed.band_rows[0] < seed.band_rows[1] < reel_rect.height
                ):
                    locked_band = seed.band_rows
                if seed.fish_x is not None and 0.0 <= seed.fish_x <= float(reel_rect.width):
                    prev_fish_x = seed.fish_x
                if seed.bar_center is not None and 0.0 <= seed.bar_center <= float(reel_rect.width):
                    prev_bar_center = seed.bar_center
                if seed.bar_width > 6.0 and seed.bar_width <= float(reel_rect.width):
                    prev_bar_width = seed.bar_width
                if (
                    seed.track_left is not None
                    and seed.track_right is not None
                    and seed.track_width > 20.0
                    and seed.track_right <= float(reel_rect.width) + 2.0
                ):
                    prev_track_bounds = (seed.track_left, seed.track_right)
                if seed.bar_style:
                    locked_style = seed.bar_style
            self._progress_pct = None
            self._special_status = "" if rod_mode == "Auto" else rod_mode
            self._set_state(
                MacroState.REELING,
                "Reeling minigame active" if rod_mode == "Auto" else f"Reeling ({rod_mode} mode)",
            )

        target_dt = 1.0 / max(20, cfg.timing.reel_fps)
        start = time.monotonic()
        prev_time = start
        last_seen_bar = start
        last_eff_track_w = float(reel_rect.width)
        last_auto_inv = False
        frames = 0
        fps_window_start = start

        try:
            while time.monotonic() - start < cfg.timing.reel_timeout_s:
                if not self._check_focus_and_pause():
                    return False

                loop_start = time.monotonic()
                dt = loop_start - prev_time
                prev_time = loop_start

                frame = self._capturer.grab(reel_rect)
                det = detect_minigame_bar(
                    frame,
                    cfg.colors,
                    locked_band=None if is_silly else locked_band,
                    prev_fish_x=prev_fish_x,
                    prev_bar_center=prev_bar_center,
                    prev_bar_width=prev_bar_width,
                    prev_track_bounds=None if is_silly else prev_track_bounds,
                    locked_style=None if is_silly else locked_style,
                    static_ignore_cols=None if is_silly else static_ignore_cols,
                )

                # User-configured Spot + Color action triggers run throughout active reeling
                if coord.has_custom_triggers():
                    for trig_key, trig_label in coord.check_custom_triggers(self._capturer, win_rect):
                        self._fire_special_action(trig_key)
                        self._log(f"Custom trigger fired: {trig_label} ({trig_key})")

                if det.active:
                    last_seen_bar = loop_start
                    active_frames += 1

                    # Build 2-frame verified static scenery ignore mask right after initial lock
                    if (
                        not is_silly
                        and static_ignore_cols is None
                        and det.band_rows is not None
                        and det.bar_left is not None
                        and det.bar_right is not None
                    ):
                        if scenery_frame_0 is None:
                            scenery_frame_0 = frame.copy()
                            scenery_band_0 = det.band_rows
                        elif scenery_band_0 == det.band_rows:
                            static_ignore_cols = compute_static_scenery_mask(
                                scenery_frame_0,
                                frame,
                                det.band_rows,
                                det.bar_left,
                                det.bar_right,
                            )
                            scenery_frame_0 = None

                    if det.band_rows is not None and not is_silly:
                        locked_band = det.band_rows
                    if det.fish_x is not None:
                        prev_fish_x = det.fish_x
                    if det.bar_center is not None:
                        prev_bar_center = det.bar_center
                    if det.bar_width > 4.0:
                        if prev_bar_width is None or (
                            (loop_start - start) < 0.8 and det.bar_width >= prev_bar_width * 1.45
                        ):
                            prev_bar_width = det.bar_width
                        else:
                            # Smooth EMA adapts to dynamic-width rods while filtering 1-frame glitches
                            prev_bar_width = 0.35 * det.bar_width + 0.65 * prev_bar_width
                    if det.track_left is not None and det.track_right is not None and det.track_width > 20.0:
                        prev_track_bounds = (det.track_left, det.track_right)
                    if det.bar_style:
                        locked_style = det.bar_style

                    # Sample progress bar every 2nd active frame for real catch vs escape verification
                    if cfg.utilities.progress_catch_verify and (active_frames % 2 == 1):
                        prog = detect_progress_bar_fill(
                            frame, det.band_rows, det.track_left, det.track_right
                        )
                        if prog is not None:
                            progress_samples += 1
                            last_progress = prog
                            if prog > peak_progress:
                                peak_progress = prog
                            with self._lock:
                                self._progress_pct = prog

                    upper_bgr = None
                    upper_rect = None
                    if coord.needs_upper_capture():
                        upper_rect = coord.compute_upper_rect(det.band_rows)
                        upper_bgr = self._capturer.grab(upper_rect)

                    pre = coord.pre_control(frame, upper_bgr, upper_rect, det, dt)
                    eff_fish_abs = pre.target_fish_x if pre.target_fish_x is not None else det.fish_x

                    if det.track_left is not None and det.track_width > 20.0:
                        adj_fish = (eff_fish_abs - det.track_left) if eff_fish_abs is not None else None
                        adj_bar = (det.bar_center - det.track_left) if det.bar_center is not None else None
                        eff_track_w = det.track_width
                    else:
                        adj_fish = eff_fish_abs
                        adj_bar = det.bar_center
                        eff_track_w = float(reel_rect.width)
                    last_eff_track_w = eff_track_w

                    decision = self._controller.update(
                        fish_x=adj_fish,
                        bar_x=adj_bar,
                        roi_width=eff_track_w,
                        dt=dt,
                        bar_width=det.bar_width,
                        auto_invert_detect=allow_auto_invert,
                        perfect_catch_mode=perfect_catch,
                    )

                    post = coord.post_control(
                        pd_want_hold=decision.hold_left_mouse,
                        currently_holding=steering_held if use_space else self._input.mouse_is_down,
                        error_px=decision.error_px,
                        bar_width=det.bar_width,
                        dt=dt,
                        auto_inverted=decision.auto_inverted,
                    )
                    if post.overridden:
                        self._controller.notify_actual_hold(post.hold_left_mouse)
                    _steer(post.hold_left_mouse)

                    if pre.fire_lullaby_click:
                        self._input.pulse_left_click()
                    if pre.fire_special_key:
                        self._fire_special_action(cfg.special_rods.special_action_key)
                    if pre.click_screen_pos is not None:
                        self._input.quick_click_at(
                            pre.click_screen_pos[0], pre.click_screen_pos[1], restore_cursor=True
                        )

                    badge = post.status_badge or pre.status_badge
                    logged_rod = False
                    with self._lock:
                        self._last_detection = det
                        self._last_decision = decision
                        self._special_status = badge
                        if decision.detected_rod_label and decision.detected_rod_label != self._detected_rod:
                            self._detected_rod = decision.detected_rod_label
                            logged_rod = True
                    if logged_rod:
                        self._log(f"Detected rod physics: {decision.detected_rod_label}")
                    if decision.auto_inverted != last_auto_inv:
                        last_auto_inv = decision.auto_inverted
                        self._log(
                            "Inverted controls detected — auto-flipped M1!"
                            if last_auto_inv
                            else "Controls returned to normal polarity"
                        )
                    if pre.log_event:
                        self._log(pre.log_event)
                    if post.log_event:
                        self._log(post.log_event)
                else:
                    with self._lock:
                        self._last_detection = det
                    lost_ms = (loop_start - last_seen_bar) * 1000.0
                    if lost_ms >= cfg.timing.bar_lost_timeout_ms:
                        if (
                            cfg.utilities.progress_catch_verify
                            and progress_samples >= 3
                            and last_progress <= 0.18
                            and peak_progress < 0.85
                        ):
                            with self._lock:
                                self._lost += 1
                            self._log(f"Fish escaped (progress drained to {last_progress:.0%})")
                            return False
                        if progress_samples >= 1:
                            self._log(f"Minigame completed (progress {peak_progress:.0%})")
                        else:
                            self._log("Minigame completed")
                        return True
                    # Bridge transient VFX flashes (lasers/slashes/QTE) with controller occlusion coasting
                    coast_limit = min(float(cfg.pd.occlusion_hold_ms), cfg.timing.bar_lost_timeout_ms * 0.75)
                    if lost_ms < coast_limit and prev_bar_center is not None and rod_mode != "Lullaby":
                        decision = self._controller.update(
                            fish_x=None,
                            bar_x=None,
                            roi_width=last_eff_track_w,
                            dt=dt,
                            bar_width=prev_bar_width or 0.0,
                            auto_invert_detect=False,
                            perfect_catch_mode=perfect_catch,
                        )
                        _steer(decision.hold_left_mouse)
                        with self._lock:
                            self._last_decision = decision
                    elif lost_ms >= 220.0:
                        # Reset locked style after sustained miss in case lighting/phase shifted drastically
                        locked_style = None

                frames += 1
                elapsed_fps = loop_start - fps_window_start
                if elapsed_fps >= 0.4:
                    with self._lock:
                        self._fps = frames / elapsed_fps
                    frames = 0
                    fps_window_start = loop_start

                spent = time.monotonic() - loop_start
                sleep_s = target_dt - spent
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)

            with self._lock:
                self._timeouts += 1
                self._lost += 1
            self._log("Reel timeout reached")
            self._handle_timeout_recovery()
            return False
        finally:
            self._input.release_all()
            with self._lock:
                self._special_status = ""
                self._progress_pct = None
