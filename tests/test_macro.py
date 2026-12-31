"""Unit tests for config, vision detectors, predictive PD controller, and state machine engine."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

from fisch_macro.config import (
    ColorSpec,
    MacroConfig,
    PDParams,
    Rect,
    RelativeROI,
    VisionColors,
    load_config,
    save_config,
)
from fisch_macro.controller import PredictivePDController
from fisch_macro.engine import MacroEngine, MacroState
from fisch_macro.input_driver import MockInputDriver
from fisch_macro.vision import BarDetection, detect_cast_fill, detect_minigame_bar, detect_shake_button


def make_minigame_frame(
    width: int = 600,
    height: int = 36,
    bar_center: float | None = 300.0,
    bar_width: int = 110,
    fish_x: float | None = 320.0,
    include_track: bool = True,
    colors: VisionColors | None = None,
) -> np.ndarray:
    """Render a synthetic BGR minigame strip matching VisionColors."""
    colors = colors or VisionColors()
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (15, 25, 35)  # unrelated ocean background

    if include_track:
        frame[4 : height - 4, 8 : width - 8] = colors.bar_track.bgr

    if bar_center is not None:
        left = max(0, int(round(bar_center - bar_width / 2)))
        right = min(width, int(round(bar_center + bar_width / 2)))
        frame[6 : height - 6, left:right] = colors.catch_bar.bgr

    if fish_x is not None:
        fx = int(round(fish_x))
        f0 = max(0, fx - 2)
        f1 = min(width, fx + 3)
        frame[2 : height - 2, f0:f1] = colors.fish_marker.bgr

    return frame


class SyntheticCapturer:
    """Scripted capturer driving a full Cast -> Shake -> Reel -> Cooldown test cycle."""

    def __init__(self, colors: VisionColors) -> None:
        self.colors = colors
        self.phase = "empty"
        self.fish_x = 240.0
        self.bar_x = 300.0
        self.reel_frames_served = 0

    def get_primary_screen_rect(self) -> Rect:
        return Rect(0, 0, 1920, 1080)

    def grab(self, rect: Rect) -> np.ndarray:
        if self.phase == "shake_button":
            frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
            cy, cx = rect.height // 2, rect.width // 2
            frame[cy - 10 : cy + 10, cx - 15 : cx + 15] = self.colors.shake_button.bgr
            return frame

        if self.phase == "reel":
            self.reel_frames_served += 1
            return make_minigame_frame(
                width=rect.width,
                height=rect.height,
                bar_center=self.bar_x,
                bar_width=100,
                fish_x=self.fish_x,
                include_track=True,
                colors=self.colors,
            )

        return np.zeros((rect.height, rect.width, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


class TestConfig(unittest.TestCase):
    def test_relative_roi_roundtrip(self) -> None:
        win = Rect(left=100, top=50, width=1600, height=900)
        orig = Rect(left=500, top=770, width=640, height=54)
        rel = RelativeROI.from_rect(orig, win)
        restored = rel.to_rect(win)
        self.assertAlmostEqual(restored.left, orig.left, delta=1)
        self.assertAlmostEqual(restored.top, orig.top, delta=1)
        self.assertAlmostEqual(restored.width, orig.width, delta=1)
        self.assertAlmostEqual(restored.height, orig.height, delta=1)

    def test_json_save_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            cfg = MacroConfig(window_title="RobloxTest")
            cfg.pd.kp = 1.75
            cfg.colors.fish_marker = ColorSpec(r=12, g=34, b=56, tolerance=15)
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertEqual(loaded.window_title, "RobloxTest")
            self.assertAlmostEqual(loaded.pd.kp, 1.75)
            self.assertEqual(loaded.colors.fish_marker.rgb, (12, 34, 56))
            self.assertEqual(loaded.colors.fish_marker.tolerance, 15)


class TestVision(unittest.TestCase):
    def test_detect_minigame_bar_active(self) -> None:
        colors = VisionColors()
        frame = make_minigame_frame(width=600, height=36, bar_center=250.0, bar_width=100, fish_x=410.0, colors=colors)
        det = detect_minigame_bar(frame, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.fish_x)
        self.assertIsNotNone(det.bar_center)
        self.assertAlmostEqual(det.fish_x, 410.0, delta=1.5)
        self.assertAlmostEqual(det.bar_center, 250.0, delta=2.0)
        self.assertAlmostEqual(det.bar_width, 100.0, delta=3.0)

    def test_detect_minigame_bar_inactive_on_ocean(self) -> None:
        colors = VisionColors()
        frame = make_minigame_frame(bar_center=None, fish_x=None, include_track=False, colors=colors)
        det = detect_minigame_bar(frame, colors)
        self.assertFalse(det.active)

    def test_detect_shake_button_centroid(self) -> None:
        spec = ColorSpec(255, 255, 255, tolerance=12)
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        frame[110:130, 170:210] = spec.bgr
        det = detect_shake_button(frame, spec, min_blob_pixels=20)
        self.assertTrue(det.found)
        self.assertAlmostEqual(det.rel_x, 190, delta=3)
        self.assertAlmostEqual(det.rel_y, 120, delta=3)

    def test_detect_cast_fill(self) -> None:
        spec = ColorSpec(115, 225, 95, tolerance=25)
        frame = np.zeros((100, 20, 3), dtype=np.uint8)
        frame[20:100, 4:16] = spec.bgr  # 80% filled from bottom
        fill = detect_cast_fill(frame, spec)
        self.assertIsNotNone(fill)
        self.assertAlmostEqual(fill, 0.80, delta=0.03)


class TestPredictivePDController(unittest.TestCase):
    def test_closed_loop_physics_tracking_accuracy(self) -> None:
        """
        Simulate a 1D Fisch minigame bar with inertia & sudden fish dashes ("ankle-breakers")
        for 6 seconds at 120 Hz and verify the PD controller keeps the fish inside the catch bar
        over 90% of the time.
        """
        ctrl = PredictivePDController(PDParams())
        roi_w = 600.0
        bar_w = 110.0
        half_bar = bar_w * 0.5
        bar_x = 300.0
        bar_v = 0.0
        dt = 1.0 / 120.0

        accel_hold = 2400.0
        accel_release = -2350.0
        drag = 3.2

        in_bar_frames = 0
        total_frames = int(6.0 / dt)
        fish_x = 300.0

        for step in range(total_frames):
            t = step * dt
            # Continuous waypoint target with aggressive dashes to left & right walls
            target = 300.0 + 180.0 * math.sin(1.4 * t) + 70.0 * math.cos(3.1 * t)
            if 2.0 <= t < 2.8:
                target = 80.0
            elif 4.0 <= t < 4.8:
                target = 520.0
            diff = target - fish_x
            step_move = max(-420.0 * dt, min(420.0 * dt, diff * 6.0 * dt))
            fish_x = max(15.0, min(roi_w - 15.0, fish_x + step_move))

            dec = ctrl.update(fish_x=fish_x, bar_x=bar_x, roi_width=roi_w, dt=dt, bar_width=bar_w)

            # Bar physics step
            accel = accel_hold if dec.hold_left_mouse else accel_release
            bar_v += (accel - drag * bar_v) * dt
            bar_x += bar_v * dt
            if bar_x < half_bar:
                bar_x = half_bar
                bar_v = max(0.0, bar_v * -0.25)
            elif bar_x > roi_w - half_bar:
                bar_x = roi_w - half_bar
                bar_v = min(0.0, bar_v * -0.25)

            if abs(fish_x - bar_x) <= half_bar:
                in_bar_frames += 1

        accuracy = in_bar_frames / total_frames
        self.assertGreaterEqual(accuracy, 0.90, f"Tracking accuracy too low: {accuracy:.1%}")

    def test_occlusion_coasting(self) -> None:
        ctrl = PredictivePDController(PDParams(occlusion_hold_ms=150))
        ctrl.update(fish_x=350.0, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=90.0)
        dec = ctrl.update(fish_x=None, bar_x=305.0, roi_width=600.0, dt=0.016, bar_width=90.0)
        self.assertTrue(dec.occluded)
        self.assertTrue(dec.hold_left_mouse)

    def test_edge_clamping(self) -> None:
        ctrl = PredictivePDController(PDParams())
        left = ctrl.update(fish_x=10.0, bar_x=50.0, roi_width=600.0, dt=0.016, bar_width=90.0)
        self.assertFalse(left.hold_left_mouse)
        self.assertEqual(left.clamped_edge, "left")

        right = ctrl.update(fish_x=590.0, bar_x=550.0, roi_width=600.0, dt=0.016, bar_width=90.0)
        self.assertTrue(right.hold_left_mouse)
        self.assertEqual(right.clamped_edge, "right")


class TestMacroEngine(unittest.TestCase):
    def test_full_cycle_and_safe_release_on_stop(self) -> None:
        cfg = MacroConfig()
        cfg.cast.hold_ms = 80
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 40
        cfg.shake.nav_delay_ms = 30
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 80
        cfg.timing.cooldown_ms = 60

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)

        engine.start()
        try:
            # Wait until engine reaches SHAKING
            deadline = time.monotonic() + 2.0
            while engine.snapshot().state != MacroState.SHAKING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.SHAKING)

            # Simulate minigame bar appearing
            cap.phase = "reel"
            deadline = time.monotonic() + 2.0
            while engine.snapshot().state != MacroState.REELING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.REELING)

            # Let it track a few frames then finish minigame
            time.sleep(0.08)
            cap.phase = "empty"

            deadline = time.monotonic() + 2.0
            while engine.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            snap = engine.snapshot()
            self.assertGreaterEqual(snap.catches, 1)
            self.assertGreaterEqual(cap.reel_frames_served, 2)
        finally:
            engine.stop()

        self.assertFalse(drv.mouse_is_down)
        self.assertEqual(engine.snapshot().state, MacroState.IDLE)

    def test_focus_loss_pauses_and_releases_mouse(self) -> None:
        cfg = MacroConfig()
        cfg.require_window_focus = True
        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=False, can_focus=False)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.0
            while engine.snapshot().state != MacroState.WAITING_FOCUS and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.WAITING_FOCUS)
            self.assertFalse(drv.mouse_is_down)
        finally:
            engine.stop()

    def test_startup_auto_equip_and_camera_zoom(self) -> None:
        cfg = MacroConfig()
        cfg.utilities.auto_equip_rod = True
        cfg.utilities.rod_slot_key = "1"
        cfg.utilities.auto_camera_setup = True
        cfg.utilities.camera_zoom_steps = 4
        cfg.cast.hold_ms = 60
        cfg.cast.post_cast_delay_ms = 20

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while ("scroll_wheel", 4) not in drv.events and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIn(("tap_key", "1"), drv.events)
            self.assertIn(("scroll_wheel", 4), drv.events)
        finally:
            engine.stop()

    def test_reel_only_mode_is_passive_until_bar_appears(self) -> None:
        cfg = MacroConfig()
        cfg.session_mode = "Reel only"
        cfg.utilities.auto_equip_rod = False
        cfg.utilities.auto_camera_setup = False
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 70
        cfg.timing.cooldown_ms = 40

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            time.sleep(0.12)
            # Zero cast or shake inputs should have been sent while waiting passively
            self.assertEqual(drv.events, [])
            self.assertEqual(engine.snapshot().lost, 0)

            # User finishes manual cast & bite triggers minigame bar
            cap.phase = "reel"
            deadline = time.monotonic() + 1.5
            while engine.snapshot().state != MacroState.REELING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.REELING)

            time.sleep(0.06)
            cap.phase = "empty"
            deadline = time.monotonic() + 1.5
            while engine.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            snap = engine.snapshot()
            self.assertEqual(snap.catches, 1)
            self.assertEqual(snap.lost, 0)
            self.assertAlmostEqual(snap.success_rate, 100.0)
        finally:
            engine.stop()

    def test_click_shake_mode_clicks_detected_button(self) -> None:
        cfg = MacroConfig()
        cfg.shake.mode = "click"
        cfg.shake.click_delay_ms = 30
        cfg.cast.hold_ms = 50
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 20
        cfg.utilities.auto_equip_rod = False

        cap = SyntheticCapturer(cfg.colors)
        cap.phase = "shake_button"
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while not any(e[0] == "click_at" for e in drv.events) and time.monotonic() < deadline:
                time.sleep(0.01)
            clicks = [e for e in drv.events if e[0] == "click_at"]
            self.assertGreaterEqual(len(clicks), 1)
        finally:
            engine.stop()

    def test_visual_cast_meter_releases_early(self) -> None:
        cfg = MacroConfig()
        cfg.cast.hold_ms = 1200  # long fallback
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 20
        cfg.cast.use_visual_meter = True
        cfg.cast.meter_release_ratio = 0.85
        cfg.utilities.auto_equip_rod = False

        class MeterCapturer(SyntheticCapturer):
            def grab(self, rect: Rect) -> np.ndarray:
                # Return a 92% filled green cast meter frame
                frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
                top = int(rect.height * 0.08)
                frame[top:, :] = self.colors.cast_meter_fill.bgr
                return frame

        cap = MeterCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        t0 = time.monotonic()
        engine.start()
        try:
            deadline = time.monotonic() + 1.0
            while engine.snapshot().state != MacroState.SHAKING and time.monotonic() < deadline:
                time.sleep(0.01)
            elapsed = time.monotonic() - t0
            self.assertEqual(engine.snapshot().state, MacroState.SHAKING)
            # Released well before the 1.2s timed fallback
            self.assertLess(elapsed, 0.5)
        finally:
            engine.stop()

    def test_timeout_increments_lost_and_triggers_rod_recovery(self) -> None:
        cfg = MacroConfig()
        cfg.cast.hold_ms = 40
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 10
        cfg.shake.timeout_s = 0.08
        cfg.shake.nav_delay_ms = 25
        cfg.utilities.auto_equip_rod = False
        cfg.utilities.rod_slot_key = "3"
        cfg.utilities.recovery_after_timeouts = 1

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while engine.snapshot().lost < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            snap = engine.snapshot()
            self.assertGreaterEqual(snap.lost, 1)
            self.assertGreaterEqual(snap.timeouts, 1)
            self.assertIn(("tap_key", "3"), drv.events)
        finally:
            engine.stop()

    def test_scheduled_auto_totem_and_anti_afk(self) -> None:
        cfg = MacroConfig()
        cfg.utilities.auto_equip_rod = False
        cfg.utilities.anti_afk_enabled = True
        cfg.utilities.anti_afk_interval_min = 1
        cfg.utilities.auto_totem_enabled = True
        cfg.utilities.totem_slot_key = "2"
        cfg.utilities.rod_slot_key = "1"
        cfg.utilities.totem_interval_min = 1

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        # Force timers past interval and invoke utility scheduler directly
        engine._last_afk_at = time.monotonic() - 120.0
        engine._last_totem_at = time.monotonic() - 120.0
        ok = engine._maybe_run_scheduled_utilities()
        self.assertTrue(ok)
        self.assertIn(("nudge_mouse", 2, 0), drv.events)
        self.assertIn(("tap_key", "2"), drv.events)
        self.assertIn(("tap_key", "1"), drv.events)


class TestProfilesAndWebhook(unittest.TestCase):
    def test_builtin_and_custom_profile_crud(self) -> None:
        from fisch_macro.profiles import ProfileManager

        with tempfile.TemporaryDirectory() as tmp:
            pm = ProfileManager(Path(tmp) / "profiles")
            builtins = pm.list_profiles()
            self.assertGreaterEqual(len(builtins), 4)

            cfg = MacroConfig()
            cfg.pd.kp = 1.85
            saved = pm.save_from_config("Seraphic Custom", "My endgame rod", cfg)
            self.assertFalse(saved.builtin)

            loaded = pm.get("Seraphic Custom")
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded.pd.kp, 1.85)

            self.assertTrue(pm.delete("Seraphic Custom"))
            self.assertIsNone(pm.get("Seraphic Custom"))

    def test_webhook_rejects_invalid_url(self) -> None:
        from fisch_macro.config import WebhookParams
        from fisch_macro.webhook import DiscordWebhookNotifier

        notifier = DiscordWebhookNotifier(WebhookParams())
        ok, msg = notifier.send_test_sync("https://example.com/not-discord")
        self.assertFalse(ok)
        self.assertIn("discord.com/api/webhooks", msg)

    def test_adaptive_bar_scaling_tightens_deadzone_on_narrow_rod(self) -> None:
        params = PDParams(kp=1.0, kd_bar=0.0, kd_fish=0.0, deadzone_px=6.0, hysteresis_px=0.0, adaptive_bar_scaling=True)
        ctrl_narrow = PredictivePDController(params)
        ctrl_wide = PredictivePDController(params)

        # Error of +4.5px: narrow bar (10% width -> deadzone ~3.3px) triggers HOLD;
        # wide bar (30% width -> deadzone ~9.9px) stays released.
        dec_narrow = ctrl_narrow.update(fish_x=304.5, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=60.0)
        dec_wide = ctrl_wide.update(fish_x=304.5, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=180.0)
        self.assertTrue(dec_narrow.hold_left_mouse)
        self.assertFalse(dec_wide.hold_left_mouse)

    def test_invert_direction_and_tracking_methods(self) -> None:
        normal = PredictivePDController(PDParams(tracking_method="Predict", invert_direction=False))
        inverted = PredictivePDController(PDParams(tracking_method="Predict", invert_direction=True))
        d1 = normal.update(fish_x=450.0, bar_x=250.0, roi_width=600.0, dt=0.016, bar_width=100.0)
        d2 = inverted.update(fish_x=450.0, bar_x=250.0, roi_width=600.0, dt=0.016, bar_width=100.0)
        self.assertTrue(d1.hold_left_mouse)
        self.assertFalse(d2.hold_left_mouse)

        # Spam mode alternates micro-pulses when centered
        spam = PredictivePDController(PDParams(tracking_method="Spam", spam_pulse_ms=20))
        states = set()
        for _ in range(6):
            dec = spam.update(fish_x=300.0, bar_x=300.0, roi_width=600.0, dt=0.025, bar_width=120.0)
            states.add(dec.hold_left_mouse)
        self.assertEqual(states, {True, False})

    def test_ten_builtin_rod_profiles(self) -> None:
        from fisch_macro.profiles import BUILTIN_PROFILES

        self.assertGreaterEqual(len(BUILTIN_PROFILES), 11)
        methods = {p.pd.tracking_method for p in BUILTIN_PROFILES.values()}
        self.assertEqual(methods, {"Auto", "Hybrid", "Predict", "Spam"})

    def test_multi_totem_aquarium_sell_sovereign_appraise_and_corner_stop(self) -> None:
        cfg = MacroConfig()
        u = cfg.utilities
        u.auto_equip_rod = False
        u.anti_afk_enabled = False
        u.auto_totem_enabled = True
        u.totem_schedule = "2:1, 4:1"
        u.rod_slot_key = "1"
        u.sovereign_enabled = True
        u.sovereign_slot_key = "3"
        u.sovereign_interval_min = 1
        u.sovereign_hold_ms = 50
        u.auto_aquarium_enabled = True
        u.aquarium_every_n_catches = 5
        u.auto_sell_enabled = True
        u.auto_sell_every_n_catches = 5
        u.auto_appraise_enabled = True
        u.appraise_every_n_catches = 5

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine._last_totem_at = time.monotonic() - 120.0
        engine._last_sovereign_at = time.monotonic() - 120.0
        engine._catches = 5

        ok = engine._maybe_run_scheduled_utilities(Rect(0, 0, 1920, 1080))
        self.assertTrue(ok)
        self.assertIn(("tap_key", "2"), drv.events)
        self.assertIn(("tap_key", "4"), drv.events)
        self.assertIn(("tap_key", "3"), drv.events)
        self.assertIn(("tap_key", "1"), drv.events)
        clicks = [e for e in drv.events if e[0] == "click_at"]
        self.assertEqual(len(clicks), 3)  # Aquarium + Auto Sell + Auto Appraise

        # Verify top-left corner panic failsafe triggers immediately
        drv.cursor_pos = (0, 0)
        self.assertTrue(engine._check_corner_failsafe())


class TestZeroConfigAutomation(unittest.TestCase):
    def test_wide_zero_calibration_roi_auto_locks_bar_and_fish(self) -> None:
        """Wide 162px-tall ocean+hotbar ROI should auto-lock onto the exact bar strip."""
        colors = VisionColors()
        frame = np.zeros((162, 1075, 3), dtype=np.uint8)
        frame[:, :] = (165, 110, 45)  # Ocean blue BGR background
        # Place the Fisch minigame rail off-center vertically at rows 92..112
        frame[92:112, 160:915] = colors.bar_track.bgr
        frame[94:110, 420:560] = colors.catch_bar.bgr
        frame[92:112, 650:656] = colors.fish_marker.bgr

        det = detect_minigame_bar(frame, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.bar_center)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.bar_center, 489.5, delta=3.0)
        self.assertAlmostEqual(det.fish_x, 652.5, delta=3.0)

    def test_fish_overlapping_center_of_white_bar_preserves_bar_center(self) -> None:
        """When the dark fish line sits right in the middle of the white bar, bar_center must not jump."""
        colors = VisionColors()
        frame = np.zeros((40, 600, 3), dtype=np.uint8)
        frame[10:30, 40:560] = colors.bar_track.bgr
        frame[12:28, 220:360] = colors.catch_bar.bgr  # true center = 289.5, width = 140
        # Dark fish indicator cutting straight through center of white bar
        frame[10:30, 287:293] = colors.fish_marker.bgr

        det = detect_minigame_bar(frame, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.bar_center)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.bar_center, 289.5, delta=2.0)
        self.assertGreater(det.bar_width, 130.0)
        self.assertAlmostEqual(det.fish_x, 289.5, delta=2.0)

    def test_lighting_shifted_bar_and_fish_detected_without_calibration(self) -> None:
        """Nighttime / cool shader RGB shifts outside default tolerances should still auto-lock."""
        colors = VisionColors()
        frame = np.zeros((120, 800, 3), dtype=np.uint8)
        frame[:, :] = (90, 55, 25)  # Dark night ocean
        # Shifted cool-tinted rail, dim cool white bar, and very dark silhouette fish needle
        frame[50:70, 120:680] = (72, 62, 52)   # BGR dark track
        frame[52:68, 300:440] = (232, 220, 212)  # BGR cool white (R=212, outside default 242±24!)
        frame[50:70, 360:366] = (26, 22, 18)   # BGR very dark fish (outside default 67,75,91±22!)

        det = detect_minigame_bar(frame, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.bar_center)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.bar_center, 369.5, delta=3.0)
        self.assertAlmostEqual(det.fish_x, 362.5, delta=3.0)

    def test_auto_focus_roblox_and_neutral_cast_cursor(self) -> None:
        """Starting the macro while unfocused should auto-focus Roblox and move cursor to safe water before cast."""
        cfg = MacroConfig()
        cfg.require_window_focus = True
        cfg.utilities.auto_equip_rod = False
        cfg.cast.hold_ms = 60
        cfg.cast.post_cast_delay_ms = 20
        cfg.shake.timeout_s = 0.25

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(window_rect=Rect(100, 50, 1280, 720), focused=False)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        time.sleep(0.45)
        engine.stop()

        self.assertIn(("focus_window", "Roblox"), drv.events)
        moves = [e for e in drv.events if e[0] == "move_to"]
        self.assertTrue(len(moves) >= 1)
        mx, my = moves[0][1], moves[0][2]
        # Neutral point inside Rect(100, 50, 1280, 720): x ≈ 740, y ≈ 324
        self.assertAlmostEqual(mx, 740, delta=5)
        self.assertAlmostEqual(my, 324, delta=5)

    def test_shake_detector_ignores_white_cloud_and_finds_button_with_dark_text(self) -> None:
        """A huge uniform white cloud should be ignored in favor of the compact white Shake button with dark text."""
        colors = VisionColors()
        frame = np.zeros((420, 640, 3), dtype=np.uint8)
        frame[:, :] = (160, 110, 50)  # Ocean BGR
        # Huge uniform bright white cloud at top-left (180x160 px)
        frame[10:170, 10:190] = (255, 255, 255)
        # Compact Shake button at bottom-right (x=460..540, y=260..300) with dark "Shake" letters inside
        frame[260:300, 460:540] = (255, 255, 255)
        frame[274:286, 475:525:4] = (30, 30, 35)

        det = detect_shake_button(frame, colors.shake_button)
        self.assertTrue(det.found)
        self.assertAlmostEqual(det.rel_x, 500, delta=25)
        self.assertAlmostEqual(det.rel_y, 280, delta=25)

    def test_auto_shake_clicks_button_and_does_not_unequip_held_rod(self) -> None:
        """Default zero-setup config should cast without tapping rod slot '1' and click Shake visually."""
        cfg = MacroConfig()
        cfg.cast.hold_ms = 50
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 15
        cfg.shake.click_delay_ms = 25

        cap = SyntheticCapturer(cfg.colors)
        cap.phase = "shake_button"
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while not any(e[0] == "click_at" for e in drv.events) and time.monotonic() < deadline:
                time.sleep(0.01)
            clicks = [e for e in drv.events if e[0] == "click_at"]
            self.assertGreaterEqual(len(clicks), 1)
            # Must NOT have blindly tapped "1" at startup (which would unequip an already-held rod)
            self.assertNotIn(("tap_key", "1"), drv.events)
        finally:
            engine.stop()

    def test_hotkey_debounce_blocks_double_trigger(self) -> None:
        from fisch_macro.hotkeys import GlobalHotkeyManager

        hits = {"start": 0, "kill": 0}
        hk = GlobalHotkeyManager(
            MacroConfig().hotkeys,
            on_toggle_start=lambda: hits.__setitem__("start", hits["start"] + 1),
            on_toggle_pause=lambda: None,
            on_emergency_stop=lambda: hits.__setitem__("kill", hits["kill"] + 1),
            on_toggle_overlay=lambda: None,
            debounce_s=0.30,
        )
        hk._dispatch_key_name("f3")
        hk._dispatch_key_name("f3")  # rapid key repeat should be ignored
        self.assertEqual(hits["start"], 1)
        # Emergency kill switch must never be debounced
        hk._dispatch_key_name("f9")
        hk._dispatch_key_name("f9")
        self.assertEqual(hits["kill"], 2)

    def test_auto_detect_rod_classifies_narrow_balanced_wide_and_swaps_live(self) -> None:
        """Auto mode should detect narrow, balanced, and wide rods from bar_width/track_width and re-detect on swap."""
        ctrl = PredictivePDController(PDParams(tracking_method="Auto"))

        # 1. Narrow / Tryhard-class rod (10% bar width) -> Predict
        dec = ctrl.update(fish_x=320.0, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=60.0)
        self.assertEqual(dec.effective_method, "predict")
        self.assertIn("Narrow Rod", dec.detected_rod_label)

        # 2. Swap mid-session to Balanced rod (21% bar width) -> Hybrid
        ctrl.reset()
        dec = ctrl.update(fish_x=320.0, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=126.0)
        self.assertEqual(dec.effective_method, "hybrid")
        self.assertIn("Balanced Rod", dec.detected_rod_label)

        # 3. Swap mid-session to Wide / High-Control rod (35% bar width) -> Spam
        ctrl.reset()
        dec = ctrl.update(fish_x=320.0, bar_x=300.0, roi_width=600.0, dt=0.016, bar_width=210.0)
        self.assertEqual(dec.effective_method, "spam")
        self.assertIn("Wide Rod", dec.detected_rod_label)

    def test_auto_detect_rod_closed_loop_accuracy_across_all_rod_widths(self) -> None:
        """Closed-loop 1D Fisch physics check proving Auto mode catches accurately on narrow, balanced, and wide rods."""
        for label, bar_w, min_acc in [("narrow", 72.0, 0.85), ("balanced", 120.0, 0.92), ("wide", 210.0, 0.96)]:
            ctrl = PredictivePDController(PDParams(tracking_method="Auto"))
            roi_w = 600.0
            half_bar = bar_w * 0.5
            dt = 1.0 / 120.0
            bar_x = 300.0
            bar_v = 0.0
            fish_x = 300.0
            in_bar = 0
            steps = 720  # 6 seconds at 120 FPS

            for i in range(steps):
                t = i * dt
                target = 300.0 + 180.0 * math.sin(1.4 * t) + 70.0 * math.cos(3.1 * t)
                if 2.0 <= t < 2.8:
                    target = 80.0
                elif 4.0 <= t < 4.8:
                    target = 520.0
                diff = target - fish_x
                step_move = max(-420.0 * dt, min(420.0 * dt, diff * 6.0 * dt))
                fish_x = max(15.0, min(roi_w - 15.0, fish_x + step_move))

                dec = ctrl.update(fish_x=fish_x, bar_x=bar_x, roi_width=roi_w, dt=dt, bar_width=bar_w)
                accel = 2400.0 if dec.hold_left_mouse else -2350.0
                bar_v += (accel - 3.2 * bar_v) * dt
                bar_x += bar_v * dt
                if bar_x < half_bar:
                    bar_x = half_bar
                    bar_v = max(0.0, bar_v * -0.25)
                elif bar_x > roi_w - half_bar:
                    bar_x = roi_w - half_bar
                    bar_v = min(0.0, bar_v * -0.25)

                if abs(fish_x - bar_x) <= half_bar:
                    in_bar += 1

            acc = in_bar / steps
            self.assertGreaterEqual(acc, min_acc, f"Auto mode {label} rod accuracy too low: {acc:.1%}")

    def test_custom_dark_skin_bar_and_hotbar_rejection(self) -> None:
        """Dark framed custom rod skins (like Black Fairy Rod) should lock cleanly while hotbar boxes return inactive."""
        colors = VisionColors()
        sim = np.zeros((150, 900, 3), dtype=np.uint8)
        sim[:, :] = (140, 95, 45)
        sim[55:95, 90:810] = (32, 30, 28)
        sim[55:95, 420:640] = (44, 42, 40)
        sim[55:57, 420:640] = (105, 110, 108)
        sim[93:95, 420:640] = (90, 92, 90)
        sim[55:95, 420:422] = (105, 110, 108)
        sim[55:95, 638:640] = (105, 110, 108)
        sim[35:98, 210:218] = (20, 20, 22)
        sim[38:96, 212:216] = (195, 198, 202)

        det = detect_minigame_bar(sim, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.bar_center)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.bar_center, 530.0, delta=4.0)
        self.assertAlmostEqual(det.fish_x, 214.0, delta=5.0)
        self.assertIsNotNone(det.band_rows)

        # Locked-band second pass must stay dead-on
        det_locked = detect_minigame_bar(sim, colors, locked_band=det.band_rows)
        self.assertTrue(det_locked.active)
        self.assertAlmostEqual(det_locked.bar_center, 530.0, delta=4.0)

        # 5 square Roblox hotbar icons on ocean must NOT trigger false active
        idle = np.zeros((180, 900, 3), dtype=np.uint8)
        idle[:, :] = (165, 115, 50)
        for k in range(5):
            x0 = 260 + k * 64
            idle[115:167, x0 : x0 + 52] = (45, 45, 50)
            idle[115:117, x0 : x0 + 52] = (140, 140, 150)
            idle[165:167, x0 : x0 + 52] = (140, 140, 150)
            idle[115:167, x0 : x0 + 2] = (140, 140, 150)
            idle[115:167, x0 + 50 : x0 + 52] = (140, 140, 150)
        self.assertFalse(detect_minigame_bar(idle, colors).active)

    def test_multi_resolution_and_single_frame_glitch_immunity(self) -> None:
        """Controller must stay >=90% locked across 720p, 1080p, 1440p, and 4K even with 1-frame particle glitches."""
        for label, roi_w in [("720p", 420.0), ("1080p", 650.0), ("1440p", 920.0), ("4K", 1380.0)]:
            ctrl = PredictivePDController(PDParams(tracking_method="Auto"))
            bar_w = roi_w * 0.22
            half_bar = bar_w * 0.5
            dt = 1.0 / 120.0
            bar_x = roi_w * 0.5
            bar_v = 0.0
            fish_x = roi_w * 0.5
            scale = roi_w / 600.0
            in_bar = 0
            steps = 720

            for i in range(steps):
                t = i * dt
                target = (300.0 + 180.0 * math.sin(1.4 * t) + 70.0 * math.cos(3.1 * t)) * scale
                diff = target - fish_x
                max_step = 420.0 * scale * dt
                fish_x = max(15.0 * scale, min(roi_w - 15.0 * scale, fish_x + max(-max_step, min(max_step, diff * 6.0 * dt))))

                # Inject a fake 1-frame particle glitch teleport every 45 frames
                measured_fish = (roi_w - fish_x) if (i > 10 and i % 45 == 0) else fish_x
                dec = ctrl.update(fish_x=measured_fish, bar_x=bar_x, roi_width=roi_w, dt=dt, bar_width=bar_w)

                accel = (2400.0 if dec.hold_left_mouse else -2350.0) * scale
                bar_v += (accel - 3.2 * bar_v) * dt
                bar_x += bar_v * dt
                if bar_x < half_bar:
                    bar_x = half_bar
                    bar_v = max(0.0, bar_v * -0.25)
                elif bar_x > roi_w - half_bar:
                    bar_x = roi_w - half_bar
                    bar_v = min(0.0, bar_v * -0.25)
                if abs(fish_x - bar_x) <= half_bar:
                    in_bar += 1

            acc = in_bar / steps
            self.assertGreaterEqual(acc, 0.90, f"{label} resolution tracking accuracy too low: {acc:.1%}")

    def test_corrupted_config_recovers_with_backup(self) -> None:
        """Corrupted JSON config should back up to .json.bak and restore clean defaults without crashing."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text("{truncated invalid json!!!", encoding="utf-8")
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.active_profile, "Auto-Detect Rod")
            self.assertTrue((Path(tmp) / "config.json.bak").exists())
            # Fresh valid JSON should now be on disk
            reloaded = load_config(cfg_path)
            self.assertEqual(reloaded.pd.tracking_method, "Auto")

    def test_engine_reset_stats_and_safe_totem_schedule(self) -> None:
        """reset_stats zeroes counters/uptime, and totem schedule parses commas, semicolons, and skips junk."""
        cfg = MacroConfig()
        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        logs: list[str] = []
        engine = MacroEngine(cfg, cap, drv, on_log=logs.append)
        engine._catches = 14
        engine._lost = 3
        engine._started_at = time.monotonic() - 120.0
        engine.reset_stats()
        snap = engine.snapshot()
        self.assertEqual(snap.catches, 0)
        self.assertEqual(snap.lost, 0)
        self.assertEqual(snap.uptime_s, 0.0)

        parsed = engine._parse_totem_schedule("2:15; 3:20, 4:0, 5:10", "2", 15)
        self.assertEqual(parsed, [("2", 15), ("3", 20), ("4", 1), ("5", 10)])

    def test_safe_tap_key_handles_unsupported_key_without_crashing(self) -> None:
        """Unsupported user-entered keys in Extra automations should log cleanly instead of crashing the engine."""
        cfg = MacroConfig()
        cap = SyntheticCapturer(cfg.colors)

        class StrictDriver(MockInputDriver):
            def tap_key(self, key: str, hold_s: float = 0.03) -> None:
                if key == "???":
                    raise ValueError("Unsupported key")
                super().tap_key(key, hold_s=hold_s)

        drv = StrictDriver(focused=True)
        logs: list[str] = []
        engine = MacroEngine(cfg, cap, drv, on_log=logs.append)
        engine._safe_tap_key("???")
        self.assertTrue(any("Unsupported key" in m for m in logs))
        engine._safe_tap_key("e")
        self.assertIn(("tap_key", "e"), drv.events)

    def test_updater_semver_and_source_resolution(self) -> None:
        """Semver comparison and source resolution should handle GitHub shorthand, HTTPS manifests, and reject plain HTTP."""
        from fisch_macro.updater import is_newer_version, resolve_source

        self.assertTrue(is_newer_version("2.10.0", "2.2.0"))
        self.assertTrue(is_newer_version("v2.2.1", "2.2.0"))
        self.assertFalse(is_newer_version("2.2.0", "2.2.0"))
        self.assertFalse(is_newer_version("2.1.9", "2.2.0"))

        kind, target = resolve_source("octocat/tidecast")
        self.assertEqual(kind, "github")
        self.assertEqual(target, "https://api.github.com/repos/octocat/tidecast/releases/latest")

        kind2, target2 = resolve_source("https://github.com/octocat/tidecast")
        self.assertEqual(kind2, "github")
        self.assertEqual(target2, "https://api.github.com/repos/octocat/tidecast/releases/latest")

        kind3, target3 = resolve_source("https://example.com/tidecast/version.json")
        self.assertEqual(kind3, "manifest")
        self.assertEqual(target3, "https://example.com/tidecast/version.json")

        with self.assertRaises(ValueError):
            resolve_source("http://example.com/insecure.json")

    def test_updater_manifest_sha256_zip_slip_and_config_preservation(self) -> None:
        """Applying an update zip must verify SHA-256, block zip-slip, update code, and preserve config.json & profiles."""
        import json, zipfile
        from fisch_macro.updater import apply_zip_update, check_for_updates, compute_sha256, download_and_apply

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app_dir = tmp_path / "app"
            (app_dir / "fisch_macro").mkdir(parents=True)
            (app_dir / "profiles").mkdir(parents=True)
            (app_dir / "fisch_macro" / "__init__.py").write_text('__version__ = "2.2.0"\n', encoding="utf-8")
            (app_dir / "config.json").write_text('{"custom_keep": true}', encoding="utf-8")
            (app_dir / "profiles" / "my_rod.json").write_text('{"name": "MyRod"}', encoding="utf-8")

            # Build a release zip wrapped in a top-level directory (like GitHub zipball) that also tries to include config.json
            rel_zip = tmp_path / "tidecast-2.3.0.zip"
            with zipfile.ZipFile(rel_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("tidecast-2.3.0/fisch_macro/__init__.py", '__version__ = "2.3.0"\n')
                zf.writestr("tidecast-2.3.0/config.json", '{"wiped": true}')

            sha = compute_sha256(rel_zip)
            manifest = tmp_path / "version.json"
            manifest.write_text(
                json.dumps({"version": "2.3.0", "url": rel_zip.name, "sha256": sha, "notes": "Faster tracking"}),
                encoding="utf-8",
            )

            # Check manifest detects v2.3.0 > v2.2.0
            res = check_for_updates(str(manifest), current_version="2.2.0")
            self.assertTrue(res.ok)
            self.assertTrue(res.update_available)
            self.assertIsNotNone(res.latest)
            self.assertEqual(res.latest.version, "2.3.0")

            # Bad SHA-256 must be rejected
            ok_bad, msg_bad = apply_zip_update(rel_zip, app_dir, expected_sha256="0" * 64)
            self.assertFalse(ok_bad)
            self.assertIn("SHA-256", msg_bad)

            # Zip-slip archive must be rejected
            evil_zip = tmp_path / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.txt", "nope")
                zf.writestr("fisch_macro/__init__.py", '__version__ = "9.9.9"\n')
            ok_evil, _ = apply_zip_update(evil_zip, app_dir)
            self.assertFalse(ok_evil)
            self.assertFalse((tmp_path / "escape.txt").exists())

            # Valid update applies cleanly while preserving config.json & profiles
            ok, _ = download_and_apply(res.latest.download_url, app_dir, expected_sha256=res.latest.sha256)
            self.assertTrue(ok)
            self.assertIn("2.3.0", (app_dir / "fisch_macro" / "__init__.py").read_text(encoding="utf-8"))
            self.assertEqual((app_dir / "config.json").read_text(encoding="utf-8"), '{"custom_keep": true}')
            self.assertTrue((app_dir / "profiles" / "my_rod.json").exists())

    def test_shake_blacklists_static_white_avatar_and_hits_real_button(self) -> None:
        """If a static bright white avatar sits on screen, Shake must blacklist it and click the real Shake button."""
        cfg = MacroConfig()
        cfg.cast.hold_ms = 30
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 10
        cfg.shake.mode = "auto"
        cfg.shake.click_delay_ms = 20
        cfg.shake.nav_delay_ms = 30
        cfg.shake.timeout_s = 2.0

        class AvatarAndShakeCapturer:
            def __init__(self) -> None:
                self.win = Rect(0, 0, 1280, 720)
            def get_primary_screen_rect(self) -> Rect:
                return self.win
            def grab(self, rect: Rect) -> np.ndarray:
                frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
                frame[:, :] = (120, 90, 45)
                if rect.height > 260:  # Shake ROI
                    # Huge bright static white avatar shirt with dark belt/outline on left
                    frame[160:240, 220:320] = (250, 250, 250)
                    frame[195:205, 235:305] = (30, 30, 35)
                    # Smaller real Shake button on right with dark text
                    frame[220:260, 760:840] = (255, 255, 255)
                    frame[234:246, 775:825:4] = (25, 25, 30)
                return frame
            def close(self) -> None:
                pass

        cap = AvatarAndShakeCapturer()
        drv = MockInputDriver(focused=True)
        drv.window_rect = Rect(0, 0, 1280, 720)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                clicks = [e for e in drv.events if e[0] == "click_at"]
                # Wait until engine clicks the right-side Shake button (abs_x > 700)
                if any(c[1] > 700 for c in clicks):
                    break
                time.sleep(0.02)
            clicks = [e for e in drv.events if e[0] == "click_at"]
            self.assertTrue(any(c[1] > 700 for c in clicks), f"Expected click on real Shake button, got: {clicks}")
        finally:
            engine.stop()

    def test_shake_motion_delta_beats_static_avatar_on_first_frame(self) -> None:
        """A newly appeared Shake button must immediately beat a larger static white avatar when prev_frame_bgr is provided."""
        colors = VisionColors()
        prev = np.zeros((420, 960, 3), dtype=np.uint8)
        prev[:, :] = (120, 90, 45)
        # Static white avatar shirt with dark belt on left
        prev[150:240, 180:290] = (252, 252, 252)
        prev[190:202, 195:275] = (28, 28, 32)

        curr = prev.copy()
        # Brand-new smaller Shake button pops up on right
        curr[210:250, 740:820] = (255, 255, 255)
        curr[224:236, 755:805:4] = (25, 25, 30)

        det = detect_shake_button(curr, colors.shake_button, prev_frame_bgr=prev)
        self.assertTrue(det.found)
        self.assertTrue(det.newly_appeared)
        self.assertGreater(det.rel_x, 700)

    def test_shaded_night_shake_button_detection(self) -> None:
        """A slightly shaded/tinted night-time Shake button should still be detected reliably."""
        colors = VisionColors()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, :] = (40, 32, 22)
        # Night-tinted Shake button (BGR 218, 210, 208) with dark text
        frame[160:200, 410:490] = (218, 210, 208)
        frame[174:186, 424:476:4] = (32, 32, 38)

        det = detect_shake_button(frame, colors.shake_button)
        self.assertTrue(det.found)
        self.assertAlmostEqual(det.rel_x, 450, delta=12)
        self.assertAlmostEqual(det.rel_y, 180, delta=12)

    def test_shake_vanish_verification_and_live_telemetry(self) -> None:
        """Clicking a real Shake button that vanishes and relocates should increment confirmed shake_clicks without blacklisting."""
        cfg = MacroConfig()
        cfg.cast.hold_ms = 25
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 10
        cfg.shake.mode = "auto"
        cfg.shake.click_delay_ms = 20
        cfg.shake.timeout_s = 2.0

        class MovingShakeCapturer:
            def __init__(self, drv_ref: MockInputDriver) -> None:
                self.win = Rect(0, 0, 1280, 720)
                self.drv = drv_ref
                self.targets = [(260, 220), (760, 260), (500, 160)]
                self.stage = 0

            def get_primary_screen_rect(self) -> Rect:
                return self.win

            def grab(self, rect: Rect) -> np.ndarray:
                frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
                frame[:, :] = (110, 80, 40)
                if rect.height > 260:  # Shake ROI
                    # Advance button whenever last click landed near current target
                    if self.stage < len(self.targets):
                        tx, ty = self.targets[self.stage]
                        for ev in self.drv.events:
                            if ev[0] == "click_at":
                                rx = ev[1] - rect.left
                                ry = ev[2] - rect.top
                                if abs(rx - tx) <= 45 and abs(ry - ty) <= 35:
                                    self.stage += 1
                                    break
                    if self.stage < len(self.targets):
                        tx, ty = self.targets[self.stage]
                        frame[ty - 18 : ty + 18, tx - 38 : tx + 38] = (255, 255, 255)
                        frame[ty - 5 : ty + 6, tx - 24 : tx + 24 : 4] = (25, 25, 30)
                return frame

            def close(self) -> None:
                pass

        drv = MockInputDriver(focused=True)
        drv.window_rect = Rect(0, 0, 1280, 720)
        cap = MovingShakeCapturer(drv)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                snap = engine.snapshot()
                if snap.shake_clicks >= 2:
                    break
                time.sleep(0.02)
            snap = engine.snapshot()
            self.assertGreaterEqual(snap.shake_clicks, 2, f"Expected >=2 confirmed shakes, got {snap.shake_clicks}")
            self.assertEqual(snap.shake_blocked, 0, "Real vanishing Shake buttons must never be blacklisted")
        finally:
            engine.stop()

    def test_legacy_narrow_shake_roi_auto_migrates_preserving_custom_rois(self) -> None:
        """Exact legacy default shake_roi (0.14, 0.18, 0.72, 0.60) should auto-migrate; custom user ROIs must stay untouched."""
        legacy = MacroConfig.from_dict(
            {"shake_roi": {"x": 0.14, "y": 0.18, "w": 0.72, "h": 0.60}}
        )
        self.assertAlmostEqual(legacy.shake_roi.x, 0.06, places=4)
        self.assertAlmostEqual(legacy.shake_roi.y, 0.12, places=4)
        self.assertAlmostEqual(legacy.shake_roi.w, 0.88, places=4)
        self.assertAlmostEqual(legacy.shake_roi.h, 0.72, places=4)

        custom = MacroConfig.from_dict(
            {"shake_roi": {"x": 0.20, "y": 0.25, "w": 0.50, "h": 0.45}}
        )
        self.assertAlmostEqual(custom.shake_roi.x, 0.20, places=4)
        self.assertAlmostEqual(custom.shake_roi.w, 0.50, places=4)


def _render_special_rod_frame(
    *,
    w: int = 960,
    h: int = 180,
    r0: int = 64,
    r1: int = 104,
    track_l: int = 110,
    track_r: int = 850,
    bar_l: int = 380,
    bar_r: int = 540,
    fish_x: int | None = 610,
    bg_bgr: tuple[int, int, int] = (140, 95, 45),
    track_bgr: tuple[int, int, int] = (34, 32, 30),
    bar_bgr: tuple[int, int, int] = (240, 240, 240),
    border_bgr: tuple[int, int, int] | None = None,
    fish_bgr: tuple[int, int, int] = (30, 30, 35),
    fish_protrude: bool = False,
    guitar_ends: bool = False,
    rainbow: bool = False,
    gradient_bgr: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
    semi_trans: bool = False,
    strings: bool = False,
    progress_bar: bool = True,
) -> np.ndarray:
    """Render a realistic BGR minigame scene for any standard or special Fisch rod style."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = bg_bgr
    ys = np.arange(h)[:, None]
    frame[:, :, 0] = np.clip(frame[:, :, 0].astype(np.int16) + ((ys * 7) % 12 - 6), 0, 255).astype(np.uint8)

    if semi_trans:
        frame[r0 : r1 + 1, track_l : track_r + 1] = (
            frame[r0 : r1 + 1, track_l : track_r + 1].astype(np.float32) * 0.45
            + np.array(track_bgr, dtype=np.float32) * 0.55
        ).astype(np.uint8)
    else:
        frame[r0 : r1 + 1, track_l : track_r + 1] = track_bgr

    if strings:
        for sy in range(r0 + 6, r1 - 4, 6):
            frame[sy, track_l : track_r + 1] = (58, 56, 54)

    if guitar_ends:
        for dy in range(-28, 32):
            yy = (r0 + r1) // 2 + dy
            if 0 <= yy < h:
                span = max(2, int(track_l * (0.2 + 0.7 * abs(dy) / 32.0)))
                frame[yy, max(8, track_l - span) : track_l] = (24, 24, 26)
                frame[yy, max(8, track_l - span) : max(10, track_l - span + 2)] = (120, 125, 125)
                frame[yy, track_r : min(w - 8, track_r + 75)] = (20, 20, 22)
        for px in range(track_r + 12, min(w - 14, track_r + 65), 14):
            frame[r0 - 12 : r0, px : px + 5] = (95, 95, 100)
            frame[r1 : r1 + 12, px : px + 5] = (95, 95, 100)

    if rainbow:
        bw = bar_r - bar_l + 1
        xs = np.linspace(0.0, 1.0, bw)
        r_ch = np.clip(255.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * xs + 0.0)), 30.0, 255.0)
        g_ch = np.clip(255.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * xs + 2.1)), 30.0, 255.0)
        b_ch = np.clip(255.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * xs + 4.2)), 30.0, 255.0)
        grad = np.stack([b_ch, g_ch, r_ch], axis=-1).astype(np.uint8)
        frame[r0 + 1 : r1, bar_l : bar_r + 1] = grad[None, :, :]
    elif gradient_bgr is not None:
        c0 = np.array(gradient_bgr[0], dtype=np.float32)
        c1 = np.array(gradient_bgr[1], dtype=np.float32)
        bw = bar_r - bar_l + 1
        t = np.linspace(0.0, 1.0, bw)[:, None]
        grad = np.clip((1.0 - t) * c0 + t * c1, 0.0, 255.0).astype(np.uint8)
        frame[r0 + 1 : r1, bar_l : bar_r + 1] = grad[None, :, :]
    elif semi_trans:
        frame[r0 + 1 : r1, bar_l : bar_r + 1] = (
            frame[r0 + 1 : r1, bar_l : bar_r + 1].astype(np.float32) * 0.35
            + np.array(bar_bgr, dtype=np.float32) * 0.65
        ).astype(np.uint8)
    else:
        frame[r0 + 1 : r1, bar_l : bar_r + 1] = bar_bgr

    if border_bgr is not None:
        frame[r0 : r0 + 2, bar_l : bar_r + 1] = border_bgr
        frame[r1 - 1 : r1 + 1, bar_l : bar_r + 1] = border_bgr
        frame[r0 : r1 + 1, bar_l : bar_l + 2] = border_bgr
        frame[r0 : r1 + 1, bar_r - 1 : bar_r + 1] = border_bgr

    if fish_x is not None:
        fx = int(round(fish_x))
        fy0 = max(2, r0 - 18) if fish_protrude else r0
        fy1 = min(h - 2, r1 + 16) if fish_protrude else r1 + 1
        frame[fy0:fy1, max(0, fx - 3) : min(w, fx + 4)] = (18, 18, 22)
        frame[fy0 + 2 : fy1 - 2, max(0, fx - 1) : min(w, fx + 2)] = fish_bgr

    if progress_bar and r1 + 42 < h:
        frame[r1 + 26 : r1 + 38, track_l + 80 : track_r - 80] = (24, 24, 26)
        frame[r1 + 26 : r1 + 28, track_l + 80 : track_r - 80] = (90, 90, 95)
        frame[r1 + 36 : r1 + 38, track_l + 80 : track_r - 80] = (90, 90, 95)
        frame[r1 + 28 : r1 + 36, track_l + 84 : track_l + 240] = (90, 195, 110)

    return frame


def _build_black_fairy_sequence_renderer(
    img_bgr: np.ndarray,
    bl0: int,
    br0: int,
    r0: int,
    r1: int,
    fx0: int,
):
    """Build a seam-free multi-frame renderer from a real Black Fairy Rod screenshot."""
    h, w, _ = img_bgr.shape
    bar_w = br0 - bl0 + 1
    neck = img_bgr.copy()
    row_prof = np.median(img_bgr[r0 - 2 : r1 + 3, 145:260], axis=1).astype(np.uint8)
    neck[r0 - 2 : r1 + 3, 130 : w - 125] = row_prof[:, None, :]
    for y in range(max(0, r0 - 65), min(h, r1 + 35)):
        if r0 - 2 <= y <= r1 + 2:
            continue
        left_px = img_bgr[y, fx0 - 28].astype(np.float32)
        right_px = img_bgr[y, fx0 + 28].astype(np.float32)
        t = np.linspace(0.0, 1.0, 56)[:, None]
        neck[y, fx0 - 28 : fx0 + 28] = (left_px * (1.0 - t) + right_px * t).astype(np.uint8)

    bar_patch = img_bgr[r0 : r1 + 1, bl0 : br0 + 1].copy()
    mid_c = fx0 - bl0
    for row in range(bar_patch.shape[0]):
        l_c = bar_patch[row, mid_c - 30].astype(np.float32)
        r_c = bar_patch[row, mid_c + 30].astype(np.float32)
        t = np.linspace(0.0, 1.0, 60)[:, None]
        bar_patch[row, mid_c - 30 : mid_c + 30] = (l_c * (1.0 - t) + r_c * t).astype(np.uint8)

    dag_y0 = max(0, r0 - 55)
    dag_y1 = min(h, r1 + 28)
    dag_patch = img_bgr[dag_y0:dag_y1, fx0 - 18 : fx0 + 18].copy()
    dag_bg = neck[dag_y0:dag_y1, fx0 - 18 : fx0 + 18].copy()
    dag_mask = np.max(np.abs(dag_patch.astype(np.int16) - dag_bg.astype(np.int16)), axis=2) > 18
    dag_mask[:, 14:22] = True

    def render(
        bar_l: int,
        fish_x: int,
        *,
        dy: int = 0,
        brightness: float = 1.0,
        qte: bool = False,
        particles: bool = False,
    ) -> np.ndarray:
        frame = neck.copy()
        bar_l_i = int(bar_l)
        frame[r0 : r1 + 1, bar_l_i : bar_l_i + bar_w] = bar_patch
        fx = int(fish_x)
        x0, x1 = max(0, fx - 18), min(w, fx + 18)
        px0 = x0 - (fx - 18)
        px1 = px0 + (x1 - x0)
        sub = frame[dag_y0:dag_y1, x0:x1]
        m = dag_mask[:, px0:px1]
        sub[m] = dag_patch[:, px0:px1][m]
        if qte:
            frame[max(0, r0 - 42) : max(0, r0 - 20), w // 2 - 130 : w // 2 + 130] = (28, 25, 32)
            frame[max(0, r0 - 42) : max(0, r0 - 40), w // 2 - 130 : w // 2 + 130] = (210, 210, 220)
            frame[max(0, r0 - 22) : max(0, r0 - 20), w // 2 - 130 : w // 2 + 130] = (210, 210, 220)
        if particles:
            rng = np.random.default_rng(bar_l_i + fx)
            for _ in range(28):
                sy = int(rng.integers(max(0, r0 - 25), min(h - 4, r1 + 25)))
                sx = int(rng.integers(100, w - 100))
                frame[sy : sy + 4, sx : sx + 4] = (245, 245, 255)
        if brightness != 1.0:
            frame = np.clip(frame.astype(np.float32) * brightness, 0.0, 255.0).astype(np.uint8)
        if dy != 0:
            shifted = np.zeros_like(frame)
            if dy > 0:
                shifted[dy:] = frame[:-dy]
                shifted[:dy] = frame[0:1]
            else:
                shifted[:dy] = frame[-dy:]
                shifted[dy:] = frame[-1:]
            frame = shifted
        return frame

    return render


class TestUniversalMultiRodV230(unittest.TestCase):
    REAL_SCREENSHOTS = (
        (
            Path("/home/antigravity/upload/2ad553a7-9b0e-41b7-804b-d4c83ba1aae9/image.png"),
            350,
            644,
            177,
            217,
            496,
        ),
        (
            Path("/home/antigravity/upload/98815200-3f12-4355-b081-74af027ae679/image.png"),
            305,
            599,
            236,
            276,
            451,
        ),
    )

    def test_real_black_fairy_screenshots_and_multiframe_zero_dropouts(self) -> None:
        """Real Black Fairy screenshots + 120 simulated mid-reel frames must achieve zero dropouts."""
        from PIL import Image

        colors = VisionColors()
        tested_any = False
        for img_path, bl0, br0, r0, r1, fx0 in self.REAL_SCREENSHOTS:
            if not img_path.exists():
                continue
            tested_any = True
            img = np.array(Image.open(img_path).convert("RGB"))[:, :, ::-1].copy()
            bar_w = br0 - bl0 + 1

            # 1. Exact detection on unmodified real screenshot (unlocked & locked)
            d0 = detect_minigame_bar(img, colors)
            self.assertTrue(d0.active, f"Real screenshot {img_path.name} failed initial lock")
            self.assertEqual(d0.bar_style, "custom")
            self.assertIsNotNone(d0.bar_center)
            self.assertIsNotNone(d0.fish_x)
            self.assertAlmostEqual(d0.bar_center, 0.5 * (bl0 + br0), delta=3.0)
            self.assertAlmostEqual(d0.bar_width, float(bar_w), delta=6.0)
            self.assertAlmostEqual(d0.fish_x, float(fx0), delta=4.0)
            self.assertIsNotNone(d0.band_rows)

            # 2. Direct disturbances on unmodified real screenshot (QTE, 0.5x dim, +-5px vertical jitter)
            for dy in (-5, -2, 2, 5):
                sh = np.zeros_like(img)
                if dy > 0:
                    sh[dy:] = img[:-dy]
                    sh[:dy] = img[0:1]
                else:
                    sh[:dy] = img[-dy:]
                    sh[dy:] = img[-1:]
                ds = detect_minigame_bar(
                    sh,
                    colors,
                    locked_band=d0.band_rows,
                    prev_fish_x=d0.fish_x,
                    prev_bar_center=d0.bar_center,
                    prev_bar_width=d0.bar_width,
                    prev_track_bounds=(d0.track_left, d0.track_right) if d0.track_left is not None else None,
                    locked_style=d0.bar_style,
                )
                self.assertTrue(ds.active, f"Dropped on dy={dy} for {img_path.name}")
                self.assertAlmostEqual(ds.bar_center, d0.bar_center, delta=4.0)
                self.assertAlmostEqual(ds.fish_x, d0.fish_x, delta=6.0)

            dim_img = np.clip(img.astype(np.float32) * 0.5, 0.0, 255.0).astype(np.uint8)
            dd = detect_minigame_bar(
                dim_img,
                colors,
                locked_band=d0.band_rows,
                prev_fish_x=d0.fish_x,
                prev_bar_center=d0.bar_center,
                prev_bar_width=d0.bar_width,
                prev_track_bounds=(d0.track_left, d0.track_right) if d0.track_left is not None else None,
                locked_style=d0.bar_style,
            )
            self.assertTrue(dd.active)
            self.assertAlmostEqual(dd.bar_center, d0.bar_center, delta=4.0)

            # 3. 60-frame dynamic mid-reel sequence: bar sweeping left/right, fish crossing both walls,
            #    Soul Judgement QTE, particle flashes, brightness flicker, and +-2px vertical jitter
            render = _build_black_fairy_sequence_renderer(img, bl0, br0, r0, r1, fx0)
            max_bl = img.shape[1] - 135 - bar_w
            state: dict[str, object] = {
                "locked_band": None,
                "prev_fish_x": None,
                "prev_bar_center": None,
                "prev_bar_width": None,
                "prev_track_bounds": None,
                "locked_style": None,
            }
            for i in range(60):
                t = i / 59.0
                bl = int(round(145 + (max_bl - 145) * (0.5 + 0.5 * math.sin(2.5 * math.pi * t))))
                if i in (8, 9, 10):
                    fx = bl  # fish directly on left wall
                elif i in (22, 23, 24):
                    fx = bl + bar_w - 1  # fish directly on right wall
                elif i == 15:
                    fx = bl - 18  # fish just outside left wall
                elif i == 30:
                    fx = bl + bar_w + 18  # fish just outside right wall
                else:
                    fx = int(round(180 + (img.shape[1] - 360) * (0.5 + 0.45 * math.cos(3.3 * math.pi * t))))
                dy = (0, 1, 2, 1, 0, -1, -2, -1)[i % 8]
                bright = 0.65 if (35 <= i <= 40) else (1.28 if (44 <= i <= 47) else 1.0)
                qte = 18 <= i <= 25
                particles = (i % 7 == 0)

                frame = render(bl, fx, dy=dy, brightness=bright, qte=qte, particles=particles)
                det = detect_minigame_bar(frame, colors, **state)
                self.assertTrue(det.active, f"Mid-reel dropout on frame {i} ({img_path.name})")
                self.assertIsNotNone(det.bar_center)
                self.assertIsNotNone(det.fish_x)
                true_bc = bl + (bar_w - 1) * 0.5
                self.assertAlmostEqual(det.bar_center, true_bc, delta=22.0)
                self.assertAlmostEqual(det.fish_x, float(fx), delta=14.0)

                if det.band_rows is not None:
                    state["locked_band"] = det.band_rows
                if det.fish_x is not None:
                    state["prev_fish_x"] = det.fish_x
                if det.bar_center is not None:
                    state["prev_bar_center"] = det.bar_center
                if det.bar_width > 6.0:
                    pw = state["prev_bar_width"]
                    state["prev_bar_width"] = (
                        det.bar_width if pw is None else 0.35 * det.bar_width + 0.65 * float(pw)
                    )
                if det.track_left is not None and det.track_right is not None:
                    state["prev_track_bounds"] = (det.track_left, det.track_right)
                if det.bar_style:
                    state["locked_style"] = det.bar_style

        if not tested_any:
            self.skipTest("Real user Black Fairy screenshots not present on disk")

    def test_universal_special_rod_bar_taxonomy(self) -> None:
        """Every Fisch rod bar style (classic, dark framed, gold, crimson, neon, gradient, translucent, decorative) must lock accurately."""
        colors = VisionColors()
        rod_cases = [
            ("classic_white", dict(bar_bgr=(245, 245, 245), track_bgr=(50, 56, 68), fish_bgr=(91, 75, 67))),
            ("classic_white_night_fish", dict(bar_bgr=(245, 245, 245), track_bgr=(50, 56, 68), fish_bgr=(30, 32, 36))),
            (
                "black_fairy_dark_guitar",
                dict(
                    bar_bgr=(40, 40, 44),
                    border_bgr=(102, 106, 104),
                    track_bgr=(28, 28, 30),
                    fish_bgr=(195, 198, 200),
                    fish_protrude=True,
                    guitar_ends=True,
                    strings=True,
                ),
            ),
            (
                "darkheart_ultra_dark",
                dict(bar_bgr=(35, 35, 35), border_bgr=(92, 92, 96), bar_l=390, bar_r=538, fish_bgr=(220, 220, 225)),
            ),
            (
                "duskwire_narrow_10pct",
                dict(
                    bar_bgr=(42, 38, 48),
                    border_bgr=(125, 120, 145),
                    bar_l=420,
                    bar_r=494,
                    fish_bgr=(230, 225, 245),
                    fish_protrude=True,
                ),
            ),
            ("gold_amber_mastery", dict(bar_bgr=(0, 215, 255), border_bgr=(140, 245, 255), fish_bgr=(25, 25, 35))),
            ("crimson_red_sanguine", dict(bar_bgr=(34, 25, 190), border_bgr=(95, 85, 245), fish_bgr=(245, 245, 250))),
            (
                "tryhard_narrow_4pct",
                dict(bar_bgr=(10, 10, 235), border_bgr=(90, 90, 255), bar_l=440, bar_r=472, fish_bgr=(245, 245, 250)),
            ),
            ("neon_green_noiseform", dict(bar_bgr=(60, 255, 0), border_bgr=(180, 255, 140), fish_bgr=(20, 20, 25))),
            ("neon_cyan_fabulous", dict(bar_bgr=(232, 236, 166), border_bgr=(255, 255, 220), fish_bgr=(35, 20, 45))),
            (
                "neon_violet_polaris_wide",
                dict(
                    bar_bgr=(255, 115, 115),
                    border_bgr=(255, 185, 185),
                    bar_l=180,
                    bar_r=690,
                    fish_x=730,
                    guitar_ends=True,
                    fish_bgr=(250, 250, 255),
                ),
            ),
            (
                "gradient_rainbow_cluster",
                dict(rainbow=True, border_bgr=(230, 230, 230), fish_bgr=(20, 20, 25)),
            ),
            (
                "gradient_astraeus_orange_purple",
                dict(
                    gradient_bgr=((0, 140, 255), (255, 0, 102)),
                    border_bgr=(220, 190, 255),
                    guitar_ends=True,
                    fish_bgr=(250, 250, 255),
                ),
            ),
            (
                "semi_transparent_dark_rail",
                dict(
                    bar_bgr=(55, 58, 62),
                    border_bgr=(140, 148, 152),
                    track_bgr=(28, 30, 34),
                    semi_trans=True,
                    fish_bgr=(215, 220, 225),
                    fish_protrude=True,
                ),
            ),
            (
                "sword_decorative_ends",
                dict(
                    bar_bgr=(50, 42, 65),
                    border_bgr=(155, 140, 195),
                    guitar_ends=True,
                    fish_bgr=(235, 235, 255),
                    fish_protrude=True,
                ),
            ),
            (
                "chromatic_pure_black",
                dict(bar_bgr=(12, 12, 14), border_bgr=(88, 92, 96), track_bgr=(38, 36, 40), fish_bgr=(240, 240, 245)),
            ),
            ("magenta_castbound", dict(bar_bgr=(100, 40, 255), border_bgr=(180, 130, 255), fish_bgr=(245, 245, 255))),
            ("neon_lime_glorp", dict(bar_bgr=(83, 255, 189), border_bgr=(175, 255, 225), fish_bgr=(20, 20, 25))),
            ("lavender_pinions_aria", dict(bar_bgr=(255, 184, 201), border_bgr=(255, 225, 235), fish_bgr=(30, 25, 40))),
        ]

        for name, kw in rod_cases:
            with self.subTest(rod=name):
                frame = _render_special_rod_frame(**kw)
                true_bc = 0.5 * (kw.get("bar_l", 380) + kw.get("bar_r", 540))
                true_fx = float(kw.get("fish_x", 610))
                det = detect_minigame_bar(frame, colors)
                self.assertTrue(det.active, f"{name} failed unlocked detection")
                self.assertIsNotNone(det.bar_center, f"{name} missing bar_center")
                self.assertIsNotNone(det.fish_x, f"{name} missing fish_x")
                self.assertAlmostEqual(det.bar_center, true_bc, delta=5.0, msg=f"{name} bar_center mismatch")
                self.assertAlmostEqual(det.fish_x, true_fx, delta=6.0, msg=f"{name} fish_x mismatch")

                # Locked second pass with shifted fish proves temporal lock stability
                kw2 = dict(kw)
                shifted_fx = 310 if true_fx > 500 else 650
                kw2["fish_x"] = shifted_fx
                frame2 = _render_special_rod_frame(**kw2)
                det2 = detect_minigame_bar(
                    frame2,
                    colors,
                    locked_band=det.band_rows,
                    prev_fish_x=det.fish_x,
                    prev_bar_center=det.bar_center,
                    prev_bar_width=det.bar_width,
                    prev_track_bounds=(det.track_left, det.track_right) if det.track_left is not None else None,
                    locked_style=det.bar_style,
                )
                self.assertTrue(det2.active, f"{name} dropped on locked pass")
                self.assertAlmostEqual(det2.bar_center, true_bc, delta=5.0)
                self.assertAlmostEqual(det2.fish_x, float(shifted_fx), delta=6.0)

    def test_negative_non_minigame_scenes_return_inactive(self) -> None:
        """Ocean waves, night sky, chat box, hotbars, white avatar on dark sea, and standalone progress bar must be inactive."""
        colors = VisionColors()

        ocean = np.zeros((180, 960, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:180, 0:960]
        ocean[:, :, 0] = np.clip(155 + 18 * np.sin(xx * 0.04 + yy * 0.12), 0, 255).astype(np.uint8)
        ocean[:, :, 1] = np.clip(105 + 14 * np.sin(xx * 0.04 + yy * 0.12), 0, 255).astype(np.uint8)
        ocean[:, :, 2] = np.clip(45 + 10 * np.cos(xx * 0.03), 0, 255).astype(np.uint8)

        night = np.full((180, 960, 3), (32, 18, 12), dtype=np.uint8)
        rng = np.random.default_rng(42)
        night[rng.integers(5, 175, size=80), rng.integers(5, 955, size=80)] = (240, 240, 250)

        chat = ocean.copy()
        chat[15:145, 20:360] = (32, 28, 26)
        for r in range(30, 130, 16):
            chat[r : r + 6, 35:290:3] = (225, 225, 230)

        hb5 = ocean.copy()
        for k in range(5):
            x0 = 290 + k * 68
            hb5[112:166, x0 : x0 + 56] = (42, 42, 46)
            hb5[112:114, x0 : x0 + 56] = (150, 150, 160)
            hb5[164:166, x0 : x0 + 56] = (150, 150, 160)
            hb5[112:166, x0 : x0 + 2] = (150, 150, 160)
            hb5[112:166, x0 + 54 : x0 + 56] = (150, 150, 160)

        hb9 = ocean.copy()
        for k in range(9):
            x0 = 160 + k * 66
            border = (245, 245, 250) if k == 2 else (130, 130, 140)
            hb9[114:166, x0 : x0 + 54] = (38, 38, 42)
            hb9[114:116, x0 : x0 + 54] = border
            hb9[164:166, x0 : x0 + 54] = border
            hb9[114:166, x0 : x0 + 2] = border
            hb9[114:166, x0 + 52 : x0 + 54] = border

        avatar_night = np.full((180, 960, 3), (45, 32, 22), dtype=np.uint8)
        avatar_night[25:135, 390:510] = (242, 242, 245)
        avatar_night[80:92, 405:495] = (35, 35, 42)

        horizon = np.zeros((180, 960, 3), dtype=np.uint8)
        horizon[:88, :] = (230, 190, 140)
        horizon[88:, :] = (70, 48, 28)

        prog_only = np.full((180, 960, 3), (140, 95, 45), dtype=np.uint8)
        prog_only[130:142, 210:750] = (24, 24, 26)
        prog_only[130:132, 210:750] = (90, 90, 95)
        prog_only[140:142, 210:750] = (90, 90, 95)
        prog_only[132:140, 214:400] = (90, 195, 110)

        for label, frame in (
            ("ocean_waves", ocean),
            ("night_sky_stars", night),
            ("roblox_chat_box", chat),
            ("hotbar_5_slots", hb5),
            ("hotbar_9_slots_selected", hb9),
            ("white_avatar_night", avatar_night),
            ("horizon_sky_sea", horizon),
            ("prog_bar_only", prog_only),
        ):
            with self.subTest(scene=label):
                det = detect_minigame_bar(frame, colors)
                self.assertFalse(det.active, f"False positive active=True on {label}: {det}")

    def test_black_fairy_engine_reel_bridges_brief_vfx_occlusion(self) -> None:
        """MacroEngine must stay locked through transient VFX occlusion on custom dark rods and finish cleanly."""
        cfg = MacroConfig()
        cfg.session_mode = "Reel only"
        cfg.utilities.auto_equip_rod = False
        cfg.utilities.auto_camera_setup = False
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 140
        cfg.timing.cooldown_ms = 40

        class BlackFairyCapturer:
            def __init__(self) -> None:
                self.win = Rect(0, 0, 1280, 720)
                self.tick = 0

            def get_primary_screen_rect(self) -> Rect:
                return self.win

            def grab(self, rect: Rect) -> np.ndarray:
                self.tick += 1
                if self.tick <= 2:
                    return np.full((rect.height, rect.width, 3), (140, 95, 45), dtype=np.uint8)
                # Brief 2-frame pure-white VFX flash mid-reel must NOT prematurely end the catch
                if self.tick in (8, 9):
                    return np.full((rect.height, rect.width, 3), (250, 250, 250), dtype=np.uint8)
                if self.tick <= 18:
                    return _render_special_rod_frame(
                        w=rect.width,
                        h=rect.height,
                        r0=max(14, rect.height // 2 - 20),
                        r1=min(rect.height - 20, rect.height // 2 + 20),
                        track_l=int(rect.width * 0.12),
                        track_r=int(rect.width * 0.88),
                        bar_l=int(rect.width * 0.36),
                        bar_r=int(rect.width * 0.58),
                        fish_x=int(rect.width * (0.42 if self.tick % 2 == 0 else 0.65)),
                        bar_bgr=(40, 40, 44),
                        border_bgr=(102, 106, 104),
                        track_bgr=(28, 28, 30),
                        fish_bgr=(195, 198, 200),
                        fish_protrude=True,
                        guitar_ends=True,
                        strings=True,
                        progress_bar=False,
                    )
                return np.full((rect.height, rect.width, 3), (140, 95, 45), dtype=np.uint8)

            def close(self) -> None:
                pass

        cap = BlackFairyCapturer()
        drv = MockInputDriver(focused=True)
        drv.window_rect = Rect(0, 0, 1280, 720)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 3.0
            while engine.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.015)
            snap = engine.snapshot()
            self.assertEqual(snap.catches, 1)
            self.assertGreaterEqual(cap.tick, 18, "Engine prematurely ended reel during 2-frame VFX flash")
        finally:
            engine.stop()

    def test_locked_reeling_detection_speed_benchmark(self) -> None:
        """Per-frame locked detect_minigame_bar must stay well under 8 ms/frame for smooth 120 FPS reeling."""
        from PIL import Image

        colors = VisionColors()
        frames: list[tuple[str, np.ndarray]] = [
            (
                "synthetic_1080p_custom",
                _render_special_rod_frame(
                    w=1180,
                    h=180,
                    bar_bgr=(40, 40, 44),
                    border_bgr=(102, 106, 104),
                    track_bgr=(28, 28, 30),
                    fish_bgr=(195, 198, 200),
                    fish_protrude=True,
                    guitar_ends=True,
                    strings=True,
                ),
            ),
        ]
        for idx, (img_path, *_rest) in enumerate(self.REAL_SCREENSHOTS, start=1):
            if img_path.exists():
                arr = np.array(Image.open(img_path).convert("RGB"))[:, :, ::-1].copy()
                frames.append((f"real_black_fairy_{idx}", arr))

        for label, frame in frames:
            d0 = detect_minigame_bar(frame, colors)
            self.assertTrue(d0.active, f"Benchmark frame {label} failed initial lock")
            samples_ms: list[float] = []
            for _ in range(40):
                t0 = time.perf_counter()
                det = detect_minigame_bar(
                    frame,
                    colors,
                    locked_band=d0.band_rows,
                    prev_fish_x=d0.fish_x,
                    prev_bar_center=d0.bar_center,
                    prev_bar_width=d0.bar_width,
                    prev_track_bounds=(d0.track_left, d0.track_right) if d0.track_left is not None else None,
                    locked_style=d0.bar_style,
                )
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertTrue(det.active)
            samples_ms.sort()
            med_ms = samples_ms[len(samples_ms) // 2]
            self.assertLess(med_ms, 8.0, f"{label} locked median latency too slow: {med_ms:.2f}ms")

    def test_external_only_safety_audit(self) -> None:
        """Codebase must remain 100% external screen-vision + input only (zero memory/DLL/game-file access)."""
        import re

        repo_root = Path(__file__).resolve().parent.parent
        forbidden = re.compile(
            r"(ReadProcessMemory|WriteProcessMemory|VirtualAllocEx|VirtualProtectEx|OpenProcess|"
            r"CreateRemoteThread|NtCreateThreadEx|LoadLibrary|pymem|frida|cheatengine|"
            r"RobloxPlayerBeta\.exe|ClientAppSettings)",
            re.IGNORECASE,
        )
        violations: list[str] = []
        for sub in ("fisch_macro", "launcher"):
            base = repo_root / sub
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".go"}:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                    for lineno, line in enumerate(text.splitlines(), start=1):
                        if forbidden.search(line):
                            violations.append(f"{p.relative_to(repo_root)}:{lineno}: {line.strip()}")
        self.assertEqual(violations, [], f"Forbidden non-external API references found: {violations}")

    def test_black_fairy_permanent_center_cross_full_bar_lock(self) -> None:
        """Black Fairy's permanent center cross emblem must NEVER split the catch bar in half or hijack fish_x."""
        colors = VisionColors()
        bar_l, bar_r = 350, 644
        bar_mid = (bar_l + bar_r) // 2
        true_bc = 0.5 * (bar_l + bar_r)
        true_bw = float(bar_r - bar_l + 1)

        for label, fx in (("fish_over_cross", bar_mid), ("fish_far_right", 785)):
            with self.subTest(case=label):
                frame = _render_special_rod_frame(
                    w=1180,
                    h=200,
                    r0=98,
                    r1=139,
                    track_l=210,
                    track_r=970,
                    bar_l=bar_l,
                    bar_r=bar_r,
                    fish_x=fx,
                    bar_bgr=(40, 40, 44),
                    border_bgr=(112, 116, 114),
                    track_bgr=(24, 24, 26),
                    fish_bgr=(215, 218, 222),
                    fish_protrude=True,
                    guitar_ends=True,
                    strings=True,
                )
                # Paint a prominent permanent 3D metallic center cross inside the catch bar
                frame[101:138, bar_mid - 7 : bar_mid + 8] = (20, 22, 24)
                frame[102:137, bar_mid - 4 : bar_mid + 5] = (145, 148, 152)
                frame[112:124, bar_mid - 14 : bar_mid + 15] = (158, 160, 165)

                det = detect_minigame_bar(frame, colors)
                self.assertTrue(det.active, f"{label} failed to detect full bar")
                self.assertIsNotNone(det.bar_center)
                self.assertIsNotNone(det.fish_x)
                self.assertAlmostEqual(det.bar_width, true_bw, delta=12.0, msg=f"{label} split bar width={det.bar_width}")
                self.assertAlmostEqual(det.bar_center, true_bc, delta=8.0, msg=f"{label} bar_center={det.bar_center}")
                self.assertAlmostEqual(det.fish_x, float(fx), delta=10.0, msg=f"{label} fish_x hijacked={det.fish_x}")

    def test_floating_hud_text_catch_banner_and_hotbar_rejected(self) -> None:
        """Floating catch banner text, sunburst rays, buff tooltip text, and bottom hotbar must return inactive."""
        colors = VisionColors()
        h, w = 200, 1381
        frame = np.full((h, w, 3), (84, 54, 34), dtype=np.uint8)
        # Bright blue water on left + gray pier rock in middle (mimicking real Fisch idle/post-catch viewport)
        frame[:, :280] = (210, 150, 75)
        frame[:, 280:1050] = (92, 74, 62)

        # Top banner text ("You just caught a Sparkling Big...") with sunburst rays behind it
        for x in range(210, 1140, 10):
            frame[36:52, x : x + 5] = (242, 242, 245)
            frame[38:50, x + 5 : x + 7] = (18, 18, 22)
        for ray in range(-5, 6):
            for yy in range(6, 72):
                xx = 690 + int(ray * (yy - 6) * 0.9)
                if 2 <= xx < w - 2:
                    frame[yy, xx - 2 : xx + 3] = (165, 200, 235)

        # Yellow rod buff tooltip line ("Makes fish 50% bigger, Decreases Lure Speed...")
        for x in range(180, 1190, 9):
            frame[123:136, x : x + 5] = (20, 195, 245)
            frame[124:135, x + 5 : x + 7] = (22, 22, 26)

        # White "Press (G) To Open" text line
        for x in range(600, 770, 8):
            frame[166:178, x : x + 4] = (240, 240, 245)

        # Bottom 9-slot hotbar border starting at y=181
        frame[181:183, 305:1075] = (210, 210, 220)
        frame[183:200, 305:1075] = (28, 28, 32)
        for k in range(10):
            sx = 305 + k * 85
            frame[181:200, sx : sx + 2] = (185, 185, 195)

        det = detect_minigame_bar(frame, colors)
        self.assertFalse(det.active, f"False positive on floating HUD text + hotbar scene: {det}")

    def test_dark_ocean_track_bounds_clamped(self) -> None:
        """Flat dark night ocean outside the playable track must not stretch track_left/track_right."""
        colors = VisionColors()
        frame = _render_special_rod_frame(
            w=1381,
            h=200,
            r0=100,
            r1=141,
            track_l=302,
            track_r=1078,
            bar_l=543,
            bar_r=837,
            fish_x=690,
            bar_bgr=(40, 40, 44),
            border_bgr=(112, 116, 114),
            track_bgr=(22, 22, 24),
            fish_bgr=(215, 218, 222),
            fish_protrude=True,
            guitar_ends=False,
            strings=True,
            bg_bgr=(82, 54, 34),  # Flat dark night ocean (max3 = 82 <= 96!)
        )
        det = detect_minigame_bar(frame, colors)
        self.assertTrue(det.active)
        self.assertIsNotNone(det.track_left)
        self.assertIsNotNone(det.track_right)
        self.assertGreater(det.track_left, 270.0, f"track_left bled into flat dark ocean: {det.track_left}")
        self.assertLess(det.track_right, 1110.0, f"track_right bled into flat dark ocean: {det.track_right}")

    def test_locked_slide_in_recovery_and_post_catch_teleport_rejection(self) -> None:
        """Locked mode must follow fast vertical slide-in (dy=-20px) and reject post-catch teleports."""
        colors = VisionColors()
        common = dict(
            w=1381,
            h=200,
            track_l=302,
            track_r=1078,
            bar_l=543,
            bar_r=837,
            fish_x=690,
            bar_bgr=(40, 40, 44),
            border_bgr=(112, 116, 114),
            track_bgr=(24, 24, 26),
            fish_bgr=(215, 218, 222),
            fish_protrude=True,
            strings=True,
        )
        f_start = _render_special_rod_frame(r0=140, r1=181, **common)
        d0 = detect_minigame_bar(f_start, colors)
        self.assertTrue(d0.active)
        self.assertIsNotNone(d0.band_rows)

        # Bar slides upward by 20px in a single frame (faster than ±6px locked jitter window)
        f_slid = _render_special_rod_frame(r0=120, r1=161, **common)
        d1 = detect_minigame_bar(
            f_slid,
            colors,
            locked_band=d0.band_rows,
            prev_fish_x=d0.fish_x,
            prev_bar_center=d0.bar_center,
            prev_bar_width=d0.bar_width,
            prev_track_bounds=(d0.track_left, d0.track_right) if d0.track_left is not None else None,
            locked_style=d0.bar_style,
        )
        self.assertTrue(d1.active, "Dropped bar during fast upward slide-in")
        self.assertIsNotNone(d1.band_rows)
        self.assertAlmostEqual(d1.band_rows[0], 120, delta=3)
        self.assertAlmostEqual(d1.bar_width, 295.0, delta=8.0)

        # After catch ends, real bar vanishes and an unrelated narrow box sits at a different y/height
        f_after = _render_special_rod_frame(
            w=1381,
            h=200,
            r0=20,
            r1=76,
            track_l=200,
            track_r=1100,
            bar_l=610,
            bar_r=690,
            fish_x=740,
            bar_bgr=(40, 40, 44),
            border_bgr=(112, 116, 114),
            track_bgr=(24, 24, 26),
            fish_bgr=(215, 218, 222),
            progress_bar=False,
        )
        d_end = detect_minigame_bar(
            f_after,
            colors,
            locked_band=d1.band_rows,
            prev_fish_x=d1.fish_x,
            prev_bar_center=d1.bar_center,
            prev_bar_width=d1.bar_width,
            prev_track_bounds=(d1.track_left, d1.track_right) if d1.track_left is not None else None,
            locked_style=d1.bar_style,
        )
        self.assertFalse(d_end.active, f"Locked fallback teleported to unrelated HUD box: {d_end}")


class TestSpecialRodMinigames(unittest.TestCase):
    """Comprehensive tests for all Fisch special rod minigames (external vision + SendInput)."""

    def test_parse_rhythm_keys_all_presets(self) -> None:
        from fisch_macro.config import RHYTHM_KEY_PRESETS
        from fisch_macro.special_rods import parse_rhythm_keys

        self.assertEqual(parse_rhythm_keys(RHYTHM_KEY_PRESETS["D F J K (Default)"]), ("d", "f", "j", "k"))
        self.assertEqual(parse_rhythm_keys(RHYTHM_KEY_PRESETS["A S D F"]), ("a", "s", "d", "f"))
        self.assertEqual(parse_rhythm_keys(RHYTHM_KEY_PRESETS["Q W O P"]), ("q", "w", "o", "p"))
        self.assertEqual(parse_rhythm_keys(RHYTHM_KEY_PRESETS["Z X , ."]), ("z", "x", ",", "."))
        self.assertEqual(
            parse_rhythm_keys(RHYTHM_KEY_PRESETS["Arrow Keys"]),
            ("left", "down", "up", "right"),
        )

    def test_input_driver_multikey_and_right_click(self) -> None:
        drv = MockInputDriver(focused=True)
        drv.set_key("d", True)
        drv.set_key("k", True)
        self.assertEqual(drv.held_keys, {"d", "k"})
        drv.set_mouse_right(True)
        self.assertTrue(drv.mouse_right_is_down)
        drv.tap_key("right_click")
        self.assertIn("right_click", drv.tapped_keys)
        drv.move_to(100, 120)
        drv.quick_click_at(450, 720, restore_cursor=True)
        self.assertIn((450, 720), drv.clicks)
        self.assertEqual(drv.get_cursor_pos(), (100, 120))
        drv.release_all()
        self.assertEqual(drv.held_keys, set())
        self.assertFalse(drv.mouse_is_down)
        self.assertFalse(drv.mouse_right_is_down)

    def test_special_rods_config_and_profiles_roundtrip(self) -> None:
        from fisch_macro.config import SPECIAL_ROD_MODES
        from fisch_macro.profiles import BUILTIN_PROFILES

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sr_cfg.json"
            cfg = MacroConfig()
            cfg.special_rods.rod_mode = "Lullaby"
            cfg.special_rods.special_action_key = "right_click"
            cfg.special_rods.rhythm_keys = "z,x,,,."
            cfg.special_rods.rhythm_upscroll = True
            cfg.special_rods.lullaby_strict_zero_miss = True
            save_config(cfg, p)

            loaded = load_config(p)
            self.assertEqual(loaded.special_rods.rod_mode, "Lullaby")
            self.assertEqual(loaded.special_rods.special_action_key, "right_click")
            self.assertEqual(loaded.special_rods.rhythm_keys, "z,x,,,.")
            self.assertTrue(loaded.special_rods.rhythm_upscroll)

        # Verify every special rod mode has a built-in profile & applies cleanly
        covered_modes = set()
        for prof in BUILTIN_PROFILES.values():
            c = MacroConfig()
            prof.apply_to(c)
            self.assertIn(c.special_rods.rod_mode, SPECIAL_ROD_MODES)
            covered_modes.add(c.special_rods.rod_mode)
        self.assertEqual(covered_modes, set(SPECIAL_ROD_MODES))

    def test_lullaby_metronome_zero_miss_closed_loop(self) -> None:
        """
        Simulate Lullaby Rod (55%-wide bar + swinging pendulum over 3 stationary white beat blocks)
        at 60Hz for 4 seconds and assert ZERO off-beat rising edges (mouse_down) + multiple beats hit!
        """
        from fisch_macro.special_rods import LullabyBeatGate, LullabyMetronomeTracker

        tracker = LullabyMetronomeTracker(lead_s=0.018)
        gate = LullabyBeatGate(strict_zero_miss=True, auto_tap_beats=True)
        ctrl = PredictivePDController(PDParams(tracking_method="Auto"))

        w, h = 600, 110
        beat_zones = [(175, 215), (280, 320), (385, 425)]  # 3 stationary white beat blocks
        dt = 1.0 / 60.0
        roi_w = 600.0
        bar_w = 310.0  # Lullaby Rod 52% control bar
        half_bar = bar_w * 0.5
        bar_x = 300.0
        bar_v = 0.0
        fish_x = 300.0
        holding = False
        off_beat_clicks = 0
        in_bar = 0
        total_frames = 240

        for step in range(total_frames):
            t = step * dt
            # Pendulum sweeps smoothly left <-> right across x = 135..465
            pend_x = 300.0 + 165.0 * math.sin(2.4 * t)
            pend_vx = 165.0 * 2.4 * math.cos(2.4 * t)
            # Ground-truth on-beat check (matching real game tolerance at click moment)
            true_on_beat = any((z0 - 4) <= (pend_x + pend_vx * 0.018) <= (z1 + 4) for z0, z1 in beat_zones)

            # Render upper metronome frame
            upper = np.full((h, w, 3), (28, 36, 48), dtype=np.uint8)
            upper[46:66, 130:470] = (40, 44, 54)  # dark metronome track
            for z0, z1 in beat_zones:
                upper[48:64, z0:z1] = (248, 248, 250)  # bright white beat block
            px_i = int(round(pend_x))
            upper[36:76, max(0, px_i - 2) : min(w, px_i + 3)] = (70, 210, 255)  # golden swinging needle

            metro = tracker.update(upper, dt)
            fish_x = 300.0 + 115.0 * math.sin(1.1 * t)
            dec = ctrl.update(
                fish_x=fish_x,
                bar_x=bar_x,
                roi_width=roi_w,
                dt=dt,
                bar_width=bar_w,
                auto_invert_detect=False,
            )
            post = gate.decide(
                pd_want_hold=dec.hold_left_mouse,
                currently_holding=holding,
                metro=metro,
                error_px=dec.error_px,
                bar_width=bar_w,
                dt=dt,
            )
            if post.overridden:
                ctrl.notify_actual_hold(post.hold_left_mouse)

            # Check for ANY rising edge off-beat after tracker warms up (step >= 5)
            if step >= 5 and (not holding) and post.hold_left_mouse and not true_on_beat:
                off_beat_clicks += 1

            holding = post.hold_left_mouse
            accel = 1900.0 if holding else -1850.0
            bar_v += (accel - 3.4 * bar_v) * dt
            bar_x = max(half_bar, min(roi_w - half_bar, bar_x + bar_v * dt))
            if abs(fish_x - bar_x) <= half_bar:
                in_bar += 1

        self.assertEqual(off_beat_clicks, 0, f"Lullaby triggered {off_beat_clicks} off-beat misses!")
        self.assertGreaterEqual(gate.beats_hit, 3, f"Expected >=3 beat hits, got {gate.beats_hit}")
        self.assertGreaterEqual(in_bar / total_frames, 0.85)

    def test_castbound_dynamic_shrinking_bar_perfect_catch(self) -> None:
        """Castbound / Ruinous Oath bar shrinks from 44% -> 15% mid-catch under Perfect Catch."""
        ctrl = PredictivePDController(PDParams(tracking_method="Auto"))
        roi_w = 600.0
        dt = 1.0 / 120.0
        bar_x = 300.0
        bar_v = 0.0
        fish_x = 300.0
        in_bar = 0
        total = int(5.0 / dt)

        for step in range(total):
            t = step * dt
            # Smoothly shrink bar width from 44% (264px) down to 15% (90px)
            frac = min(1.0, t / 3.0)
            bar_w = 264.0 * (1.0 - frac) + 90.0 * frac
            half_b = bar_w * 0.5
            target = 300.0 + 165.0 * math.sin(1.35 * t) + 55.0 * math.cos(2.7 * t)
            diff = target - fish_x
            fish_x = max(25.0, min(roi_w - 25.0, fish_x + max(-360.0 * dt, min(360.0 * dt, diff * 5.5 * dt))))

            dec = ctrl.update(
                fish_x=fish_x,
                bar_x=bar_x,
                roi_width=roi_w,
                dt=dt,
                bar_width=bar_w,
                perfect_catch_mode=True,
            )
            accel = 2400.0 if dec.hold_left_mouse else -2350.0
            bar_v += (accel - 3.2 * bar_v) * dt
            bar_x = max(half_b, min(roi_w - half_b, bar_x + bar_v * dt))
            if abs(fish_x - bar_x) <= half_b:
                in_bar += 1

        self.assertGreaterEqual(in_bar / total, 0.92, f"Castbound lock too low: {in_bar / total:.1%}")
        self.assertLess(dec.bar_ratio, 0.18)
        self.assertEqual(dec.effective_method, "predict")

    def test_dreambreaker_closed_loop_auto_inversion(self) -> None:
        """Dreambreaker flips control polarity at t=2.0s; verify automatic detection & recovery."""
        ctrl = PredictivePDController(PDParams(tracking_method="Auto"))
        roi_w = 600.0
        bar_w = 130.0
        half_b = bar_w * 0.5
        dt = 1.0 / 120.0
        bar_x = 300.0
        bar_v = 0.0
        fish_x = 300.0
        total = int(6.0 / dt)
        flip_step = int(2.0 / dt)
        detected_step: int | None = None
        post_flip_in_bar = 0
        post_flip_total = 0

        for step in range(total):
            t = step * dt
            fish_x = 300.0 + 145.0 * math.sin(1.25 * t)
            dec = ctrl.update(
                fish_x=fish_x,
                bar_x=bar_x,
                roi_width=roi_w,
                dt=dt,
                bar_width=bar_w,
                auto_invert_detect=True,
            )
            if step < flip_step:
                self.assertFalse(dec.auto_inverted, "False inversion before flip!")
                game_inverted = False
            else:
                game_inverted = True
                if dec.auto_inverted and detected_step is None:
                    detected_step = step

            eff_right = (not dec.hold_left_mouse) if game_inverted else dec.hold_left_mouse
            accel = 2400.0 if eff_right else -2350.0
            bar_v += (accel - 3.2 * bar_v) * dt
            bar_x += bar_v * dt
            if bar_x < half_b:
                bar_x = half_b
                bar_v = max(0.0, bar_v * -0.2)
            elif bar_x > roi_w - half_b:
                bar_x = roi_w - half_b
                bar_v = min(0.0, bar_v * -0.2)

            if step >= flip_step + int(0.35 / dt):
                post_flip_total += 1
                if abs(fish_x - bar_x) <= half_b:
                    post_flip_in_bar += 1

        self.assertIsNotNone(detected_step, "Failed to auto-detect Dreambreaker control inversion!")
        detect_latency_s = (detected_step - flip_step) * dt
        self.assertLess(detect_latency_s, 0.30, f"Inversion detection too slow: {detect_latency_s:.3f}s")
        self.assertGreaterEqual(post_flip_in_bar / max(1, post_flip_total), 0.88)

    @staticmethod
    def _render_rhythm_frame(
        w: int = 440,
        h: int = 560,
        upscroll: bool = False,
        notes: list[tuple[int, int, int]] | None = None,  # (lane_idx, y_head, tail_len)
    ) -> np.ndarray:
        """Render a realistic 4-lane Tranquility Rod rhythm highway frame."""
        frame = np.full((h, w, 3), (95, 72, 48), dtype=np.uint8)  # brighter ocean outer background
        lane_w = 64
        x0 = (w - 4 * lane_w) // 2
        x1 = x0 + 4 * lane_w
        # Dark semi-opaque vertical 4-lane highway + crisp borders/dividers
        frame[20 : h - 20, x0:x1] = (20, 22, 28)
        for i in range(5):
            bx = x0 + i * lane_w
            frame[20 : h - 20, max(0, bx - 1) : min(w, bx + 2)] = (95, 100, 120)

        rec_y = 66 if upscroll else (h - 66)
        # 4 bright rounded receptor targets
        for i in range(4):
            cx = x0 + i * lane_w + lane_w // 2
            frame[rec_y - 14 : rec_y + 15, cx - 20 : cx + 21] = (210, 220, 235)
            frame[rec_y - 9 : rec_y + 10, cx - 15 : cx + 16] = (32, 36, 46)

        # Notes & optional hold tails
        lane_colors = [(255, 220, 80), (120, 245, 160), (245, 130, 255), (90, 200, 255)]
        for lane, ny, tlen in (notes or []):
            cx = x0 + lane * lane_w + lane_w // 2
            col = lane_colors[lane % 4]
            if tlen > 0:
                if upscroll:
                    ty0, ty1 = max(20, ny), min(h - 20, ny + tlen)
                else:
                    ty0, ty1 = max(20, ny - tlen), min(h - 20, ny)
                frame[ty0:ty1, cx - 10 : cx + 11] = tuple(int(c * 0.78) for c in col)
            hy0 = max(20, ny - 10)
            hy1 = min(h - 20, ny + 11)
            if hy1 > hy0:
                frame[hy0:hy1, cx - 18 : cx + 19] = col
        return frame

    def test_tranquility_4lane_rhythm_downscroll_and_upscroll_chords_and_holds(self) -> None:
        from fisch_macro.special_rods import TranquilityRhythmSolver, detect_rhythm_highway

        # 1. Negative test: wavy ocean has zero false detections
        rng = np.random.default_rng(7)
        ocean = rng.integers(35, 95, size=(560, 440, 3), dtype=np.uint8)
        self.assertFalse(detect_rhythm_highway(ocean, upscroll=False).active)
        self.assertFalse(detect_rhythm_highway(ocean, upscroll=True).active)

        # 2. Downscroll: single note in lane 1, simultaneous chord in lanes 0+3, hold note in lane 2
        for upscroll in (False, True):
            solver = TranquilityRhythmSolver(upscroll=upscroll, lead_ms=35)
            dt = 1.0 / 60.0
            speed = 360.0  # px/s
            chord_seen = False
            lane1_seen = False
            hold_frames_lane2 = 0

            # Spawn notes at distinct starting positions upstream of receptor
            # (lane, start_y, tail_len)
            if not upscroll:
                scripted = [
                    (1, 220.0, 0),    # single note
                    (0, 120.0, 0),    # chord left
                    (3, 120.0, 0),    # chord right
                    (2, 40.0, 130),   # long hold note
                ]
            else:
                scripted = [
                    (1, 340.0, 0),
                    (0, 440.0, 0),
                    (3, 440.0, 0),
                    (2, 520.0, 130),
                ]

            for step in range(95):
                t = step * dt
                cur_notes = []
                for lane, sy, tlen in scripted:
                    ny = sy - speed * t if upscroll else sy + speed * t
                    if -140 <= ny <= 700:
                        cur_notes.append((lane, int(round(ny)), tlen))
                frame = self._render_rhythm_frame(upscroll=upscroll, notes=cur_notes)
                res = solver.step(frame, dt)
                self.assertTrue(res.active, f"Lost highway (upscroll={upscroll}) at step {step}")
                if res.desired_down[1]:
                    lane1_seen = True
                if res.desired_down[0] and res.desired_down[3]:
                    chord_seen = True
                if res.desired_down[2]:
                    hold_frames_lane2 += 1

            self.assertTrue(lane1_seen, f"Missed single note in lane 1 (upscroll={upscroll})")
            self.assertTrue(chord_seen, f"Missed simultaneous 0+3 chord (upscroll={upscroll})")
            self.assertGreaterEqual(
                hold_frames_lane2,
                10,
                f"Did not sustain hold note in lane 2 (only {hold_frames_lane2} frames, upscroll={upscroll})",
            )

    def test_tranquility_engine_auto_detect_and_complete(self) -> None:
        """MacroEngine in Auto mode auto-detects Tranquility 4K highway, plays notes, and finishes catch."""
        cfg = MacroConfig()
        cfg.special_rods.rod_mode = "Auto"
        cfg.special_rods.auto_rhythm_detect = True
        cfg.cast.hold_ms = 60
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 30
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 80
        cfg.timing.cooldown_ms = 40

        render = self._render_rhythm_frame

        class RhythmCapturer:
            def __init__(self) -> None:
                self.phase = "shake"
                self.t0 = time.monotonic()

            def get_primary_screen_rect(self) -> Rect:
                return Rect(0, 0, 1000, 720)

            def grab(self, rect: Rect) -> np.ndarray:
                if self.phase == "rhythm" and rect.height >= 400:
                    elapsed = time.monotonic() - self.t0
                    ny = int(round(120 + elapsed * 700.0))
                    notes = [(0, ny, 0), (3, ny, 0)] if ny < rect.height else []
                    return render(w=rect.width, h=rect.height, upscroll=False, notes=notes)
                return np.zeros((rect.height, rect.width, 3), dtype=np.uint8)

            def close(self) -> None:
                pass

        cap = RhythmCapturer()
        drv = MockInputDriver(window_rect=Rect(0, 0, 1000, 720), focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 2.5
            while engine.snapshot().state != MacroState.SHAKING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.SHAKING)

            # Spawn Tranquility 4-lane rhythm highway
            cap.t0 = time.monotonic()
            cap.phase = "rhythm"
            deadline = time.monotonic() + 2.5
            while engine.snapshot().state != MacroState.REELING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.snapshot().state, MacroState.REELING)

            # Let notes cross receptor (from y=120 to y=496 at 700px/s takes ~0.54s)
            deadline = time.monotonic() + 1.4
            while ("d" not in drv.tapped_keys or "k" not in drv.tapped_keys) and time.monotonic() < deadline:
                time.sleep(0.02)
            # End rhythm minigame
            cap.phase = "done"
            deadline = time.monotonic() + 2.5
            while engine.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(engine.snapshot().catches, 1)
            self.assertIn("d", drv.tapped_keys)
            self.assertIn("k", drv.tapped_keys)
        finally:
            engine.stop()
        self.assertEqual(drv.held_keys, set())

    def test_black_fairy_soul_judgement_center_qte(self) -> None:
        from fisch_macro.special_rods import CenterTimingQTESolver

        solver = CenterTimingQTESolver(lead_s=0.020)
        w, h = 600, 140
        dt = 1.0 / 60.0

        # Static ocean frames -> 0 fires
        ocean = np.full((h, w, 3), (32, 42, 58), dtype=np.uint8)
        for _ in range(12):
            fired, _ = solver.update(ocean, dt)
            self.assertFalse(fired)

        # Horizontal Soul Judgement gauge centered at x=300 (x=180..420, y=58..82)
        fired_at_x: list[float] = []
        for step in range(42):
            cx = 190.0 + step * 5.2
            frame = np.full((h, w, 3), (28, 36, 48), dtype=np.uint8)
            frame[58:83, 180:421] = (24, 24, 30)
            frame[57:59, 180:421] = (220, 225, 235)
            frame[82:84, 180:421] = (220, 225, 235)
            frame[59:82, 298:303] = (90, 90, 230)  # center target marker
            ix = int(round(cx))
            frame[59:82, max(180, ix - 2) : min(420, ix + 3)] = (255, 255, 255)  # sweeping knife line
            fired, _ = solver.update(frame, dt)
            if fired:
                fired_at_x.append(cx)

        self.assertEqual(len(fired_at_x), 1, f"Expected exactly 1 Soul Judgement fire, got {fired_at_x}")
        self.assertAlmostEqual(fired_at_x[0], 294.0, delta=18.0)

    def test_record_breaker_radial_vinyl_qte(self) -> None:
        from fisch_macro.special_rods import RadialVinylQTESolver

        solver = RadialVinylQTESolver(lead_s=0.024)
        w, h = 420, 180
        cx, cy, rad = 210, 90, 58
        yy, xx = np.ogrid[:h, :w]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        disc = dist2 <= rad ** 2
        rim = (dist2 >= (rad - 14) ** 2) & disc
        ang_map = np.arctan2(yy - cy, xx - cx) % (2.0 * math.pi)
        target_angle = 1.6  # stationary cyan/gold notch

        dt = 1.0 / 60.0
        fired_angles: list[float] = []
        for step in range(45):
            needle_angle = (0.35 + step * 0.065) % (2.0 * math.pi)
            frame = np.full((h, w, 3), (120, 105, 95), dtype=np.uint8)
            frame[disc] = (24, 24, 28)
            # Stationary target notch on rim
            notch_mask = rim & (np.abs(((ang_map - target_angle + math.pi) % (2 * math.pi)) - math.pi) <= 0.14)
            frame[notch_mask] = (255, 220, 50)
            # Spinning needle on rim
            needle_mask = rim & (np.abs(((ang_map - needle_angle + math.pi) % (2 * math.pi)) - math.pi) <= 0.08)
            frame[needle_mask] = (255, 255, 255)
            fired, _ = solver.update(frame, dt)
            if fired:
                fired_angles.append(needle_angle)

        self.assertEqual(len(fired_angles), 1, f"Expected 1 Record Breaker vinyl hit, got {fired_angles}")
        err = abs(((fired_angles[0] - target_angle + math.pi) % (2 * math.pi)) - math.pi)
        self.assertLess(err, 0.32, f"Vinyl fired too far from notch: {err:.2f} rad")

    def test_oppressor_parry_and_noiseform_3zone_beam(self) -> None:
        from fisch_macro.special_rods import TrackZoneInterceptSolver

        colors = VisionColors()
        dt = 1.0 / 60.0

        # --- Oppressor: glowing landing zone at x=430 -> steer -> parry when bar covers x=430 ---
        opp = TrackZoneInterceptSolver("Oppressor")
        for _ in range(5):
            base = make_minigame_frame(width=600, height=40, bar_center=220.0, bar_width=100, fish_x=220.0, colors=colors)
            det = detect_minigame_bar(base, colors)
            opp.step(base, det, dt)

        # Glowing projectile target appears at x=405..455
        glow = make_minigame_frame(width=600, height=40, bar_center=220.0, bar_width=100, fish_x=220.0, colors=colors)
        glow[6:34, 405:455] = (255, 230, 60)
        det = detect_minigame_bar(glow, colors)
        tx, fired, _ = opp.step(glow, det, dt)
        self.assertIsNotNone(tx)
        self.assertAlmostEqual(tx, 430.0, delta=18.0)
        self.assertFalse(fired)

        # Bar moves onto x=430 -> parry fires!
        at_zone = make_minigame_frame(width=600, height=40, bar_center=430.0, bar_width=100, fish_x=220.0, colors=colors)
        det2 = detect_minigame_bar(at_zone, colors)
        _, fired2, badge2 = opp.step(at_zone, det2, dt)
        self.assertTrue(fired2, "Oppressor failed to fire parry once bar covered landing zone")
        self.assertIn("PARRY", badge2)

        # --- Noiseform: 3 warning flashes highlight zone #2 at x=450 ---
        nf = TrackZoneInterceptSolver("Noiseform")
        for _ in range(5):
            base = make_minigame_frame(width=600, height=40, bar_center=160.0, bar_width=100, fish_x=160.0, colors=colors)
            nf.step(base, detect_minigame_bar(base, colors), dt)
        last_tx = None
        for pulse in range(6):
            f = make_minigame_frame(width=600, height=40, bar_center=160.0, bar_width=100, fish_x=160.0, colors=colors)
            if pulse % 2 == 0:
                f[6:34, 420:480] = (240, 240, 255)  # flashing winning beam zone
            tx_nf, _, _ = nf.step(f, detect_minigame_bar(f, colors), dt)
            if tx_nf is not None:
                last_tx = tx_nf
        self.assertIsNotNone(last_tx, "Noiseform did not lock onto flashing zone")
        self.assertAlmostEqual(last_tx, 450.0, delta=22.0)

    def test_pinion_nevermoor_falling_object_intercept(self) -> None:
        from fisch_macro.special_rods import FallingObjectInterceptor

        colors = VisionColors()
        solver = FallingObjectInterceptor()
        reel = make_minigame_frame(width=600, height=40, bar_center=250.0, bar_width=110, fish_x=250.0, colors=colors)
        det = detect_minigame_bar(reel, colors)
        dt = 1.0 / 60.0
        target_seen = None

        for step in range(18):
            upper = np.full((120, 600, 3), (26, 34, 46), dtype=np.uint8)
            if step >= 2:
                ny = 18 + (step - 2) * 6  # falling downward at 360 px/s toward x=410
                if ny + 12 < 120:
                    upper[ny : ny + 12, 404:416] = (255, 240, 120)
            tx, _ = solver.step(upper, det, dt)
            if tx is not None:
                target_seen = tx

        self.assertIsNotNone(target_seen, "FallingObjectInterceptor missed descending note/icicle")
        self.assertAlmostEqual(target_seen, 410.0, delta=15.0)

    def test_remembrance_white_vs_dark_and_dred_dual_fish(self) -> None:
        from fisch_macro.special_rods import DREDTargetSolver, RemembranceTargetSolver

        colors = VisionColors()

        # --- Remembrance: white fish at x=300, dark fish chasing at x=345, bar_w=120 ---
        frame = np.full((44, 600, 3), (18, 26, 36), dtype=np.uint8)
        frame[6:38, 20:580] = (95, 102, 114)  # mid-tone track so both white & dark fish stand out
        frame[8:36, 240:360] = (145, 152, 165)  # bar centered at 300, width 120
        frame[4:40, 298:303] = (252, 252, 255)  # bright WHITE fish at 300
        frame[4:40, 343:348] = (12, 14, 18)     # DARK fish at 345
        det_rem = BarDetection(
            active=True,
            fish_x=300.0,
            bar_left=240.0,
            bar_right=360.0,
            bar_center=300.0,
            bar_width=120.0,
            track_coverage=0.9,
            track_left=20.0,
            track_right=580.0,
            track_width=560.0,
            band_rows=(6, 38),
        )
        rem = RemembranceTargetSolver()
        tx_rem, badge_rem = rem.step(frame, det_rem)
        self.assertIsNotNone(tx_rem)
        # Shifted left so white (300) remains inside [tx-60, tx+60] while dark (345) stays outside!
        self.assertLess(tx_rem, 290.0, f"Remembrance failed to shift away from dark fish: {tx_rem}")
        self.assertLessEqual(abs(300.0 - tx_rem), 55.0, "Remembrance dropped white fish outside bar!")
        self.assertGreater(abs(345.0 - tx_rem), 60.0, "Remembrance left dark fish inside bar!")
        self.assertIn("Dodging", badge_rem)

        # --- D.R.E.D.: two entangled fish at x=270 and x=330 with 120px bar -> target midpoint ~300 ---
        frame_d = np.full((44, 600, 3), (18, 26, 36), dtype=np.uint8)
        frame_d[6:38, 20:580] = (42, 48, 62)
        frame_d[8:36, 200:320] = (230, 232, 238)
        frame_d[4:40, 268:273] = (20, 24, 34)   # fish #1 at 270
        frame_d[4:40, 328:333] = (245, 245, 250)  # fish #2 at 330
        det_dred = BarDetection(
            active=True,
            fish_x=270.0,
            bar_left=200.0,
            bar_right=320.0,
            bar_center=260.0,
            bar_width=120.0,
            track_coverage=0.9,
            track_left=20.0,
            track_right=580.0,
            track_width=560.0,
            band_rows=(6, 38),
        )
        dred = DREDTargetSolver()
        tx_dred, badge_dred = dred.step(frame_d, det_dred)
        self.assertIsNotNone(tx_dred)
        self.assertAlmostEqual(tx_dred, 300.0, delta=6.0)
        self.assertIn("Dual", badge_dred)

    def test_stellarwave_zodiac_wheel_ncc_matcher(self) -> None:
        from fisch_macro.special_rods import ZodiacWheelSolver

        def _make_glyph(idx: int) -> np.ndarray:
            """Generate 6 visually distinct 24x24 Zodiac-like symbols."""
            g = np.full((24, 24), 40.0, dtype=np.float32)
            if idx == 0:  # plus cross
                g[10:14, 4:20] = 230.0
                g[4:20, 10:14] = 230.0
            elif idx == 1:  # diagonal slash
                for k in range(4, 20):
                    g[k, max(0, k - 1) : min(24, k + 2)] = 230.0
            elif idx == 2:  # hollow square
                g[4:20, 4:7] = 230.0
                g[4:20, 17:20] = 230.0
                g[4:7, 4:20] = 230.0
                g[17:20, 4:20] = 230.0
            elif idx == 3:  # upper-left triangle
                for r in range(4, 20):
                    g[r, 4 : 24 - r] = 230.0
            elif idx == 4:  # double horizontal bars
                g[5:9, 4:20] = 230.0
                g[15:19, 4:20] = 230.0
            else:  # anti-diagonal X
                for k in range(4, 20):
                    g[k, max(0, 22 - k) : min(24, 25 - k)] = 230.0
            return g

        upper = np.full((80, 400, 3), (26, 30, 40), dtype=np.uint8)
        reel = np.full((80, 400, 3), (26, 30, 40), dtype=np.uint8)
        prompt_order = [0, 1, 2, 3, 4, 5]
        shuffled_order = [4, 2, 5, 0, 3, 1]  # glyph #3 sits at slot index 4!
        active_prompt_slot = 3  # glyph #3 is highlighted!

        for i, gid in enumerate(prompt_order):
            x0 = 28 + i * 58
            g = _make_glyph(gid)
            if i == active_prompt_slot:
                # Highlighted golden glow around active Zodiac prompt
                upper[24:56, x0 - 4 : x0 + 28] = (75, 220, 255)
                upper[28:52, x0 : x0 + 24, 0] = np.clip(g * 0.4 + 40, 0, 255).astype(np.uint8)
                upper[28:52, x0 : x0 + 24, 1] = np.clip(g * 0.95 + 20, 0, 255).astype(np.uint8)
                upper[28:52, x0 : x0 + 24, 2] = np.clip(g + 20, 0, 255).astype(np.uint8)
            else:
                for ch in range(3):
                    upper[28:52, x0 : x0 + 24, ch] = (g * 0.65).astype(np.uint8)

        for j, gid in enumerate(shuffled_order):
            x0 = 28 + j * 58
            g = _make_glyph(gid)
            for ch in range(3):
                reel[28:52, x0 : x0 + 24, ch] = (g * 0.85).astype(np.uint8)

        upper_rect = Rect(left=200, top=600, width=400, height=80)
        reel_rect = Rect(left=200, top=700, width=400, height=80)
        solver = ZodiacWheelSolver()
        click_pos, badge = solver.step(upper, upper_rect, reel, reel_rect, dt=1.0 / 60.0)
        self.assertIsNotNone(click_pos, f"ZodiacWheelSolver failed to match active glyph: {badge}")
        expected_x = reel_rect.left + 28 + 4 * 58 + 12  # slot index 4
        expected_y = reel_rect.top + 40
        self.assertAlmostEqual(click_pos[0], expected_x, delta=6)
        self.assertAlmostEqual(click_pos[1], expected_y, delta=6)


class TestLullabyShakeCastCancelProof(unittest.TestCase):
    def test_shake_button_lullaby_pill_and_hotbar_inside_reel_roi_rejected(self) -> None:
        """White Shake buttons, Lullaby white HUD pills, and selected white-icon hotbar slots must NEVER trigger detect_minigame_bar."""
        colors = VisionColors()

        def _scene(bg: tuple[int, int, int]) -> np.ndarray:
            f = np.zeros((216, 1382, 3), dtype=np.uint8)
            f[:, :] = bg
            return f

        # 1. White Shake buttons of various sizes over dark ocean
        for bw, bh in ((95, 40), (140, 52), (180, 60), (220, 70)):
            f = _scene((48, 36, 24))
            f[80 : 80 + bh, 620 : 620 + bw] = (255, 255, 255)
            f[80 + bh // 3 : 80 + (2 * bh) // 3, 640 : 620 + bw - 20 : 5] = (30, 30, 35)
            det = detect_minigame_bar(f, colors)
            self.assertFalse(det.active, f"False positive on {bw}x{bh} Shake button: {det}")

        # 2. White Lullaby HUD pill over dark ocean
        f_pill = _scene((48, 36, 24))
        f_pill[140:176, 520:860] = (245, 245, 245)
        f_pill[150:166, 580:800:8] = (25, 25, 30)
        self.assertFalse(detect_minigame_bar(f_pill, colors).active)

        # 3. Full & bottom-clipped Roblox hotbars with bright white Lullaby icon selected in slot 1
        for bg in ((48, 36, 24), (165, 110, 45)):
            for clipped in (False, True):
                f_hb = _scene(bg)
                y0 = 168 if clipped else 155
                y1 = 216 if clipped else 210
                for i in range(6):
                    x0 = 420 + i * 86
                    f_hb[y0:y1, x0 : x0 + 74] = (32, 32, 36)
                    border = (220, 220, 220) if i == 0 else (90, 90, 95)
                    f_hb[y0 : y0 + 2, x0 : x0 + 74] = border
                    if not clipped:
                        f_hb[y1 - 2 : y1, x0 : x0 + 74] = border
                    f_hb[y0:y1, x0 : x0 + 2] = border
                    f_hb[y0:y1, x0 + 72 : x0 + 74] = border
                f_hb[y0 + 8 : min(y1 - 4, y0 + 44), 434:480] = (245, 245, 245)
                det_hb = detect_minigame_bar(f_hb, colors)
                self.assertFalse(
                    det_hb.active,
                    f"False positive on hotbar (bg={bg}, clipped={clipped}): {det_hb}",
                )

        # 4. Real wide Lullaby/classic bar over dark night ocean must STILL lock cleanly with true rail width
        f_real = _scene((48, 36, 24))
        f_real[80:108, 290:1090] = (34, 34, 38)
        f_real[80:82, 290:1090] = (145, 145, 155)
        f_real[106:108, 290:1090] = (145, 145, 155)
        f_real[82:106, 520:840] = (242, 242, 242)
        f_real[80:108, 690:698] = (28, 28, 32)
        det_real = detect_minigame_bar(f_real, colors)
        self.assertTrue(det_real.active)
        self.assertAlmostEqual(det_real.track_width, 800.0, delta=12.0)
        self.assertAlmostEqual(det_real.bar_center, 679.5, delta=4.0)
        self.assertAlmostEqual(det_real.fish_x, 693.5, delta=4.0)

    def test_lullaby_shake_cast_cancel_proof_simulation(self) -> None:
        """
        Simulate Fisch's exact cast-cancel rule on Lullaby Rod:
        - Animated dark ocean + static white avatar + selected white Lullaby hotbar slot
        - Pure-white Lullaby bobber splash appears after cast
        - Real Shake buttons spawn INSIDE reel_roi
        - ANY click_at outside the active Shake button cancels the cast immediately!
        Engine must produce 0 misclicks, never skip Shake, complete both shakes, and catch the fish.
        """
        from fisch_macro.profiles import BUILTIN_PROFILES

        cfg = MacroConfig()
        BUILTIN_PROFILES["Lullaby Rod (Metronome)"].apply_to(cfg)
        self.assertGreaterEqual(cfg.cast.post_cast_delay_ms, 700)
        cfg.cast.hold_ms = 30
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 20
        cfg.shake.click_delay_ms = 25
        cfg.shake.nav_delay_ms = 30
        cfg.shake.timeout_s = 3.0
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 70
        cfg.timing.cooldown_ms = 30
        cfg.utilities.auto_equip_rod = False

        win = Rect(0, 0, 1920, 1080)
        shake_rect = cfg.shake_roi.to_rect(win)
        reel_rect = cfg.reel_roi.to_rect(win)

        # Two Shake button screen boxes — the first spawns RIGHT INSIDE reel_roi!
        shake_boxes_abs = [
            (860, 820, 1000, 872),  # Inside both shake_roi (y=130..907) and reel_roi (y=778..994)!
            (520, 420, 660, 472),
        ]

        class RealFischLullabySim:
            def __init__(self, drv_ref: MockInputDriver) -> None:
                self.drv = drv_ref
                self.tick = 0
                self.cast_released = False
                self.cast_canceled = False
                self.valid_shakes = 0
                self.reel_ticks = 0
                self.seen_events = 0
                self.ui_nav_on = False
                self.misclicks: list[tuple[int, int]] = []

            def get_primary_screen_rect(self) -> Rect:
                return win

            def _sync_events(self) -> None:
                evs = self.drv.events[self.seen_events :]
                self.seen_events = len(self.drv.events)
                for ev in evs:
                    kind = ev[0]
                    if kind == "mouse_up" and not self.cast_released:
                        self.cast_released = True
                    elif kind == "tap_key" and ev[1] == "\\":
                        self.ui_nav_on = not self.ui_nav_on
                    elif kind == "tap_key" and ev[1] == "enter" and self.ui_nav_on:
                        if self.cast_released and not self.cast_canceled and self.valid_shakes < len(shake_boxes_abs):
                            self.valid_shakes += 1
                    elif kind == "click_at":
                        if self.cast_released and not self.cast_canceled and self.valid_shakes < len(shake_boxes_abs):
                            cx, cy = ev[1], ev[2]
                            x0, y0, x1, y1 = shake_boxes_abs[self.valid_shakes]
                            if x0 <= cx <= x1 and y0 <= cy <= y1:
                                self.valid_shakes += 1
                            else:
                                self.cast_canceled = True
                                self.misclicks.append((cx, cy))

            def grab(self, rect: Rect) -> np.ndarray:
                self._sync_events()
                self.tick += 1
                # Animated dark ocean (changes subtly every frame -> live_scene=True)
                wave = (self.tick * 3) % 10
                frame = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
                frame[:, :] = (44 + wave, 34 + wave // 2, 24)

                # Static white avatar shirt + dark belt in upper-left of screen (abs x=220..330, y=240..330)
                def _fill_abs(ax0: int, ay0: int, ax1: int, ay1: int, bgr: tuple[int, int, int], step_x: int = 1) -> None:
                    lx0 = max(0, ax0 - rect.left)
                    ly0 = max(0, ay0 - rect.top)
                    lx1 = min(rect.width, ax1 - rect.left)
                    ly1 = min(rect.height, ay1 - rect.top)
                    if lx1 > lx0 and ly1 > ly0:
                        frame[ly0:ly1, lx0:lx1:step_x] = bgr

                _fill_abs(220, 240, 330, 330, (250, 250, 250))
                _fill_abs(235, 278, 315, 290, (28, 28, 32))

                # Selected white Lullaby Rod icon in Roblox hotbar at bottom of reel_roi (y=948..994)
                for i in range(6):
                    hx0 = 640 + i * 86
                    _fill_abs(hx0, 948, hx0 + 74, 994, (32, 32, 36))
                    bcol = (220, 220, 220) if i == 0 else (90, 90, 95)
                    _fill_abs(hx0, 948, hx0 + 74, 950, bcol)
                    _fill_abs(hx0, 948, hx0 + 2, 994, bcol)
                    _fill_abs(hx0 + 72, 948, hx0 + 74, 994, bcol)
                _fill_abs(654, 956, 700, 988, (245, 245, 245))

                if self.cast_released and not self.cast_canceled:
                    # Pure-white Lullaby #ffffff bobber splash in center water (NO dark text!)
                    _fill_abs(940, 490, 984, 526, (255, 255, 255))

                    if self.valid_shakes < len(shake_boxes_abs):
                        # Active "Shake" button (white pill with dark "Shake" letters)
                        sx0, sy0, sx1, sy1 = shake_boxes_abs[self.valid_shakes]
                        _fill_abs(sx0, sy0, sx1, sy1, (255, 255, 255))
                        _fill_abs(sx0 + 22, sy0 + 18, sx1 - 22, sy1 - 18, (25, 25, 30), step_x=5)
                    elif self.reel_ticks < 8:
                        # Bite triggered! Show real Lullaby reeling bar inside reel_roi
                        if rect == reel_rect:
                            self.reel_ticks += 1
                        _fill_abs(560, 860, 1360, 888, (34, 34, 38))
                        _fill_abs(560, 860, 1360, 862, (150, 150, 160))
                        _fill_abs(560, 886, 1360, 888, (150, 150, 160))
                        _fill_abs(790, 862, 1110, 886, (242, 242, 242))
                        _fill_abs(955, 860, 963, 888, (28, 28, 32))
                return frame

            def close(self) -> None:
                pass

        drv = MockInputDriver(window_rect=win, focused=True)
        cap = RealFischLullabySim(drv)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 2.5
            while engine.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            snap = engine.snapshot()
            self.assertFalse(cap.cast_canceled, f"Misclick canceled cast! misclicks={cap.misclicks}")
            self.assertEqual(cap.valid_shakes, len(shake_boxes_abs), "Shake stage must complete all Shake buttons")
            self.assertGreaterEqual(snap.catches, 1, f"Expected catch after Shake->Reel, snap={snap}")
            self.assertNotIn(("tap_key", "1"), drv.events, "Must never tap slot 1 and unequip held Lullaby Rod")
        finally:
            engine.stop()

    def test_shake_never_unequips_rod_and_engages_ui_nav_backup(self) -> None:
        """When auto_equip_rod=False and no Shake button is visible yet, engine must engage UI Nav backup without tapping slot '1'."""
        cfg = MacroConfig()
        cfg.utilities.auto_equip_rod = False
        cfg.utilities.rod_slot_key = "1"
        cfg.cast.hold_ms = 25
        cfg.cast.jitter_ms = 0
        cfg.cast.post_cast_delay_ms = 10
        cfg.shake.mode = "auto"
        cfg.shake.nav_delay_ms = 40
        cfg.shake.timeout_s = 6.0

        cap = SyntheticCapturer(cfg.colors)
        drv = MockInputDriver(focused=True)
        engine = MacroEngine(cfg, cap, drv)
        engine.start()
        try:
            deadline = time.monotonic() + 2.2
            while ("tap_key", "enter") not in drv.events and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIn(("tap_key", "\\"), drv.events, "Auto mode should activate UI Nav backup within ~0.65s")
            self.assertIn(("tap_key", "enter"), drv.events, "UI Nav backup should pulse Enter to hit Shake safely")
            self.assertNotIn(("tap_key", "1"), drv.events, "Must never unequip already-held rod by tapping slot 1")
        finally:
            engine.stop()


class TestTidelineCoreUpgrades(unittest.TestCase):
    def test_static_scenery_mask_ignores_endcaps_not_moving_fish(self) -> None:
        from fisch_macro.vision import compute_static_scenery_mask

        colors = VisionColors()
        # Frame A & B: dark ocean, bordered purple custom rod bar at x=250..370,
        # permanent bright decorative end-cap pillar at x=510 (stationary across both frames),
        # and a real fish moving from x=430 -> x=446 across the two frames.
        def _scene(fish_x: int) -> np.ndarray:
            f = np.full((110, 720, 3), (34, 28, 22), dtype=np.uint8)
            f[36:64, 90:630] = (32, 34, 42)
            f[36:38, 90:630] = (145, 145, 155)
            f[62:64, 90:630] = (145, 145, 155)
            # Custom violet catch bar [250..370]
            f[38:62, 250:370] = (210, 120, 165)
            f[36:64, 249:251] = (240, 210, 245)
            f[36:64, 369:371] = (240, 210, 245)
            # Permanent bright vertical decorative pillar at x=510..514
            f[36:64, 510:515] = (248, 248, 252)
            # Moving dark/bright fish marker
            f[34:66, fish_x - 2 : fish_x + 3] = (245, 225, 120)
            return f

        fa = _scene(430)
        fb = _scene(446)
        mask = compute_static_scenery_mask(fa, fb, band_rows=(36, 64), bar_left=250.0, bar_right=370.0)
        self.assertIsNotNone(mask)
        # Permanent pillar at x=510 MUST be masked; moving fish at x=430 / 446 MUST NOT be masked!
        self.assertTrue(bool(mask[510]), "Static vertical pillar should be masked")
        self.assertFalse(bool(mask[430]), "Moving fish position in frame A must not be masked")
        self.assertFalse(bool(mask[446]), "Moving fish position in frame B must not be masked")
        self.assertFalse(bool(mask[310]), "Initial catch bar interior must never be masked")

        # Feeding static_ignore_cols to detect_minigame_bar ensures fish_x locks onto the real fish (~446)
        det = detect_minigame_bar(
            fb,
            colors,
            prev_bar_width=120.0,
            prev_bar_center=310.0,
            locked_band=(36, 64),
            static_ignore_cols=mask,
        )
        self.assertTrue(det.active)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.fish_x, 446.0, delta=8.0)

    def test_stage3_edge_template_dropout_recovery(self) -> None:
        from fisch_macro.vision import _track_bar_edge_template

        # Low-contrast custom bar whose fill matches the rail closely, leaving crisp 1px rim edges
        # at rows 34..62 and columns 310..420 (width=111) plus a fish line at x=495.
        f = np.full((110, 720, 3), (46, 50, 58), dtype=np.uint8)
        f[34:63, 100:620] = (46, 50, 58)
        # Thin border outline around the bar [310..420]
        f[34:36, 310:421] = (118, 122, 132)
        f[61:63, 310:421] = (118, 122, 132)
        f[34:63, 310:312] = (118, 122, 132)
        f[34:63, 419:421] = (118, 122, 132)
        # Fish marker at x=495
        f[36:61, 494:498] = (230, 230, 240)

        det = _track_bar_edge_template(
            f,
            locked_band=(34, 62),
            bar_width=111.0,
            prev_bar_center=350.0,
            prev_fish_x=485.0,
            prev_track_bounds=(100.0, 620.0),
        )
        self.assertIsNotNone(det)
        self.assertTrue(det.active)
        self.assertAlmostEqual(det.bar_center, 365.5, delta=3.5)
        self.assertIsNotNone(det.fish_x)
        self.assertAlmostEqual(det.fish_x, 495.5, delta=4.5)

        # Teleport guard: if prev_bar_center is far away (>max_shift), Stage 3 must reject rather than teleport
        far = _track_bar_edge_template(
            f,
            locked_band=(34, 62),
            bar_width=111.0,
            prev_bar_center=120.0,
            prev_track_bounds=(100.0, 620.0),
        )
        self.assertIsNone(far)

    def test_progress_bar_catch_vs_escape_verification(self) -> None:
        from fisch_macro.vision import detect_progress_bar_fill

        def _frame_with_progress(prog: float | None, bar_cx: float = 360.0) -> np.ndarray:
            f = np.full((150, 720, 3), (38, 32, 26), dtype=np.uint8)
            # Main reel bar at rows 32..60, x=110..610
            f[32:60, 110:610] = (34, 34, 38)
            f[32:34, 110:610] = (150, 150, 160)
            f[58:60, 110:610] = (150, 150, 160)
            bl = int(bar_cx - 75)
            br = int(bar_cx + 75)
            f[34:58, bl:br] = (242, 242, 242)
            f[32:60, int(bar_cx) - 3 : int(bar_cx) + 4] = (28, 28, 32)
            if prog is not None:
                # Progress bar directly below reel bar at rows 86..100, centered x=170..550 (w=380)
                f[86:100, 170:550] = (26, 28, 34)
                f[86:88, 170:550] = (135, 138, 148)
                f[98:100, 170:550] = (135, 138, 148)
                f[86:100, 170:172] = (135, 138, 148)
                f[86:100, 548:550] = (135, 138, 148)
                inner_w = 547 - 173
                fill_px = int(round(inner_w * max(0.0, min(1.0, prog))))
                if fill_px > 0:
                    f[88:98, 173 : 173 + fill_px] = (238, 242, 248)
            return f

        # 1. Direct fill ratio accuracy
        self.assertIsNone(detect_progress_bar_fill(_frame_with_progress(None), (32, 60), 110.0, 610.0))
        self.assertAlmostEqual(
            detect_progress_bar_fill(_frame_with_progress(0.0), (32, 60), 110.0, 610.0), 0.0, delta=0.04
        )
        self.assertAlmostEqual(
            detect_progress_bar_fill(_frame_with_progress(0.50), (32, 60), 110.0, 610.0), 0.50, delta=0.04
        )
        self.assertAlmostEqual(
            detect_progress_bar_fill(_frame_with_progress(0.95), (32, 60), 110.0, 610.0), 0.95, delta=0.04
        )

        # 2. Engine catch vs escape verification in Reel-only mode
        for scenario, prog_seq, expect_caught in [
            ("escaped", [0.40, 0.25, 0.14, 0.08, 0.05], False),
            ("caught", [0.45, 0.65, 0.80, 0.92, 0.96], True),
        ]:
            cfg = MacroConfig()
            cfg.session_mode = "Reel only"
            cfg.utilities.progress_catch_verify = True
            cfg.timing.bar_appear_confirm_frames = 2
            cfg.timing.bar_lost_timeout_ms = 60
            cfg.timing.cooldown_ms = 30
            cfg.timing.reel_fps = 120
            win = Rect(0, 0, 1000, 750)
            reel_r = cfg.reel_roi.to_rect(win)

            class _ProgCap:
                def __init__(self, seq: list[float]) -> None:
                    self.seq = seq
                    self.idx = 0

                def get_primary_screen_rect(self) -> Rect:
                    return win

                def grab(self, rect: Rect) -> np.ndarray:
                    if rect == reel_r and self.idx < len(self.seq) + 3:
                        p = self.seq[min(max(0, self.idx - 2), len(self.seq) - 1)]
                        self.idx += 1
                        return _frame_with_progress(p)
                    return np.full((rect.height, rect.width, 3), (38, 32, 26), dtype=np.uint8)

                def close(self) -> None:
                    pass

            cap = _ProgCap(prog_seq)
            drv = MockInputDriver(window_rect=win, focused=True)
            eng = MacroEngine(cfg, cap, drv)
            eng.start()
            try:
                deadline = time.monotonic() + 2.5
                while (eng.snapshot().catches + eng.snapshot().lost) < 1 and time.monotonic() < deadline:
                    time.sleep(0.015)
                snap = eng.snapshot()
                if expect_caught:
                    self.assertGreaterEqual(snap.catches, 1, f"{scenario}: expected catch, got {snap}")
                    self.assertEqual(snap.lost, 0, f"{scenario}: unexpected lost count, got {snap}")
                else:
                    self.assertGreaterEqual(snap.lost, 1, f"{scenario}: expected lost escape, got {snap}")
                    self.assertEqual(snap.catches, 0, f"{scenario}: escaped fish counted as caught! {snap}")
            finally:
                eng.stop()

    def test_space_reel_input_and_lullaby_dual_patch_fallback(self) -> None:
        from fisch_macro.special_rods import LullabyMetronomeTracker

        # 1. Dual-patch rolling-median fallback activates after 0.75s when no bright white blocks exist
        tracker = LullabyMetronomeTracker()
        bh = 28
        w, h = 600, 120
        cx = w // 2
        half_span = max(24, int(round(bh * 3.2)))
        cy = max(10, h - max(10, int(round(bh * 0.45))))
        lx = cx - half_span
        beat_fired = False
        dt = 0.05
        for step in range(30):
            # Dark textured background (never >= 195 so primary white-block detector stays inactive)
            frame = np.full((h, w, 3), (45, 52, 62), dtype=np.uint8)
            if step in (20, 21):
                # Pendulum sweeps across the left dual-patch spot (brightness jumps strongly vs median!)
                frame[cy - 10 : cy + 11, lx - 10 : lx + 11] = (140, 148, 165)
            st = tracker.update(frame, dt, bar_height=bh)
            if step >= 18 and st.active and st.on_beat:
                beat_fired = True
                break
        self.assertTrue(beat_fired, "Lullaby dual-patch fallback failed to detect pendulum pass!")

        # 2. Space reel_input drives Space key_down/key_up (never mouse_down for steering) + releases Space on exit
        cfg = MacroConfig()
        cfg.session_mode = "Reel only"
        cfg.pd.reel_input = "Space"
        cfg.special_rods.rod_mode = "Lullaby"
        cfg.utilities.progress_catch_verify = False
        cfg.timing.bar_appear_confirm_frames = 2
        cfg.timing.bar_lost_timeout_ms = 60
        cfg.timing.cooldown_ms = 30

        win = Rect(0, 0, 1000, 750)
        reel_r = cfg.reel_roi.to_rect(win)

        class _SpaceReelCap:
            def __init__(self) -> None:
                self.n = 0

            def get_primary_screen_rect(self) -> Rect:
                return win

            def grab(self, rect: Rect) -> np.ndarray:
                if rect == reel_r:
                    self.n += 1
                    if self.n <= 10:
                        # Fish well to the right of bar -> controller wants hold=True -> key_down("space")
                        return make_minigame_frame(
                            width=rect.width, height=rect.height, bar_center=220.0, bar_width=110, fish_x=520.0, colors=cfg.colors
                        )
                    return np.full((rect.height, rect.width, 3), (30, 35, 45), dtype=np.uint8)
                return np.full((rect.height, rect.width, 3), (30, 35, 45), dtype=np.uint8)

            def close(self) -> None:
                pass

        cap = _SpaceReelCap()
        drv = MockInputDriver(window_rect=win, focused=True)
        eng = MacroEngine(cfg, cap, drv)
        eng.start()
        try:
            deadline = time.monotonic() + 2.5
            while eng.snapshot().catches < 1 and time.monotonic() < deadline:
                time.sleep(0.015)
            self.assertGreaterEqual(eng.snapshot().catches, 1)
            self.assertIn(("key_down", "space"), drv.events, "Space reel input must hold Space key")
            self.assertNotIn(("mouse_down",), drv.events, "Space reel input must NOT hold M1 for steering")
            self.assertNotIn("space", drv.held_keys, "Space key must be cleanly released on reel exit")
        finally:
            eng.stop()

    def test_custom_spot_color_triggers_edge_triggered_and_config_roundtrip(self) -> None:
        from fisch_macro.config import CustomActionTrigger
        from fisch_macro.special_rods import CustomTriggerRunner

        trig_e = CustomActionTrigger(name="Ability", key="e", x=0.25, y=0.50, r=250, g=200, b=40, tolerance=25, has_color=True)
        trig_click = CustomActionTrigger(name="Tap", key="click", x=0.75, y=0.50, r=80, g=240, b=120, tolerance=25, has_color=True)
        win = Rect(100, 50, 800, 600)

        class _SpotCap:
            def __init__(self) -> None:
                self.bgr_left = (20, 20, 20)
                self.bgr_right = (20, 20, 20)

            def grab(self, rect: Rect) -> np.ndarray:
                col = self.bgr_left if rect.left < 500 else self.bgr_right
                f = np.zeros((rect.height, rect.width, 3), dtype=np.uint8)
                f[:, :] = col
                return f

        cap = _SpotCap()
        runner = CustomTriggerRunner([trig_e, trig_click, CustomActionTrigger()])
        self.assertTrue(runner.has_configured())

        # Off -> no fire
        self.assertEqual(runner.step(cap, win), [])
        # Rising edge on slot 0 (BGR for RGB(250,200,40) is (40,200,250)) -> fires ONCE
        cap.bgr_left = (40, 200, 250)
        self.assertEqual(runner.step(cap, win), [("e", "Ability")])
        # Still held on next frame -> disarmed, does NOT spam
        self.assertEqual(runner.step(cap, win), [])
        # Clears -> re-arms; meanwhile slot 1 appears -> fires "click"
        cap.bgr_left = (20, 20, 20)
        cap.bgr_right = (120, 240, 80)
        self.assertEqual(runner.step(cap, win), [("click", "Tap")])
        # Slot 0 reappears -> fires again cleanly
        cap.bgr_left = (40, 200, 250)
        self.assertEqual(runner.step(cap, win), [("e", "Ability")])
        self.assertEqual(runner.fires, 3)

        # Config JSON round-trip preserves custom_triggers, reel_input, private_server_url, progress_catch_verify
        cfg = MacroConfig()
        cfg.pd.reel_input = "Space"
        cfg.utilities.private_server_url = "https://www.roblox.com/games/16732694052/Fisch?privateServerLinkCode=123"
        cfg.utilities.reconnect_after_s = 45
        cfg.utilities.progress_catch_verify = False
        cfg.special_rods.custom_triggers[0] = trig_e
        cfg.special_rods.custom_triggers[1] = trig_click
        reloaded = MacroConfig.from_dict(cfg.to_dict())
        self.assertEqual(reloaded.pd.reel_input, "Space")
        self.assertEqual(reloaded.utilities.private_server_url, cfg.utilities.private_server_url)
        self.assertEqual(reloaded.utilities.reconnect_after_s, 45)
        self.assertFalse(reloaded.utilities.progress_catch_verify)
        self.assertEqual(len(reloaded.special_rods.custom_triggers), 4)
        self.assertTrue(reloaded.special_rods.custom_triggers[0].configured)
        self.assertEqual(reloaded.special_rods.custom_triggers[0].key, "e")
        self.assertEqual(reloaded.special_rods.custom_triggers[1].key, "click")

    def test_private_server_auto_reconnect_and_url_validation(self) -> None:
        from fisch_macro.config import is_safe_roblox_server_url

        # URL safety whitelist checks
        self.assertTrue(is_safe_roblox_server_url("https://www.roblox.com/games/16732694052/Fisch?privateServerLinkCode=abc"))
        self.assertTrue(is_safe_roblox_server_url("https://web.roblox.com/games/16732694052/Fisch"))
        self.assertTrue(is_safe_roblox_server_url("roblox://placeId=16732694052"))
        self.assertFalse(is_safe_roblox_server_url(""))
        self.assertFalse(is_safe_roblox_server_url("http://www.roblox.com/games/1"))
        self.assertFalse(is_safe_roblox_server_url("file:///C:/Windows/System32/cmd.exe"))
        self.assertFalse(is_safe_roblox_server_url("cmd.exe /c calc"))

        # Engine fires reconnect launcher after Roblox window stays closed for > reconnect_after_s
        cfg = MacroConfig()
        cfg.require_window_focus = True
        cfg.utilities.private_server_url = "https://www.roblox.com/games/16732694052/Fisch?privateServerLinkCode=xyz"
        cfg.utilities.reconnect_after_s = 0  # clamped to 0.05s when _reconnect_launcher hook is injected

        launched: list[str] = []
        drv = MockInputDriver(focused=False)
        drv.window_open = False
        cap = SyntheticCapturer(cfg.colors)
        eng = MacroEngine(cfg, cap, drv)
        eng._reconnect_launcher = lambda url: launched.append(url)
        eng._maybe_auto_reconnect()
        self.assertEqual(launched, [])
        time.sleep(0.07)
        eng._maybe_auto_reconnect()
        self.assertEqual(launched, [cfg.utilities.private_server_url])

    def test_detection_diagnostic_snapshot_png(self) -> None:
        cfg = MacroConfig()
        win = Rect(0, 0, 1000, 750)
        reel_r = cfg.reel_roi.to_rect(win)

        class _SnapCap:
            def get_primary_screen_rect(self) -> Rect:
                return win

            def grab(self, rect: Rect) -> np.ndarray:
                if rect == reel_r:
                    return make_minigame_frame(
                        width=rect.width, height=rect.height, bar_center=360.0, bar_width=130, fish_x=390.0, colors=cfg.colors
                    )
                return np.zeros((rect.height, rect.width, 3), dtype=np.uint8)

            def close(self) -> None:
                pass

        drv = MockInputDriver(window_rect=win, focused=True)
        eng = MacroEngine(cfg, _SnapCap(), drv)
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "debug_detection.png"
            det, summary, saved = eng.run_detection_test(str(out_png))
            self.assertTrue(det.active)
            self.assertTrue(summary.startswith("LOCKED"), f"Unexpected diagnostic summary: {summary}")
            self.assertEqual(saved, str(out_png))
            self.assertTrue(out_png.exists())
            raw = out_png.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"), "Output must be a valid PNG file")
            self.assertGreater(len(raw), 500)

    def test_rod_identification_classic_custom_and_special_rods(self) -> None:
        from fisch_macro.vision import identify_rod_from_capture

        colors = VisionColors()

        # 1. Classic Narrow (12% -> Predict), Balanced (22% -> Hybrid), Wide (35% -> Spam)
        for bw_px, exp_name, exp_track, exp_ctrl in [
            (72, "Narrow Classic Rod", "Predict", -0.18),
            (132, "Balanced Classic Rod", "Hybrid", -0.08),
            (210, "Wide Classic Rod", "Spam", 0.05),
        ]:
            f = make_minigame_frame(width=600, height=120, bar_center=300.0, bar_width=bw_px, fish_x=340.0, colors=colors)
            det = detect_minigame_bar(f, colors)
            self.assertTrue(det.active)
            rid = identify_rod_from_capture(f, det)
            self.assertTrue(rid.detected)
            self.assertEqual(rid.rod_name, exp_name, f"bw={bw_px}: {rid}")
            self.assertEqual(rid.recommended_tracking, exp_track)
            self.assertIsNotNone(rid.est_control)
            self.assertAlmostEqual(rid.est_control, exp_ctrl, delta=0.04)

        # 2. Black Fairy Rod: dark matte custom bar + permanent bright center cross emblem
        bf = np.full((120, 720, 3), (38, 30, 24), dtype=np.uint8)
        bf[42:72, 110:610] = (28, 30, 36)
        bf[42:44, 110:610] = (145, 145, 155)
        bf[70:72, 110:610] = (145, 145, 155)
        bf[44:70, 260:430] = (38, 40, 44)  # dark matte bar [260..430], center=345
        bf[42:72, 259:261] = (225, 225, 232)
        bf[42:72, 429:431] = (225, 225, 232)
        bf[46:68, 343:348] = (232, 232, 238)  # permanent bright center cross emblem
        bf[42:72, 505:510] = (240, 220, 120)  # fish away from center
        det_bf = detect_minigame_bar(bf, colors)
        self.assertTrue(det_bf.active)
        rid_bf = identify_rod_from_capture(bf, det_bf)
        self.assertTrue(rid_bf.detected)
        self.assertEqual(rid_bf.rod_name, "Black Fairy Rod")
        self.assertEqual(rid_bf.rod_mode, "Black Fairy")
        self.assertEqual(rid_bf.recommended_profile, "Black Fairy (Soul Judgement)")

        # 3. Colored custom rod (Crimson)
        crim = np.full((120, 720, 3), (36, 30, 24), dtype=np.uint8)
        crim[42:72, 110:610] = (30, 32, 38)
        crim[42:44, 110:610] = (145, 145, 155)
        crim[70:72, 110:610] = (145, 145, 155)
        crim[44:70, 270:420] = (45, 48, 210)  # BGR crimson (R=210, G=48, B=45)
        crim[42:72, 269:271] = (235, 180, 180)
        crim[42:72, 419:421] = (235, 180, 180)
        crim[42:72, 500:505] = (245, 245, 250)
        det_c = detect_minigame_bar(crim, colors)
        self.assertTrue(det_c.active)
        rid_c = identify_rod_from_capture(crim, det_c)
        self.assertEqual(rid_c.rod_name, "Crimson Custom Rod")

        # 4. Special minigame overrides (Tranquility 4K, Lullaby, Record Breaker, Stellarwave)
        empty_det = BarDetection(
            active=False,
            fish_x=None,
            bar_left=None,
            bar_right=None,
            bar_center=None,
            bar_width=0.0,
            track_coverage=0.0,
        )
        rid_tr = identify_rod_from_capture(bf, empty_det, rhythm_active=True)
        self.assertTrue(rid_tr.detected)
        self.assertEqual(rid_tr.rod_mode, "Tranquility")
        rid_lu = identify_rod_from_capture(bf, det_bf, lullaby_active=True)
        self.assertEqual(rid_lu.rod_mode, "Lullaby")
        rid_none = identify_rod_from_capture(bf, empty_det)
        self.assertFalse(rid_none.detected)

    def test_engine_multiframe_rod_detection_burst_and_hud_banner(self) -> None:
        cfg = MacroConfig()
        win = Rect(0, 0, 1000, 750)
        reel_r = cfg.reel_roi.to_rect(win)

        class _LullabyBurstCap:
            def __init__(self) -> None:
                self.step = 0

            def get_primary_screen_rect(self) -> Rect:
                return win

            def grab(self, rect: Rect) -> np.ndarray:
                if rect == reel_r:
                    self.step += 1
                    return make_minigame_frame(
                        width=rect.width, height=rect.height, bar_center=360.0, bar_width=185, fish_x=420.0, colors=cfg.colors
                    )
                # Upper watchband: Lullaby metronome with 2 white beat squares + moving pendulum
                up = np.full((rect.height, rect.width, 3), (36, 40, 52), dtype=np.uint8)
                cy = rect.height // 2
                up[cy - 10 : cy + 10, 240:275] = (248, 248, 250)
                up[cy - 10 : cy + 10, 445:480] = (248, 248, 250)
                px = 260 + (self.step * 26) % 210
                up[cy - 16 : cy + 16, px : px + 5] = (20, 22, 26)
                return up

            def close(self) -> None:
                pass

        drv = MockInputDriver(window_rect=win, focused=True)
        eng = MacroEngine(cfg, _LullabyBurstCap(), drv)
        eng.set_test_banner("Test Detection · 5s")
        self.assertEqual(eng.snapshot().test_banner, "Test Detection · 5s")

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "rod_test.png"
            det, rod_id, saved = eng.run_rod_detection_test(str(out_png), scan_frames=6, sample_interval_s=0.0)
            self.assertTrue(det.active)
            self.assertTrue(rod_id.detected)
            self.assertEqual(rod_id.rod_name, "Lullaby Rod")
            self.assertEqual(rod_id.rod_mode, "Lullaby")
            self.assertEqual(saved, str(out_png))
            self.assertTrue(out_png.exists())
            self.assertIn("Lullaby Rod", eng.snapshot().detected_rod)

        eng.set_test_banner("")
        self.assertEqual(eng.snapshot().test_banner, "")


if __name__ == "__main__":
    unittest.main()





