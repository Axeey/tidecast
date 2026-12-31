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
from fisch_macro.vision import detect_cast_fill, detect_minigame_bar, detect_shake_button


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


if __name__ == "__main__":
    unittest.main()



