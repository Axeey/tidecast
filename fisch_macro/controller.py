"""Resolution-independent Predictive PD reeling controller with Auto-Detect Rod, glitch immunity, and active braking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import PDParams


@dataclass(frozen=True)
class ControlDecision:
    """Output of a single PD controller step."""

    hold_left_mouse: bool
    signal: float
    error_px: float
    fish_vel: float
    bar_vel: float
    clamped_edge: Optional[str] = None  # "left", "right", or None
    occluded: bool = False
    effective_method: str = "hybrid"
    detected_rod_label: str = ""
    bar_ratio: float = 0.0
    auto_inverted: bool = False


class PredictivePDController:
    """
    Controls left-mouse hold/release to keep the catch bar magnetically locked onto the fish.

    Key features:
      - Automatic Rod Control Detection ("Auto" mode): measures real-time `bar_width / track_width`
        on every catch and dynamically picks the ideal tracking mode (Predict / Hybrid / Spam)
        and PD gains for narrow, balanced, wide, or dynamically shrinking rods (Castbound,
        Ruinous Oath, Blade of Glorp, Silly Fun Happy Bossfight).
      - Automatic Control-Inversion Detection: detects inverted-input phases (e.g. Dreambreaker
        at 40% progress) directly from closed-loop bar acceleration and flips output automatically.
      - Resolution-independent normalization to a 600px reference track (identical feel on
        720p, 1080p, 1440p, 4K, and windowed Roblox).
      - Single-frame particle glitch rejection & velocity clamping to prevent wild bar flings.
      - Active counter-braking inside the deadzone so fast-moving bars stop dead on the fish.
      - Dash-aware edge clamping near the left/right ends of the track rail.
      - Short occlusion coasting when effects briefly obscure the fish indicator.
    """

    REF_WIDTH = 600.0
    MAX_VEL_REF = 1400.0

    def __init__(self, params: PDParams) -> None:
        self.params = params
        self._prev_fish_x: Optional[float] = None
        self._prev_bar_x: Optional[float] = None
        self._pending_fish_jump: Optional[float] = None
        self._fish_samples: int = 0
        self._fish_vel: float = 0.0  # in reference 600px-scale px/s
        self._bar_vel: float = 0.0   # in reference 600px-scale px/s
        self._prev_fish_dir: int = 0
        self._mouse_down: bool = False
        self._occlusion_elapsed_ms: float = 0.0
        self._spam_timer_s: float = 0.0
        self._spam_phase: bool = False
        self._ema_bar_ratio: Optional[float] = None
        self._bar_samples: int = 0
        self._detected_rod_label: str = ""
        self._effective_method: str = "hybrid"
        # Closed-loop adaptive inversion detection (Dreambreaker & future inverted phases)
        self._auto_inverted: bool = False
        self._last_sent_hold: Optional[bool] = None
        self._same_cmd_frames: int = 0
        self._invert_evidence: int = 0
        self._invert_wrong_s: float = 0.0
        self._invert_cooldown_s: float = 0.0

    @property
    def detected_rod_label(self) -> str:
        return self._detected_rod_label

    @property
    def effective_method(self) -> str:
        return self._effective_method

    @property
    def auto_inverted(self) -> bool:
        return self._auto_inverted

    def reset(self) -> None:
        self._prev_fish_x = None
        self._prev_bar_x = None
        self._pending_fish_jump = None
        self._fish_samples = 0
        self._fish_vel = 0.0
        self._bar_vel = 0.0
        self._prev_fish_dir = 0
        self._mouse_down = False
        self._occlusion_elapsed_ms = 0.0
        self._spam_timer_s = 0.0
        self._spam_phase = False
        self._ema_bar_ratio = None
        self._bar_samples = 0
        self._detected_rod_label = ""
        self._auto_inverted = False
        self._last_sent_hold = None
        self._same_cmd_frames = 0
        self._invert_evidence = 0
        self._invert_wrong_s = 0.0
        self._invert_cooldown_s = 0.0

    def notify_actual_hold(self, actual_hold: bool) -> None:
        """Inform controller if an external gate (e.g. Lullaby metronome) overrode physical M1."""
        if self._last_sent_hold != actual_hold:
            self._last_sent_hold = actual_hold
            self._same_cmd_frames = 0

    def _effective_invert(self) -> bool:
        return bool(self.params.invert_direction) ^ bool(self._auto_inverted)

    def _apply_invert(self, hold: bool) -> bool:
        return (not hold) if self._effective_invert() else hold

    def _record_sent_hold(self, sent_hold: bool) -> bool:
        if self._last_sent_hold is not None and self._last_sent_hold == sent_hold:
            self._same_cmd_frames += 1
        else:
            self._last_sent_hold = sent_hold
            self._same_cmd_frames = 1
        return sent_hold

    def _update_inversion_detector(
        self,
        bar_x: float,
        prev_bar_x: float,
        prev_bar_vel: float,
        bar_width: float,
        roi_width: float,
        dt: float,
    ) -> None:
        """
        Detect control-sign inversion (e.g. Dreambreaker 40% inverted phase) from
        closed-loop bar acceleration away from rail edges.
        """
        if self._invert_cooldown_s > 0.0:
            self._invert_cooldown_s = max(0.0, self._invert_cooldown_s - dt)
            return
        if self._last_sent_hold is None or self._same_cmd_frames < 2:
            return
        if dt < 0.003 or dt > 0.085:
            return

        # Stay well clear of both track rail walls so wall bounces never masquerade as inversion
        wall_margin = max(roi_width * 0.08, bar_width * 0.56 + 6.0)
        if wall_margin >= roi_width * 0.45:
            wall_margin = roi_width * 0.22
        if not (
            wall_margin < bar_x < (roi_width - wall_margin)
            and wall_margin < prev_bar_x < (roi_width - wall_margin)
        ):
            self._invert_evidence = max(0, self._invert_evidence - 1)
            if self._invert_evidence == 0:
                self._invert_wrong_s = 0.0
            return

        bar_acc = (self._bar_vel - prev_bar_vel) / dt
        # Physical direction expected from the last sent hold under current effective inversion
        eff_inv = self._effective_invert()
        expected_right = (not self._last_sent_hold) if eff_inv else self._last_sent_hold
        expected_sign = 1.0 if expected_right else -1.0
        aligned_acc = expected_sign * bar_acc

        if aligned_acc < -240.0:
            self._invert_evidence += 1
            self._invert_wrong_s += dt
            if self._invert_evidence >= 4 and self._invert_wrong_s >= 0.045:
                self._auto_inverted = not self._auto_inverted
                self._invert_evidence = 0
                self._invert_wrong_s = 0.0
                self._invert_cooldown_s = 0.30
                self._same_cmd_frames = 0
        elif aligned_acc > 120.0:
            self._invert_evidence = max(0, self._invert_evidence - 2)
            self._invert_wrong_s = 0.0
        elif abs(bar_acc) < 80.0:
            self._invert_evidence = max(0, self._invert_evidence - 1)
            if self._invert_evidence == 0:
                self._invert_wrong_s = 0.0

    def _resolve_auto_tuning(
        self,
        bar_width: float,
        track_width: float,
        perfect_catch_mode: bool = False,
    ) -> tuple[str, float, float, float, float, int, float]:
        """
        Return (effective_method, kp, kd_bar, kd_fish, deadzone_ref, spam_pulse_ms, ab_boost).
        """
        raw_method = self.params.tracking_method.strip().lower()
        if bar_width > 4.0 and track_width > 20.0:
            ratio = max(0.01, min(0.75, bar_width / track_width))
            self._bar_samples += 1
            if self._ema_bar_ratio is None:
                self._ema_bar_ratio = ratio
            else:
                # Adapt faster downward so shrinking rods (Castbound, Ruinous Oath, Blade of Glorp,
                # Silly Fun Happy Bossfight) tighten gains immediately before the fish can slip out.
                if self._bar_samples <= 5:
                    a = 0.48
                elif ratio < self._ema_bar_ratio:
                    a = 0.35
                else:
                    a = 0.14
                self._ema_bar_ratio = a * ratio + (1.0 - a) * self._ema_bar_ratio

        if raw_method != "auto":
            self._effective_method = raw_method
            kp = self.params.kp
            kd_bar = self.params.kd_bar
            kd_fish = self.params.kd_fish
            dz = self.params.deadzone_px
            ab_boost = self.params.ankle_breaker_boost
            if perfect_catch_mode:
                dz *= 0.60
                kd_bar *= 1.15
                kd_fish *= 1.18
            return (
                raw_method,
                kp,
                kd_bar,
                kd_fish,
                dz,
                self.params.spam_pulse_ms,
                ab_boost,
            )

        r = self._ema_bar_ratio if self._ema_bar_ratio is not None else 0.20
        pct = int(round(r * 100.0))

        if perfect_catch_mode:
            # Castbound / Ruinous Oath / Fabulous / Fangsplitter: never let fish touch bar edge
            # while bar dynamically shrinks (e.g. 44% -> 15%). Avoid PWM hover jitter.
            if r < 0.21:
                self._effective_method = "predict"
                self._detected_rod_label = f"Perfect Catch · Tight ({pct}% · Predict)"
                return ("predict", 1.72, 0.30, 0.16, 1.1, 26, 1.65)
            self._effective_method = "hybrid"
            self._detected_rod_label = f"Perfect Catch ({pct}% · Hybrid)"
            return ("hybrid", 1.48, 0.29, 0.13, 1.5, 30, 1.55)

        if r < 0.145:
            # Narrow / Low-Control rod (Tryhard, Dusk Wire, No-Life, 1% Bossfight) -> aggressive Predict
            self._effective_method = "predict"
            self._detected_rod_label = f"Auto · Narrow Rod ({pct}% · Predict)"
            return ("predict", 1.65, 0.26, 0.14, 1.8, 28, 1.60)
        if r < 0.275:
            # Balanced / Mid-Control rod (Seraphic, RotD, Sovereign, Trident) -> smooth Hybrid
            t = (r - 0.145) / (0.275 - 0.145)
            kp = 1.44 - 0.24 * t
            kd_bar = 0.25 + 0.02 * t
            kd_fish = 0.11 - 0.04 * t
            dz = 2.4 + 1.8 * t
            ab_boost = 1.52 - 0.12 * t
            self._effective_method = "hybrid"
            self._detected_rod_label = f"Auto · Balanced Rod ({pct}% · Hybrid)"
            return ("hybrid", kp, kd_bar, kd_fish, dz, 36, ab_boost)

        # Wide / High-Control or Custom-Skin wide rod (Black Fairy, Heaven's, Onirifalx) -> zero-overshoot Spam
        self._effective_method = "spam"
        self._detected_rod_label = f"Auto · Wide Rod ({pct}% · Spam)"
        return ("spam", 1.15, 0.28, 0.07, 4.8, 32, 1.35)

    def update(
        self,
        fish_x: Optional[float],
        bar_x: Optional[float],
        roi_width: float,
        dt: float,
        bar_width: float = 0.0,
        auto_invert_detect: bool = True,
        perfect_catch_mode: bool = False,
    ) -> ControlDecision:
        """Compute whether LMB should be held down for the current frame."""
        dt = max(1e-4, min(dt, 0.25))
        roi_width = max(40.0, float(roi_width))
        scale = self.REF_WIDTH / roi_width  # Normalize any resolution (720p..4K) to 600px reference
        alpha = max(0.05, min(1.0, self.params.velocity_alpha))
        occluded = False

        method, kp, kd_bar, kd_fish, base_dz, spam_ms, ab_boost = self._resolve_auto_tuning(
            bar_width, roi_width, perfect_catch_mode=perfect_catch_mode
        )
        cur_ratio = self._ema_bar_ratio or (bar_width / roi_width if bar_width > 0 else 0.0)

        # Single-frame outlier / particle-flash glitch rejection once tracking is established
        if fish_x is not None and self._prev_fish_x is not None and self._fish_samples >= 3 and dt < 0.05:
            jump_frac = abs(fish_x - self._prev_fish_x) / roi_width
            if jump_frac > 0.22:
                if (
                    self._pending_fish_jump is not None
                    and abs(fish_x - self._pending_fish_jump) / roi_width <= 0.12
                ):
                    self._pending_fish_jump = None  # Confirmed real move
                else:
                    self._pending_fish_jump = fish_x
                    fish_x = None  # Treat single-frame spike as momentary occlusion
            else:
                self._pending_fish_jump = None
        elif fish_x is None:
            self._pending_fish_jump = None
        if fish_x is not None:
            self._fish_samples += 1

        # Handle temporary fish occlusion by coasting with damped last velocity
        if fish_x is None:
            occluded = True
            self._occlusion_elapsed_ms += dt * 1000.0
            if (
                self._prev_fish_x is not None
                and self._occlusion_elapsed_ms <= self.params.occlusion_hold_ms
            ):
                self._fish_vel *= 0.85
                fish_x = max(
                    0.0, min(roi_width, self._prev_fish_x + (self._fish_vel / scale) * dt)
                )
            else:
                sent = self._record_sent_hold(self._apply_invert(self._mouse_down))
                return ControlDecision(
                    hold_left_mouse=sent,
                    signal=0.0,
                    error_px=0.0,
                    fish_vel=self._fish_vel,
                    bar_vel=self._bar_vel,
                    occluded=True,
                    effective_method=method,
                    detected_rod_label=self._detected_rod_label,
                    bar_ratio=cur_ratio,
                    auto_inverted=self._auto_inverted,
                )
        else:
            self._occlusion_elapsed_ms = 0.0
            if self._prev_fish_x is not None:
                raw_fv = ((fish_x - self._prev_fish_x) * scale) / dt
                raw_fv = max(-self.MAX_VEL_REF, min(self.MAX_VEL_REF, raw_fv))
                self._fish_vel = alpha * raw_fv + (1.0 - alpha) * self._fish_vel
            self._prev_fish_x = fish_x

        if bar_x is None:
            if self._prev_bar_x is not None:
                bar_x = max(0.0, min(roi_width, self._prev_bar_x + (self._bar_vel / scale) * dt))
            else:
                sent = self._record_sent_hold(self._apply_invert(self._mouse_down))
                return ControlDecision(
                    hold_left_mouse=sent,
                    signal=0.0,
                    error_px=0.0,
                    fish_vel=self._fish_vel,
                    bar_vel=self._bar_vel,
                    occluded=True,
                    effective_method=method,
                    detected_rod_label=self._detected_rod_label,
                    bar_ratio=cur_ratio,
                    auto_inverted=self._auto_inverted,
                )
        else:
            prev_bx = self._prev_bar_x
            prev_bv = self._bar_vel
            if prev_bx is not None:
                raw_bv = ((bar_x - prev_bx) * scale) / dt
                raw_bv = max(-self.MAX_VEL_REF, min(self.MAX_VEL_REF, raw_bv))
                self._bar_vel = alpha * raw_bv + (1.0 - alpha) * self._bar_vel
                if auto_invert_detect and not occluded:
                    self._update_inversion_detector(
                        bar_x=bar_x,
                        prev_bar_x=prev_bx,
                        prev_bar_vel=prev_bv,
                        bar_width=bar_width,
                        roi_width=roi_width,
                        dt=dt,
                    )
            self._prev_bar_x = bar_x

        # Dash-aware edge clamping: clamp to wall unless fish is already darting away from that wall
        edge_margin = max(roi_width * self.params.edge_clamp_ratio, bar_width * 0.25)
        if fish_x <= edge_margin and self._fish_vel <= 75.0:
            self._mouse_down = False
            sent = self._record_sent_hold(self._apply_invert(False))
            return ControlDecision(
                hold_left_mouse=sent,
                signal=-999.0,
                error_px=fish_x - bar_x,
                fish_vel=self._fish_vel,
                bar_vel=self._bar_vel,
                clamped_edge="left",
                occluded=occluded,
                effective_method=method,
                detected_rod_label=self._detected_rod_label,
                bar_ratio=cur_ratio,
                auto_inverted=self._auto_inverted,
            )
        if fish_x >= roi_width - edge_margin and self._fish_vel >= -75.0:
            self._mouse_down = True
            sent = self._record_sent_hold(self._apply_invert(True))
            return ControlDecision(
                hold_left_mouse=sent,
                signal=999.0,
                error_px=fish_x - bar_x,
                fish_vel=self._fish_vel,
                bar_vel=self._bar_vel,
                clamped_edge="right",
                occluded=occluded,
                effective_method=method,
                detected_rod_label=self._detected_rod_label,
                bar_ratio=cur_ratio,
                auto_inverted=self._auto_inverted,
            )

        error_px = fish_x - bar_x
        error_ref = error_px * scale

        # Predictive PD signal with ankle-breaker reversal detection
        lead_gain = kd_fish
        fish_dir = 1 if self._fish_vel > 40.0 else (-1 if self._fish_vel < -40.0 else 0)
        if (
            fish_dir != 0
            and self._prev_fish_dir != 0
            and fish_dir != self._prev_fish_dir
            and abs(self._fish_vel) >= self.params.ankle_breaker_vel
        ):
            lead_gain *= ab_boost
        if fish_dir != 0:
            self._prev_fish_dir = fish_dir

        rel_vel = self._fish_vel - self._bar_vel
        # Full relative-velocity damping in ALL modes (eliminates wide-bar overshoot/bounce)
        signal = (
            (kp * error_ref)
            + (kd_bar * rel_vel)
            + (lead_gain * self._fish_vel)
        )

        # Effective deadzone in reference coordinates
        dz = base_dz
        if (
            self.params.tracking_method.strip().lower() != "auto"
            and self.params.adaptive_bar_scaling
            and bar_width > 12.0
        ):
            bar_ratio = bar_width / roi_width
            dz *= max(0.55, min(1.65, bar_ratio / 0.18))

        # Magnet-lock deadzone behavior:
        #   - If bar is still moving fast through center, actively brake against bar velocity!
        #   - Once slowed down inside deadzone in Spam/Hybrid, run signal-biased proportional PWM hover
        #     so asymmetric gravity never causes slow drift or oscillation.
        pwm_period = max(0.048, (spam_ms * 1.8) / 1000.0)
        if (
            method in ("spam", "hybrid")
            and not perfect_catch_mode
            and abs(error_ref) <= dz
            and abs(self._fish_vel) < 120.0
        ):
            if abs(self._bar_vel) >= 160.0:
                self._mouse_down = self._bar_vel < 0.0
            else:
                self._spam_timer_s = (self._spam_timer_s + dt) % pwm_period
                # Smoothly bias duty cycle around 50% using PD signal (starts neutral-off on entry)
                duty = max(0.25, min(0.70, 0.50 + signal * 0.03))
                self._mouse_down = self._spam_timer_s >= (pwm_period * (1.0 - duty))
        else:
            hyst = self.params.hysteresis_px * (0.6 if perfect_catch_mode else 1.0)
            if self._mouse_down:
                if signal < -(dz - hyst):
                    self._mouse_down = False
            else:
                if signal > (dz + hyst):
                    self._mouse_down = True

        sent = self._record_sent_hold(self._apply_invert(self._mouse_down))
        return ControlDecision(
            hold_left_mouse=sent,
            signal=signal,
            error_px=error_px,
            fish_vel=self._fish_vel,
            bar_vel=self._bar_vel,
            clamped_edge=None,
            occluded=occluded,
            effective_method=method,
            detected_rod_label=self._detected_rod_label,
            bar_ratio=cur_ratio,
            auto_inverted=self._auto_inverted,
        )

