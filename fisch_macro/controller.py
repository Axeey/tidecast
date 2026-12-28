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


class PredictivePDController:
    """
    Controls left-mouse hold/release to keep the catch bar magnetically locked onto the fish.

    Key features:
      - Automatic Rod Control Detection ("Auto" mode): measures real-time `bar_width / track_width`
        on every catch and dynamically picks the ideal tracking mode (Predict / Hybrid / Spam)
        and PD gains for narrow, balanced, or high-control/custom-skinned rods automatically.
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

    @property
    def detected_rod_label(self) -> str:
        return self._detected_rod_label

    @property
    def effective_method(self) -> str:
        return self._effective_method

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

    def _apply_invert(self, hold: bool) -> bool:
        return (not hold) if self.params.invert_direction else hold

    def _resolve_auto_tuning(
        self,
        bar_width: float,
        track_width: float,
    ) -> tuple[str, float, float, float, float, int, float]:
        """
        Return (effective_method, kp, kd_bar, kd_fish, deadzone_ref, spam_pulse_ms, ab_boost).
        """
        raw_method = self.params.tracking_method.strip().lower()
        if bar_width > 6.0 and track_width > 20.0:
            ratio = max(0.04, min(0.75, bar_width / track_width))
            self._bar_samples += 1
            if self._ema_bar_ratio is None:
                self._ema_bar_ratio = ratio
            else:
                a = 0.45 if self._bar_samples <= 5 else 0.12
                self._ema_bar_ratio = a * ratio + (1.0 - a) * self._ema_bar_ratio

        if raw_method != "auto":
            self._effective_method = raw_method
            return (
                raw_method,
                self.params.kp,
                self.params.kd_bar,
                self.params.kd_fish,
                self.params.deadzone_px,
                self.params.spam_pulse_ms,
                self.params.ankle_breaker_boost,
            )

        r = self._ema_bar_ratio if self._ema_bar_ratio is not None else 0.20
        pct = int(round(r * 100.0))
        if r < 0.145:
            # Narrow / Low-Control rod (Tryhard, Dusk Wire, No-Life) -> aggressive Predict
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
    ) -> ControlDecision:
        """Compute whether LMB should be held down for the current frame."""
        dt = max(1e-4, min(dt, 0.25))
        roi_width = max(40.0, float(roi_width))
        scale = self.REF_WIDTH / roi_width  # Normalize any resolution (720p..4K) to 600px reference
        alpha = max(0.05, min(1.0, self.params.velocity_alpha))
        occluded = False

        method, kp, kd_bar, kd_fish, base_dz, spam_ms, ab_boost = self._resolve_auto_tuning(
            bar_width, roi_width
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
                return ControlDecision(
                    hold_left_mouse=self._apply_invert(self._mouse_down),
                    signal=0.0,
                    error_px=0.0,
                    fish_vel=self._fish_vel,
                    bar_vel=self._bar_vel,
                    occluded=True,
                    effective_method=method,
                    detected_rod_label=self._detected_rod_label,
                    bar_ratio=cur_ratio,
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
                return ControlDecision(
                    hold_left_mouse=self._apply_invert(self._mouse_down),
                    signal=0.0,
                    error_px=0.0,
                    fish_vel=self._fish_vel,
                    bar_vel=self._bar_vel,
                    occluded=True,
                    effective_method=method,
                    detected_rod_label=self._detected_rod_label,
                    bar_ratio=cur_ratio,
                )
        else:
            if self._prev_bar_x is not None:
                raw_bv = ((bar_x - self._prev_bar_x) * scale) / dt
                raw_bv = max(-self.MAX_VEL_REF, min(self.MAX_VEL_REF, raw_bv))
                self._bar_vel = alpha * raw_bv + (1.0 - alpha) * self._bar_vel
            self._prev_bar_x = bar_x

        # Dash-aware edge clamping: clamp to wall unless fish is already darting away from that wall
        edge_margin = max(roi_width * self.params.edge_clamp_ratio, bar_width * 0.25)
        if fish_x <= edge_margin and self._fish_vel <= 75.0:
            self._mouse_down = False
            return ControlDecision(
                hold_left_mouse=self._apply_invert(False),
                signal=-999.0,
                error_px=fish_x - bar_x,
                fish_vel=self._fish_vel,
                bar_vel=self._bar_vel,
                clamped_edge="left",
                occluded=occluded,
                effective_method=method,
                detected_rod_label=self._detected_rod_label,
                bar_ratio=cur_ratio,
            )
        if fish_x >= roi_width - edge_margin and self._fish_vel >= -75.0:
            self._mouse_down = True
            return ControlDecision(
                hold_left_mouse=self._apply_invert(True),
                signal=999.0,
                error_px=fish_x - bar_x,
                fish_vel=self._fish_vel,
                bar_vel=self._bar_vel,
                clamped_edge="right",
                occluded=occluded,
                effective_method=method,
                detected_rod_label=self._detected_rod_label,
                bar_ratio=cur_ratio,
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
        if method in ("spam", "hybrid") and abs(error_ref) <= dz and abs(self._fish_vel) < 120.0:
            if abs(self._bar_vel) >= 160.0:
                self._mouse_down = self._bar_vel < 0.0
            else:
                self._spam_timer_s = (self._spam_timer_s + dt) % pwm_period
                # Smoothly bias duty cycle around 50% using PD signal (starts neutral-off on entry)
                duty = max(0.25, min(0.70, 0.50 + signal * 0.03))
                self._mouse_down = self._spam_timer_s >= (pwm_period * (1.0 - duty))
        else:
            hyst = self.params.hysteresis_px
            if self._mouse_down:
                if signal < -(dz - hyst):
                    self._mouse_down = False
            else:
                if signal > (dz + hyst):
                    self._mouse_down = True

        return ControlDecision(
            hold_left_mouse=self._apply_invert(self._mouse_down),
            signal=signal,
            error_px=error_px,
            fish_vel=self._fish_vel,
            bar_vel=self._bar_vel,
            clamped_edge=None,
            occluded=occluded,
            effective_method=method,
            detected_rod_label=self._detected_rod_label,
            bar_ratio=cur_ratio,
        )
