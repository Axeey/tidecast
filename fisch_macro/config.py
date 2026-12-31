"""Configuration models and JSON persistence for ReelPilot Vision Macro."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Tuple


@dataclass
class Rect:
    """Absolute screen-space rectangle in physical pixels."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def to_mss(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": max(1, int(self.width)),
            "height": max(1, int(self.height)),
        }


@dataclass
class RelativeROI:
    """
    Region of interest stored as fractions [0.0, 1.0] of the target window.
    Keeps calibration consistent across 1080p, 1440p, and windowed sizes.
    """

    x: float
    y: float
    w: float
    h: float

    def to_rect(self, window: Rect) -> Rect:
        left = int(round(window.left + self.x * window.width))
        top = int(round(window.top + self.y * window.height))
        width = max(4, int(round(self.w * window.width)))
        height = max(4, int(round(self.h * window.height)))
        return Rect(left=left, top=top, width=width, height=height)

    @classmethod
    def from_rect(cls, rect: Rect, window: Rect) -> "RelativeROI":
        win_w = max(1, window.width)
        win_h = max(1, window.height)
        x = max(0.0, min(1.0, (rect.left - window.left) / win_w))
        y = max(0.0, min(1.0, (rect.top - window.top) / win_h))
        w = max(0.005, min(1.0 - x, rect.width / win_w))
        h = max(0.005, min(1.0 - y, rect.height / win_h))
        return cls(x=round(x, 5), y=round(y, 5), w=round(w, 5), h=round(h, 5))


@dataclass
class ColorSpec:
    """RGB color target with per-channel tolerance."""

    r: int
    g: int
    b: int
    tolerance: int = 20

    @property
    def rgb(self) -> Tuple[int, int, int]:
        return (self.r, self.g, self.b)

    @property
    def bgr(self) -> Tuple[int, int, int]:
        return (self.b, self.g, self.r)

    @property
    def hex(self) -> str:
        return f"#{self.r:02X}{self.g:02X}{self.b:02X}"

    @classmethod
    def from_hex(cls, hex_str: str, tolerance: int = 20) -> "ColorSpec":
        cleaned = hex_str.strip().lstrip("#")
        if len(cleaned) != 6:
            raise ValueError(f"Invalid hex color: {hex_str}")
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return cls(r=r, g=g, b=b, tolerance=tolerance)


@dataclass
class PDParams:
    """Parameters for the adaptive predictive PD / Auto / Hybrid / Spam reeling controller."""

    tracking_method: str = "Auto"  # "Auto", "Hybrid", "Predict", or "Spam"
    kp: float = 1.25
    kd_bar: float = 0.24
    kd_fish: float = 0.08
    deadzone_px: float = 3.5
    hysteresis_px: float = 1.5
    velocity_alpha: float = 0.45
    edge_clamp_ratio: float = 0.065
    ankle_breaker_vel: float = 380.0
    ankle_breaker_boost: float = 1.45
    occlusion_hold_ms: int = 180
    spam_pulse_ms: int = 38
    adaptive_bar_scaling: bool = True
    invert_direction: bool = False
    reel_input: str = "Mouse"  # "Mouse" (LMB) or "Space" (leaves LMB free for Lullaby/click triggers)


@dataclass
class CastParams:
    """Casting stage settings."""

    hold_ms: int = 700
    jitter_ms: int = 25
    post_cast_delay_ms: int = 650
    use_visual_meter: bool = False
    meter_release_ratio: float = 0.92


@dataclass
class ShakeParams:
    """Shake stage settings."""

    mode: str = "auto"  # "auto" (visual click + nav fallback), "navigation", or "click"
    ui_nav_key: str = "\\"
    nav_delay_ms: int = 95
    click_delay_ms: int = 95
    timeout_s: float = 14.0
    min_blob_pixels: int = 18


@dataclass
class UtilityParams:
    """External UI/input automation helpers (pure screen click/key sequences — no memory access)."""

    auto_equip_rod: bool = False
    rod_slot_key: str = "1"
    auto_camera_setup: bool = False
    camera_zoom_steps: int = 6
    anti_afk_enabled: bool = True
    anti_afk_interval_min: int = 12
    corner_failsafe_enabled: bool = True

    # Multi-Totem scheduler: comma-separated "slot:minutes" pairs, e.g. "2:15,3:20" (empty uses slot+interval above)
    auto_totem_enabled: bool = False
    totem_slot_key: str = "2"
    totem_interval_min: int = 15
    totem_schedule: str = ""

    # Auto Aquarium (opens aquarium & deposits/feeds every N catches using calibrated click point)
    auto_aquarium_enabled: bool = False
    aquarium_every_n_catches: int = 20
    aquarium_open_key: str = "e"
    aquarium_click_x: float = 0.500
    aquarium_click_y: float = 0.720

    # Sovereign Recharge (equips/triggers recharge sequence on timer)
    sovereign_enabled: bool = False
    sovereign_interval_min: int = 10
    sovereign_slot_key: str = "3"
    sovereign_hold_ms: int = 850

    # Automatic Sell (Sell Anywhere: opens inventory/menu and clicks calibrated Sell All point)
    auto_sell_enabled: bool = False
    auto_sell_every_n_catches: int = 30
    sell_open_key: str = "g"
    sell_click_x: float = 0.500
    sell_click_y: float = 0.650

    # Auto Appraise (interacts with appraiser NPC & clicks confirm point every N catches)
    auto_appraise_enabled: bool = False
    appraise_every_n_catches: int = 10
    appraise_interact_key: str = "e"
    appraise_click_x: float = 0.500
    appraise_click_y: float = 0.680

    # Private Server Auto-Reconnect (launches Roblox server URL if window closes > reconnect_after_s)
    private_server_url: str = ""
    reconnect_after_s: int = 30

    # Auto-detect Fisch progress bar below the reel bar to separate real catches from escaped fish
    progress_catch_verify: bool = True

    recovery_after_timeouts: int = 3


@dataclass
class WebhookParams:
    """Optional Discord webhook telemetry settings."""

    enabled: bool = False
    url: str = ""
    notify_every_n_catches: int = 25
    notify_on_timeout_alert: bool = True
    notify_on_start_stop: bool = False


@dataclass
class OverlayParams:
    """In-game floating HUD appearance and placement."""

    enabled: bool = True
    refresh_fps: int = 60  # 30, 60, or 120
    position: str = "top_right"  # top_left, top_right, bottom_left, bottom_right
    opacity: int = 90  # 50..100


@dataclass
class TimingParams:
    """Loop cadence and failsafe timeouts."""

    reel_fps: int = 120
    bar_appear_confirm_frames: int = 2
    bar_lost_timeout_ms: int = 650
    reel_timeout_s: float = 45.0
    cooldown_ms: int = 1100


@dataclass
class HotkeyParams:
    """Global hotkey bindings."""

    toggle_start: str = "f3"
    toggle_pause: str = "f4"
    emergency_stop: str = "f9"
    toggle_overlay: str = "f2"


@dataclass
class UpdateParams:
    """Auto-updater source and startup behavior."""

    source: str = "Axeey/tidecast"  # GitHub "owner/repo" OR direct HTTPS manifest JSON URL
    auto_check_on_startup: bool = True
    auto_install: bool = False
    last_checked_iso: str = ""


@dataclass
class VisionColors:
    """Calibrated RGB colors for minigame and shake UI elements."""

    fish_marker: ColorSpec = field(
        default_factory=lambda: ColorSpec(r=67, g=75, b=91, tolerance=22)
    )
    catch_bar: ColorSpec = field(
        default_factory=lambda: ColorSpec(r=242, g=242, b=242, tolerance=24)
    )
    bar_track: ColorSpec = field(
        default_factory=lambda: ColorSpec(r=42, g=48, b=62, tolerance=26)
    )
    shake_button: ColorSpec = field(
        default_factory=lambda: ColorSpec(r=255, g=255, b=255, tolerance=16)
    )
    cast_meter_fill: ColorSpec = field(
        default_factory=lambda: ColorSpec(r=115, g=225, b=95, tolerance=35)
    )


SPECIAL_ROD_MODES: tuple[str, ...] = (
    "Auto",
    "Lullaby",
    "Castbound / Oath",
    "Tranquility",
    "Black Fairy",
    "Record Breaker",
    "Oppressor",
    "Noiseform",
    "Pinion / Nevermoor",
    "Remembrance",
    "D.R.E.D.",
    "Stellarwave",
    "MiguRod",
    "Dreambreaker",
    "Charge / Active",
    "Silly Fun Happy",
)

RHYTHM_KEY_PRESETS: dict[str, str] = {
    "D F J K (Default)": "d,f,j,k",
    "A S D F": "a,s,d,f",
    "Q W O P": "q,w,o,p",
    "Z X , .": "z,x,,,.",
    "Arrow Keys": "left,down,up,right",
}


def is_safe_roblox_server_url(url: str) -> bool:
    """Validate that an auto-reconnect URL only targets official Roblox web/client schemes."""
    s = str(url or "").strip()
    lo = s.lower()
    return (
        lo.startswith("https://www.roblox.com/")
        or lo.startswith("https://web.roblox.com/")
        or lo.startswith("roblox://")
    )


@dataclass
class CustomActionTrigger:
    """User-defined Spot + Color action trigger (fires a key or M1 click once per color appearance)."""

    name: str = ""
    key: str = ""  # Any key (e.g. "e", "f", "shift", "space") or "click"
    x: float = -1.0  # Normalized window X [0.0..1.0], <0 means unset
    y: float = -1.0  # Normalized window Y [0.0..1.0], <0 means unset
    r: int = 255
    g: int = 255
    b: int = 255
    tolerance: int = 28
    has_color: bool = False

    @property
    def configured(self) -> bool:
        return (
            bool(self.key.strip())
            and 0.0 <= self.x <= 1.0
            and 0.0 <= self.y <= 1.0
            and self.has_color
        )

    @property
    def color_spec(self) -> ColorSpec:
        return ColorSpec(r=self.r, g=self.g, b=self.b, tolerance=self.tolerance)

    @property
    def hex(self) -> str:
        return f"#{self.r:02X}{self.g:02X}{self.b:02X}"


@dataclass
class SpecialRodParams:
    """Configuration for Fisch special rod minigames (100% external screen-vision + SendInput)."""

    rod_mode: str = "Auto"  # One of SPECIAL_ROD_MODES
    special_action_key: str = "shift"  # "shift", "f", "ctrl", "alt", "space", or "right_click"
    auto_invert_detect: bool = True  # Auto-detect Dreambreaker & inverted-input phases
    auto_rhythm_detect: bool = True  # Auto-detect Tranquility Rod 4-lane rhythm game in Auto mode
    auto_qte_assist: bool = True  # Auto-hit center-timing QTEs (Black Fairy / MiguRod) in Auto mode
    lullaby_strict_zero_miss: bool = True  # Never initiate M1 press off-beat on Lullaby Metronome
    lullaby_auto_tap_beats: bool = True  # Tap fresh metronome beats for buff & progress gain
    rhythm_keys: str = "d,f,j,k"  # 4-lane keyboard bindings left -> right
    rhythm_upscroll: bool = False  # False = Downscroll (default), True = Upscroll
    rhythm_lead_ms: int = 38  # Lead time before receptor center for 4-lane rhythm taps
    charge_release_interval_ms: int = 1650  # Release pulse interval for Maelstrom / Lemonade
    active_ability_interval_ms: int = 2400  # Ability trigger cadence for xorcist / Dutchman's Rod
    custom_triggers: list[CustomActionTrigger] = field(
        default_factory=lambda: [CustomActionTrigger() for _ in range(4)]
    )


@dataclass
class MacroConfig:
    """Top-level macro configuration saved to config.json."""

    active_profile: str = "Auto-Detect Rod"
    tracking_style: str = "Auto"  # Auto, Hybrid, Predict, Spam
    session_mode: str = "Fully active"  # "Fully active" or "Reel only"
    window_title: str = "Roblox"
    require_window_focus: bool = True
    show_overlay: bool = True

    reel_roi: RelativeROI = field(
        default_factory=lambda: RelativeROI(x=0.140, y=0.720, w=0.720, h=0.200)
    )
    shake_roi: RelativeROI = field(
        default_factory=lambda: RelativeROI(x=0.060, y=0.120, w=0.880, h=0.720)
    )
    cast_roi: RelativeROI = field(
        default_factory=lambda: RelativeROI(x=0.530, y=0.350, w=0.050, h=0.300)
    )
    rhythm_roi: RelativeROI = field(
        default_factory=lambda: RelativeROI(x=0.280, y=0.100, w=0.440, h=0.780)
    )

    colors: VisionColors = field(default_factory=VisionColors)
    pd: PDParams = field(default_factory=PDParams)
    cast: CastParams = field(default_factory=CastParams)
    shake: ShakeParams = field(default_factory=ShakeParams)
    special_rods: SpecialRodParams = field(default_factory=SpecialRodParams)
    utilities: UtilityParams = field(default_factory=UtilityParams)
    webhook: WebhookParams = field(default_factory=WebhookParams)
    overlay: OverlayParams = field(default_factory=OverlayParams)
    timing: TimingParams = field(default_factory=TimingParams)
    hotkeys: HotkeyParams = field(default_factory=HotkeyParams)
    updates: UpdateParams = field(default_factory=UpdateParams)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MacroConfig":
        defaults = cls()

        def _roi(key: str, default: RelativeROI) -> RelativeROI:
            raw = data.get(key)
            if isinstance(raw, dict):
                return RelativeROI(
                    x=float(raw.get("x", default.x)),
                    y=float(raw.get("y", default.y)),
                    w=float(raw.get("w", default.w)),
                    h=float(raw.get("h", default.h)),
                )
            return default

        def _color(raw_colors: dict[str, Any], key: str, default: ColorSpec) -> ColorSpec:
            raw = raw_colors.get(key)
            if isinstance(raw, dict):
                return ColorSpec(
                    r=int(raw.get("r", default.r)),
                    g=int(raw.get("g", default.g)),
                    b=int(raw.get("b", default.b)),
                    tolerance=int(raw.get("tolerance", default.tolerance)),
                )
            return default

        raw_colors = data.get("colors", {}) if isinstance(data.get("colors"), dict) else {}
        colors = VisionColors(
            fish_marker=_color(raw_colors, "fish_marker", defaults.colors.fish_marker),
            catch_bar=_color(raw_colors, "catch_bar", defaults.colors.catch_bar),
            bar_track=_color(raw_colors, "bar_track", defaults.colors.bar_track),
            shake_button=_color(raw_colors, "shake_button", defaults.colors.shake_button),
            cast_meter_fill=_color(raw_colors, "cast_meter_fill", defaults.colors.cast_meter_fill),
        )

        def _sub(dc_cls, key: str, default_obj):
            raw = data.get(key)
            if not isinstance(raw, dict):
                return default_obj
            merged = asdict(default_obj)
            for k in merged:
                if k in raw:
                    merged[k] = raw[k]
            return dc_cls(**merged)

        updates = _sub(UpdateParams, "updates", defaults.updates)
        if not str(updates.source or "").strip():
            updates.source = defaults.updates.source

        shake_roi = _roi("shake_roi", defaults.shake_roi)
        # Auto-migrate exact legacy narrow default shake_roi (v2.2.0/v2.2.1) -> wider v2.2.2+ ROI
        if (
            abs(shake_roi.x - 0.14) < 1e-4
            and abs(shake_roi.y - 0.18) < 1e-4
            and abs(shake_roi.w - 0.72) < 1e-4
            and abs(shake_roi.h - 0.60) < 1e-4
        ):
            shake_roi = defaults.shake_roi

        raw_sr = data.get("special_rods")
        if isinstance(raw_sr, dict):
            sr_merged = asdict(defaults.special_rods)
            for k in sr_merged:
                if k in raw_sr and k != "custom_triggers":
                    sr_merged[k] = raw_sr[k]
            raw_trigs = raw_sr.get("custom_triggers")
            parsed_trigs: list[CustomActionTrigger] = []
            if isinstance(raw_trigs, list):
                for item in raw_trigs[:4]:
                    if isinstance(item, dict):
                        parsed_trigs.append(
                            CustomActionTrigger(
                                name=str(item.get("name", "")),
                                key=str(item.get("key", "")),
                                x=float(item.get("x", -1.0)),
                                y=float(item.get("y", -1.0)),
                                r=int(item.get("r", 255)),
                                g=int(item.get("g", 255)),
                                b=int(item.get("b", 255)),
                                tolerance=int(item.get("tolerance", 28)),
                                has_color=bool(item.get("has_color", False)),
                            )
                        )
            while len(parsed_trigs) < 4:
                parsed_trigs.append(CustomActionTrigger())
            sr_merged["custom_triggers"] = parsed_trigs
            special_rods = SpecialRodParams(**sr_merged)
        else:
            special_rods = defaults.special_rods

        if special_rods.rod_mode not in SPECIAL_ROD_MODES:
            special_rods.rod_mode = "Auto"

        pd_params = _sub(PDParams, "pd", defaults.pd)
        pd_params.reel_input = (
            "Space" if str(pd_params.reel_input).strip().lower() == "space" else "Mouse"
        )

        return cls(
            active_profile=str(data.get("active_profile", defaults.active_profile)),
            tracking_style=str(data.get("tracking_style", defaults.tracking_style)),
            session_mode=str(data.get("session_mode", defaults.session_mode)),
            window_title=str(data.get("window_title", defaults.window_title)),
            require_window_focus=bool(
                data.get("require_window_focus", defaults.require_window_focus)
            ),
            show_overlay=bool(data.get("show_overlay", defaults.show_overlay)),
            reel_roi=_roi("reel_roi", defaults.reel_roi),
            shake_roi=shake_roi,
            cast_roi=_roi("cast_roi", defaults.cast_roi),
            rhythm_roi=_roi("rhythm_roi", defaults.rhythm_roi),
            colors=colors,
            pd=pd_params,
            cast=_sub(CastParams, "cast", defaults.cast),
            shake=_sub(ShakeParams, "shake", defaults.shake),
            special_rods=special_rods,
            utilities=_sub(UtilityParams, "utilities", defaults.utilities),
            webhook=_sub(WebhookParams, "webhook", defaults.webhook),
            overlay=_sub(OverlayParams, "overlay", defaults.overlay),
            timing=_sub(TimingParams, "timing", defaults.timing),
            hotkeys=_sub(HotkeyParams, "hotkeys", defaults.hotkeys),
            updates=updates,
        )


def load_config(path: str | Path = "config.json") -> MacroConfig:
    """Load config from JSON file, falling back to clean defaults if missing or corrupted."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        cfg = MacroConfig()
        save_config(cfg, cfg_path)
        return cfg
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("Config root is not a JSON object")
        return MacroConfig.from_dict(data)
    except Exception:
        try:
            bak = cfg_path.with_suffix(".json.bak")
            cfg_path.replace(bak)
        except Exception:
            pass
        cfg = MacroConfig()
        save_config(cfg, cfg_path)
        return cfg


def save_config(config: MacroConfig, path: str | Path = "config.json") -> None:
    """Persist configuration as pretty-printed JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2)
