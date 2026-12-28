"""10 built-in Fisch rod presets (Predict / Spam / Hybrid) and custom JSON profile management."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

from .config import CastParams, MacroConfig, PDParams, ShakeParams


@dataclass
class RodProfile:
    """A saved rod tuning profile (PD gains, tracking method, cast timing, shake behavior)."""

    name: str
    description: str
    builtin: bool
    pd: PDParams
    cast: CastParams
    shake: ShakeParams

    def apply_to(self, config: MacroConfig) -> None:
        config.active_profile = self.name
        config.tracking_style = self.pd.tracking_method
        config.pd = PDParams(**asdict(self.pd))
        config.cast = CastParams(**asdict(self.cast))
        config.shake = ShakeParams(**asdict(self.shake))


BUILTIN_PROFILES: Dict[str, RodProfile] = {
    "Auto-Detect Rod": RodProfile(
        name="Auto-Detect Rod",
        description="Automatically detects your rod bar width & enchants on every bite and picks Predict, Hybrid, or Spam live.",
        builtin=True,
        pd=PDParams(
            tracking_method="Auto",
            kp=1.25,
            kd_bar=0.24,
            kd_fish=0.08,
            deadzone_px=3.5,
            hysteresis_px=1.5,
            velocity_alpha=0.45,
            edge_clamp_ratio=0.065,
            ankle_breaker_vel=380.0,
            ankle_breaker_boost=1.45,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=700, jitter_ms=25, post_cast_delay_ms=650),
        shake=ShakeParams(mode="auto", nav_delay_ms=95, click_delay_ms=120),
    ),
    "Balanced (All-Rounder)": RodProfile(
        name="Balanced (All-Rounder)",
        description="Hybrid predictive + hover tracking tuned for general mid-to-endgame rods.",
        builtin=True,
        pd=PDParams(
            tracking_method="Hybrid",
            kp=1.25,
            kd_bar=0.24,
            kd_fish=0.08,
            deadzone_px=3.5,
            hysteresis_px=1.5,
            velocity_alpha=0.45,
            edge_clamp_ratio=0.065,
            ankle_breaker_vel=380.0,
            ankle_breaker_boost=1.45,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=580, jitter_ms=25, post_cast_delay_ms=420),
        shake=ShakeParams(mode="navigation", nav_delay_ms=90, click_delay_ms=120),
    ),
    "Tryhard Rod (Predict)": RodProfile(
        name="Tryhard Rod (Predict)",
        description="High-speed Predict mode with strong velocity lead for ultra-narrow control bars.",
        builtin=True,
        pd=PDParams(
            tracking_method="Predict",
            kp=1.68,
            kd_bar=0.26,
            kd_fish=0.15,
            deadzone_px=1.5,
            hysteresis_px=0.8,
            velocity_alpha=0.58,
            edge_clamp_ratio=0.080,
            ankle_breaker_vel=290.0,
            ankle_breaker_boost=1.70,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=600, jitter_ms=18, post_cast_delay_ms=380),
        shake=ShakeParams(mode="navigation", nav_delay_ms=75, click_delay_ms=105),
    ),
    "Dusk Wire Rod (Predict)": RodProfile(
        name="Dusk Wire Rod (Predict)",
        description="Aggressive predictive lead tuned for low-control fast-dash catches.",
        builtin=True,
        pd=PDParams(
            tracking_method="Predict",
            kp=1.58,
            kd_bar=0.25,
            kd_fish=0.14,
            deadzone_px=2.0,
            hysteresis_px=1.0,
            velocity_alpha=0.55,
            edge_clamp_ratio=0.075,
            ankle_breaker_vel=310.0,
            ankle_breaker_boost=1.65,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=590, jitter_ms=20, post_cast_delay_ms=390),
        shake=ShakeParams(mode="navigation", nav_delay_ms=80, click_delay_ms=110),
    ),
    "Heaven's Rod (Spam)": RodProfile(
        name="Heaven's Rod (Spam)",
        description="Calm Spam hover pulsing tuned for wide high-control catch bars.",
        builtin=True,
        pd=PDParams(
            tracking_method="Spam",
            kp=1.05,
            kd_bar=0.28,
            kd_fish=0.05,
            deadzone_px=5.5,
            hysteresis_px=2.0,
            velocity_alpha=0.38,
            edge_clamp_ratio=0.060,
            spam_pulse_ms=42,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=550, jitter_ms=25, post_cast_delay_ms=430),
        shake=ShakeParams(mode="navigation", nav_delay_ms=88, click_delay_ms=120),
    ),
    "Onirifalx (Spam / High-Control)": RodProfile(
        name="Onirifalx (Spam / High-Control)",
        description="Crisp micro-pulse Spam stabilization for high-control endgame rods.",
        builtin=True,
        pd=PDParams(
            tracking_method="Spam",
            kp=1.12,
            kd_bar=0.26,
            kd_fish=0.06,
            deadzone_px=5.0,
            hysteresis_px=1.8,
            velocity_alpha=0.40,
            edge_clamp_ratio=0.062,
            spam_pulse_ms=34,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=520, jitter_ms=20, post_cast_delay_ms=380),
        shake=ShakeParams(mode="navigation", nav_delay_ms=78, click_delay_ms=110),
    ),
    "Seraphic Rod (Hybrid)": RodProfile(
        name="Seraphic Rod (Hybrid)",
        description="Smooth Hybrid tracking combining fast catch-up with zero-overshoot hovering.",
        builtin=True,
        pd=PDParams(
            tracking_method="Hybrid",
            kp=1.18,
            kd_bar=0.27,
            kd_fish=0.07,
            deadzone_px=4.5,
            hysteresis_px=1.6,
            velocity_alpha=0.42,
            edge_clamp_ratio=0.065,
            spam_pulse_ms=38,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=540, jitter_ms=22, post_cast_delay_ms=400),
        shake=ShakeParams(mode="navigation", nav_delay_ms=82, click_delay_ms=115),
    ),
    "Rod of the Depths (Hybrid)": RodProfile(
        name="Rod of the Depths (Hybrid)",
        description="Balanced Hybrid profile tuned for consistent AFK farming with RotD.",
        builtin=True,
        pd=PDParams(
            tracking_method="Hybrid",
            kp=1.22,
            kd_bar=0.25,
            kd_fish=0.08,
            deadzone_px=4.0,
            hysteresis_px=1.5,
            velocity_alpha=0.44,
            edge_clamp_ratio=0.065,
            spam_pulse_ms=38,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=560, jitter_ms=25, post_cast_delay_ms=410),
        shake=ShakeParams(mode="navigation", nav_delay_ms=85, click_delay_ms=118),
    ),
    "No-Life Rod (Predict)": RodProfile(
        name="No-Life Rod (Predict)",
        description="Snappy Predict tracking with quick reversal boost for Mythic & Exotic catches.",
        builtin=True,
        pd=PDParams(
            tracking_method="Predict",
            kp=1.42,
            kd_bar=0.24,
            kd_fish=0.11,
            deadzone_px=2.8,
            hysteresis_px=1.2,
            velocity_alpha=0.50,
            edge_clamp_ratio=0.070,
            ankle_breaker_vel=340.0,
            ankle_breaker_boost=1.55,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=510, jitter_ms=20, post_cast_delay_ms=360),
        shake=ShakeParams(mode="navigation", nav_delay_ms=75, click_delay_ms=105),
    ),
    "Sovereign Rod (Hybrid)": RodProfile(
        name="Sovereign Rod (Hybrid)",
        description="Hybrid tracking paired cleanly with Sovereign Recharge in the Extra tab.",
        builtin=True,
        pd=PDParams(
            tracking_method="Hybrid",
            kp=1.32,
            kd_bar=0.25,
            kd_fish=0.09,
            deadzone_px=3.5,
            hysteresis_px=1.4,
            velocity_alpha=0.46,
            edge_clamp_ratio=0.068,
            spam_pulse_ms=36,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=540, jitter_ms=20, post_cast_delay_ms=380),
        shake=ShakeParams(mode="navigation", nav_delay_ms=80, click_delay_ms=110),
    ),
    "Polaris / Fast-Cast AFK": RodProfile(
        name="Polaris / Fast-Cast AFK",
        description="Rapid cast + ultra-fast shake cadence for maximum catches/hour overnight.",
        builtin=True,
        pd=PDParams(
            tracking_method="Hybrid",
            kp=1.35,
            kd_bar=0.24,
            kd_fish=0.10,
            deadzone_px=3.2,
            hysteresis_px=1.3,
            velocity_alpha=0.48,
            edge_clamp_ratio=0.068,
            spam_pulse_ms=34,
            adaptive_bar_scaling=True,
        ),
        cast=CastParams(hold_ms=420, jitter_ms=18, post_cast_delay_ms=290),
        shake=ShakeParams(mode="navigation", nav_delay_ms=65, click_delay_ms=95),
    ),
}


class ProfileManager:
    """Loads built-in presets and persists user custom rod profiles under `profiles/`."""

    def __init__(self, profiles_dir: str | Path = "profiles") -> None:
        self._dir = Path(profiles_dir)

    @staticmethod
    def _slug(name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
        return clean or "custom_rod"

    def list_profiles(self) -> List[RodProfile]:
        result: Dict[str, RodProfile] = dict(BUILTIN_PROFILES)
        if self._dir.exists():
            for path in sorted(self._dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    prof = RodProfile(
                        name=str(data["name"]),
                        description=str(data.get("description", "Custom saved rod profile.")),
                        builtin=False,
                        pd=PDParams(**{k: v for k, v in data.get("pd", {}).items() if k in asdict(PDParams())}),
                        cast=CastParams(**{k: v for k, v in data.get("cast", {}).items() if k in asdict(CastParams())}),
                        shake=ShakeParams(**{k: v for k, v in data.get("shake", {}).items() if k in asdict(ShakeParams())}),
                    )
                    result[prof.name] = prof
                except Exception:
                    continue
        return list(result.values())

    def get(self, name: str) -> RodProfile | None:
        for prof in self.list_profiles():
            if prof.name == name:
                return prof
        return None

    def save_from_config(self, name: str, description: str, config: MacroConfig) -> RodProfile:
        self._dir.mkdir(parents=True, exist_ok=True)
        prof = RodProfile(
            name=name.strip(),
            description=description.strip() or "Custom saved rod profile.",
            builtin=False,
            pd=PDParams(**asdict(config.pd)),
            cast=CastParams(**asdict(config.cast)),
            shake=ShakeParams(**asdict(config.shake)),
        )
        payload = {
            "name": prof.name,
            "description": prof.description,
            "pd": asdict(prof.pd),
            "cast": asdict(prof.cast),
            "shake": asdict(prof.shake),
        }
        out_path = self._dir / f"{self._slug(prof.name)}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return prof

    def delete(self, name: str) -> bool:
        if name in BUILTIN_PROFILES:
            return False
        if not self._dir.exists():
            return False
        for path in self._dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("name") == name:
                    path.unlink()
                    return True
            except Exception:
                continue
        return False
