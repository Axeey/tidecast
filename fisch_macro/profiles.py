"""Built-in Fisch rod presets (classic + all special rod minigames) and custom JSON profile management."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .config import SPECIAL_ROD_MODES, CastParams, MacroConfig, PDParams, ShakeParams


@dataclass
class RodProfile:
    """A saved rod tuning profile (PD gains, tracking method, cast timing, shake behavior, special rod mode)."""

    name: str
    description: str
    builtin: bool
    pd: PDParams
    cast: CastParams
    shake: ShakeParams
    special_rod_mode: Optional[str] = None

    def apply_to(self, config: MacroConfig) -> None:
        prev_reel_input = config.pd.reel_input
        config.active_profile = self.name
        config.tracking_style = self.pd.tracking_method
        config.pd = PDParams(**asdict(self.pd))
        if self.builtin and self.pd.reel_input == "Mouse" and prev_reel_input in ("Mouse", "Space"):
            config.pd.reel_input = prev_reel_input
        config.cast = CastParams(**asdict(self.cast))
        config.shake = ShakeParams(**asdict(self.shake))
        if self.special_rod_mode and self.special_rod_mode in SPECIAL_ROD_MODES:
            config.special_rods.rod_mode = self.special_rod_mode
        else:
            config.special_rods.rod_mode = "Auto"


def _auto_pd(**overrides) -> PDParams:
    base = dict(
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
    )
    base.update(overrides)
    return PDParams(**base)


BUILTIN_PROFILES: Dict[str, RodProfile] = {
    "Auto-Detect Rod": RodProfile(
        name="Auto-Detect Rod",
        description="Works with all 292 rods — auto-detects bar width, Tranquility 4K rhythm, Dreambreaker inversion & QTEs.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=700, jitter_ms=25, post_cast_delay_ms=700),
        shake=ShakeParams(mode="auto", nav_delay_ms=95, click_delay_ms=95),
        special_rod_mode="Auto",
    ),
    "Lullaby Rod (Metronome)": RodProfile(
        name="Lullaby Rod (Metronome)",
        description="Zero-miss metronome M1 gate: only starts clicks on white beat blocks & taps fresh beats for buffs.",
        builtin=True,
        pd=_auto_pd(deadzone_px=4.2),
        cast=CastParams(hold_ms=650, jitter_ms=22, post_cast_delay_ms=750),
        shake=ShakeParams(mode="auto", nav_delay_ms=90, click_delay_ms=92),
        special_rod_mode="Lullaby",
    ),
    "Castbound / Ruinous Oath": RodProfile(
        name="Castbound / Ruinous Oath",
        description="Strict Perfect-Catch lock with fast shrinking-bar adaptation (44% -> 15%) for maximum slashes.",
        builtin=True,
        pd=_auto_pd(deadzone_px=1.5, kd_bar=0.28, kd_fish=0.13),
        cast=CastParams(hold_ms=620, jitter_ms=20, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=85, click_delay_ms=90),
        special_rod_mode="Castbound / Oath",
    ),
    "Tranquility Rod (4K Rhythm)": RodProfile(
        name="Tranquility Rod (4K Rhythm)",
        description="120Hz+ 4-lane vertical rhythm solver supporting chords, Slash/Freeze notes, holds & Upscroll.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Tranquility",
    ),
    "Black Fairy (Soul Judgement)": RodProfile(
        name="Black Fairy (Soul Judgement)",
        description="Guitar-bar vision tracker + Soul Judgement center-timing knife QTE auto-trigger (+55% & stun).",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=660, jitter_ms=22, post_cast_delay_ms=540),
        shake=ShakeParams(mode="auto", nav_delay_ms=90, click_delay_ms=92),
        special_rod_mode="Black Fairy",
    ),
    "Dreambreaker (Auto-Invert)": RodProfile(
        name="Dreambreaker (Auto-Invert)",
        description="Closed-loop physics auto-inversion detects the 40% inverted phase in ~65ms and flips M1 seamlessly.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Dreambreaker",
    ),
    "Oppressor (Projectile Parry)": RodProfile(
        name="Oppressor (Projectile Parry)",
        description="Steers onto glowing projectile landing zones and fires Special Action Key for both parries & bounces.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=620, jitter_ms=22, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Oppressor",
    ),
    "Noiseform (3-Zone Beam)": RodProfile(
        name="Noiseform (3-Zone Beam)",
        description="Tracks temporal warning flashes across the 3 track zones and intercepts the beam (+20% progress).",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=620, jitter_ms=22, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Noiseform",
    ),
    "Record Breaker (Vinyl QTE)": RodProfile(
        name="Record Breaker (Vinyl QTE)",
        description="Polar ring tracker aligns spinning vinyl needle to target notch for Crit! Flowstate & +15% progress.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=620, jitter_ms=22, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Record Breaker",
    ),
    "Pinion's Aria / Nevermoor": RodProfile(
        name="Pinion's Aria / Nevermoor",
        description="Intercepts falling music notes, icicles, and harpoon markers above the track while keeping fish locked.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=620, jitter_ms=22, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Pinion / Nevermoor",
    ),
    "Remembrance (White vs Dark)": RodProfile(
        name="Remembrance (White vs Dark)",
        description="Tracks white fish for speed & progress while shifting bar away from the chasing dark fish.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Remembrance",
    ),
    "D.R.E.D. (Dual Fish Lock)": RodProfile(
        name="D.R.E.D. (Dual Fish Lock)",
        description="Centers bar between both entangled fish when within reach for 1.2x progress & OVERDRIVE.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="D.R.E.D.",
    ),
    "Stellarwave Melody (Zodiac)": RodProfile(
        name="Stellarwave Melody (Zodiac)",
        description="Live template-matches the active Zodiac prompt icon and quick-clicks the matching sign on the bar.",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Stellarwave",
    ),
    "MiguRod (Slash + Counter)": RodProfile(
        name="MiguRod (Slash + Counter)",
        description="Dodges Chimera's Wrath '!' slash marks and nails Retaliatory Counterattack QTEs (+20% progress).",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=620, jitter_ms=22, post_cast_delay_ms=480),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="MiguRod",
    ),
    "Maelstrom / Lemonade / xorcist": RodProfile(
        name="Maelstrom / Lemonade / xorcist",
        description="Timed charge-release pulses (Maelstrom / Lemonade) + Special Action cadence (xorcist / Dutchman).",
        builtin=True,
        pd=_auto_pd(),
        cast=CastParams(hold_ms=640, jitter_ms=22, post_cast_delay_ms=500),
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=90),
        special_rod_mode="Charge / Active",
    ),
    "Silly Fun Happy (Bossfight)": RodProfile(
        name="Silly Fun Happy (Bossfight)",
        description="Full-ROI unlocked vertical tracking + 1% ultra-narrow Predict gains for erratic moving boss bars.",
        builtin=True,
        pd=_auto_pd(kp=1.70, kd_bar=0.28, kd_fish=0.15, deadzone_px=1.4),
        cast=CastParams(hold_ms=600, jitter_ms=20, post_cast_delay_ms=450),
        shake=ShakeParams(mode="auto", nav_delay_ms=85, click_delay_ms=88),
        special_rod_mode="Silly Fun Happy",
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
        shake=ShakeParams(mode="auto", nav_delay_ms=90, click_delay_ms=95),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=75, click_delay_ms=85),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=80, click_delay_ms=88),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=88, click_delay_ms=95),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=78, click_delay_ms=88),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=82, click_delay_ms=90),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=85, click_delay_ms=92),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=75, click_delay_ms=85),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=80, click_delay_ms=88),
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
        shake=ShakeParams(mode="auto", nav_delay_ms=65, click_delay_ms=80),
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
                    srm = data.get("special_rod_mode")
                    if srm not in SPECIAL_ROD_MODES:
                        srm = None
                    prof = RodProfile(
                        name=str(data["name"]),
                        description=str(data.get("description", "Custom saved rod profile.")),
                        builtin=False,
                        pd=PDParams(**{k: v for k, v in data.get("pd", {}).items() if k in asdict(PDParams())}),
                        cast=CastParams(**{k: v for k, v in data.get("cast", {}).items() if k in asdict(CastParams())}),
                        shake=ShakeParams(**{k: v for k, v in data.get("shake", {}).items() if k in asdict(ShakeParams())}),
                        special_rod_mode=srm,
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
            special_rod_mode=config.special_rods.rod_mode,
        )
        payload = {
            "name": prof.name,
            "description": prof.description,
            "pd": asdict(prof.pd),
            "cast": asdict(prof.cast),
            "shake": asdict(prof.shake),
            "special_rod_mode": prof.special_rod_mode,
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
