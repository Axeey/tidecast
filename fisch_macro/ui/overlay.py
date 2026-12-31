"""Compact floating click-through in-game HUD card for tidecast. (Windows 10/11)."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from typing import Optional
from PIL import ImageTk

from .. import __version__
from ..config import MacroConfig, Rect
from ..engine import MacroState, TelemetrySnapshot
from .icons import render_brand_mark

BG_HUD = "#0B0C0F"
BG_PILL = "#131419"
BORDER_HUD = "#22242C"
DIVIDER_HUD = "#1A1B21"
ACCENT = "#A78BFA"
ACCENT_FILL = "#2B2245"
TEXT = "#F4F5F7"
MUTED = "#7E8391"
DIM = "#585D6B"


def _apply_windows_click_through(win: tk.Toplevel) -> None:
    """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE so clicks pass through."""
    if sys.platform != "win32":
        return
    try:
        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
        if not hwnd:
            hwnd = win.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    except Exception:
        pass


def _rounded_rect(
    c: tk.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r: float = 6.0,
    fill: str = "",
    outline: str = "",
    width: int = 1,
) -> int:
    """Draw a smooth rounded rectangle on a Tkinter Canvas."""
    r = max(0.0, min(r, (x1 - x0) * 0.5, (y1 - y0) * 0.5))
    pts = [
        x0 + r, y0,
        x1 - r, y0,
        x1, y0,
        x1, y0 + r,
        x1, y1 - r,
        x1, y1,
        x1 - r, y1,
        x0 + r, y1,
        x0, y1,
        x0, y1 - r,
        x0, y0 + r,
        x0, y0,
    ]
    return c.create_polygon(pts, smooth=True, splinesteps=12, fill=fill, outline=outline, width=width)


def draw_hud_card(
    canvas: tk.Canvas,
    snap: TelemetrySnapshot,
    config: MacroConfig,
    logo_photo: Optional[ImageTk.PhotoImage],
    width: int = 276,
    height: int = 320,
) -> None:
    """Render the compact tidecast. floating HUD card onto any Tkinter Canvas."""
    c = canvas
    c.delete("all")

    # Outer dark matte card + hairline border + subtle violet top highlight bar
    c.create_rectangle(0, 0, width - 1, height - 1, fill=BG_HUD, outline=BORDER_HUD, width=1)
    c.create_line(1, 1, width - 1, 1, fill="#4E3F80", width=2)

    # Header bar
    if logo_photo is not None:
        c.create_image(14, 14, anchor="nw", image=logo_photo)
    c.create_text(38, 23, anchor="w", text="tidecast.", fill=TEXT, font=("Segoe UI", 11, "bold"))
    c.create_text(118, 24, anchor="w", text=f"v{__version__}", fill="#7D8294", font=("Consolas", 8, "bold"))
    det = snap.detection
    if det and det.active:
        conn_txt, conn_col, badge_fill, badge_bd = "● LOCKED", "#4ADE80", "#11241B", "#23523B"
    elif snap.running or snap.window_rect:
        conn_txt, conn_col, badge_fill, badge_bd = "● ACTIVE" if snap.running else "● READY", ACCENT, "#191529", "#3B2F63"
    else:
        conn_txt, conn_col, badge_fill, badge_bd = "● STANDBY", MUTED, "#13141A", "#22242E"
    _rounded_rect(c, width - 86, 13, width - 13, 33, r=7, fill=badge_fill, outline=badge_bd, width=1)
    c.create_text(width - 49, 23, anchor="center", text=conn_txt, fill=conn_col, font=("Segoe UI", 7, "bold"))
    c.create_line(14, 43, width - 14, 43, fill=DIVIDER_HUD)

    # State title + right percentage/metric
    state_label = snap.state.value.replace("_", " ").title()
    c.create_text(14, 62, anchor="w", text=state_label, fill=TEXT, font=("Segoe UI", 15, "bold"))
    if snap.state == MacroState.REELING and snap.progress_pct is not None:
        prog_int = int(round(max(0.0, min(1.0, snap.progress_pct)) * 100.0))
        right_stat = f"PROG {prog_int}%"
        right_col = "#4ADE80" if prog_int >= 45 else ("#FBBF24" if prog_int >= 22 else "#FB7185")
        c.create_text(width - 14, 62, anchor="e", text=right_stat, fill=right_col, font=("Segoe UI", 11, "bold"))
    else:
        right_stat = f"{snap.success_rate:.0f}%" if snap.attempts > 0 else f"{snap.fps:0.0f} fps"
        c.create_text(width - 14, 62, anchor="e", text=right_stat, fill=ACCENT, font=("Segoe UI", 14, "bold"))

    if snap.test_banner:
        action_sub = snap.test_banner[:38]
    elif snap.state == MacroState.REELING:
        if snap.special_status:
            action_sub = snap.special_status[:36]
        else:
            inp_lbl = "Space" if config.pd.reel_input.strip().lower() == "space" else "M1"
            holding_now = snap.decision.hold_mouse if snap.decision is not None else snap.mouse_down
            action_sub = f"Reeling · holding {inp_lbl}" if holding_now else f"Reeling · releasing {inp_lbl}"
    elif snap.state == MacroState.SHAKING:
        method_tag = snap.shake_method or "Vision"
        if method_tag == "UI Nav":
            action_sub = "UI Navigation keyboard backup"
        elif snap.shake_blocked > 0:
            action_sub = f"Vision click · {snap.shake_blocked} static filtered"
        else:
            action_sub = "Vision click · scanning Shake ROI"
    else:
        action_sub = snap.last_event[:36]
    sub_col = (
        "#38BDF8"
        if snap.test_banner
        else (
            "#F59E0B"
            if (snap.decision and snap.decision.auto_inverted)
            else (ACCENT if (snap.state == MacroState.REELING and snap.special_status) else MUTED)
        )
    )
    c.create_text(14, 82, anchor="w", text=action_sub, fill=sub_col, font=("Segoe UI", 8, "bold" if sub_col != MUTED else "normal"))

    # Mini tracking rail (rounded well, mapped 1:1 to true detected track_left..track_right)
    rx0, ry0, rx1, ry1 = 14, 97, width - 14, 117
    rw = rx1 - rx0
    on_fish = bool(
        det
        and det.active
        and det.bar_left is not None
        and det.bar_right is not None
        and det.fish_x is not None
        and det.bar_left <= det.fish_x <= det.bar_right
    )
    rail_outline = (
        "#38BDF8"
        if snap.test_banner
        else ("#2A6046" if on_fish else ("#3F3466" if (det and det.active) else "#232531"))
    )
    _rounded_rect(c, rx0, ry0, rx1, ry1, r=6, fill="#12131A", outline=rail_outline, width=1)

    reel_rect = snap.reel_rect
    if snap.test_banner and not (det and det.active and snap.state == MacroState.REELING):
        c.create_text(
            (rx0 + rx1) / 2.0,
            (ry0 + ry1) / 2.0,
            anchor="center",
            text=f"●  {snap.test_banner[:30]}",
            fill="#38BDF8",
            font=("Segoe UI", 8, "bold"),
        )
    elif det and det.active and reel_rect and reel_rect.width > 0:
        if det.track_left is not None and det.track_width > 20.0:
            t_off = det.track_left
            t_w = det.track_width
        else:
            t_off = 0.0
            t_w = float(reel_rect.width)
        scale = rw / max(1.0, t_w)
        if det.bar_left is not None and det.bar_right is not None:
            bx0 = max(rx0 + 2, min(rx1 - 6, rx0 + (det.bar_left - t_off) * scale))
            bx1 = max(bx0 + 6, min(rx1 - 2, rx0 + (det.bar_right - t_off) * scale))
            _rounded_rect(
                c,
                bx0,
                ry0 + 2,
                bx1,
                ry1 - 2,
                r=4,
                fill="#193326" if on_fish else ACCENT_FILL,
                outline="#4ADE80" if on_fish else ACCENT,
                width=1,
            )
        if det.fish_x is not None:
            fx = max(rx0 + 4, min(rx1 - 4, rx0 + (det.fish_x - t_off) * scale))
            c.create_rectangle(fx - 1.5, ry0 + 3, fx + 1.5, ry1 - 3, fill="#FFFFFF", outline="")
    elif snap.state == MacroState.REELING and snap.special_status:
        c.create_text(
            (rx0 + rx1) / 2.0,
            (ry0 + ry1) / 2.0,
            anchor="center",
            text=f"●  {snap.special_status[:28]}",
            fill="#4ADE80",
            font=("Segoe UI", 8, "bold"),
        )
    elif snap.state == MacroState.SHAKING:
        shake_rail_txt = (
            f"●  {snap.shake_clicks} Shake hit" + ("" if snap.shake_clicks == 1 else "s")
            if snap.shake_clicks > 0
            else (
                "●  UI Navigation active"
                if snap.shake_method == "UI Nav"
                else "●  Waiting for Shake button…"
            )
        )
        c.create_text(
            (rx0 + rx1) / 2.0,
            (ry0 + ry1) / 2.0,
            anchor="center",
            text=shake_rail_txt,
            fill=ACCENT,
            font=("Segoe UI", 8, "bold"),
        )
    else:
        mid = (rx0 + rx1) / 2
        _rounded_rect(c, mid - 24, ry0 + 2, mid + 24, ry1 - 2, r=4, fill="#1B1926", outline="#322B4B", width=1)
        c.create_rectangle(mid - 1.5, ry0 + 4, mid + 1.5, ry1 - 4, fill=DIM, outline="")

    # Compact live catch-progress strip right below the tracking rail when detected
    if snap.state == MacroState.REELING and snap.progress_pct is not None:
        prog_clamped = max(0.0, min(1.0, float(snap.progress_pct)))
        py0, py1 = ry1 + 3, ry1 + 7
        c.create_rectangle(rx0, py0, rx1, py1, fill="#151722", outline="")
        fill_w = max(2.0, rw * prog_clamped) if prog_clamped > 0.0 else 0.0
        if fill_w > 0.0:
            p_col = "#4ADE80" if prog_clamped >= 0.45 else ("#FBBF24" if prog_clamped >= 0.22 else "#FB7185")
            c.create_rectangle(rx0, py0, rx0 + fill_w, py1, fill=p_col, outline="")

    # Row 1: SESSION TIME / AQUARIUM / AUTO SELL
    total_s = int(snap.uptime_s)
    hh, rem = divmod(total_s, 3600)
    mm, ss = divmod(rem, 60)
    uptime_str = f"{hh:02d}:{mm:02d}:{ss:02d}"
    u = config.utilities
    aq_str = f"/{u.aquarium_every_n_catches}c" if u.auto_aquarium_enabled else "Off"
    sell_str = f"/{u.auto_sell_every_n_catches}c" if u.auto_sell_enabled else "Off"

    cols = [14, 118, 198]
    for cx, title, val in [
        (cols[0], "SESSION TIME", uptime_str),
        (cols[1], "AQUARIUM", aq_str),
        (cols[2], "AUTO SELL", sell_str),
    ]:
        c.create_text(cx, 134, anchor="w", text=title, fill=DIM, font=("Segoe UI", 7, "bold"))
        c.create_text(cx, 151, anchor="w", text=val, fill=TEXT, font=("Segoe UI", 11, "bold"))

    c.create_line(14, 168, width - 14, 168, fill=DIVIDER_HUD)

    # Row 2: CAUGHT / LOST / SUCCESS
    finished = snap.catches + snap.lost
    rate_str = f"{snap.success_rate:.1f}%" if finished > 0 else "—"
    for cx, val, lbl in [
        (cols[0], str(snap.catches), "CAUGHT"),
        (cols[1], str(snap.lost), "LOST"),
        (cols[2], rate_str, "SUCCESS"),
    ]:
        c.create_text(cx, 185, anchor="w", text=val, fill=TEXT, font=("Segoe UI", 13, "bold"))
        c.create_text(cx, 202, anchor="w", text=lbl, fill=DIM, font=("Segoe UI", 7, "bold"))

    c.create_line(14, 216, width - 14, 216, fill=DIVIDER_HUD)

    # Profile / Auto-Detected Rod line
    c.create_text(14, 231, anchor="w", text="ROD", fill=DIM, font=("Segoe UI", 7, "bold"))
    if config.special_rods.rod_mode != "Auto":
        rod_display = config.special_rods.rod_mode
    elif config.pd.tracking_method.lower() == "auto" and snap.detected_rod:
        rod_display = snap.detected_rod.removeprefix("Auto · ")
    else:
        rod_display = config.active_profile
    if len(rod_display) > 27:
        rod_display = rod_display[:26].rstrip() + "…"
    c.create_text(48, 231, anchor="w", text=rod_display, fill=TEXT, font=("Segoe UI", 9, "bold"))

    # 2x2 Rounded Mini Status Pills with indicator dots
    eff_track = config.pd.tracking_method
    if config.special_rods.rod_mode != "Auto":
        eff_track = config.special_rods.rod_mode
    elif eff_track.lower() == "auto" and snap.decision and snap.decision.effective_method:
        eff_track = f"Auto · {snap.decision.effective_method.title()}"
    pills = [
        ("Aquarium On" if u.auto_aquarium_enabled else "Aquarium Off", u.auto_aquarium_enabled),
        ("Totem On" if u.auto_totem_enabled else "Totem Off", u.auto_totem_enabled),
        ("Sovereign On" if u.sovereign_enabled else "Sovereign Off", u.sovereign_enabled),
        (eff_track, True),
    ]
    pw = (width - 28 - 8) // 2
    ph = 26
    for idx, (ptxt, active) in enumerate(pills):
        col_i = idx % 2
        row_i = idx // 2
        px0 = 14 + col_i * (pw + 8)
        py0 = 247 + row_i * (ph + 6)
        _rounded_rect(
            c,
            px0,
            py0,
            px0 + pw,
            py0 + ph,
            r=7,
            fill="#171423" if active else BG_PILL,
            outline="#3B2F63" if active else "#1E2028",
            width=1,
        )
        dot_y = py0 + ph / 2.0
        c.create_oval(
            px0 + 8,
            dot_y - 3.0,
            px0 + 14,
            dot_y + 3.0,
            fill=ACCENT if active else "#454957",
            outline="",
        )
        c.create_text(
            px0 + 20,
            dot_y,
            anchor="w",
            text=ptxt[:16],
            fill=TEXT if active else MUTED,
            font=("Segoe UI", 8, "bold"),
        )


class LiveDebugOverlay:
    """
    Compact click-through topmost floating HUD positioned in any corner of the Roblox window.
    Supports configurable corner placement and opacity (50%–100%).
    """

    HUD_W = 276
    HUD_H = 320
    MARGIN = 18

    def __init__(self, parent: tk.Misc) -> None:
        self._parent = parent
        self._win: Optional[tk.Toplevel] = None
        self._canvas: Optional[tk.Canvas] = None
        self._logo_photo: Optional[ImageTk.PhotoImage] = None
        self._visible: bool = False
        self._last_geom: Optional[tuple[int, int]] = None
        self._last_alpha: Optional[float] = None

    @property
    def visible(self) -> bool:
        return self._visible

    def show(self) -> None:
        if self._win is None:
            self._create_window()
        self._visible = True
        if self._win is not None:
            self._win.deiconify()
            _apply_windows_click_through(self._win)

    def hide(self) -> None:
        self._visible = False
        if self._win is not None:
            self._win.withdraw()

    def toggle(self) -> bool:
        if self._visible:
            self.hide()
        else:
            self.show()
        return self._visible

    def destroy(self) -> None:
        self._visible = False
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None
            self._canvas = None

    def _create_window(self) -> None:
        win = tk.Toplevel(self._parent)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=BG_HUD)

        canvas = tk.Canvas(
            win,
            width=self.HUD_W,
            height=self.HUD_H,
            bg=BG_HUD,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill="both", expand=True)
        self._logo_photo = ImageTk.PhotoImage(render_brand_mark(18, BG_HUD, ACCENT))
        self._win = win
        self._canvas = canvas
        _apply_windows_click_through(win)

    def render(self, snap: TelemetrySnapshot, config: MacroConfig, fallback_rect: Rect) -> None:
        if not self._visible or self._win is None or self._canvas is None:
            return

        win_rect = snap.window_rect or fallback_rect
        pos = config.overlay.position
        if pos == "top_left":
            x = win_rect.left + self.MARGIN
            y = win_rect.top + self.MARGIN
        elif pos == "bottom_left":
            x = win_rect.left + self.MARGIN
            y = win_rect.bottom - self.HUD_H - self.MARGIN
        elif pos == "bottom_right":
            x = win_rect.right - self.HUD_W - self.MARGIN
            y = win_rect.bottom - self.HUD_H - self.MARGIN
        else:  # top_right
            x = win_rect.right - self.HUD_W - self.MARGIN
            y = win_rect.top + self.MARGIN

        if self._last_geom != (x, y):
            self._win.geometry(f"{self.HUD_W}x{self.HUD_H}+{x}+{y}")
            self._last_geom = (x, y)

        alpha = max(0.45, min(1.0, config.overlay.opacity / 100.0))
        if self._last_alpha != alpha:
            try:
                self._win.attributes("-alpha", alpha)
            except Exception:
                pass
            self._last_alpha = alpha

        draw_hud_card(self._canvas, snap, config, self._logo_photo, self.HUD_W, self.HUD_H)
