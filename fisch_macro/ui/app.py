"""tidecast. — Minimalist matte-graphite & soft-violet desktop GUI for Fisch Vision Macro."""

from __future__ import annotations

import datetime
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional
from PIL import Image, ImageTk

try:
    import customtkinter as ctk

    HAS_CTK = True
except Exception:
    ctk = None
    HAS_CTK = False

from .. import __version__
from ..capture import Capturer
from ..config import (
    RHYTHM_KEY_PRESETS,
    SPECIAL_ROD_MODES,
    ColorSpec,
    CustomActionTrigger,
    MacroConfig,
    Rect,
    RelativeROI,
    is_safe_roblox_server_url,
    save_config,
)
from ..engine import MacroEngine, MacroState, TelemetrySnapshot
from ..hotkeys import GlobalHotkeyManager
from ..input_driver import InputDriver
from ..profiles import ProfileManager, RodProfile
from ..updater import (
    UpdateInfo,
    apply_zip_update,
    check_for_updates,
    download_and_apply,
    relaunch_app,
)
from ..vision import (
    RodIdentification,
    detect_minigame_bar,
    detect_progress_bar_fill,
    detect_shake_button,
    identify_rod_from_capture,
    render_detection_diagnostic,
)
from ..webhook import DiscordWebhookNotifier
from .calibrator import ColorEyedropperOverlay, PointPickerOverlay, ROISelectorOverlay
from .icons import render_brand_mark, render_line_icon
from .overlay import LiveDebugOverlay

# --- tidecast. Matte Graphite & Soft Electric Violet Palette ---
BG_SIDEBAR = "#0A0A0D"
BG_MAIN = "#0D0E11"
BG_CARD = "#121318"
BG_SURFACE = "#181920"
BG_SURFACE_HOVER = "#20222C"
BG_WELL = "#0B0C0F"
BORDER = "#20222B"
DIVIDER = "#1A1B22"

ACCENT = "#A78BFA"          # Soft Electric Violet
ACCENT_HOVER = "#C4B5FD"    # Lavender Hover
ACCENT_TINT = "#1C182B"     # Subtle tinted active segment fill
ACCENT_BORDER = "#4E3F80"   # Subtle violet segment border
ACCENT_DARK_TXT = "#0A0A0D"

GREEN = "#4ADE80"
AMBER = "#FBBF24"
CYAN = "#38BDF8"
ROSE = "#FB7185"

TEXT = "#F4F5F7"
TEXT_SUB = "#8B90A0"
TEXT_DIM = "#5A5F6E"


class MacroApp:
    """Minimalist matte-graphite & violet desktop hub for tidecast."""

    def __init__(
        self,
        config: MacroConfig,
        config_path: Path,
        engine: MacroEngine,
        capturer: Capturer,
        input_driver: InputDriver,
        hotkeys: GlobalHotkeyManager,
        profile_manager: Optional[ProfileManager] = None,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self._app_dir = Path(__file__).resolve().parents[2]
        self.engine = engine
        self.capturer = capturer
        self.input_driver = input_driver
        self.hotkeys = hotkeys
        self.profiles = profile_manager or ProfileManager(config_path.parent / "profiles")
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._img_refs: list = []
        self._pending_update: Optional[UpdateInfo] = None
        self._update_busy: bool = False

        if HAS_CTK:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("blue")
            self.root = ctk.CTk(fg_color=BG_MAIN)
        else:
            self.root = tk.Tk()
            self.root.configure(bg=BG_MAIN)

        self.root.title(f"tidecast.  v{__version__}")
        try:
            ico_path = self._app_dir / "assets" / "tidecast.ico"
            if sys.platform == "win32":
                if not ico_path.exists():
                    ico_path.parent.mkdir(parents=True, exist_ok=True)
                    render_brand_mark(256, "#0D0E11", "#A78BFA").save(
                        ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128)]
                    )
                self.root.iconbitmap(default=str(ico_path))
        except Exception:
            pass
        self.root.geometry("980x635")
        self.root.minsize(920, 590)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.overlay = LiveDebugOverlay(self.root)
        self._pages: dict[str, tk.Misc] = {}
        self._nav_items: dict[str, tuple] = {}
        self._active_page: str = "session"

        # Dynamic widgets / state holders
        self._extra_status_vars: dict[str, tk.StringVar] = {}
        self._extra_status_lbls: dict[str, tk.Misc] = {}
        self._extra_status_pills: dict[str, tk.Misc] = {}
        self._extra_cards: dict[str, tk.Misc] = {}
        self._extra_bool_vars: dict[str, tk.BooleanVar] = {}
        self._extra_detail_frames: dict[str, tk.Misc] = {}
        self._point_vars: dict[str, tk.StringVar] = {}
        self._overlay_on_btns: dict[bool, tk.Misc] = {}
        self._overlay_fps_btns: dict[int, tk.Misc] = {}
        self._overlay_pos_btns: dict[str, tk.Misc] = {}
        self._overlay_op_btns: dict[int, tk.Misc] = {}
        self._cal_roi_vars: dict[str, tk.StringVar] = {}
        self._cal_color_swatches: dict[str, tk.Canvas] = {}
        self._cal_color_vars: dict[str, tk.StringVar] = {}
        self._pref_slider_vars: dict[str, tk.StringVar] = {}
        self._trigger_rows: list[dict] = []
        self._detect_test_busy: bool = False
        self._reel_input_var = tk.StringVar(
            value=self.config.pd.reel_input
            if self.config.pd.reel_input in ("Mouse", "Space")
            else "Mouse"
        )
        self._delay_var = tk.StringVar(value="2.5")

        self._build_layout()
        self._bind_mousewheel_scroll()
        self.select_page("session")

        if self.config.overlay.enabled:
            self.overlay.show()

        self._schedule_ui_refresh()
        self.root.after(2200, self._maybe_auto_check_updates)

    def _bind_mousewheel_scroll(self) -> None:
        """Enable smooth mouse-wheel scrolling across CTkScrollableFrame pages even over tk.Label children."""
        def _scroll(delta_units: int, event) -> None:
            w = getattr(event, "widget", None)
            if w is getattr(self, "_log_text", None):
                return
            page = self._pages.get(self._active_page)
            canvas = getattr(page, "_parent_canvas", None)
            if canvas is None:
                return
            try:
                # Only scroll if content actually exceeds visible viewport
                bbox = canvas.bbox("all")
                if bbox is not None and (bbox[3] - bbox[1]) <= canvas.winfo_height():
                    return
                canvas.yview_scroll(delta_units, "units")
            except Exception:
                pass

        self.root.bind_all("<MouseWheel>", lambda e: _scroll(-1 if e.delta > 0 else 1, e), add="+")
        self.root.bind_all("<Button-4>", lambda e: _scroll(-1, e), add="+")
        self.root.bind_all("<Button-5>", lambda e: _scroll(1, e), add="+")

    def push_log(self, message: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._log_queue.put(f"[{ts}] {message}")

    def run(self) -> None:
        self.hotkeys.start()
        hk = self.config.hotkeys
        self.push_log(
            f"tidecast. ready — {hk.toggle_start.upper()} Start · {hk.toggle_pause.upper()} Stop · "
            f"{hk.toggle_overlay.upper()} Overlay · {hk.emergency_stop.upper()} Kill"
        )
        self.root.mainloop()

    # ================================================================== Shell Layout

    def _build_layout(self) -> None:
        self.root.grid_columnconfigure(0, weight=0, minsize=184)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # ---- Narrow Left Sidebar (#0A0A0D) ----
        sidebar_wrap = tk.Frame(self.root, bg=BG_SIDEBAR, width=184)
        sidebar_wrap.grid(row=0, column=0, sticky="nsew")
        sidebar_wrap.pack_propagate(False)
        sidebar_wrap.grid_propagate(False)

        # Crisp 1px vertical divider on right edge of sidebar
        tk.Frame(sidebar_wrap, width=1, bg=DIVIDER).pack(side="right", fill="y")

        sb_inner = tk.Frame(sidebar_wrap, bg=BG_SIDEBAR)
        sb_inner.pack(side="left", fill="both", expand=True)
        self._build_sidebar(sb_inner)

        # ---- Main Content Canvas (#0D0E11) ----
        main_col = tk.Frame(self.root, bg=BG_MAIN)
        main_col.grid(row=0, column=1, sticky="nsew")
        main_col.grid_columnconfigure(0, weight=1)
        main_col.grid_rowconfigure(2, weight=1)

        # Subtle top utility strip with version pill + compact shortcut badges
        util_strip = tk.Frame(main_col, bg=BG_MAIN, height=28)
        util_strip.grid(row=0, column=0, sticky="ew", padx=24, pady=(10, 0))
        hk_top = self.config.hotkeys
        for lbl_txt, key_txt in [
            ("Kill", hk_top.emergency_stop.upper()),
            ("Overlay", hk_top.toggle_overlay.upper()),
        ]:
            chip = self._card(util_strip, bg=BG_CARD, border=BORDER, radius=6)
            chip.pack(side="right", padx=(8, 0))
            chip_in = tk.Frame(chip, bg=BG_CARD)
            chip_in.pack(padx=7, pady=2)
            tk.Label(chip_in, text=lbl_txt, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8)).pack(side="left", padx=(0, 5))
            tk.Label(chip_in, text=key_txt, bg=BG_CARD, fg=TEXT_SUB, font=("Consolas", 8, "bold")).pack(side="left")

        ver_chip = self._card(util_strip, bg=ACCENT_TINT, border=ACCENT_BORDER, radius=6)
        ver_chip.pack(side="right", padx=(0, 2))
        ver_lbl = tk.Label(
            ver_chip,
            text=f"v{__version__}",
            bg=ACCENT_TINT,
            fg=ACCENT,
            font=("Consolas", 8, "bold"),
            cursor="hand2",
        )
        ver_lbl.pack(padx=8, pady=2)
        for w in (ver_chip, ver_lbl):
            w.bind("<Button-1>", lambda _e: self.select_page("preferences"))

        # Collapsible Update Notification Banner (only shown when a newer release is found)
        self._update_banner = self._card(main_col, bg=ACCENT_TINT, border=ACCENT_BORDER, radius=8)
        ub_in = tk.Frame(self._update_banner, bg=ACCENT_TINT)
        ub_in.pack(fill="x", padx=12, pady=7)
        self._update_banner_var = tk.StringVar(value="")
        tk.Label(
            ub_in,
            textvariable=self._update_banner_var,
            bg=ACCENT_TINT,
            fg=TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self._action_btn(
            ub_in,
            "×",
            command=self._dismiss_update_banner,
            bg=ACCENT_TINT,
            hover="#29223E",
            fg=TEXT_SUB,
            border=ACCENT_TINT,
            width=26,
            height=24,
        ).pack(side="right", padx=(6, 0))
        self._banner_install_btn = self._action_btn(
            ub_in,
            "Install & Restart",
            command=self._install_pending_update,
            bg=ACCENT,
            hover=ACCENT_HOVER,
            fg=ACCENT_DARK_TXT,
            border=ACCENT,
            width=120,
            height=26,
        )
        self._banner_install_btn.pack(side="right")

        # Page container
        self._content_host = tk.Frame(main_col, bg=BG_MAIN)
        self._content_host.grid(row=2, column=0, sticky="nsew", padx=24, pady=(6, 18))
        self._content_host.grid_columnconfigure(0, weight=1)
        self._content_host.grid_rowconfigure(0, weight=1)

        self._build_session_page()
        self._build_extra_page()
        self._build_overlay_page()
        self._build_calibration_page()
        self._build_profiles_page()
        self._build_preferences_page()

    def _build_sidebar(self, parent: tk.Frame) -> None:
        # Top Brand Wordmark: [icon] tidecast.
        brand = tk.Frame(parent, bg=BG_SIDEBAR)
        brand.pack(fill="x", padx=16, pady=(20, 22))
        logo_photo = ImageTk.PhotoImage(render_brand_mark(22, BG_SIDEBAR, ACCENT))
        self._img_refs.append(logo_photo)
        tk.Label(brand, image=logo_photo, bg=BG_SIDEBAR, bd=0).pack(side="left", padx=(0, 9))
        tk.Label(
            brand, text="tidecast.", bg=BG_SIDEBAR, fg=TEXT, font=("Segoe UI", 14, "bold")
        ).pack(side="left")

        # Primary Nav Links
        nav_wrap = tk.Frame(parent, bg=BG_SIDEBAR)
        nav_wrap.pack(fill="x", padx=10)
        for key, label, icon_name in [
            ("session", "Session", "session"),
            ("extra", "Extra", "extra"),
            ("overlay", "Overlay", "overlay"),
            ("calibration", "Calibration", "calibration"),
            ("profiles", "Profiles", "profiles"),
        ]:
            self._add_nav_row(nav_wrap, key, label, icon_name)

        # Bottom Section: Preferences + Connection Status Pill
        bottom = tk.Frame(parent, bg=BG_SIDEBAR)
        bottom.pack(side="bottom", fill="x")

        tk.Frame(bottom, height=1, bg=DIVIDER).pack(fill="x", padx=14, pady=(0, 8))
        pref_wrap = tk.Frame(bottom, bg=BG_SIDEBAR)
        pref_wrap.pack(fill="x", padx=10, pady=(0, 10))
        self._add_nav_row(pref_wrap, "preferences", "Preferences", "preferences")

        pill_wrap = self._card(bottom, bg="#101117", border="#1C1E27", radius=8)
        pill_wrap.pack(fill="x", padx=12, pady=(2, 14))
        status_row = tk.Frame(pill_wrap, bg="#101117")
        status_row.pack(fill="x", padx=10, pady=7)
        self._sb_dot_cv = tk.Canvas(status_row, width=8, height=8, bg="#101117", highlightthickness=0)
        self._sb_dot_cv.pack(side="left", padx=(0, 7))
        self._sb_dot_id = self._sb_dot_cv.create_oval(1, 1, 7, 7, fill=ACCENT, outline="")
        self._sb_conn_var = tk.StringVar(value="Connected")
        self._sb_conn_lbl = tk.Label(
            status_row,
            textvariable=self._sb_conn_var,
            bg="#101117",
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
        )
        self._sb_conn_lbl.pack(side="left")
        tk.Label(
            status_row,
            text=f"v{__version__}",
            bg="#101117",
            fg=TEXT_SUB,
            font=("Consolas", 8, "bold"),
        ).pack(side="right")

    def _add_nav_row(self, parent: tk.Frame, key: str, label: str, icon_name: str) -> None:
        if HAS_CTK:
            row = ctk.CTkFrame(parent, fg_color=BG_SIDEBAR, corner_radius=8, height=36)
        else:
            row = tk.Frame(parent, bg=BG_SIDEBAR, height=36)
        row.pack(fill="x", pady=2)
        row.pack_propagate(False)

        # Crisp 3px left accent indicator bar (visible on active page)
        bar = tk.Frame(row, width=3, bg=BG_SIDEBAR)
        bar.pack(side="left", fill="y", padx=(4, 0), pady=8)

        icon_lbl = tk.Label(row, bg=BG_SIDEBAR, bd=0, cursor="hand2")
        icon_lbl.pack(side="left", padx=(8, 10))
        txt_lbl = tk.Label(
            row, text=label, bg=BG_SIDEBAR, fg=TEXT_SUB, font=("Segoe UI", 11, "bold"), anchor="w", cursor="hand2"
        )
        txt_lbl.pack(side="left", fill="x", expand=True)

        def _set_hover(hovered: bool, k=key):
            if self._active_page == k:
                return
            bg_c = "#13141B" if hovered else BG_SIDEBAR
            fg_c = TEXT if hovered else TEXT_SUB
            if HAS_CTK:
                row.configure(fg_color=bg_c)
            else:
                row.configure(bg=bg_c)
            bar.configure(bg=bg_c)
            icon_lbl.configure(bg=bg_c)
            txt_lbl.configure(bg=bg_c, fg=fg_c)

        for widget in (row, bar, icon_lbl, txt_lbl):
            widget.bind("<Button-1>", lambda _e, k=key: self.select_page(k))
            widget.bind("<Enter>", lambda _e: _set_hover(True))
            widget.bind("<Leave>", lambda _e: _set_hover(False))
            try:
                widget.configure(cursor="hand2")
            except Exception:
                pass

        self._nav_items[key] = (row, bar, icon_lbl, txt_lbl, icon_name)

    def select_page(self, key: str) -> None:
        self._active_page = key
        for k, page in self._pages.items():
            if k == key:
                page.grid(row=0, column=0, sticky="nsew")
            else:
                page.grid_forget()

        for k, (row, bar, icon_lbl, txt_lbl, icon_name) in self._nav_items.items():
            active = k == key
            row_bg = BG_SURFACE if active else BG_SIDEBAR
            icon_col = ACCENT if active else "#757A89"
            txt_col = TEXT if active else TEXT_SUB
            if HAS_CTK:
                row.configure(fg_color=row_bg)
            else:
                row.configure(bg=row_bg)
            bar.configure(bg=ACCENT if active else row_bg)
            img = ImageTk.PhotoImage(render_line_icon(icon_name, 18, icon_col, row_bg))
            self._img_refs.append(img)
            icon_lbl.configure(image=img, bg=row_bg)
            txt_lbl.configure(bg=row_bg, fg=txt_col)

    # ================================================================== Page 1: Session

    def _build_session_page(self) -> None:
        page = tk.Frame(self._content_host, bg=BG_MAIN)
        self._pages["session"] = page

        # --- Top Header Row (Session + Stop [F4] + Start fishing [F3]) ---
        hdr = tk.Frame(page, bg=BG_MAIN)
        hdr.pack(fill="x", pady=(0, 14))

        left_hdr = tk.Frame(hdr, bg=BG_MAIN)
        left_hdr.pack(side="left", fill="x", expand=True)
        tk.Label(left_hdr, text="Session", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")

        sub_row = tk.Frame(left_hdr, bg=BG_MAIN)
        sub_row.pack(anchor="w", pady=(3, 0))
        self._sess_conn_var = tk.StringVar(value="● Connected")
        self._sess_state_var = tk.StringVar(value="● Stopped")
        self._sess_mode_var = tk.StringVar(value="Casting · Automatic")
        self._sess_conn_lbl = tk.Label(
            sub_row, textvariable=self._sess_conn_var, bg=BG_MAIN, fg=ACCENT, font=("Segoe UI", 10, "bold")
        )
        self._sess_conn_lbl.pack(side="left", padx=(0, 16))
        self._sess_state_lbl = tk.Label(
            sub_row, textvariable=self._sess_state_var, bg=BG_MAIN, fg=TEXT_SUB, font=("Segoe UI", 10)
        )
        self._sess_state_lbl.pack(side="left", padx=(0, 16))
        tk.Label(
            sub_row, textvariable=self._sess_mode_var, bg=BG_MAIN, fg=TEXT_SUB, font=("Segoe UI", 10)
        ).pack(side="left")

        # Right Action Buttons
        btn_group = tk.Frame(hdr, bg=BG_MAIN)
        btn_group.pack(side="right", pady=(4, 0))

        hk = self.config.hotkeys
        self._stop_btn = self._action_btn(
            btn_group,
            f"Stop   [{hk.toggle_pause.upper()}]",
            command=self._handle_stop_btn,
            bg=BG_CARD,
            hover=BG_SURFACE,
            fg=TEXT_SUB,
            border=BORDER,
            width=108,
            height=38,
        )
        self._stop_btn.pack(side="left", padx=(0, 10))

        self._start_btn = self._action_btn(
            btn_group,
            f"Start fishing   [{hk.toggle_start.upper()}]",
            command=self._handle_start_btn,
            bg=ACCENT,
            hover=ACCENT_HOVER,
            fg=ACCENT_DARK_TXT,
            border=ACCENT,
            width=168,
            height=38,
        )
        self._start_btn.pack(side="left")

        # --- Unified 4-Column Stat Strip Card ---
        stat_card = self._card(page)
        stat_card.pack(fill="x", pady=(0, 14))
        stat_grid = tk.Frame(stat_card, bg=BG_CARD)
        stat_grid.pack(fill="x", padx=2, pady=2)

        self._stat_vars = {
            "caught": tk.StringVar(value="0"),
            "lost": tk.StringVar(value="0"),
            "rate": tk.StringVar(value="—"),
            "time": tk.StringVar(value="00:00:00"),
        }
        self._stat_sub_vars = {
            "caught": tk.StringVar(value="0.0 / hr · streak 0"),
            "lost": tk.StringVar(value="0 timeouts"),
            "rate": tk.StringVar(value="avg — reel"),
            "time": tk.StringVar(value="0 attempts"),
        }
        stat_defs = [
            ("FISH CAUGHT", "caught"),
            ("FISH LOST", "lost"),
            ("SUCCESS RATE", "rate"),
            ("SESSION TIME", "time"),
        ]
        for idx, (lbl, key) in enumerate(stat_defs):
            col_i = idx * 2
            stat_grid.grid_columnconfigure(col_i, weight=1)
            cell = tk.Frame(stat_grid, bg=BG_CARD)
            cell.grid(row=0, column=col_i, sticky="nsew", padx=16, pady=11)
            hdr_cell = tk.Frame(cell, bg=BG_CARD)
            hdr_cell.pack(fill="x")
            tk.Label(hdr_cell, text=lbl, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(side="left")
            if key == "time":
                self._reset_stats_btn = self._action_btn(
                    hdr_cell,
                    "Reset",
                    command=self._reset_session_stats,
                    bg=BG_WELL,
                    hover=BG_SURFACE,
                    fg=TEXT_DIM,
                    border=DIVIDER,
                    width=50,
                    height=20,
                )
                self._reset_stats_btn.pack(side="right")
            tk.Label(
                cell, textvariable=self._stat_vars[key], bg=BG_CARD, fg=TEXT, font=("Segoe UI", 19, "bold")
            ).pack(anchor="w", pady=(3, 0))
            tk.Label(
                cell, textvariable=self._stat_sub_vars[key], bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8)
            ).pack(anchor="w", pady=(1, 0))
            if idx < len(stat_defs) - 1:
                tk.Frame(stat_grid, width=1, bg=DIVIDER).grid(row=0, column=col_i + 1, sticky="ns", pady=8)

        # --- 2-Column Main Split: Left FISHING SETUP + Right PROFILE & SHORTCUTS ---
        split = tk.Frame(page, bg=BG_MAIN)
        split.pack(fill="both", expand=True)
        split.grid_columnconfigure(0, weight=21)
        split.grid_columnconfigure(1, weight=10)
        split.grid_rowconfigure(0, weight=1)

        # Left Card: FISHING SETUP
        setup_card = self._card(split)
        setup_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        tk.Label(
            setup_card, text="FISHING SETUP", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18, pady=(12, 6))

        # Row 1: Tracking + Smoothness slider + Tracking preset dropdown
        r1 = tk.Frame(setup_card, bg=BG_CARD)
        r1.pack(fill="x", padx=18, pady=(4, 9))
        r1_left = tk.Frame(r1, bg=BG_CARD)
        r1_left.pack(side="left", fill="x", expand=True)
        tk.Label(r1_left, text="Tracking", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")

        sm_row = tk.Frame(r1_left, bg=BG_CARD)
        sm_row.pack(anchor="w", pady=(3, 0))
        tk.Label(sm_row, text="Smoothness", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(
            side="left", padx=(0, 10)
        )
        self._smooth_var = tk.DoubleVar(value=round(self.config.pd.kp, 2))
        self._smooth_txt = tk.StringVar(value=f"{self.config.pd.kp:.2f}")
        if HAS_CTK:
            sm_slider = ctk.CTkSlider(
                sm_row,
                from_=0.50,
                to=2.50,
                number_of_steps=40,
                variable=self._smooth_var,
                width=125,
                progress_color=ACCENT,
                fg_color="#252730",
                button_color=TEXT,
                button_hover_color=ACCENT_HOVER,
                command=self._on_smooth_slide,
            )
            sm_slider.pack(side="left", padx=(0, 8))
            sm_slider.bind("<ButtonRelease-1>", lambda _e: self._save_config_quiet())
        badge = self._card(sm_row, bg=BG_WELL, radius=6)
        badge.pack(side="left")
        tk.Label(
            badge, textvariable=self._smooth_txt, bg=BG_WELL, fg=TEXT, font=("Consolas", 9, "bold")
        ).pack(padx=7, pady=2)

        self._tracking_style_var = tk.StringVar(
            value=self.config.pd.tracking_method
            if self.config.pd.tracking_method in ("Auto", "Hybrid", "Predict", "Spam")
            else "Auto"
        )
        self._dropdown(
            r1,
            ["Auto", "Hybrid", "Predict", "Spam"],
            self._tracking_style_var,
            command=self._on_tracking_style_change,
            width=185,
        ).pack(side="right", pady=(4, 0))

        self._hairline(setup_card)

        # Row 2: Special Rod Minigame selector (all 292 rods + dedicated special minigame solvers)
        self._rod_mode_var = tk.StringVar(
            value=self.config.special_rods.rod_mode
            if self.config.special_rods.rod_mode in SPECIAL_ROD_MODES
            else "Auto"
        )
        self._rod_mode_sub_var = tk.StringVar(value=self._describe_rod_mode(self._rod_mode_var.get()))
        self._setup_dropdown_row(
            setup_card,
            "Rod minigame",
            self._rod_mode_sub_var,
            list(SPECIAL_ROD_MODES),
            self._rod_mode_var,
            self._on_session_quick_change,
        )
        self._hairline(setup_card)

        # Row 3: Casting
        self._cast_mode_var = tk.StringVar(
            value="Visual Perfect" if self.config.cast.use_visual_meter else "Timed"
        )
        self._setup_dropdown_row(
            setup_card,
            "Casting",
            "Timed hold or visual power bar",
            ["Timed", "Visual Perfect"],
            self._cast_mode_var,
            self._on_session_quick_change,
        )
        self._hairline(setup_card)

        # Row 4: Shake mode
        if self.config.shake.mode == "auto":
            shake_initial = "Auto"
        elif self.config.shake.mode == "click":
            shake_initial = "Click Vision"
        else:
            shake_initial = (
                "Ultra"
                if self.config.shake.nav_delay_ms <= 70
                else ("Fast" if self.config.shake.nav_delay_ms <= 105 else "Normal")
            )
        self._shake_speed_var = tk.StringVar(value=shake_initial)
        self._shake_sub_var = tk.StringVar(value=self._describe_shake_mode(shake_initial))
        self._setup_dropdown_row(
            setup_card,
            "Shake mode",
            self._shake_sub_var,
            ["Auto", "Ultra", "Fast", "Normal", "Click Vision"],
            self._shake_speed_var,
            self._on_session_quick_change,
        )
        self._hairline(setup_card)

        # Row 5: Rod slot
        self._rod_slot_var = tk.StringVar(value=self.config.utilities.rod_slot_key or "1")
        self._setup_dropdown_row(
            setup_card,
            "Rod slot",
            "Hotbar key for auto-equip & recovery",
            [str(i) for i in range(1, 10)],
            self._rod_slot_var,
            self._on_session_quick_change,
        )
        self._hairline(setup_card)

        # Row 6: Mode
        self._session_mode_var = tk.StringVar(value=self.config.session_mode)
        self._setup_dropdown_row(
            setup_card,
            "Mode",
            "Automatic or manual casting",
            ["Fully active", "Reel only"],
            self._session_mode_var,
            self._on_session_quick_change,
        )

        # Right Card: ACTIVE PROFILE + SHORTCUTS
        right_card = self._card(split)
        right_card.grid(row=0, column=1, sticky="nsew")

        prof_hdr = tk.Frame(right_card, bg=BG_CARD)
        prof_hdr.pack(fill="x", padx=18, pady=(12, 6))
        tk.Label(
            prof_hdr, text="ACTIVE PROFILE", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")
        ).pack(side="left")
        badge_mode = self._card(prof_hdr, bg=ACCENT_TINT, border=ACCENT_BORDER, radius=5)
        badge_mode.pack(side="right")
        self._active_prof_tag_var = tk.StringVar(
            value="AUTO" if self.config.pd.tracking_method.lower() == "auto" else self.config.pd.tracking_method.upper()
        )
        tk.Label(
            badge_mode,
            textvariable=self._active_prof_tag_var,
            bg=ACCENT_TINT,
            fg=ACCENT,
            font=("Consolas", 7, "bold"),
        ).pack(padx=6, pady=1)

        self._active_prof_var = tk.StringVar(value=self.config.active_profile)
        tk.Label(
            right_card,
            textvariable=self._active_prof_var,
            bg=BG_CARD,
            fg=TEXT,
            font=("Segoe UI", 12, "bold"),
            wraplength=210,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        self._hairline(right_card)

        tk.Label(
            right_card, text="SHORTCUTS", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18, pady=(12, 8))

        for lbl, keycap in [
            ("Start", hk.toggle_start.upper()),
            ("Stop", hk.toggle_pause.upper()),
            ("Overlay", hk.toggle_overlay.upper()),
            ("Kill switch", hk.emergency_stop.upper()),
        ]:
            srow = tk.Frame(right_card, bg=BG_CARD)
            srow.pack(fill="x", padx=18, pady=5)
            tk.Label(srow, text=lbl, bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 10)).pack(side="left")
            cap = self._card(srow, bg="#171922", border="#2A2D39", radius=6)
            cap.pack(side="right")
            tk.Label(
                cap, text=keycap, bg="#171922", fg=TEXT, font=("Consolas", 9, "bold"), width=6
            ).pack(padx=8, pady=3)

        # Quick Reel Input selector + one-click Test Detection diagnostic snapshot
        self._hairline(right_card)
        ri_row = tk.Frame(right_card, bg=BG_CARD)
        ri_row.pack(fill="x", padx=18, pady=(8, 4))
        tk.Label(ri_row, text="Reel input", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9, "bold")).pack(side="left")
        self._dropdown(
            ri_row,
            ["Mouse", "Space"],
            self._reel_input_var,
            command=self._on_reel_input_change,
            width=98,
        ).pack(side="right")

        det_btn_wrap = tk.Frame(right_card, bg=BG_CARD)
        det_btn_wrap.pack(fill="x", padx=18, pady=(4, 6))
        self._test_det_btn = self._action_btn(
            det_btn_wrap,
            "Test Detection  (5s)",
            command=self._run_detection_test_now,
            bg=ACCENT_TINT,
            hover="#261F3D",
            fg=ACCENT,
            border=ACCENT_BORDER,
            width=190,
            height=30,
        )
        self._test_det_btn.pack(fill="x")

        # Subtle live tracker status footer at bottom of right card
        self._sess_live_bar_var = tk.StringVar(value="Tracker: Standby · 0 FPS")
        tk.Label(
            right_card,
            textvariable=self._sess_live_bar_var,
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=18, pady=(2, 10))

    @staticmethod
    def _describe_shake_mode(label: str) -> str:
        return {
            "Auto": "Vision click + UI Nav backup",
            "Click Vision": "Visual Shake button clicking only",
            "Ultra": "UI Nav keyboard (65ms ultra)",
            "Fast": "UI Nav keyboard (90ms fast)",
            "Normal": "UI Nav keyboard (135ms safe)",
        }.get(label, "Vision click + UI Nav backup")

    @staticmethod
    def _describe_rod_mode(mode: str) -> str:
        return {
            "Auto": "All rods · auto 4K rhythm, invert & QTE",
            "Lullaby": "Zero-miss metronome M1 beat gate",
            "Castbound / Oath": "Perfect-Catch lock · shrinking bar",
            "Tranquility": "4-lane vertical rhythm (chords & holds)",
            "Black Fairy": "Guitar bar + Soul Judgement QTE",
            "Record Breaker": "Spinning vinyl radial notch QTE",
            "Oppressor": "Projectile parry + bounce intercept",
            "Noiseform": "3-zone warning-flash beam intercept",
            "Pinion / Nevermoor": "Catch falling notes, icicles & harpoons",
            "Remembrance": "Track white fish & dodge dark fish",
            "D.R.E.D.": "Dual entangled fish midpoint lock",
            "Stellarwave": "Zodiac wheel icon match & quick-click",
            "MiguRod": "Dodge '!' slashes + counter QTE",
            "Dreambreaker": "Auto-invert controls at 40% phase",
            "Charge / Active": "Charge-release & Special Action cadence",
            "Silly Fun Happy": "Unlocked full-ROI bossfight bar",
        }.get(mode, "All rods · auto 4K rhythm, invert & QTE")

    def _setup_dropdown_row(
        self,
        parent: tk.Misc,
        title: str,
        subtitle: Optional[str | tk.StringVar],
        values: list[str],
        var: tk.StringVar,
        command: Callable[[str], None],
    ) -> None:
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill="x", padx=18, pady=5)
        left = tk.Frame(row, bg=BG_CARD)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(left, text=title, bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        if isinstance(subtitle, tk.StringVar):
            tk.Label(left, textvariable=subtitle, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(anchor="w")
        elif subtitle:
            tk.Label(left, text=subtitle, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(anchor="w")
        self._dropdown(row, values, var, command=command, width=185).pack(side="right")

    # ================================================================== Page 2: Extra

    def _build_extra_page(self) -> None:
        page = self._scrollable(self._content_host)
        self._pages["extra"] = page

        ehdr = tk.Frame(page, bg=BG_MAIN)
        ehdr.pack(fill="x", pady=(0, 14))
        el = tk.Frame(ehdr, bg=BG_MAIN)
        el.pack(side="left")
        tk.Label(el, text="Extra", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            el,
            text="Automations that run alongside fishing (pure click/key sequences)",
            bg=BG_MAIN,
            fg=TEXT_SUB,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(2, 0))
        self._extra_count_pill = self._card(ehdr, bg=ACCENT_TINT, border=ACCENT_BORDER, radius=8)
        self._extra_count_pill.pack(side="right", pady=8)
        self._extra_count_var = tk.StringVar(value="0 active")
        self._extra_count_lbl = tk.Label(
            self._extra_count_pill,
            textvariable=self._extra_count_var,
            bg=ACCENT_TINT,
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
        )
        self._extra_count_lbl.pack(padx=10, pady=4)

        u = self.config.utilities
        self._auto_aquarium_var = tk.BooleanVar(value=u.auto_aquarium_enabled)
        self._auto_totem_var = tk.BooleanVar(value=u.auto_totem_enabled)
        self._sovereign_var = tk.BooleanVar(value=u.sovereign_enabled)
        self._auto_sell_var = tk.BooleanVar(value=u.auto_sell_enabled)
        self._auto_appraise_var = tk.BooleanVar(value=u.auto_appraise_enabled)
        self._auto_equip_var = tk.BooleanVar(value=u.auto_equip_rod)
        self._auto_cam_var = tk.BooleanVar(value=u.auto_camera_setup)
        self._anti_afk_var = tk.BooleanVar(value=u.anti_afk_enabled)
        self._wh_enabled_var = tk.BooleanVar(value=self.config.webhook.enabled)

        self._aq_every_var = tk.StringVar(value=str(u.aquarium_every_n_catches))
        self._aq_key_var = tk.StringVar(value=u.aquarium_open_key)
        self._totem_sched_var = tk.StringVar(value=u.totem_schedule or f"{u.totem_slot_key}:{u.totem_interval_min}")
        self._sov_slot_var = tk.StringVar(value=u.sovereign_slot_key)
        self._sov_min_var = tk.StringVar(value=str(u.sovereign_interval_min))
        self._sell_every_var = tk.StringVar(value=str(u.auto_sell_every_n_catches))
        self._sell_key_var = tk.StringVar(value=u.sell_open_key)
        self._app_every_var = tk.StringVar(value=str(u.appraise_every_n_catches))
        self._app_key_var = tk.StringVar(value=u.appraise_interact_key)
        self._cam_steps_var = tk.StringVar(value=str(u.camera_zoom_steps))
        self._afk_min_var = tk.StringVar(value=str(u.anti_afk_interval_min))

        extras = [
            (
                "auto_aquarium",
                "Auto Aquarium",
                "Deposits or feeds aquarium every N catches using your captured screen button.",
                "profiles",
                CYAN,
                self._auto_aquarium_var,
                ("Every (catches)", self._aq_every_var, "Key", self._aq_key_var, ("aquarium", "Aquarium Button")),
            ),
            (
                "auto_totem",
                "Auto Totem (All Totems)",
                "Re-activates multiple equipped totems on independent timers (format: slot:min, e.g. 2:15,3:20).",
                "totem",
                AMBER,
                self._auto_totem_var,
                ("Schedule (slot:min)", self._totem_sched_var, None, None, None),
            ),
            (
                "sovereign",
                "Sovereign Recharge",
                "Runs the Sovereign rod recharge slot & hold sequence automatically on a timer.",
                "preferences",
                ACCENT,
                self._sovereign_var,
                ("Slot", self._sov_slot_var, "Every (min)", self._sov_min_var, None),
            ),
            (
                "auto_sell",
                "Automatic Sell",
                "Opens inventory / Sell Anywhere and clicks your calibrated Sell All button every N catches.",
                "shield",
                GREEN,
                self._auto_sell_var,
                ("Every (catches)", self._sell_every_var, "Open key", self._sell_key_var, ("sell", "Sell All Button")),
            ),
            (
                "auto_appraise",
                "Auto Appraise",
                "Interacts with the appraiser NPC and clicks confirm every N catches.",
                "extra",
                "#F472B6",
                self._auto_appraise_var,
                ("Every (catches)", self._app_every_var, "Interact", self._app_key_var, ("appraise", "Appraise Button")),
            ),
            (
                "auto_equip",
                "Auto-Equip Rod",
                "Equips your configured rod hotbar slot on session start and after timeout recovery.",
                "rod",
                CYAN,
                self._auto_equip_var,
                None,
            ),
            (
                "anti_afk",
                "Anti-AFK Guard",
                "Sends subtle periodic input pulses between casts so Roblox never disconnects after 20m.",
                "shield",
                GREEN,
                self._anti_afk_var,
                ("Interval (min)", self._afk_min_var, None, None, None),
            ),
            (
                "auto_camera",
                "Auto-Camera Zoom",
                "Scrolls the camera in automatically when starting so the minigame bar stays clear.",
                "camera",
                ACCENT,
                self._auto_cam_var,
                ("Scroll steps", self._cam_steps_var, None, None, None),
            ),
            (
                "webhooks",
                "Discord Webhooks",
                "Sends catch milestone summaries and timeout recovery alerts to your Discord channel.",
                "webhook",
                "#C084FC",
                self._wh_enabled_var,
                None,
            ),
        ]

        for key, title, desc, icon_name, icon_col, bool_var, inline_cfg in extras:
            is_on = bool(bool_var.get())
            card = self._card(page, border="#352B57" if is_on else BORDER)
            card.pack(fill="x", pady=4)

            row = tk.Frame(card, bg=BG_CARD, cursor="hand2")
            row.pack(fill="x", padx=14, pady=11)

            icon_img = ImageTk.PhotoImage(
                render_line_icon(icon_name, 36, icon_col, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
            )
            self._img_refs.append(icon_img)
            icon_lbl = tk.Label(row, image=icon_img, bg=BG_CARD, bd=0, cursor="hand2")
            icon_lbl.pack(side="left", padx=(0, 14))

            # Pack right status pill FIRST so long descriptions NEVER push or clip it!
            right = tk.Frame(row, bg=BG_CARD, cursor="hand2")
            right.pack(side="right", padx=(12, 2))

            st_pill = self._card(
                right,
                bg=ACCENT_TINT if is_on else "#15161D",
                border=ACCENT_BORDER if is_on else "#242630",
                radius=10,
            )
            st_pill.pack(side="left", padx=(0, 10))
            st_var = tk.StringVar(value="• On" if is_on else "• Off")
            st_lbl = tk.Label(
                st_pill,
                textvariable=st_var,
                bg=ACCENT_TINT if is_on else "#15161D",
                fg=ACCENT if is_on else TEXT_DIM,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            st_lbl.pack(padx=9, pady=2)

            chev = tk.Label(
                right,
                text="▾" if (is_on and inline_cfg is not None) else "›",
                bg=BG_CARD,
                fg=ACCENT if is_on else TEXT_DIM,
                font=("Segoe UI", 13),
                width=2,
                cursor="hand2",
            )
            chev.pack(side="left")

            mid = tk.Frame(row, bg=BG_CARD, cursor="hand2")
            mid.pack(side="left", fill="x", expand=True)
            t_lbl = tk.Label(mid, text=title, bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold"), anchor="w")
            t_lbl.pack(anchor="w")
            d_lbl = tk.Label(
                mid,
                text=desc,
                bg=BG_CARD,
                fg=TEXT_DIM,
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=460,
            )
            d_lbl.pack(anchor="w", pady=(1, 0))

            self._extra_status_vars[key] = st_var
            self._extra_status_lbls[key] = st_lbl
            self._extra_status_pills[key] = st_pill
            self._extra_cards[key] = card
            self._extra_bool_vars[key] = bool_var

            if inline_cfg is not None:
                l1, v1, l2, v2, point_spec = inline_cfg
                sub = tk.Frame(card, bg=BG_CARD)
                tk.Frame(sub, height=1, bg=DIVIDER).pack(fill="x", padx=14, pady=(0, 10))
                inner = tk.Frame(sub, bg=BG_CARD)
                inner.pack(fill="x", padx=64, pady=(0, 12))
                tk.Label(inner, text=l1, bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
                w1 = 128 if "Schedule" in l1 else 54
                e1 = self._entry(inner, v1, width=w1)
                e1.pack(side="left", padx=(6, 14))
                e1.bind("<FocusOut>", lambda _e: self._save_config_quiet())
                e1.bind("<Return>", lambda _e: self._apply_and_save())
                if l2 and v2:
                    tk.Label(inner, text=l2, bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
                    e2 = self._entry(inner, v2, width=46)
                    e2.pack(side="left", padx=(6, 14))
                    e2.bind("<FocusOut>", lambda _e: self._save_config_quiet())
                    e2.bind("<Return>", lambda _e: self._apply_and_save())
                save_btn = self._action_btn(
                    inner, "Save", command=lambda: None, bg=BG_SURFACE, hover=BG_SURFACE_HOVER, fg=TEXT, border=BORDER, width=68, height=28
                )
                save_btn.configure(command=lambda b=save_btn: self._save_with_feedback(b))
                save_btn.pack(side="right")
                if point_spec is not None:
                    p_key, p_title = point_spec
                    px_val, py_val = self._get_point_xy(p_key)
                    pt_var = tk.StringVar(value=f"({px_val:.2f}, {py_val:.2f})")
                    self._point_vars[p_key] = pt_var
                    self._action_btn(
                        inner,
                        "Pick Point",
                        command=lambda pk=p_key, pt=p_title: self._start_point_pick(pk, pt),
                        bg=ACCENT_TINT,
                        hover=BG_SURFACE_HOVER,
                        fg=ACCENT,
                        border=ACCENT_BORDER,
                        width=86,
                        height=28,
                    ).pack(side="right", padx=(0, 6))
                    tk.Label(
                        inner,
                        textvariable=pt_var,
                        bg=BG_CARD,
                        fg=TEXT_DIM,
                        font=("Consolas", 8),
                    ).pack(side="right", padx=(0, 8))
                self._extra_detail_frames[key] = sub
                if is_on:
                    sub.pack(fill="x")

            def _toggle(k=key, bv=bool_var, c=card, pill=st_pill, lbl=st_lbl, ch=chev, has_sub=(inline_cfg is not None)):
                new_val = not bv.get()
                bv.set(new_val)
                self._extra_status_vars[k].set("• On" if new_val else "• Off")
                pill_bg = ACCENT_TINT if new_val else "#15161D"
                pill_bd = ACCENT_BORDER if new_val else "#242630"
                lbl.configure(fg=ACCENT if new_val else TEXT_DIM, bg=pill_bg)
                ch.configure(text="▾" if (new_val and has_sub) else "›", fg=ACCENT if new_val else TEXT_DIM)
                if HAS_CTK:
                    pill.configure(fg_color=pill_bg, border_color=pill_bd)
                    c.configure(border_color="#352B57" if new_val else BORDER)
                if k in self._extra_detail_frames:
                    if new_val:
                        self._extra_detail_frames[k].pack(fill="x")
                    else:
                        self._extra_detail_frames[k].pack_forget()
                self._refresh_extra_active_badge()
                self._apply_and_save()

            def _card_hover(hovered: bool, bv=bool_var, c=card):
                if HAS_CTK:
                    c.configure(border_color=ACCENT_BORDER if hovered else ("#352B57" if bv.get() else BORDER))

            for w in (row, icon_lbl, mid, t_lbl, d_lbl, right, st_pill, st_lbl, chev):
                w.bind("<Button-1>", lambda _e, fn=_toggle: fn())
                w.bind("<Enter>", lambda _e, fn=_card_hover: fn(True))
                w.bind("<Leave>", lambda _e, fn=_card_hover: fn(False))

        # Private Server Auto-Reconnect Card (launches Roblox private server link if Roblox closes)
        self._reconnect_url_var = tk.StringVar(value=u.private_server_url)
        self._reconnect_sec_var = tk.StringVar(value=str(u.reconnect_after_s))
        rec_valid = is_safe_roblox_server_url(u.private_server_url)
        self._reconnect_card = self._card(page, border="#352B57" if rec_valid else BORDER)
        self._reconnect_card.pack(fill="x", pady=(6, 4))

        rec_hdr = tk.Frame(self._reconnect_card, bg=BG_CARD)
        rec_hdr.pack(fill="x", padx=14, pady=(11, 8))
        rec_ic = ImageTk.PhotoImage(
            render_line_icon("shield", 36, CYAN, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(rec_ic)
        tk.Label(rec_hdr, image=rec_ic, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 14))

        self._reconnect_pill = self._card(
            rec_hdr,
            bg=ACCENT_TINT if rec_valid else "#15161D",
            border=ACCENT_BORDER if rec_valid else "#242630",
            radius=10,
        )
        self._reconnect_pill.pack(side="right", padx=(12, 2))
        self._reconnect_status_var = tk.StringVar(value="• Active" if rec_valid else "• Off")
        self._reconnect_status_lbl = tk.Label(
            self._reconnect_pill,
            textvariable=self._reconnect_status_var,
            bg=ACCENT_TINT if rec_valid else "#15161D",
            fg=ACCENT if rec_valid else TEXT_DIM,
            font=("Segoe UI", 9, "bold"),
        )
        self._reconnect_status_lbl.pack(padx=9, pady=2)

        rec_mid = tk.Frame(rec_hdr, bg=BG_CARD)
        rec_mid.pack(side="left", fill="x", expand=True)
        tk.Label(
            rec_mid, text="Private Server Auto-Reconnect", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold"), anchor="w"
        ).pack(anchor="w")
        tk.Label(
            rec_mid,
            text="Automatically relaunches your Roblox private server URL if Roblox disconnects or closes.",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            wraplength=460,
        ).pack(anchor="w", pady=(1, 0))

        tk.Frame(self._reconnect_card, height=1, bg=DIVIDER).pack(fill="x", padx=14, pady=(0, 10))
        rec_in = tk.Frame(self._reconnect_card, bg=BG_CARD)
        rec_in.pack(fill="x", padx=64, pady=(0, 12))
        self._reconnect_url_entry = self._entry(
            rec_in, None, width=290, placeholder="https://www.roblox.com/games/... or roblox://..."
        )
        if u.private_server_url:
            self._reconnect_url_entry.insert(0, u.private_server_url)
        self._reconnect_url_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self._reconnect_url_entry.bind("<FocusOut>", lambda _e: self._on_reconnect_change())
        self._reconnect_url_entry.bind("<Return>", lambda _e: self._on_reconnect_change(save_log=True))

        tk.Label(rec_in, text="After (s)", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        rec_sec_e = self._entry(rec_in, self._reconnect_sec_var, width=48)
        rec_sec_e.pack(side="left", padx=(6, 10))
        rec_sec_e.bind("<FocusOut>", lambda _e: self._on_reconnect_change())
        rec_sec_e.bind("<Return>", lambda _e: self._on_reconnect_change(save_log=True))

        rec_save_btn = self._action_btn(
            rec_in, "Save", command=lambda: None, bg=BG_SURFACE, hover=BG_SURFACE_HOVER, fg=TEXT, border=BORDER, width=68, height=28
        )
        rec_save_btn.configure(command=lambda b=rec_save_btn: self._save_reconnect_with_feedback(b))
        rec_save_btn.pack(side="right")

        self._refresh_reconnect_badge()
        self._refresh_extra_active_badge()

    def _on_reconnect_change(self, save_log: bool = False) -> None:
        self._refresh_reconnect_badge()
        self._refresh_extra_active_badge()
        if save_log:
            self._apply_and_save()
        else:
            self._save_config_quiet()

    def _save_reconnect_with_feedback(self, btn) -> None:
        self._refresh_reconnect_badge()
        self._refresh_extra_active_badge()
        self._save_with_feedback(btn)

    def _refresh_reconnect_badge(self) -> None:
        if not hasattr(self, "_reconnect_url_entry"):
            return
        url = self._reconnect_url_entry.get().strip()
        if not url:
            txt, fg, bg, bd, card_bd = "• Off", TEXT_DIM, "#15161D", "#242630", BORDER
        elif is_safe_roblox_server_url(url):
            txt, fg, bg, bd, card_bd = "• Active", ACCENT, ACCENT_TINT, ACCENT_BORDER, "#352B57"
        else:
            txt, fg, bg, bd, card_bd = "• Roblox URL only", ROSE, "#23161E", "#5C2B3D", "#5C2B3D"
        self._reconnect_status_var.set(txt)
        self._reconnect_status_lbl.configure(fg=fg, bg=bg)
        if HAS_CTK:
            self._reconnect_pill.configure(fg_color=bg, border_color=bd)
            self._reconnect_card.configure(border_color=card_bd)

    def _refresh_extra_active_badge(self) -> None:
        if not hasattr(self, "_extra_count_var"):
            return
        active_n = sum(1 for bv in self._extra_bool_vars.values() if bv.get())
        if hasattr(self, "_reconnect_url_entry") and is_safe_roblox_server_url(self._reconnect_url_entry.get().strip()):
            active_n += 1
        self._extra_count_var.set(f"● {active_n} active" if active_n > 0 else "0 active")
        bg = ACCENT_TINT if active_n > 0 else BG_CARD
        bd = ACCENT_BORDER if active_n > 0 else BORDER
        fg = ACCENT if active_n > 0 else TEXT_DIM
        self._extra_count_lbl.configure(bg=bg, fg=fg)
        if HAS_CTK:
            self._extra_count_pill.configure(fg_color=bg, border_color=bd)

    # ================================================================== Page 3: Overlay

    def _build_overlay_page(self) -> None:
        page = self._scrollable(self._content_host)
        self._pages["overlay"] = page

        tk.Label(page, text="Overlay", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            page,
            text="Live tracking and session results on top of the game",
            bg=BG_MAIN,
            fg=TEXT_SUB,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(2, 16))

        # Card 1: In-game overlay On / Off
        c1 = self._card(page)
        c1.pack(fill="x", pady=(0, 12))
        r1 = tk.Frame(c1, bg=BG_CARD)
        r1.pack(fill="x", padx=16, pady=14)
        ic1 = ImageTk.PhotoImage(
            render_line_icon("overlay", 34, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic1)
        tk.Label(r1, image=ic1, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 14))
        t1 = tk.Frame(r1, bg=BG_CARD)
        t1.pack(side="left", fill="x", expand=True)
        tk.Label(t1, text="In-game overlay", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(
            t1, text="Shows tracking and session results while you fish.", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)
        ).pack(anchor="w")

        seg_on = self._card(r1, bg=BG_WELL, radius=8)
        seg_on.pack(side="right")
        seg_on_in = tk.Frame(seg_on, bg=BG_WELL)
        seg_on_in.pack(padx=3, pady=3)
        for val, lbl in [(True, "On"), (False, "Off")]:
            b = self._segment_btn(seg_on_in, lbl, lambda v=val: self._set_overlay_enabled(v), width=66, height=30)
            b.pack(side="left", padx=1)
            self._overlay_on_btns[val] = b

        # Row 2: 2-Column Split (Refresh rate | Position corner picker)
        mid_row = tk.Frame(page, bg=BG_MAIN)
        mid_row.pack(fill="x", pady=(0, 12))
        mid_row.grid_columnconfigure(0, weight=1)
        mid_row.grid_columnconfigure(1, weight=1)

        # Left: Refresh rate
        c_fps = self._card(mid_row)
        c_fps.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        fhdr = tk.Frame(c_fps, bg=BG_CARD)
        fhdr.pack(fill="x", padx=16, pady=(14, 10))
        ic_f = ImageTk.PhotoImage(
            render_line_icon("gauge", 32, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic_f)
        tk.Label(fhdr, image=ic_f, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 12))
        ft = tk.Frame(fhdr, bg=BG_CARD)
        ft.pack(side="left")
        tk.Label(ft, text="Refresh rate", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(ft, text="How often the overlay redraws", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(anchor="w")

        tk.Label(
            c_fps,
            text="Actual updates depend on the game and your PC.",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=16, pady=(4, 24))

        fps_well = self._card(c_fps, bg=BG_WELL, radius=8)
        fps_well.pack(fill="x", padx=16, pady=(0, 16))
        fps_in = tk.Frame(fps_well, bg=BG_WELL)
        fps_in.pack(fill="x", padx=3, pady=3)
        fps_in.grid_columnconfigure((0, 1, 2), weight=1)
        for i, fps_val in enumerate((30, 60, 120)):
            b = self._segment_btn(
                fps_in, f"{fps_val} fps", lambda v=fps_val: self._set_overlay_fps(v), width=90, height=32
            )
            b.grid(row=0, column=i, sticky="ew", padx=2)
            self._overlay_fps_btns[fps_val] = b

        # Right: Position Corner Picker
        c_pos = self._card(mid_row)
        c_pos.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        phdr = tk.Frame(c_pos, bg=BG_CARD)
        phdr.pack(fill="x", padx=16, pady=(14, 10))
        ic_p = ImageTk.PhotoImage(
            render_line_icon("position", 32, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic_p)
        tk.Label(phdr, image=ic_p, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 12))
        pt = tk.Frame(phdr, bg=BG_CARD)
        pt.pack(side="left")
        tk.Label(pt, text="Position", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(pt, text="Pick a corner of the game", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(anchor="w")

        win_box = self._card(c_pos, bg=BG_WELL, radius=8)
        win_box.pack(fill="both", expand=True, padx=16, pady=(4, 16))
        wb_in = tk.Frame(win_box, bg=BG_WELL)
        wb_in.pack(fill="both", expand=True, padx=10, pady=10)
        wb_in.grid_columnconfigure((0, 1), weight=1)

        corners = [
            ("top_left", "Top left", 0, 0),
            ("top_right", "Top right", 0, 1),
            ("bottom_left", "Bottom left", 2, 0),
            ("bottom_right", "Bottom right", 2, 1),
        ]
        for key, lbl, r_i, c_i in corners:
            b = self._segment_btn(wb_in, lbl, lambda k=key: self._set_overlay_pos(k), width=118, height=30)
            b.grid(row=r_i, column=c_i, sticky="ew", padx=4, pady=2)
            self._overlay_pos_btns[key] = b
        tk.Label(wb_in, text="Game window", bg=BG_WELL, fg=TEXT_DIM, font=("Segoe UI", 8)).grid(
            row=1, column=0, columnspan=2, pady=6
        )

        # Card 3: Opacity 50%..100%
        c_op = self._card(page)
        c_op.pack(fill="x", pady=(0, 10))
        ohdr = tk.Frame(c_op, bg=BG_CARD)
        ohdr.pack(fill="x", padx=16, pady=(14, 12))
        ic_o = ImageTk.PhotoImage(
            render_line_icon("opacity", 32, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic_o)
        tk.Label(ohdr, image=ic_o, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 12))
        ot = tk.Frame(ohdr, bg=BG_CARD)
        ot.pack(side="left")
        tk.Label(ot, text="Opacity", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(
            ot, text="Lower values let more of the game show through", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9)
        ).pack(anchor="w")

        op_well = self._card(c_op, bg=BG_WELL, radius=8)
        op_well.pack(fill="x", padx=16, pady=(0, 16))
        op_in = tk.Frame(op_well, bg=BG_WELL)
        op_in.pack(fill="x", padx=3, pady=3)
        op_in.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)
        for i, op_val in enumerate((50, 60, 70, 80, 90, 100)):
            b = self._segment_btn(
                op_in, f"{op_val}%", lambda v=op_val: self._set_overlay_opacity(v), width=90, height=32
            )
            b.grid(row=0, column=i, sticky="ew", padx=2)
            self._overlay_op_btns[op_val] = b

        self._refresh_overlay_selectors()

    # ================================================================== Page 4: Calibration

    def _build_calibration_page(self) -> None:
        page = self._scrollable(self._content_host)
        self._pages["calibration"] = page

        hdr = tk.Frame(page, bg=BG_MAIN)
        hdr.pack(fill="x", pady=(0, 14))
        lh = tk.Frame(hdr, bg=BG_MAIN)
        lh.pack(side="left")
        tk.Label(lh, text="Calibration", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            lh,
            text="Screen-vision regions of interest and UI color signatures",
            bg=BG_MAIN,
            fg=TEXT_SUB,
            font=("Segoe UI", 10),
        ).pack(anchor="w")
        self._action_btn(
            hdr,
            "Pick Reel ROI",
            command=lambda: self._start_roi_pick("reel_roi", "Reel Minigame Bar ROI"),
            bg=BG_CARD,
            hover=BG_SURFACE,
            fg=TEXT,
            border=BORDER,
            width=112,
            height=34,
        ).pack(side="right", pady=4)
        self._test_vision_btn = self._action_btn(
            hdr,
            "Test Rod (5s)",
            command=self._run_detection_test_now,
            bg=ACCENT_TINT,
            hover=BG_SURFACE_HOVER,
            fg=ACCENT,
            border=ACCENT_BORDER,
            width=106,
            height=34,
        )
        self._test_vision_btn.pack(side="right", padx=(0, 7), pady=4)
        self._test_shake_btn = self._action_btn(
            hdr,
            "Test Shake",
            command=self._test_shake_now,
            bg=BG_SURFACE,
            hover=BG_SURFACE_HOVER,
            fg=TEXT,
            border=BORDER,
            width=96,
            height=34,
        )
        self._test_shake_btn.pack(side="right", padx=(0, 7), pady=4)

        # Hero Status Card
        self._cal_hero_card = self._card(page, border="#352B57")
        self._cal_hero_card.pack(fill="x", pady=(0, 12))
        hr = tk.Frame(self._cal_hero_card, bg=BG_CARD)
        hr.pack(fill="x", padx=20, pady=18)

        chk_img = ImageTk.PhotoImage(render_line_icon("check_circle", 54, ACCENT, BG_CARD))
        self._img_refs.append(chk_img)
        tk.Label(hr, image=chk_img, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 18))

        tk.Label(hr, text="• External vision", bg=BG_CARD, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(
            side="right", anchor="n", padx=(10, 0)
        )

        htxt = tk.Frame(hr, bg=BG_CARD)
        htxt.pack(side="left", fill="x", expand=True)
        self._cal_hero_title_var = tk.StringVar(value="●  Vision Ready")
        self._cal_hero_sub_var = tk.StringVar(
            value="Screen capture active — press F3 directly, or click Test Vision while reeling."
        )
        self._cal_hero_title_lbl = tk.Label(
            htxt, textvariable=self._cal_hero_title_var, bg=BG_CARD, fg=ACCENT, font=("Segoe UI", 15, "bold")
        )
        self._cal_hero_title_lbl.pack(anchor="w")
        tk.Label(
            htxt,
            textvariable=self._cal_hero_sub_var,
            bg=BG_CARD,
            fg=TEXT_SUB,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(3, 0))

        # 2x2 Grid of Calibration Info/Action Cards
        grid2 = tk.Frame(page, bg=BG_MAIN)
        grid2.pack(fill="x", pady=(0, 12))
        grid2.grid_columnconfigure((0, 1), weight=1)

        # Tile 1: REEL BAR ROI
        self._cal_roi_vars["reel_roi"] = tk.StringVar(value=self._fmt_roi(self.config.reel_roi))
        self._build_cal_roi_tile(
            grid2, 0, 0, "REEL MINIGAME ROI", self._cal_roi_vars["reel_roi"], "reel_roi", "Reel Minigame Bar ROI"
        )
        # Tile 2: SHAKE AREA ROI
        self._cal_roi_vars["shake_roi"] = tk.StringVar(value=self._fmt_roi(self.config.shake_roi))
        self._build_cal_roi_tile(
            grid2, 0, 1, "SHAKE AREA ROI", self._cal_roi_vars["shake_roi"], "shake_roi", "Shake Button Area ROI"
        )

        # Tile 3: FISH & CATCH BAR COLORS
        self._build_cal_color_tile(
            grid2,
            1,
            0,
            "MINIGAME COLORS",
            [("fish_marker", "Fish"), ("catch_bar", "Bar")],
        )
        # Tile 4: TRACK & SHAKE COLORS
        self._build_cal_color_tile(
            grid2,
            1,
            1,
            "RAIL & SHAKE COLORS",
            [("bar_track", "Track"), ("shake_button", "Shake")],
        )

        # Bottom Full-Width Details Card
        det_card = self._card(page)
        det_card.pack(fill="x", pady=(0, 8))
        dhdr = tk.Frame(det_card, bg=BG_CARD)
        dhdr.pack(fill="x", padx=18, pady=(14, 8))
        ic_i = ImageTk.PhotoImage(
            render_line_icon("info", 32, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic_i)
        tk.Label(dhdr, image=ic_i, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 12))
        dt = tk.Frame(dhdr, bg=BG_CARD)
        dt.pack(side="left")
        tk.Label(dt, text="Calibration details", bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(
            dt,
            text="Freeze delay before drag-select or eyedropper so you can switch into Roblox",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        drow = tk.Frame(det_card, bg=BG_CARD)
        drow.pack(fill="x", padx=18, pady=(4, 14))
        tk.Label(drow, text="Freeze countdown (s):", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 10)).pack(side="left")
        self._entry(drow, self._delay_var, width=56).pack(side="left", padx=(8, 18))
        self._action_btn(
            drow,
            "Pick Cast Meter ROI",
            command=lambda: self._start_roi_pick("cast_roi", "Cast Power Meter ROI"),
            bg=BG_SURFACE,
            hover=BG_SURFACE_HOVER,
            fg=TEXT,
            border=BORDER,
            width=142,
            height=30,
        ).pack(side="left")
        self._action_btn(
            drow,
            "Reset defaults",
            command=self._reset_defaults,
            bg=BG_WELL,
            hover=BG_SURFACE,
            fg=TEXT_SUB,
            border=BORDER,
            width=112,
            height=30,
        ).pack(side="right")

    def _build_cal_roi_tile(
        self,
        parent: tk.Frame,
        row_i: int,
        col_i: int,
        heading: str,
        val_var: tk.StringVar,
        roi_key: str,
        pick_title: str,
    ) -> None:
        tile = self._card(parent)
        tile.grid(row=row_i, column=col_i, sticky="nsew", padx=(0 if col_i == 0 else 6, 6 if col_i == 0 else 0), pady=5)
        inner = tk.Frame(tile, bg=BG_CARD)
        inner.pack(fill="x", padx=16, pady=14)
        ic = ImageTk.PhotoImage(
            render_line_icon("roi", 32, ACCENT, BG_CARD, box_bg_hex="#171920", box_border_hex="#232630")
        )
        self._img_refs.append(ic)
        tk.Label(inner, image=ic, bg=BG_CARD, bd=0).pack(side="left", padx=(0, 12))
        mid = tk.Frame(inner, bg=BG_CARD)
        mid.pack(side="left", fill="x", expand=True)
        tk.Label(mid, text=heading, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(mid, textvariable=val_var, bg=BG_CARD, fg=TEXT, font=("Consolas", 9, "bold")).pack(anchor="w", pady=(3, 0))
        self._action_btn(
            inner,
            "Select",
            command=lambda k=roi_key, t=pick_title: self._start_roi_pick(k, t),
            bg=BG_SURFACE,
            hover=BG_SURFACE_HOVER,
            fg=ACCENT,
            border=BORDER,
            width=66,
            height=28,
        ).pack(side="right")

    def _build_cal_color_tile(
        self,
        parent: tk.Frame,
        row_i: int,
        col_i: int,
        heading: str,
        items: list[tuple[str, str]],
    ) -> None:
        tile = self._card(parent)
        tile.grid(row=row_i, column=col_i, sticky="nsew", padx=(0 if col_i == 0 else 6, 6 if col_i == 0 else 0), pady=5)
        tk.Label(tile, text=heading, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(
            anchor="w", padx=16, pady=(12, 6)
        )
        for key, short_lbl in items:
            spec: ColorSpec = getattr(self.config.colors, key)
            r = tk.Frame(tile, bg=BG_CARD)
            r.pack(fill="x", padx=16, pady=(2, 8))
            if HAS_CTK:
                sw = ctk.CTkFrame(r, width=18, height=18, fg_color=spec.hex, border_color="#343847", border_width=1, corner_radius=5)
                sw.pack_propagate(False)
            else:
                sw = tk.Canvas(r, width=16, height=16, bg=spec.hex, highlightthickness=1, highlightbackground=BORDER)
            sw.pack(side="left", padx=(0, 9))
            self._cal_color_swatches[key] = sw
            v = tk.StringVar(value=f"{short_lbl}: {spec.hex} ±{spec.tolerance}")
            self._cal_color_vars[key] = v
            tk.Label(r, textvariable=v, bg=BG_CARD, fg=TEXT, font=("Consolas", 9)).pack(side="left")
            self._action_btn(
                r,
                "Pick",
                command=lambda k=key, lbl=f"{short_lbl} Color": self._start_color_pick(k, lbl),
                bg=BG_SURFACE,
                hover=BG_SURFACE_HOVER,
                fg=ACCENT,
                border=BORDER,
                width=54,
                height=24,
            ).pack(side="right")

    # ================================================================== Page 5: Profiles

    def _build_profiles_page(self) -> None:
        page = self._scrollable(self._content_host)
        self._pages["profiles"] = page

        tk.Label(page, text="Profiles", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            page,
            text="Switch rod presets or save your current PD tuning",
            bg=BG_MAIN,
            fg=TEXT_SUB,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(2, 14))

        save_card = self._card(page)
        save_card.pack(fill="x", pady=(0, 12))
        srow = tk.Frame(save_card, bg=BG_CARD)
        srow.pack(fill="x", padx=14, pady=12)
        self._new_prof_name_entry = self._entry(srow, None, width=190, placeholder="Custom rod name...")
        self._new_prof_name_entry.pack(side="left", padx=(0, 8))
        self._new_prof_desc_entry = self._entry(srow, None, width=250, placeholder="Short description (optional)")
        self._new_prof_desc_entry.pack(side="left", padx=(0, 10), fill="x", expand=True)
        self._action_btn(
            srow,
            "Save profile",
            command=self._save_custom_profile,
            bg=ACCENT,
            hover=ACCENT_HOVER,
            fg=ACCENT_DARK_TXT,
            border=ACCENT,
            width=110,
            height=32,
        ).pack(side="right")

        self._profiles_host = tk.Frame(page, bg=BG_MAIN)
        self._profiles_host.pack(fill="x")
        self._rebuild_profile_cards()

    def _rebuild_profile_cards(self) -> None:
        for child in self._profiles_host.winfo_children():
            child.destroy()

        for prof in self.profiles.list_profiles():
            active = prof.name == self.config.active_profile
            card = self._card(self._profiles_host, border="#56468C" if active else BORDER)
            card.pack(fill="x", pady=4)
            row = tk.Frame(card, bg=BG_CARD)
            row.pack(fill="x", padx=16, pady=12)

            # Pack right-side action buttons FIRST so long descriptions NEVER squish them!
            btn_col = tk.Frame(row, bg=BG_CARD)
            btn_col.pack(side="right", padx=(14, 0))
            if not prof.builtin:
                self._action_btn(
                    btn_col,
                    "Delete",
                    command=lambda n=prof.name: self._delete_profile(n),
                    bg=BG_WELL,
                    hover="#2B1620",
                    fg=ROSE,
                    border=BORDER,
                    width=66,
                    height=28,
                ).pack(side="right", padx=(6, 0))

            self._action_btn(
                btn_col,
                "● Active" if active else "Load",
                command=lambda p=prof: self._apply_profile(p),
                bg=ACCENT_TINT if active else BG_SURFACE,
                hover=ACCENT_TINT if active else BG_SURFACE_HOVER,
                fg=ACCENT if active else TEXT,
                border=ACCENT_BORDER if active else BORDER,
                width=82,
                height=28,
            ).pack(side="right")

            left = tk.Frame(row, bg=BG_CARD)
            left.pack(side="left", fill="x", expand=True)
            top_l = tk.Frame(left, bg=BG_CARD)
            top_l.pack(anchor="w")
            tk.Label(top_l, text=prof.name, bg=BG_CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(side="left")

            badge_bg = ACCENT_TINT if prof.builtin else "#261E11"
            badge_bd = ACCENT_BORDER if prof.builtin else "#5C441D"
            badge_fg = ACCENT if prof.builtin else AMBER
            badge = self._card(top_l, bg=badge_bg, border=badge_bd, radius=5)
            badge.pack(side="left", padx=(8, 0))
            tk.Label(
                badge,
                text="BUILT-IN" if prof.builtin else "CUSTOM",
                bg=badge_bg,
                fg=badge_fg,
                font=("Consolas", 7, "bold"),
            ).pack(padx=6, pady=1)

            tk.Label(
                left,
                text=prof.description,
                bg=BG_CARD,
                fg=TEXT_DIM,
                font=("Segoe UI", 9),
                anchor="w",
                justify="left",
                wraplength=510,
            ).pack(anchor="w", pady=(3, 4))
            stats = f"Kp {prof.pd.kp:.2f} · Kd Bar {prof.pd.kd_bar:.2f} · Kd Fish {prof.pd.kd_fish:.2f} · Cast {prof.cast.hold_ms}ms"
            tk.Label(left, text=stats, bg=BG_CARD, fg=TEXT_SUB, font=("Consolas", 8)).pack(anchor="w")

    # ================================================================== Page 6: Preferences

    def _build_preferences_page(self) -> None:
        page = self._scrollable(self._content_host)
        self._pages["preferences"] = page

        hdr = tk.Frame(page, bg=BG_MAIN)
        hdr.pack(fill="x", pady=(0, 12))
        lh = tk.Frame(hdr, bg=BG_MAIN)
        lh.pack(side="left")
        tk.Label(lh, text="Preferences", bg=BG_MAIN, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            lh,
            text="Advanced PD tuning, Discord webhooks, focus guard, and logs",
            bg=BG_MAIN,
            fg=TEXT_SUB,
            font=("Segoe UI", 10),
        ).pack(anchor="w")
        self._pref_save_btn = self._action_btn(
            hdr,
            "Save changes",
            command=lambda: None,
            bg=ACCENT,
            hover=ACCENT_HOVER,
            fg=ACCENT_DARK_TXT,
            border=ACCENT,
            width=122,
            height=34,
        )
        self._pref_save_btn.configure(command=lambda: self._save_with_feedback(self._pref_save_btn, "Saved ✓"))
        self._pref_save_btn.pack(side="right", pady=4)

        # Card 1: Advanced PD & Shake Controller
        pd_card = self._card(page)
        pd_card.pack(fill="x", pady=(0, 10))
        tk.Label(pd_card, text="REELING & SHAKE CONTROLLER", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(
            anchor="w", padx=16, pady=(11, 5)
        )
        self._kd_bar_var = self._pref_slider(pd_card, "kd_bar", "Kd Bar (inertia damping)", 0.0, 0.8, self.config.pd.kd_bar, 0.01)
        self._kd_fish_var = self._pref_slider(pd_card, "kd_fish", "Kd Fish (velocity lead)", 0.0, 0.4, self.config.pd.kd_fish, 0.01)
        self._deadzone_var = self._pref_slider(pd_card, "deadzone", "Deadzone (px)", 0.0, 14.0, self.config.pd.deadzone_px, 0.5)
        self._edge_clamp_var = self._pref_slider(pd_card, "edge", "Edge clamp ratio", 0.02, 0.16, self.config.pd.edge_clamp_ratio, 0.005)
        self._cast_hold_var = self._pref_slider(pd_card, "cast_hold", "Cast hold duration (ms)", 150, 1300, float(self.config.cast.hold_ms), 10)
        self._shake_delay_var = self._pref_slider(pd_card, "shake_delay", "Shake click delay (ms)", 60, 220, float(self.config.shake.click_delay_ms), 5)
        self._shake_timeout_var = self._pref_slider(pd_card, "shake_timeout", "Shake timeout (s)", 6.0, 25.0, float(self.config.shake.timeout_s), 1.0)
        self._cooldown_var = self._pref_slider(pd_card, "cooldown", "Post-catch cooldown (ms)", 300, 2600, float(self.config.timing.cooldown_ms), 50)

        tk.Frame(pd_card, height=1, bg=DIVIDER).pack(fill="x", padx=16, pady=(6, 8))

        ri_pref_row = tk.Frame(pd_card, bg=BG_CARD)
        ri_pref_row.pack(fill="x", padx=16, pady=(0, 8))
        tk.Label(ri_pref_row, text="Reel input:", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._dropdown(
            ri_pref_row,
            ["Mouse", "Space"],
            self._reel_input_var,
            command=self._on_reel_input_change,
            width=116,
        ).pack(side="left", padx=(8, 12))
        tk.Label(
            ri_pref_row,
            text="Space leaves M1 free for Lullaby beat clicks & custom click triggers",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
        ).pack(side="left")

        sw_grid = tk.Frame(pd_card, bg=BG_CARD)
        sw_grid.pack(fill="x", padx=16, pady=(0, 11))
        sw_grid.grid_columnconfigure((0, 1), weight=1, uniform="sw")
        self._adaptive_bar_var = tk.BooleanVar(value=self.config.pd.adaptive_bar_scaling)
        self._focus_var = tk.BooleanVar(value=self.config.require_window_focus)
        self._invert_dir_var = tk.BooleanVar(value=self.config.pd.invert_direction)
        self._corner_fail_var = tk.BooleanVar(value=self.config.utilities.corner_failsafe_enabled)
        self._progress_verify_var = tk.BooleanVar(value=self.config.utilities.progress_catch_verify)
        self._switch(sw_grid, "Adaptive bar-width scaling", self._adaptive_bar_var, command=self._save_config_quiet).grid(row=0, column=0, sticky="w", pady=3)
        self._switch(sw_grid, "Pause when Roblox unfocused", self._focus_var, command=self._save_config_quiet).grid(row=0, column=1, sticky="w", pady=3)
        self._switch(sw_grid, "Invert reel direction", self._invert_dir_var, command=self._save_config_quiet).grid(row=1, column=0, sticky="w", pady=3)
        self._switch(sw_grid, "Top-left corner panic stop", self._corner_fail_var, command=self._save_config_quiet).grid(row=1, column=1, sticky="w", pady=3)
        self._switch(sw_grid, "Verify catch via progress bar", self._progress_verify_var, command=self._save_config_quiet).grid(row=2, column=0, sticky="w", pady=3)

        # Card 1B: Special Rod Minigames (Lullaby, Tranquility 4K, Black Fairy, Dreambreaker, Record Breaker, etc.)
        sr = self.config.special_rods
        while len(sr.custom_triggers) < 4:
            sr.custom_triggers.append(CustomActionTrigger())
        sr_card = self._card(page)
        sr_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            sr_card,
            text="SPECIAL ROD MINIGAMES",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=16, pady=(11, 6))

        sr_row1 = tk.Frame(sr_card, bg=BG_CARD)
        sr_row1.pack(fill="x", padx=16, pady=(2, 8))

        self._special_key_labels = {
            "shift": "Shift",
            "f": "F",
            "ctrl": "Ctrl",
            "alt": "Alt",
            "space": "Space",
            "right_click": "Right Click",
        }
        self._special_key_by_label = {v: k for k, v in self._special_key_labels.items()}
        init_skey_lbl = self._special_key_labels.get(sr.special_action_key.strip().lower(), "Shift")
        self._special_key_var = tk.StringVar(value=init_skey_lbl)
        tk.Label(sr_row1, text="Special Action key:", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._dropdown(
            sr_row1,
            list(self._special_key_labels.values()),
            self._special_key_var,
            command=lambda _v: self._save_config_quiet(),
            width=120,
        ).pack(side="left", padx=(8, 20))

        init_rhythm_lbl = next(
            (lbl for lbl, spec in RHYTHM_KEY_PRESETS.items() if spec == sr.rhythm_keys),
            "D F J K (Default)",
        )
        self._rhythm_keys_var = tk.StringVar(value=init_rhythm_lbl)
        tk.Label(sr_row1, text="Tranquility 4K keys:", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._dropdown(
            sr_row1,
            list(RHYTHM_KEY_PRESETS.keys()),
            self._rhythm_keys_var,
            command=lambda _v: self._save_config_quiet(),
            width=165,
        ).pack(side="left", padx=(8, 0))

        tk.Frame(sr_card, height=1, bg=DIVIDER).pack(fill="x", padx=16, pady=(2, 8))

        sr_grid = tk.Frame(sr_card, bg=BG_CARD)
        sr_grid.pack(fill="x", padx=16, pady=(0, 8))
        sr_grid.grid_columnconfigure((0, 1), weight=1, uniform="srsw")
        self._sr_auto_invert_var = tk.BooleanVar(value=sr.auto_invert_detect)
        self._sr_auto_rhythm_var = tk.BooleanVar(value=sr.auto_rhythm_detect)
        self._sr_auto_qte_var = tk.BooleanVar(value=sr.auto_qte_assist)
        self._sr_lullaby_strict_var = tk.BooleanVar(value=sr.lullaby_strict_zero_miss)
        self._sr_lullaby_tap_var = tk.BooleanVar(value=sr.lullaby_auto_tap_beats)
        self._sr_upscroll_var = tk.BooleanVar(value=sr.rhythm_upscroll)

        self._switch(sr_grid, "Auto-invert (Dreambreaker)", self._sr_auto_invert_var, command=self._save_config_quiet).grid(row=0, column=0, sticky="w", pady=3)
        self._switch(sr_grid, "Auto 4K rhythm (Tranquility)", self._sr_auto_rhythm_var, command=self._save_config_quiet).grid(row=0, column=1, sticky="w", pady=3)
        self._switch(sr_grid, "Auto center-QTE assist", self._sr_auto_qte_var, command=self._save_config_quiet).grid(row=1, column=0, sticky="w", pady=3)
        self._switch(sr_grid, "Tranquility Upscroll mode", self._sr_upscroll_var, command=self._save_config_quiet).grid(row=1, column=1, sticky="w", pady=3)
        self._switch(sr_grid, "Lullaby strict 0-miss gate", self._sr_lullaby_strict_var, command=self._save_config_quiet).grid(row=2, column=0, sticky="w", pady=3)
        self._switch(sr_grid, "Lullaby auto-tap fresh beats", self._sr_lullaby_tap_var, command=self._save_config_quiet).grid(row=2, column=1, sticky="w", pady=3)

        # Custom Spot + Color Action Triggers (4 slots, normalized window coords, fires key or "click")
        tk.Frame(sr_card, height=1, bg=DIVIDER).pack(fill="x", padx=16, pady=(4, 8))
        trig_hdr = tk.Frame(sr_card, bg=BG_CARD)
        trig_hdr.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(
            trig_hdr,
            text="CUSTOM ACTION TRIGGERS (SPOT + COLOR)",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        tk.Label(
            trig_hdr,
            text="Fires key or 'click' once when spot matches color",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
        ).pack(side="right")

        self._trigger_rows = []
        for idx in range(4):
            trig = sr.custom_triggers[idx]
            trow = tk.Frame(sr_card, bg=BG_CARD)
            trow.pack(fill="x", padx=16, pady=(2, 5 if idx < 3 else 11))

            sw_hex = trig.hex if trig.has_color else "#181920"
            if HAS_CTK:
                sw = ctk.CTkFrame(
                    trow, width=18, height=18, fg_color=sw_hex, border_color="#343847", border_width=1, corner_radius=5
                )
                sw.pack_propagate(False)
            else:
                sw = tk.Canvas(trow, width=16, height=16, bg=sw_hex, highlightthickness=1, highlightbackground=BORDER)
            sw.pack(side="left", padx=(0, 8))

            name_e = self._entry(trow, None, width=116, placeholder=f"Slot {idx + 1} label")
            if trig.name:
                name_e.insert(0, trig.name)
            name_e.pack(side="left", padx=(0, 6))
            name_e.bind("<FocusOut>", lambda _e: self._save_config_quiet())

            key_e = self._entry(trow, None, width=68, placeholder="e / click")
            if trig.key:
                key_e.insert(0, trig.key)
            key_e.pack(side="left", padx=(0, 8))
            key_e.bind("<FocusOut>", lambda _e: self._save_config_quiet())

            spot_var = tk.StringVar(
                value=(f"({trig.x:.2f},{trig.y:.2f}) {trig.hex}" if (trig.has_color and trig.x >= 0.0) else "Spot not set")
            )
            tk.Label(trow, textvariable=spot_var, bg=BG_CARD, fg=TEXT_DIM, font=("Consolas", 8), anchor="w").pack(
                side="left", fill="x", expand=True, padx=(0, 6)
            )

            self._action_btn(
                trow,
                "×",
                command=lambda i=idx: self._clear_trigger_slot(i),
                bg=BG_WELL,
                hover="#2B1620",
                fg=TEXT_SUB,
                border=BORDER,
                width=28,
                height=26,
            ).pack(side="right", padx=(5, 0))

            self._action_btn(
                trow,
                "Pick Spot",
                command=lambda i=idx: self._start_trigger_pick(i),
                bg=BG_SURFACE,
                hover=BG_SURFACE_HOVER,
                fg=ACCENT,
                border=BORDER,
                width=78,
                height=26,
            ).pack(side="right")

            self._trigger_rows.append(
                {
                    "swatch": sw,
                    "name_entry": name_e,
                    "key_entry": key_e,
                    "spot_var": spot_var,
                }
            )

        # Card 2: Discord Webhook + Target Window
        wh_card = self._card(page)
        wh_card.pack(fill="x", pady=(0, 10))
        wh_hdr = tk.Frame(wh_card, bg=BG_CARD)
        wh_hdr.pack(fill="x", padx=16, pady=(11, 5))
        tk.Label(wh_hdr, text="WEBHOOK & WINDOW", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(side="left")
        self._wh_status_var = tk.StringVar(value="")
        self._wh_status_lbl = tk.Label(
            wh_hdr, textvariable=self._wh_status_var, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")
        )
        self._wh_status_lbl.pack(side="right")

        wr1 = tk.Frame(wh_card, bg=BG_CARD)
        wr1.pack(fill="x", padx=16, pady=(2, 7))
        self._wh_url_entry = self._entry(wr1, None, width=360, placeholder="https://discord.com/api/webhooks/...")
        if self.config.webhook.url:
            self._wh_url_entry.insert(0, self.config.webhook.url)
        self._wh_url_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._wh_every_var = tk.StringVar(value=str(self.config.webhook.notify_every_n_catches))
        tk.Label(wr1, text="Every", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._entry(wr1, self._wh_every_var, width=44).pack(side="left", padx=4)
        self._wh_test_btn = self._action_btn(
            wr1, "Test", command=self._test_webhook, bg=BG_SURFACE, hover=BG_SURFACE_HOVER, fg=ACCENT, border=BORDER, width=64, height=30
        )
        self._wh_test_btn.pack(side="right", padx=(6, 0))

        wr2 = tk.Frame(wh_card, bg=BG_CARD)
        wr2.pack(fill="x", padx=16, pady=(2, 7))
        tk.Label(wr2, text="Target window:", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._win_title_var = tk.StringVar(value=self.config.window_title)
        self._entry(wr2, self._win_title_var, width=130).pack(side="left", padx=(6, 16))
        tk.Label(wr2, text="UI Nav key:", bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 9)).pack(side="left")
        self._ui_nav_var = tk.StringVar(value=self.config.shake.ui_nav_key)
        self._entry(wr2, self._ui_nav_var, width=44).pack(side="left", padx=6)

        wr3 = tk.Frame(wh_card, bg=BG_CARD)
        wr3.pack(fill="x", padx=16, pady=(2, 11))
        wr3.grid_columnconfigure((0, 1), weight=1, uniform="whsw")
        self._wh_start_stop_var = tk.BooleanVar(value=self.config.webhook.notify_on_start_stop)
        self._wh_timeout_var = tk.BooleanVar(value=self.config.webhook.notify_on_timeout_alert)
        self._switch(wr3, "Start / Stop alerts", self._wh_start_stop_var, command=self._save_config_quiet).grid(row=0, column=0, sticky="w", pady=2)
        self._switch(wr3, "Timeout recovery alerts", self._wh_timeout_var, command=self._save_config_quiet).grid(row=0, column=1, sticky="w", pady=2)

        # Card 3: Auto-Update
        upd_card = self._card(page)
        upd_card.pack(fill="x", pady=(0, 10))
        uhdr = tk.Frame(upd_card, bg=BG_CARD)
        uhdr.pack(fill="x", padx=16, pady=(11, 5))
        tk.Label(uhdr, text="AUTO-UPDATE", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(side="left")
        ver_pill = self._card(uhdr, bg=ACCENT_TINT, border=ACCENT_BORDER, radius=5)
        ver_pill.pack(side="left", padx=(8, 0))
        tk.Label(ver_pill, text=f"v{__version__}", bg=ACCENT_TINT, fg=ACCENT, font=("Consolas", 7, "bold")).pack(padx=6, pady=1)
        self._upd_status_var = tk.StringVar(
            value="Ready — set a GitHub repo or manifest URL, or apply a .zip"
            if not self.config.updates.source.strip()
            else f"Source configured · v{__version__}"
        )
        self._upd_status_lbl = tk.Label(
            uhdr, textvariable=self._upd_status_var, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")
        )
        self._upd_status_lbl.pack(side="right")

        ur1 = tk.Frame(upd_card, bg=BG_CARD)
        ur1.pack(fill="x", padx=16, pady=(2, 7))
        self._upd_source_entry = self._entry(
            ur1, None, width=280, placeholder="owner/repo  or  https://.../version.json"
        )
        if self.config.updates.source:
            self._upd_source_entry.insert(0, self.config.updates.source)
        self._upd_source_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._upd_source_entry.bind("<FocusOut>", lambda _e: self._save_config_quiet())
        self._upd_source_entry.bind("<Return>", lambda _e: self._check_updates_now())

        self._upd_zip_btn = self._action_btn(
            ur1,
            "Apply .zip",
            command=self._apply_local_zip_update,
            bg=BG_WELL,
            hover=BG_SURFACE,
            fg=TEXT_SUB,
            border=BORDER,
            width=82,
            height=30,
        )
        self._upd_zip_btn.pack(side="right", padx=(6, 0))

        self._upd_install_btn = self._action_btn(
            ur1,
            "Install",
            command=self._install_pending_update,
            bg=BG_WELL,
            hover=BG_SURFACE,
            fg=TEXT_DIM,
            border=BORDER,
            width=72,
            height=30,
        )
        self._upd_install_btn.pack(side="right", padx=(6, 0))

        self._upd_check_btn = self._action_btn(
            ur1,
            "Check",
            command=self._check_updates_now,
            bg=BG_SURFACE,
            hover=BG_SURFACE_HOVER,
            fg=ACCENT,
            border=BORDER,
            width=72,
            height=30,
        )
        self._upd_check_btn.pack(side="right")

        ur2 = tk.Frame(upd_card, bg=BG_CARD)
        ur2.pack(fill="x", padx=16, pady=(2, 11))
        ur2.grid_columnconfigure((0, 1), weight=1, uniform="updsw")
        self._upd_auto_check_var = tk.BooleanVar(value=self.config.updates.auto_check_on_startup)
        self._upd_auto_install_var = tk.BooleanVar(value=self.config.updates.auto_install)
        self._switch(ur2, "Auto-check on startup", self._upd_auto_check_var, command=self._save_config_quiet).grid(row=0, column=0, sticky="w", pady=2)
        self._switch(ur2, "Auto-install updates", self._upd_auto_install_var, command=self._save_config_quiet).grid(row=0, column=1, sticky="w", pady=2)

        # Card 4: Console Log
        log_card = self._card(page)
        log_card.pack(fill="x", pady=(0, 6))
        lh2 = tk.Frame(log_card, bg=BG_CARD)
        lh2.pack(fill="x", padx=16, pady=(10, 4))
        tk.Label(lh2, text="EVENT LOG", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(side="left")
        self._action_btn(
            lh2, "Clear", command=self._clear_logs, bg=BG_WELL, hover=BG_SURFACE, fg=TEXT_SUB, border=BORDER, width=58, height=24
        ).pack(side="right")
        self._copy_logs_btn = self._action_btn(
            lh2, "Copy", command=self._copy_logs, bg=BG_WELL, hover=BG_SURFACE, fg=ACCENT, border=BORDER, width=64, height=24
        )
        self._copy_logs_btn.pack(side="right", padx=(0, 6))
        self._log_text = tk.Text(
            log_card,
            height=6,
            bg=BG_WELL,
            fg=TEXT_SUB,
            font=("Consolas", 9),
            state="disabled",
            wrap="word",
            bd=0,
            highlightthickness=1,
            highlightbackground=DIVIDER,
            padx=10,
            pady=8,
        )
        self._log_text.pack(fill="x", padx=16, pady=(2, 12))

    # ================================================================== Event Handlers

    def _on_smooth_slide(self, v) -> None:
        val = round(float(v), 2)
        self._smooth_txt.set(f"{val:.2f}")
        self.config.pd.kp = val
        self.engine.update_config(self.config)

    def _on_tracking_style_change(self, style: str) -> None:
        self._tracking_style_var.set(style)
        self.config.tracking_style = style
        self.config.pd.tracking_method = style
        if hasattr(self, "_active_prof_tag_var"):
            self._active_prof_tag_var.set(style.upper())
        presets = {
            "Auto": (1.25, 0.24, 0.08, 3.5),
            "Hybrid": (1.25, 0.24, 0.08, 3.5),
            "Predict": (1.60, 0.25, 0.14, 1.8),
            "Spam": (1.08, 0.27, 0.05, 5.2),
        }
        kp, kdb, kdf, dz = presets.get(style, (1.25, 0.24, 0.08, 3.5))
        self.config.pd.kp = kp
        self.config.pd.kd_bar = kdb
        self.config.pd.kd_fish = kdf
        self.config.pd.deadzone_px = dz
        self._smooth_var.set(kp)
        self._smooth_txt.set(f"{kp:.2f}")
        self._kd_bar_var.set(kdb)
        self._kd_fish_var.set(kdf)
        self._deadzone_var.set(dz)
        for k, v in [("kd_bar", kdb), ("kd_fish", kdf), ("deadzone", dz)]:
            if k in self._pref_slider_vars:
                self._pref_slider_vars[k].set(self._fmt_num(v))
        self._apply_and_save()

    def _on_session_quick_change(self, _val: str) -> None:
        if hasattr(self, "_rod_mode_var"):
            rm = self._rod_mode_var.get()
            self.config.special_rods.rod_mode = rm if rm in SPECIAL_ROD_MODES else "Auto"
            if hasattr(self, "_rod_mode_sub_var"):
                self._rod_mode_sub_var.set(self._describe_rod_mode(self.config.special_rods.rod_mode))
        self.config.cast.use_visual_meter = self._cast_mode_var.get() == "Visual Perfect"
        spd = self._shake_speed_var.get()
        if spd == "Auto":
            self.config.shake.mode = "auto"
            self.config.shake.click_delay_ms = 95
            self.config.shake.nav_delay_ms = 95
        elif spd == "Click Vision":
            self.config.shake.mode = "click"
            self.config.shake.click_delay_ms = 90
        else:
            self.config.shake.mode = "navigation"
            self.config.shake.nav_delay_ms = {"Ultra": 65, "Fast": 90, "Normal": 135}.get(spd, 95)
        if hasattr(self, "_shake_sub_var"):
            self._shake_sub_var.set(self._describe_shake_mode(spd))
        if hasattr(self, "_shake_delay_var"):
            self._shake_delay_var.set(float(self.config.shake.click_delay_ms))
            if "shake_delay" in self._pref_slider_vars:
                self._pref_slider_vars["shake_delay"].set(self._fmt_num(float(self.config.shake.click_delay_ms)))
        self.config.utilities.rod_slot_key = self._rod_slot_var.get()
        self.config.session_mode = self._session_mode_var.get()
        self._sess_mode_var.set(
            "Casting · Automatic" if self.config.session_mode == "Fully active" else "Casting · Manual"
        )
        self._apply_and_save()

    def _on_reel_input_change(self, val: str) -> None:
        cleaned = "Space" if str(val).strip().lower() == "space" else "Mouse"
        self._reel_input_var.set(cleaned)
        self.config.pd.reel_input = cleaned
        self._apply_and_save()
        self.push_log(f"Reel input set to {cleaned}")

    def _set_overlay_enabled(self, enabled: bool) -> None:
        self.config.overlay.enabled = enabled
        self.config.show_overlay = enabled
        if enabled:
            self.overlay.show()
        else:
            self.overlay.hide()
        self._refresh_overlay_selectors()
        save_config(self.config, self.config_path)
        self._refresh_once()

    def _set_overlay_fps(self, fps: int) -> None:
        self.config.overlay.refresh_fps = fps
        self._refresh_overlay_selectors()
        save_config(self.config, self.config_path)
        self._refresh_once()

    def _set_overlay_pos(self, pos: str) -> None:
        self.config.overlay.position = pos
        self._refresh_overlay_selectors()
        save_config(self.config, self.config_path)
        self._refresh_once()

    def _set_overlay_opacity(self, opacity: int) -> None:
        self.config.overlay.opacity = opacity
        self._refresh_overlay_selectors()
        save_config(self.config, self.config_path)
        self._refresh_once()

    def _refresh_overlay_selectors(self) -> None:
        for val, btn in self._overlay_on_btns.items():
            self._style_segment(btn, val == self.config.overlay.enabled)
        for val, btn in self._overlay_fps_btns.items():
            self._style_segment(btn, val == self.config.overlay.refresh_fps)
        for val, btn in self._overlay_pos_btns.items():
            self._style_segment(btn, val == self.config.overlay.position)
        for val, btn in self._overlay_op_btns.items():
            self._style_segment(btn, val == self.config.overlay.opacity)

    def _apply_profile(self, prof: RodProfile) -> None:
        prof.apply_to(self.config)
        self._active_prof_var.set(prof.name)
        if hasattr(self, "_active_prof_tag_var"):
            tag = (
                self.config.special_rods.rod_mode.upper()
                if self.config.special_rods.rod_mode != "Auto"
                else prof.pd.tracking_method.upper()
            )
            self._active_prof_tag_var.set(tag[:10])
        if hasattr(self, "_rod_mode_var"):
            self._rod_mode_var.set(self.config.special_rods.rod_mode)
            if hasattr(self, "_rod_mode_sub_var"):
                self._rod_mode_sub_var.set(self._describe_rod_mode(self.config.special_rods.rod_mode))
        if hasattr(self, "_reel_input_var"):
            self._reel_input_var.set(
                self.config.pd.reel_input if self.config.pd.reel_input in ("Mouse", "Space") else "Mouse"
            )
        self._tracking_style_var.set(prof.pd.tracking_method)
        self._cast_mode_var.set("Visual Perfect" if prof.cast.use_visual_meter else "Timed")
        if prof.shake.mode == "auto":
            shake_lbl = "Auto"
        elif prof.shake.mode == "click":
            shake_lbl = "Click Vision"
        else:
            shake_lbl = (
                "Ultra"
                if prof.shake.nav_delay_ms <= 70
                else ("Fast" if prof.shake.nav_delay_ms <= 105 else "Normal")
            )
        self._shake_speed_var.set(shake_lbl)
        if hasattr(self, "_shake_sub_var"):
            self._shake_sub_var.set(self._describe_shake_mode(shake_lbl))
        self._smooth_var.set(prof.pd.kp)
        self._smooth_txt.set(f"{prof.pd.kp:.2f}")
        self._kd_bar_var.set(prof.pd.kd_bar)
        self._kd_fish_var.set(prof.pd.kd_fish)
        self._deadzone_var.set(prof.pd.deadzone_px)
        self._edge_clamp_var.set(prof.pd.edge_clamp_ratio)
        self._cast_hold_var.set(float(prof.cast.hold_ms))
        if hasattr(self, "_shake_delay_var"):
            self._shake_delay_var.set(float(prof.shake.click_delay_ms))
        if hasattr(self, "_shake_timeout_var"):
            self._shake_timeout_var.set(float(prof.shake.timeout_s))
        self._adaptive_bar_var.set(prof.pd.adaptive_bar_scaling)
        self._invert_dir_var.set(prof.pd.invert_direction)
        for k, v in [
            ("kd_bar", prof.pd.kd_bar),
            ("kd_fish", prof.pd.kd_fish),
            ("deadzone", prof.pd.deadzone_px),
            ("edge", prof.pd.edge_clamp_ratio),
            ("cast_hold", float(prof.cast.hold_ms)),
            ("shake_delay", float(prof.shake.click_delay_ms)),
            ("shake_timeout", float(prof.shake.timeout_s)),
        ]:
            if k in self._pref_slider_vars:
                self._pref_slider_vars[k].set(self._fmt_num(v))
        self.engine.update_config(self.config)
        save_config(self.config, self.config_path)
        self._rebuild_profile_cards()
        self.push_log(f"Loaded profile: {prof.name} ({prof.pd.tracking_method})")

    def _save_custom_profile(self) -> None:
        name = self._new_prof_name_entry.get().strip()
        if not name:
            messagebox.showwarning("Profile Name", "Enter a name for the custom profile.")
            return
        self._apply_ui_to_config()
        prof = self.profiles.save_from_config(name, self._new_prof_desc_entry.get(), self.config)
        self.config.active_profile = prof.name
        self._active_prof_var.set(prof.name)
        save_config(self.config, self.config_path)
        self._new_prof_name_entry.delete(0, "end")
        self._new_prof_desc_entry.delete(0, "end")
        self._rebuild_profile_cards()
        self.push_log(f"Saved custom profile: {prof.name}")

    def _delete_profile(self, name: str) -> None:
        if self.profiles.delete(name):
            if self.config.active_profile == name:
                self.config.active_profile = "Auto-Detect Rod"
                self._active_prof_var.set(self.config.active_profile)
                save_config(self.config, self.config_path)
            self._rebuild_profile_cards()
            self.push_log(f"Deleted profile: {name}")

    def _test_webhook(self) -> None:
        url = self._wh_url_entry.get().strip()
        self._wh_status_var.set("Sending test…")
        self._wh_status_lbl.configure(fg=TEXT_SUB)
        self.push_log("Sending test Discord webhook...")

        def _worker():
            ok, msg = DiscordWebhookNotifier(self.config.webhook).send_test_sync(url)
            self.push_log(f"Webhook test {'OK' if ok else 'FAILED'}: {msg}")

            def _ui_done():
                if ok:
                    self._wh_status_var.set(f"✓ Connected ({msg})")
                    self._wh_status_lbl.configure(fg=GREEN)
                    self.config.webhook.url = url
                    self.config.webhook.enabled = True
                    self._wh_enabled_var.set(True)
                    if "webhooks" in self._extra_status_vars:
                        self._extra_status_vars["webhooks"].set("• On")
                        self._extra_status_lbls["webhooks"].configure(fg=ACCENT, bg=ACCENT_TINT)
                        if HAS_CTK and "webhooks" in self._extra_status_pills:
                            self._extra_status_pills["webhooks"].configure(fg_color=ACCENT_TINT, border_color=ACCENT_BORDER)
                        if HAS_CTK and "webhooks" in self._extra_cards:
                            self._extra_cards["webhooks"].configure(border_color="#352B57")
                    self._refresh_extra_active_badge()
                    self.engine.update_config(self.config)
                    save_config(self.config, self.config_path)
                else:
                    short_err = msg if len(msg) <= 44 else (msg[:41] + "...")
                    self._wh_status_var.set(f"✗ {short_err}")
                    self._wh_status_lbl.configure(fg=ROSE)

            try:
                self.root.after(0, _ui_done)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _get_point_xy(self, target_key: str) -> tuple[float, float]:
        u = self.config.utilities
        if target_key == "aquarium":
            return u.aquarium_click_x, u.aquarium_click_y
        if target_key == "sell":
            return u.sell_click_x, u.sell_click_y
        if target_key == "appraise":
            return u.appraise_click_x, u.appraise_click_y
        return 0.5, 0.5

    def _reset_session_stats(self) -> None:
        self.engine.reset_stats()
        self._refresh_once()
        if hasattr(self, "_reset_stats_btn"):
            self._flash_button(self._reset_stats_btn, "Done", "Reset", ms=900)

    def _flash_button(self, btn, temp_text: str, orig_text: Optional[str] = None, ms: int = 1200) -> None:
        try:
            current = orig_text if orig_text is not None else btn.cget("text")
            if current == temp_text:
                return
            btn.configure(text=temp_text)
            self.root.after(ms, lambda: btn.configure(text=current) if btn.winfo_exists() else None)
        except Exception:
            pass

    def _save_config_quiet(self) -> None:
        try:
            self._apply_ui_to_config()
            save_config(self.config, self.config_path)
        except Exception:
            pass

    def _save_with_feedback(self, btn, temp_text: str = "Saved ✓") -> None:
        self._apply_and_save()
        self._flash_button(btn, temp_text)

    def _get_capture_delay_ms(self) -> int:
        try:
            sec = max(0.0, min(10.0, float(self._delay_var.get())))
        except ValueError:
            sec = 2.0
        return int(sec * 1000)

    def _prepare_capture_overlay(self) -> bool:
        """Temporarily hide tidecast + HUD and bring Roblox forward before freezing the screen."""
        was_overlay_visible = self.overlay.visible
        if was_overlay_visible:
            self.overlay.hide()
        try:
            self.root.withdraw()
        except Exception:
            pass
        try:
            self.input_driver.focus_window(self.config.window_title)
        except Exception:
            pass
        return was_overlay_visible

    def _restore_after_capture(self, was_overlay_visible: bool) -> None:
        """Restore tidecast window and HUD cleanly after picking or canceling."""
        try:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
        except Exception:
            pass
        if was_overlay_visible and self.config.overlay.enabled:
            self.overlay.show()

    def _test_vision_now(self) -> None:
        """Grab one snapshot of reel_roi right now, verify lock, and save debug_detection.png."""
        win_rect = self.input_driver.get_window_rect(self.config.window_title)
        source_label = self.config.window_title if win_rect is not None else "Primary monitor"
        if win_rect is None:
            win_rect = self.capturer.get_primary_screen_rect()
        roi_rect = self.config.reel_roi.to_rect(win_rect)
        out_path = str(self.config_path.parent / "debug_detection.png")
        try:
            frame = self.capturer.grab(roi_rect)
            det = detect_minigame_bar(frame, self.config.colors)
            prog = (
                detect_progress_bar_fill(frame, det.band_rows, det.track_left, det.track_right)
                if det.active
                else None
            )
            render_detection_diagnostic(frame, det, out_path=out_path, progress=prog)
        except Exception as exc:
            self._cal_hero_title_var.set("●  Capture Error")
            self._cal_hero_title_lbl.configure(fg=ROSE)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#592434")
            self._cal_hero_sub_var.set(f"Could not capture {source_label}: {exc}")
            self.push_log(f"Test Vision error: {exc}")
            return

        if det.active and det.bar_left is not None and det.bar_right is not None:
            pct = int(round(det.bar_ratio * 100)) if det.bar_ratio > 0 else 0
            if det.bar_ratio >= 0.275:
                tier = "Wide Rod"
            elif det.bar_ratio > 0 and det.bar_ratio < 0.145:
                tier = "Narrow Rod"
            else:
                tier = "Balanced Rod"
            fish_str = f"Fish x={det.fish_x:.0f}" if det.fish_x is not None else "Fish pending"
            prog_str = f" · Prog {int(round(prog * 100))}%" if prog is not None else ""
            self._cal_hero_title_var.set(f"●  Vision Locked · {tier} ({pct}% bar)")
            self._cal_hero_title_lbl.configure(fg=GREEN)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#24593C")
            self._cal_hero_sub_var.set(
                f"{source_label} · {fish_str} · Bar [{det.bar_left:.0f}..{det.bar_right:.0f}]{prog_str} · Saved debug_detection.png"
            )
            self.push_log(f"Test Vision LOCKED: {tier} ({pct}%), {fish_str}{prog_str} -> {out_path}")
        else:
            self._cal_hero_title_var.set("●  Vision Ready · No Minigame Bar Visible")
            self._cal_hero_title_lbl.configure(fg=AMBER)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#594624")
            self._cal_hero_sub_var.set(
                f"Checked {source_label} ({roi_rect.width}×{roi_rect.height}px ROI). Start reeling a fish in Roblox, then click Test Vision."
            )
            self.push_log(f"Test Vision: no active bar found in {source_label} ROI ({roi_rect.width}x{roi_rect.height})")

    def _run_detection_test_now(self, countdown_s: int = 5) -> None:
        """
        Tideline-inspired 5-second live rod detection test:
          1. Counts down 5s while focusing Roblox (live countdown shown in-app AND on floating HUD).
          2. Runs a multi-frame burst scan of the minigame bar, upper watchband & rhythm highway.
          3. Identifies the rod / bar style / estimated Control stat, saves debug_detection.png,
             and opens a clean preview dialog with 1-click Apply Rod Settings.
        """
        if self._detect_test_busy:
            return
        self._detect_test_busy = True
        self._apply_ui_to_config()
        out_path = str(self.config_path.parent / "debug_detection.png")
        try:
            self.input_driver.focus_window(self.config.window_title)
        except Exception:
            pass

        def _set_btn_text(sess_txt: str, cal_txt: str) -> None:
            for attr, txt in (("_test_det_btn", sess_txt), ("_test_vision_btn", cal_txt)):
                btn = getattr(self, attr, None)
                if btn is not None:
                    try:
                        btn.configure(text=txt)
                    except Exception:
                        pass

        def _tick(rem: int) -> None:
            if rem > 0:
                _set_btn_text(f"Go to Roblox · {rem}s…", f"Testing {rem}s…")
                self._sess_live_bar_var.set(f"Go to Roblox & reel a fish ({rem}s)…")
                self.engine.set_test_banner(f"Test Detection · {rem}s (reel fish)")
                self.root.after(1000, lambda r=rem - 1: _tick(r))
                return

            _set_btn_text("Scanning rod bar…", "Scanning…")
            self._sess_live_bar_var.set("Scanning rod bar & special UI…")
            self.engine.set_test_banner("Scanning rod bar…")

            def _worker() -> None:
                try:
                    det, rod_id, saved_path = self.engine.run_rod_detection_test(
                        out_path, scan_frames=10, sample_interval_s=0.065
                    )
                    err_txt = ""
                except Exception as exc:
                    det, rod_id, saved_path, err_txt = None, None, out_path, str(exc)

                def _done() -> None:
                    self._detect_test_busy = False
                    _set_btn_text("Test Detection  (5s)", "Test Rod (5s)")
                    if err_txt or rod_id is None:
                        self.engine.set_test_banner("")
                        self._sess_live_bar_var.set(f"Test error: {err_txt[:28]}")
                        self.push_log(f"Test Detection error: {err_txt}")
                        return

                    if rod_id.detected:
                        pct_tag = f" ({int(round(rod_id.bar_ratio * 100))}%)" if rod_id.bar_ratio > 0 else ""
                        banner_ok = f"✓ {rod_id.rod_name}{pct_tag}"
                        self.engine.set_test_banner(banner_ok)
                        self._sess_live_bar_var.set(banner_ok[:36])
                        self._active_prof_var.set(f"{rod_id.rod_name}{pct_tag}")
                        if hasattr(self, "_cal_hero_title_var"):
                            self._cal_hero_title_var.set(f"●  {rod_id.rod_name}{pct_tag}")
                            self._cal_hero_title_lbl.configure(fg=GREEN)
                            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                                self._cal_hero_card.configure(border_color="#24593C")
                            self._cal_hero_sub_var.set(rod_id.details)
                    else:
                        self.engine.set_test_banner("✗ No rod bar found")
                        self._sess_live_bar_var.set("No rod bar seen — try while reeling")
                        if hasattr(self, "_cal_hero_title_var"):
                            self._cal_hero_title_var.set("●  No Rod Bar Detected")
                            self._cal_hero_title_lbl.configure(fg=AMBER)
                            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                                self._cal_hero_card.configure(border_color="#594624")
                            self._cal_hero_sub_var.set(rod_id.details)

                    self.root.after(4200, lambda: self.engine.set_test_banner(""))
                    self.push_log(f"Test Detection -> {rod_id.summary} (saved {saved_path})")
                    self._show_rod_detection_dialog(rod_id)

                try:
                    self.root.after(0, _done)
                except Exception:
                    self._detect_test_busy = False
                    self.engine.set_test_banner("")

            threading.Thread(target=_worker, name="RodDetectionTest", daemon=True).start()

        self.push_log(f"Test Detection started — switch to Roblox & reel a fish ({countdown_s}s countdown)...")
        _tick(max(1, int(countdown_s)))

    def _apply_detected_rod(self, rod_id: RodIdentification) -> None:
        """Apply the rod mode & recommended profile identified by Test Detection and save config."""
        if not rod_id.detected:
            return
        # Load matching built-in profile if available (preserves user's reel_input!)
        matched_prof = None
        for prof in self.profiles.list_profiles():
            if prof.name == rod_id.recommended_profile:
                matched_prof = prof
                break
        if matched_prof is not None:
            self._apply_profile(matched_prof)
        if rod_id.rod_mode in SPECIAL_ROD_MODES:
            self.config.special_rods.rod_mode = rod_id.rod_mode
            if hasattr(self, "_rod_mode_var"):
                self._rod_mode_var.set(rod_id.rod_mode)
            if hasattr(self, "_rod_mode_sub_var"):
                self._rod_mode_sub_var.set(self._describe_rod_mode(rod_id.rod_mode))
        if hasattr(self, "_active_prof_tag_var"):
            tag = (
                rod_id.rod_mode.upper()[:10]
                if rod_id.rod_mode != "Auto"
                else rod_id.recommended_tracking.upper()[:10]
            )
            self._active_prof_tag_var.set(tag)
        self.engine.update_config(self.config)
        save_config(self.config, self.config_path)
        self.push_log(
            f"Applied detected rod: {rod_id.rod_name} (mode={self.config.special_rods.rod_mode}, "
            f"profile={self.config.active_profile})"
        )

    def _show_rod_detection_dialog(self, rod_id: RodIdentification) -> tk.Toplevel:
        """Show a sleek matte-graphite modal with the captured rod bar preview & 1-click Apply."""
        try:
            self.root.deiconify()
            self.root.lift()
        except Exception:
            pass

        dlg = tk.Toplevel(self.root)
        dlg.title("tidecast. — Rod Detection Result")
        dlg.configure(bg=BG_MAIN)
        dlg.resizable(False, False)
        dlg.transient(self.root)

        wrap = tk.Frame(dlg, bg=BG_MAIN)
        wrap.pack(fill="both", expand=True, padx=18, pady=16)

        # Header row: Detected Rod Title + Confidence Badge
        hdr = tk.Frame(wrap, bg=BG_MAIN)
        hdr.pack(fill="x", pady=(0, 10))
        title_col = GREEN if rod_id.detected else AMBER
        tk.Label(
            hdr,
            text=f"●  {rod_id.rod_name}",
            bg=BG_MAIN,
            fg=title_col,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")

        badge_bg = "#13291E" if rod_id.detected else "#2B2112"
        badge_bd = "#24593C" if rod_id.detected else "#594624"
        badge = self._card(hdr, bg=badge_bg, border=badge_bd, radius=6)
        badge.pack(side="right")
        tk.Label(
            badge,
            text=f"{rod_id.confidence.upper()} CONFIDENCE" if rod_id.detected else "NO LOCK",
            bg=badge_bg,
            fg=title_col,
            font=("Consolas", 8, "bold"),
        ).pack(padx=8, pady=3)

        # Annotated Rod Bar Capture Preview Image
        if rod_id.png_path and Path(rod_id.png_path).is_file():
            try:
                raw_img = Image.open(rod_id.png_path).convert("RGB")
                max_w, max_h = 540, 175
                scale = min(max_w / max(1, raw_img.width), max_h / max(1, raw_img.height), 1.0)
                nw = max(120, int(round(raw_img.width * scale)))
                nh = max(48, int(round(raw_img.height * scale)))
                thumb = raw_img.resize((nw, nh), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(thumb)
                dlg._preview_photo = photo  # keep reference alive
                prev_card = self._card(wrap, bg=BG_WELL, border=BORDER, radius=8)
                prev_card.pack(fill="x", pady=(0, 10))
                tk.Label(prev_card, image=photo, bg=BG_WELL, bd=0).pack(padx=6, pady=6)
            except Exception:
                pass

        # Measured Rod & Bar Stats Card
        info_card = self._card(wrap, bg=BG_CARD, border=BORDER, radius=8)
        info_card.pack(fill="x", pady=(0, 12))
        info_in = tk.Frame(info_card, bg=BG_CARD)
        info_in.pack(fill="x", padx=14, pady=10)

        if rod_id.detected:
            pct_str = f"{int(round(rod_id.bar_ratio * 100))}% ({rod_id.bar_width_px:.0f} / {rod_id.track_width_px:.0f} px)" if rod_id.bar_ratio > 0 else "4K Rhythm Highway"
            ctrl_str = f"{rod_id.est_control:+.2f}" if rod_id.est_control is not None else "—"
            prog_str = f"{int(round(rod_id.progress_pct * 100))}%" if rod_id.progress_pct is not None else "Not visible"
            rows = [
                ("Rod Bar Width", pct_str),
                ("Est. Control Stat", ctrl_str),
                ("Recommended Mode", f"{rod_id.rod_mode}  ·  {rod_id.recommended_profile}"),
                ("Auto Tracking Tier", rod_id.recommended_tracking),
                ("Progress Bar", prog_str),
            ]
            for lbl, val in rows:
                r = tk.Frame(info_in, bg=BG_CARD)
                r.pack(fill="x", pady=2)
                tk.Label(r, text=lbl, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9), width=18, anchor="w").pack(side="left")
                tk.Label(r, text=val, bg=BG_CARD, fg=TEXT, font=("Consolas", 9, "bold"), anchor="w").pack(side="left")

            if rod_id.bar_rgb is not None:
                r_col = tk.Frame(info_in, bg=BG_CARD)
                r_col.pack(fill="x", pady=(4, 1))
                tk.Label(r_col, text="Sampled Bar Color", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9), width=18, anchor="w").pack(side="left")
                hex_c = f"#{rod_id.bar_rgb[0]:02X}{rod_id.bar_rgb[1]:02X}{rod_id.bar_rgb[2]:02X}"
                tk.Canvas(r_col, width=16, height=16, bg=hex_c, highlightthickness=1, highlightbackground="#3A3F52").pack(side="left", padx=(0, 8))
                tk.Label(
                    r_col,
                    text=f"{hex_c}  RGB{rod_id.bar_rgb}",
                    bg=BG_CARD,
                    fg=TEXT_SUB,
                    font=("Consolas", 9),
                ).pack(side="left")
        else:
            tk.Label(
                info_in,
                text=rod_id.details,
                bg=BG_CARD,
                fg=TEXT_SUB,
                font=("Segoe UI", 10),
                wraplength=490,
                justify="left",
            ).pack(anchor="w")

        # Footer Action Buttons
        btns = tk.Frame(wrap, bg=BG_MAIN)
        btns.pack(fill="x")

        self._action_btn(
            btns,
            "Close",
            command=dlg.destroy,
            bg=BG_CARD,
            hover=BG_SURFACE,
            fg=TEXT_SUB,
            border=BORDER,
            width=76,
            height=32,
        ).pack(side="right")

        def _retry():
            dlg.destroy()
            self._run_detection_test_now(countdown_s=5)

        self._action_btn(
            btns,
            "Retry (5s)",
            command=_retry,
            bg=BG_SURFACE,
            hover=BG_SURFACE_HOVER,
            fg=TEXT,
            border=BORDER,
            width=92,
            height=32,
        ).pack(side="right", padx=(0, 8))

        if rod_id.png_path and Path(rod_id.png_path).is_file():
            def _open_png():
                if sys.platform == "win32" and hasattr(os, "startfile"):
                    try:
                        os.startfile(rod_id.png_path)
                    except Exception:
                        pass

            self._action_btn(
                btns,
                "Open PNG",
                command=_open_png,
                bg=BG_SURFACE,
                hover=BG_SURFACE_HOVER,
                fg=ACCENT,
                border=BORDER,
                width=92,
                height=32,
            ).pack(side="left")

        if rod_id.detected:
            def _apply_and_close():
                self._apply_detected_rod(rod_id)
                dlg.destroy()

            self._action_btn(
                btns,
                "Apply Rod Settings",
                command=_apply_and_close,
                bg=ACCENT,
                hover=ACCENT_HOVER,
                fg=ACCENT_DARK_TXT,
                border=ACCENT,
                width=148,
                height=32,
            ).pack(side="right", padx=(0, 8))

        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        return dlg

    def _test_shake_now(self) -> None:
        """Grab one snapshot of shake_roi right now and verify whether tidecast locates the Shake button."""
        win_rect = self.input_driver.get_window_rect(self.config.window_title)
        source_label = self.config.window_title if win_rect is not None else "Primary monitor"
        if win_rect is None:
            win_rect = self.capturer.get_primary_screen_rect()
        roi_rect = self.config.shake_roi.to_rect(win_rect)
        try:
            frame = self.capturer.grab(roi_rect)
            sdet = detect_shake_button(
                frame,
                self.config.colors.shake_button,
                min_blob_pixels=self.config.shake.min_blob_pixels,
            )
        except Exception as exc:
            self._cal_hero_title_var.set("●  Shake Capture Error")
            self._cal_hero_title_lbl.configure(fg=ROSE)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#592434")
            self._cal_hero_sub_var.set(f"Could not capture {source_label}: {exc}")
            self.push_log(f"Test Shake error: {exc}")
            return

        if sdet.found:
            abs_x = roi_rect.left + sdet.rel_x
            abs_y = roi_rect.top + sdet.rel_y
            self._cal_hero_title_var.set(f"●  Shake Target Found · ({abs_x}, {abs_y})")
            self._cal_hero_title_lbl.configure(fg=GREEN)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#24593C")
            self._cal_hero_sub_var.set(
                f"{source_label} · {sdet.pixel_count} bright px inside {roi_rect.width}×{roi_rect.height}px Shake ROI · Ready."
            )
            self.push_log(f"Test Shake FOUND at ({abs_x}, {abs_y}), {sdet.pixel_count}px")
        else:
            self._cal_hero_title_var.set("●  Shake Ready · No Shake Button Visible")
            self._cal_hero_title_lbl.configure(fg=AMBER)
            if HAS_CTK and hasattr(self, "_cal_hero_card"):
                self._cal_hero_card.configure(border_color="#594624")
            self._cal_hero_sub_var.set(
                f"Checked {source_label} ({roi_rect.width}×{roi_rect.height}px Shake ROI). Cast in Roblox until Shake appears, then click Test Shake."
            )
            self.push_log(f"Test Shake: no Shake button found in {source_label} ROI ({roi_rect.width}x{roi_rect.height})")

    def _set_swatch_color(self, key: str, hex_col: str) -> None:
        sw = self._cal_color_swatches.get(key)
        if sw is None:
            return
        if HAS_CTK:
            sw.configure(fg_color=hex_col)
        else:
            sw.configure(bg=hex_col)

    def _start_point_pick(self, target_key: str, label: str) -> None:
        delay_ms = self._get_capture_delay_ms()
        self.push_log(f"Freezing screen for {label} in {delay_ms / 1000:.1f}s — focusing {self.config.window_title}...")
        was_overlay_visible = self._prepare_capture_overlay()

        def _launch():
            win_rect = self.input_driver.get_window_rect(self.config.window_title)
            if win_rect is None:
                win_rect = self.capturer.get_primary_screen_rect()

            def _on_done(abs_x: int, abs_y: int):
                rx = round(max(0.0, min(1.0, (abs_x - win_rect.left) / max(1, win_rect.width))), 4)
                ry = round(max(0.0, min(1.0, (abs_y - win_rect.top) / max(1, win_rect.height))), 4)
                u = self.config.utilities
                if target_key == "aquarium":
                    u.aquarium_click_x, u.aquarium_click_y = rx, ry
                elif target_key == "sell":
                    u.sell_click_x, u.sell_click_y = rx, ry
                elif target_key == "appraise":
                    u.appraise_click_x, u.appraise_click_y = rx, ry
                if target_key in self._point_vars:
                    self._point_vars[target_key].set(f"({rx:.2f}, {ry:.2f})")
                self.engine.update_config(self.config)
                save_config(self.config, self.config_path)
                self.push_log(f"Captured {label} point: ({rx:.3f}, {ry:.3f})")
                self._restore_after_capture(was_overlay_visible)

            def _on_cancel():
                self.push_log(f"Canceled {label} pick.")
                self._restore_after_capture(was_overlay_visible)

            try:
                PointPickerOverlay(self.root, self.capturer, label, _on_done, on_cancel=_on_cancel)
            except Exception as exc:
                self.push_log(f"Point picker error: {exc}")
                self._restore_after_capture(was_overlay_visible)

        self.root.after(delay_ms, _launch)

    def _start_roi_pick(self, key: str, label: str) -> None:
        delay_ms = self._get_capture_delay_ms()
        self.push_log(f"Freezing screen for {label} in {delay_ms / 1000:.1f}s — focusing {self.config.window_title}...")
        was_overlay_visible = self._prepare_capture_overlay()

        def _launch():
            win_rect = self.input_driver.get_window_rect(self.config.window_title)
            if win_rect is None:
                win_rect = self.capturer.get_primary_screen_rect()

            def _on_done(abs_rect: Rect):
                rel = RelativeROI.from_rect(abs_rect, win_rect)
                setattr(self.config, key, rel)
                if key in self._cal_roi_vars:
                    self._cal_roi_vars[key].set(self._fmt_roi(rel))
                self.engine.update_config(self.config)
                save_config(self.config, self.config_path)
                self.push_log(f"Updated {label}: {self._fmt_roi(rel)}")
                self._restore_after_capture(was_overlay_visible)

            def _on_cancel():
                self.push_log(f"Canceled {label} selection.")
                self._restore_after_capture(was_overlay_visible)

            try:
                ROISelectorOverlay(self.root, self.capturer, label, _on_done, on_cancel=_on_cancel)
            except Exception as exc:
                self.push_log(f"ROI picker error: {exc}")
                self._restore_after_capture(was_overlay_visible)

        self.root.after(delay_ms, _launch)

    def _start_color_pick(self, key: str, label: str) -> None:
        delay_ms = self._get_capture_delay_ms()
        self.push_log(f"Freezing screen for {label} in {delay_ms / 1000:.1f}s — focusing {self.config.window_title}...")
        current_spec: ColorSpec = getattr(self.config.colors, key)
        was_overlay_visible = self._prepare_capture_overlay()

        def _launch():
            def _on_done(new_spec: ColorSpec):
                setattr(self.config.colors, key, new_spec)
                self._set_swatch_color(key, new_spec.hex)
                short = label.split()[0]
                if key in self._cal_color_vars:
                    self._cal_color_vars[key].set(f"{short}: {new_spec.hex} ±{new_spec.tolerance}")
                self.engine.update_config(self.config)
                save_config(self.config, self.config_path)
                self.push_log(f"Sampled {label}: {new_spec.hex} ±{new_spec.tolerance}")
                self._restore_after_capture(was_overlay_visible)

            def _on_cancel():
                self.push_log(f"Canceled {label} sampling.")
                self._restore_after_capture(was_overlay_visible)

            try:
                ColorEyedropperOverlay(
                    self.root, self.capturer, label, current_spec.tolerance, _on_done, on_cancel=_on_cancel
                )
            except Exception as exc:
                self.push_log(f"Color eyedropper error: {exc}")
                self._restore_after_capture(was_overlay_visible)

        self.root.after(delay_ms, _launch)

    def _refresh_trigger_row(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._trigger_rows):
            return
        sr = self.config.special_rods
        while len(sr.custom_triggers) <= idx:
            sr.custom_triggers.append(CustomActionTrigger())
        trig = sr.custom_triggers[idx]
        row = self._trigger_rows[idx]
        sw = row["swatch"]
        sw_hex = trig.hex if trig.has_color else "#181920"
        if HAS_CTK:
            sw.configure(fg_color=sw_hex)
        else:
            sw.configure(bg=sw_hex)
        if trig.has_color and 0.0 <= trig.x <= 1.0 and 0.0 <= trig.y <= 1.0:
            row["spot_var"].set(f"({trig.x:.2f},{trig.y:.2f}) {trig.hex}")
        else:
            row["spot_var"].set("Spot not set")

    def _clear_trigger_slot(self, idx: int) -> None:
        sr = self.config.special_rods
        while len(sr.custom_triggers) <= idx:
            sr.custom_triggers.append(CustomActionTrigger())
        sr.custom_triggers[idx] = CustomActionTrigger()
        if idx < len(self._trigger_rows):
            row = self._trigger_rows[idx]
            row["name_entry"].delete(0, "end")
            row["key_entry"].delete(0, "end")
            self._refresh_trigger_row(idx)
        self.engine.update_config(self.config)
        save_config(self.config, self.config_path)
        self.push_log(f"Cleared custom trigger slot #{idx + 1}")

    def _start_trigger_pick(self, idx: int) -> None:
        delay_ms = self._get_capture_delay_ms()
        label = f"Trigger #{idx + 1} Spot & Color"
        self.push_log(f"Freezing screen for {label} in {delay_ms / 1000:.1f}s — focusing {self.config.window_title}...")
        was_overlay_visible = self._prepare_capture_overlay()

        def _launch():
            win_rect = self.input_driver.get_window_rect(self.config.window_title)
            if win_rect is None:
                win_rect = self.capturer.get_primary_screen_rect()

            def _on_spot(abs_x: int, abs_y: int, spec: ColorSpec):
                rx = round(max(0.0, min(1.0, (abs_x - win_rect.left) / max(1, win_rect.width))), 4)
                ry = round(max(0.0, min(1.0, (abs_y - win_rect.top) / max(1, win_rect.height))), 4)
                sr = self.config.special_rods
                while len(sr.custom_triggers) <= idx:
                    sr.custom_triggers.append(CustomActionTrigger())
                trig = sr.custom_triggers[idx]
                trig.x = rx
                trig.y = ry
                trig.r = spec.r
                trig.g = spec.g
                trig.b = spec.b
                trig.has_color = True
                if idx < len(self._trigger_rows):
                    trig.name = self._trigger_rows[idx]["name_entry"].get().strip()
                    trig.key = self._trigger_rows[idx]["key_entry"].get().strip()
                    self._refresh_trigger_row(idx)
                self.engine.update_config(self.config)
                save_config(self.config, self.config_path)
                self.push_log(f"Picked {label}: ({rx:.3f}, {ry:.3f}) {spec.hex}")
                self._restore_after_capture(was_overlay_visible)

            def _on_cancel():
                self.push_log(f"Canceled {label} pick.")
                self._restore_after_capture(was_overlay_visible)

            try:
                ColorEyedropperOverlay(
                    self.root,
                    self.capturer,
                    label,
                    28,
                    None,
                    on_cancel=_on_cancel,
                    on_picked_spot=_on_spot,
                )
            except Exception as exc:
                self.push_log(f"Spot & Color picker error: {exc}")
                self._restore_after_capture(was_overlay_visible)

        self.root.after(delay_ms, _launch)

    def _reset_defaults(self) -> None:
        if not messagebox.askyesno("Reset Calibration", "Reset all ROIs and colors to defaults?"):
            return
        defaults = MacroConfig()
        self.config.reel_roi = defaults.reel_roi
        self.config.shake_roi = defaults.shake_roi
        self.config.cast_roi = defaults.cast_roi
        self.config.colors = defaults.colors
        for k in ("reel_roi", "shake_roi"):
            if k in self._cal_roi_vars:
                self._cal_roi_vars[k].set(self._fmt_roi(getattr(self.config, k)))
        for k, short in [("fish_marker", "Fish"), ("catch_bar", "Bar"), ("bar_track", "Track"), ("shake_button", "Shake")]:
            spec: ColorSpec = getattr(self.config.colors, k)
            self._set_swatch_color(k, spec.hex)
            self._cal_color_vars[k].set(f"{short}: {spec.hex} ±{spec.tolerance}")
        self._cal_hero_title_var.set("●  Vision Ready")
        self._cal_hero_title_lbl.configure(fg=ACCENT)
        if HAS_CTK and hasattr(self, "_cal_hero_card"):
            self._cal_hero_card.configure(border_color="#352B57")
        self._cal_hero_sub_var.set("Calibration reset to default regions and color signatures.")
        self.engine.update_config(self.config)
        save_config(self.config, self.config_path)
        self.push_log("Calibration reset to defaults.")

    def _handle_start_btn(self) -> None:
        self._apply_ui_to_config()
        if not self.engine.is_running():
            self.engine.start()

    def _handle_stop_btn(self) -> None:
        if self.engine.is_running():
            self.engine.stop()

    def _handle_toggle_start(self) -> None:
        self._apply_ui_to_config()
        self.engine.toggle_start()

    def _handle_toggle_pause(self) -> None:
        if self.engine.is_running():
            self.engine.stop()

    def _handle_emergency_stop(self) -> None:
        self.engine.stop()
        self.push_log("KILL SWITCH triggered — all inputs released.")

    def _handle_toggle_overlay(self) -> None:
        self._set_overlay_enabled(not self.overlay.visible)

    # ================================================================== Config Sync

    @staticmethod
    def _safe_int(val: str, default: int, lo: int = 0, hi: int = 9999) -> int:
        try:
            return max(lo, min(hi, int(val.strip())))
        except Exception:
            return default

    def _apply_ui_to_config(self) -> None:
        self.config.window_title = self._win_title_var.get().strip() or "Roblox"
        self.config.require_window_focus = bool(self._focus_var.get())
        self.config.pd.tracking_method = self._tracking_style_var.get()
        self.config.tracking_style = self.config.pd.tracking_method
        self.config.pd.kp = round(float(self._smooth_var.get()), 2)
        self.config.pd.kd_bar = round(float(self._kd_bar_var.get()), 3)
        self.config.pd.kd_fish = round(float(self._kd_fish_var.get()), 3)
        self.config.pd.deadzone_px = round(float(self._deadzone_var.get()), 2)
        self.config.pd.edge_clamp_ratio = round(float(self._edge_clamp_var.get()), 4)
        self.config.pd.adaptive_bar_scaling = bool(self._adaptive_bar_var.get())
        self.config.pd.invert_direction = bool(self._invert_dir_var.get())
        if hasattr(self, "_reel_input_var"):
            ri = self._reel_input_var.get().strip().lower()
            self.config.pd.reel_input = "Space" if ri == "space" else "Mouse"
        self.config.cast.hold_ms = int(round(self._cast_hold_var.get()))
        if hasattr(self, "_shake_delay_var"):
            self.config.shake.click_delay_ms = int(round(self._shake_delay_var.get()))
        if hasattr(self, "_shake_timeout_var"):
            self.config.shake.timeout_s = round(float(self._shake_timeout_var.get()), 1)
        self.config.timing.cooldown_ms = int(round(self._cooldown_var.get()))
        self.config.shake.ui_nav_key = self._ui_nav_var.get().strip() or "\\"

        u = self.config.utilities
        u.auto_equip_rod = bool(self._auto_equip_var.get())
        u.rod_slot_key = self._rod_slot_var.get().strip() or "1"
        u.auto_camera_setup = bool(self._auto_cam_var.get())
        u.camera_zoom_steps = self._safe_int(self._cam_steps_var.get(), 6, 0, 20)
        u.anti_afk_enabled = bool(self._anti_afk_var.get())
        u.anti_afk_interval_min = self._safe_int(self._afk_min_var.get(), 12, 1, 18)
        u.corner_failsafe_enabled = bool(self._corner_fail_var.get())
        if hasattr(self, "_progress_verify_var"):
            u.progress_catch_verify = bool(self._progress_verify_var.get())
        if hasattr(self, "_reconnect_url_entry"):
            u.private_server_url = self._reconnect_url_entry.get().strip()
        if hasattr(self, "_reconnect_sec_var"):
            u.reconnect_after_s = self._safe_int(self._reconnect_sec_var.get(), 30, 5, 3600)

        u.auto_totem_enabled = bool(self._auto_totem_var.get())
        u.totem_schedule = self._totem_sched_var.get().strip() or "2:15"
        u.auto_aquarium_enabled = bool(self._auto_aquarium_var.get())
        u.aquarium_every_n_catches = self._safe_int(self._aq_every_var.get(), 20, 1, 500)
        u.aquarium_open_key = self._aq_key_var.get().strip()
        u.sovereign_enabled = bool(self._sovereign_var.get())
        u.sovereign_slot_key = self._sov_slot_var.get().strip() or "3"
        u.sovereign_interval_min = self._safe_int(self._sov_min_var.get(), 10, 1, 120)
        u.auto_sell_enabled = bool(self._auto_sell_var.get())
        u.auto_sell_every_n_catches = self._safe_int(self._sell_every_var.get(), 30, 1, 500)
        u.sell_open_key = self._sell_key_var.get().strip()
        u.auto_appraise_enabled = bool(self._auto_appraise_var.get())
        u.appraise_every_n_catches = self._safe_int(self._app_every_var.get(), 10, 1, 500)
        u.appraise_interact_key = self._app_key_var.get().strip()

        self.config.webhook.enabled = bool(self._wh_enabled_var.get())
        self.config.webhook.url = self._wh_url_entry.get().strip()
        self.config.webhook.notify_every_n_catches = self._safe_int(self._wh_every_var.get(), 25, 1, 1000)
        self.config.webhook.notify_on_start_stop = bool(self._wh_start_stop_var.get())
        self.config.webhook.notify_on_timeout_alert = bool(self._wh_timeout_var.get())

        if hasattr(self, "_upd_source_entry"):
            self.config.updates.source = self._upd_source_entry.get().strip()
            self.config.updates.auto_check_on_startup = bool(self._upd_auto_check_var.get())
            self.config.updates.auto_install = bool(self._upd_auto_install_var.get())

        sr = self.config.special_rods
        if hasattr(self, "_rod_mode_var"):
            rm = self._rod_mode_var.get()
            sr.rod_mode = rm if rm in SPECIAL_ROD_MODES else "Auto"
        if hasattr(self, "_special_key_var"):
            sr.special_action_key = self._special_key_by_label.get(
                self._special_key_var.get(), "shift"
            )
        if hasattr(self, "_rhythm_keys_var"):
            sr.rhythm_keys = RHYTHM_KEY_PRESETS.get(self._rhythm_keys_var.get(), "d,f,j,k")
        if hasattr(self, "_sr_auto_invert_var"):
            sr.auto_invert_detect = bool(self._sr_auto_invert_var.get())
            sr.auto_rhythm_detect = bool(self._sr_auto_rhythm_var.get())
            sr.auto_qte_assist = bool(self._sr_auto_qte_var.get())
            sr.lullaby_strict_zero_miss = bool(self._sr_lullaby_strict_var.get())
            sr.lullaby_auto_tap_beats = bool(self._sr_lullaby_tap_var.get())
            sr.rhythm_upscroll = bool(self._sr_upscroll_var.get())
        if self._trigger_rows:
            while len(sr.custom_triggers) < len(self._trigger_rows):
                sr.custom_triggers.append(CustomActionTrigger())
            for idx, row in enumerate(self._trigger_rows):
                sr.custom_triggers[idx].name = row["name_entry"].get().strip()
                sr.custom_triggers[idx].key = row["key_entry"].get().strip()

        self.engine.update_config(self.config)

    def _apply_and_save(self) -> None:
        self._apply_ui_to_config()
        save_config(self.config, self.config_path)
        self.push_log(f"Saved {self.config_path.name}")

    # ================================================================== Auto-Updater

    def _maybe_auto_check_updates(self) -> None:
        """Silently check for updates shortly after launch when enabled and source is set."""
        if not self.config.updates.auto_check_on_startup:
            return
        if not self.config.updates.source.strip():
            return
        self._check_updates_now(silent=True)

    def _check_updates_now(self, silent: bool = False) -> None:
        if self._update_busy:
            return
        source = self._upd_source_entry.get().strip() if hasattr(self, "_upd_source_entry") else self.config.updates.source.strip()
        if not source:
            if not silent:
                self._upd_status_var.set("Enter owner/repo or manifest URL first")
                self._upd_status_lbl.configure(fg=AMBER)
            return

        self._update_busy = True
        self.config.updates.source = source
        save_config(self.config, self.config_path)
        if not silent:
            self._upd_status_var.set("Checking for updates…")
            self._upd_status_lbl.configure(fg=TEXT_SUB)
            self.push_log(f"Checking updates from {source}...")

        def _worker():
            res = check_for_updates(source, current_version=__version__)

            def _ui_done():
                self._update_busy = False
                self.config.updates.last_checked_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
                save_config(self.config, self.config_path)

                if not res.ok:
                    if not silent:
                        err_txt = res.message if len(res.message) <= 46 else res.message[:43] + "..."
                        self._upd_status_var.set(f"✗ {err_txt}")
                        self._upd_status_lbl.configure(fg=ROSE)
                    self.push_log(f"Update check failed: {res.message}")
                    return

                if res.update_available and res.latest is not None:
                    self._pending_update = res.latest
                    self._upd_status_var.set(f"● v{res.latest.version} available")
                    self._upd_status_lbl.configure(fg=ACCENT)
                    if HAS_CTK and hasattr(self, "_upd_install_btn"):
                        self._upd_install_btn.configure(
                            fg_color=ACCENT,
                            hover_color=ACCENT_HOVER,
                            text_color=ACCENT_DARK_TXT,
                            border_color=ACCENT,
                        )
                    self._show_update_banner(res.latest)
                    self.push_log(f"Update available: v{res.latest.version} (current v{__version__})")
                    if self.config.updates.auto_install and not self.engine.is_running():
                        self.push_log(f"Auto-installing update v{res.latest.version}...")
                        self._install_pending_update(auto=True)
                else:
                    self._pending_update = None
                    self._upd_status_var.set(f"✓ Up to date (v{__version__})")
                    self._upd_status_lbl.configure(fg=GREEN)
                    if not silent:
                        self.push_log(f"tidecast. is up to date (v{__version__}).")

            try:
                self.root.after(0, _ui_done)
            except Exception:
                pass

        threading.Thread(target=_worker, name="UpdateCheck", daemon=True).start()

    def _show_update_banner(self, info: UpdateInfo) -> None:
        note = f" — {info.notes}" if info.notes else ""
        self._update_banner_var.set(f"●  Update v{info.version} ready{note}")
        try:
            self._update_banner.grid(row=1, column=0, sticky="ew", padx=24, pady=(6, 2))
        except Exception:
            pass

    def _dismiss_update_banner(self) -> None:
        try:
            self._update_banner.grid_forget()
        except Exception:
            pass

    def _install_pending_update(self, auto: bool = False) -> None:
        if self._update_busy:
            return
        if self._pending_update is None:
            self._check_updates_now(silent=False)
            return
        info = self._pending_update
        self._update_busy = True
        self._upd_status_var.set(f"Downloading v{info.version}…")
        self._upd_status_lbl.configure(fg=ACCENT)
        self._update_banner_var.set(f"●  Downloading v{info.version}…")
        self.push_log(f"Downloading update v{info.version}...")

        def _worker():
            def _prog(frac: float):
                pct = int(round(frac * 100))
                try:
                    self.root.after(0, lambda p=pct: self._upd_status_var.set(f"Downloading v{info.version} ({p}%)…"))
                except Exception:
                    pass

            ok, msg = download_and_apply(
                info.download_url,
                self._app_dir,
                expected_sha256=info.sha256,
                progress_cb=_prog,
            )

            def _ui_done():
                self._update_busy = False
                if ok:
                    self._upd_status_var.set(f"✓ Installed v{info.version} — restarting…")
                    self._upd_status_lbl.configure(fg=GREEN)
                    self.push_log(f"Update v{info.version} applied: {msg}")
                    self._restart_after_update(confirm=not auto, version=info.version)
                else:
                    short_err = msg if len(msg) <= 46 else msg[:43] + "..."
                    self._upd_status_var.set(f"✗ {short_err}")
                    self._upd_status_lbl.configure(fg=ROSE)
                    self.push_log(f"Update install failed: {msg}")

            try:
                self.root.after(0, _ui_done)
            except Exception:
                pass

        threading.Thread(target=_worker, name="UpdateInstall", daemon=True).start()

    def _apply_local_zip_update(self) -> None:
        if self._update_busy:
            return
        chosen = filedialog.askopenfilename(
            parent=self.root,
            title="Select tidecast. update .zip",
            filetypes=[("ZIP archives", "*.zip"), ("All files", "*.*")],
        )
        if not chosen:
            return
        self._update_busy = True
        self._upd_status_var.set("Applying .zip patch…")
        self._upd_status_lbl.configure(fg=TEXT_SUB)

        def _worker():
            ok, msg = apply_zip_update(Path(chosen), self._app_dir)

            def _ui_done():
                self._update_busy = False
                if ok:
                    self._upd_status_var.set("✓ Patch applied — restart to load")
                    self._upd_status_lbl.configure(fg=GREEN)
                    self.push_log(f"Local patch applied: {msg}")
                    self._restart_after_update(confirm=True)
                else:
                    short_err = msg if len(msg) <= 46 else msg[:43] + "..."
                    self._upd_status_var.set(f"✗ {short_err}")
                    self._upd_status_lbl.configure(fg=ROSE)
                    self.push_log(f"Local patch failed: {msg}")

            try:
                self.root.after(0, _ui_done)
            except Exception:
                pass

        threading.Thread(target=_worker, name="LocalZipUpdate", daemon=True).start()

    def _restart_after_update(self, confirm: bool = True, version: str = "") -> None:
        label = f"v{version}" if version else "the update"
        if confirm:
            should_restart = messagebox.askyesno(
                "Update Installed",
                f"Installed {label} successfully (config.json & profiles preserved).\n\nRestart tidecast. now?",
            )
            if not should_restart:
                return
        self._apply_ui_to_config()
        save_config(self.config, self.config_path)
        self.hotkeys.stop()
        self.engine.stop()
        try:
            relaunch_app(self._app_dir)
        except Exception as exc:
            self.push_log(f"Auto-relaunch failed (reopen manually): {exc}")
            return
        self.overlay.destroy()
        self.capturer.close()
        self.root.destroy()

    # ================================================================== Refresh Loop

    def _schedule_ui_refresh(self) -> None:
        self._refresh_once()
        fps = max(15, min(120, self.config.overlay.refresh_fps))
        self.root.after(max(8, int(1000 / fps)), self._schedule_ui_refresh)

    def _refresh_once(self) -> None:
        snap = self.engine.snapshot()

        # Connection & state indicators
        connected = snap.window_rect is not None or self.input_driver.get_window_rect(self.config.window_title) is not None
        self._sb_conn_var.set("Connected" if connected else "Waiting")
        self._sb_conn_lbl.configure(fg=ACCENT if connected else TEXT_DIM)
        self._sb_dot_cv.itemconfigure(self._sb_dot_id, fill=ACCENT if connected else TEXT_DIM)

        self._sess_conn_var.set("● Connected" if connected else "● Waiting")
        self._sess_conn_lbl.configure(fg=ACCENT if connected else TEXT_DIM)
        state_pretty = "Stopped" if snap.state == MacroState.IDLE else snap.state.value.replace("_", " ").title()
        self._sess_state_var.set(f"● {state_pretty}")
        self._sess_state_lbl.configure(fg=ACCENT if snap.running else TEXT_SUB)
        self._sess_mode_var.set(
            "Casting · Automatic" if self.config.session_mode == "Fully active" else "Casting · Manual"
        )

        # Update Start / Stop button visual states
        hk = self.config.hotkeys
        if HAS_CTK:
            if snap.running:
                self._start_btn.configure(
                    text=f"Running   [{hk.toggle_start.upper()}]",
                    fg_color=ACCENT_TINT,
                    hover_color=ACCENT_TINT,
                    text_color=ACCENT,
                    border_color=ACCENT_BORDER,
                )
                self._stop_btn.configure(
                    fg_color="#23161E",
                    hover_color="#331E2A",
                    text_color=ROSE,
                    border_color="#5C2B3D",
                )
            else:
                self._start_btn.configure(
                    text=f"Start fishing   [{hk.toggle_start.upper()}]",
                    fg_color=ACCENT,
                    hover_color=ACCENT_HOVER,
                    text_color=ACCENT_DARK_TXT,
                    border_color=ACCENT,
                )
                self._stop_btn.configure(
                    fg_color=BG_CARD,
                    hover_color=BG_SURFACE,
                    text_color=TEXT_SUB,
                    border_color=BORDER,
                )

        # Stat strip
        finished = snap.catches + snap.lost
        self._stat_vars["caught"].set(str(snap.catches))
        self._stat_vars["lost"].set(str(snap.lost))
        self._stat_vars["rate"].set(f"{snap.success_rate:.0f}%" if finished > 0 else "—")
        self._stat_vars["time"].set(self._fmt_uptime(snap.uptime_s))
        if hasattr(self, "_stat_sub_vars"):
            self._stat_sub_vars["caught"].set(f"{snap.catches_per_hour:.1f} / hr · streak {snap.streak}")
            self._stat_sub_vars["lost"].set(f"{snap.timeouts} timeout" + ("" if snap.timeouts == 1 else "s"))
            self._stat_sub_vars["rate"].set(
                f"avg {snap.avg_reel_s:.1f}s reel" if snap.avg_reel_s > 0 else "avg — reel"
            )
            self._stat_sub_vars["time"].set(f"{snap.attempts} cast" + ("" if snap.attempts == 1 else "s"))
        if self.config.pd.tracking_method.lower() == "auto" and snap.detected_rod:
            self._active_prof_var.set(snap.detected_rod)
        else:
            self._active_prof_var.set(self.config.active_profile)
        if hasattr(self, "_active_prof_tag_var"):
            if self.config.special_rods.rod_mode != "Auto":
                eff = self.config.special_rods.rod_mode.upper()[:10]
            elif (
                self.config.pd.tracking_method.lower() == "auto"
                and snap.decision
                and snap.decision.effective_method
            ):
                eff = snap.decision.effective_method.upper()
            else:
                eff = self.config.pd.tracking_method.upper()
            self._active_prof_tag_var.set(eff)
        if not self._detect_test_busy:
            if snap.state == MacroState.SHAKING:
                m_tag = snap.shake_method or "Vision"
                self._sess_live_bar_var.set(
                    f"Shake: {snap.shake_clicks} hits · {m_tag}"
                    + (f" · {snap.shake_blocked} skip" if snap.shake_blocked > 0 else "")
                )
            elif snap.state == MacroState.REELING and snap.special_status:
                prog_tag = f" · {int(round(snap.progress_pct * 100))}%" if snap.progress_pct is not None else ""
                self._sess_live_bar_var.set(f"{snap.special_status[:22]}{prog_tag} · {snap.fps:0.0f} FPS")
            elif snap.state == MacroState.REELING and snap.progress_pct is not None:
                inp_tag = "Space" if self.config.pd.reel_input.strip().lower() == "space" else "M1"
                holding = snap.decision.hold_mouse if snap.decision is not None else snap.mouse_down
                self._sess_live_bar_var.set(
                    f"Prog {int(round(snap.progress_pct * 100))}% · {snap.fps:0.0f} FPS"
                    + (f" · {inp_tag}" if holding else "")
                )
            else:
                inp_tag = "Space" if self.config.pd.reel_input.strip().lower() == "space" else "M1"
                holding = snap.decision.hold_mouse if (snap.state == MacroState.REELING and snap.decision is not None) else snap.mouse_down
                self._sess_live_bar_var.set(
                    f"Tracker: {state_pretty} · {snap.fps:0.0f} FPS" + (f" · {inp_tag}" if holding else "")
                )

        if self.overlay.visible:
            fallback_rect = self.input_driver.get_window_rect(self.config.window_title)
            if fallback_rect is None:
                fallback_rect = self.capturer.get_primary_screen_rect()
            self.overlay.render(snap, self.config, fallback_rect)

        self._drain_logs()

    def _drain_logs(self) -> None:
        lines = []
        while True:
            try:
                lines.append(self._log_queue.get_nowait())
            except queue.Empty:
                break
        if not lines:
            return
        self._log_text.configure(state="normal")
        for line in lines:
            self._log_text.insert("end", line + "\n")
        self._log_text.see("end")
        self._log_text.configure(state="disabled")

    def _clear_logs(self) -> None:
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.configure(state="disabled")

    def _copy_logs(self) -> None:
        try:
            content = self._log_text.get("1.0", "end-1c").strip()
            self.root.clipboard_clear()
            self.root.clipboard_append(content)
            self.root.update_idletasks()
            if hasattr(self, "_copy_logs_btn"):
                self._flash_button(self._copy_logs_btn, "Copied ✓", "Copy", ms=1200)
        except Exception:
            pass

    def _on_close(self) -> None:
        try:
            self._apply_ui_to_config()
            save_config(self.config, self.config_path)
        except Exception:
            pass
        self.hotkeys.stop()
        self.engine.stop()
        self.overlay.destroy()
        self.capturer.close()
        self.root.destroy()

    # ================================================================== Widget Helpers

    @staticmethod
    def _fmt_roi(roi: RelativeROI) -> str:
        return f"x={roi.x:.2f}  y={roi.y:.2f}  {int(round(roi.w * 100))}%×{int(round(roi.h * 100))}%"

    @staticmethod
    def _fmt_num(val: float) -> str:
        return f"{val:.3f}".rstrip("0").rstrip(".")

    @staticmethod
    def _fmt_uptime(seconds: float) -> str:
        total = int(seconds)
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _card(self, parent, bg: str = BG_CARD, border: str = BORDER, radius: int = 10):
        if HAS_CTK:
            return ctk.CTkFrame(parent, fg_color=bg, border_color=border, border_width=1, corner_radius=radius)
        return tk.Frame(parent, bg=bg, highlightbackground=border, highlightthickness=1)

    def _hairline(self, parent) -> None:
        tk.Frame(parent, height=1, bg=DIVIDER).pack(fill="x", padx=18)

    def _scrollable(self, parent):
        if HAS_CTK:
            return ctk.CTkScrollableFrame(
                parent,
                fg_color=BG_MAIN,
                scrollbar_button_color="#22242C",
                scrollbar_button_hover_color="#323542",
            )
        return tk.Frame(parent, bg=BG_MAIN)

    def _label(self, parent, text: str, size: int = 10, color: str = TEXT, bg: str = BG_CARD, bold: bool = False):
        return tk.Label(parent, text=text, bg=bg, fg=color, font=("Segoe UI", size, "bold" if bold else "normal"))

    def _action_btn(
        self,
        parent,
        text: str,
        command: Callable[[], None],
        bg: str,
        hover: str,
        fg: str,
        border: str,
        width: int = 110,
        height: int = 34,
    ):
        if HAS_CTK:
            return ctk.CTkButton(
                parent,
                text=text,
                command=command,
                fg_color=bg,
                hover_color=hover,
                text_color=fg,
                border_color=border,
                border_width=1,
                width=width,
                height=height,
                corner_radius=8,
                font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            )
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, relief="flat", padx=10, pady=5)

    def _segment_btn(self, parent, text: str, command: Callable[[], None], width: int = 80, height: int = 30):
        return self._action_btn(
            parent,
            text=text,
            command=command,
            bg=BG_WELL,
            hover=BG_SURFACE,
            fg=TEXT_SUB,
            border=BG_WELL,
            width=width,
            height=height,
        )

    def _style_segment(self, btn, active: bool) -> None:
        if HAS_CTK:
            btn.configure(
                fg_color=ACCENT_TINT if active else BG_WELL,
                hover_color=ACCENT_TINT if active else BG_SURFACE,
                text_color=ACCENT if active else TEXT_SUB,
                border_color=ACCENT_BORDER if active else BG_WELL,
            )
        else:
            btn.configure(bg=ACCENT_TINT if active else BG_WELL, fg=ACCENT if active else TEXT_SUB)

    def _dropdown(
        self,
        parent,
        values: list[str],
        var: tk.StringVar,
        command: Callable[[str], None],
        width: int = 180,
    ):
        if HAS_CTK:
            return ctk.CTkOptionMenu(
                parent,
                values=values,
                variable=var,
                command=command,
                width=width,
                height=34,
                corner_radius=8,
                fg_color="#171922",
                button_color="#202330",
                button_hover_color="#2A2E3F",
                dropdown_fg_color=BG_CARD,
                dropdown_hover_color=ACCENT_TINT,
                text_color=TEXT,
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
        cb = ttk.Combobox(parent, values=values, textvariable=var, state="readonly", width=18)
        cb.bind("<<ComboboxSelected>>", lambda _e: command(var.get()))
        return cb

    def _entry(self, parent, var: Optional[tk.StringVar], width: int = 120, placeholder: str = ""):
        if HAS_CTK:
            kw = {
                "width": width,
                "height": 30,
                "corner_radius": 7,
                "fg_color": BG_WELL,
                "border_color": BORDER,
                "border_width": 1,
                "text_color": TEXT,
                "placeholder_text": placeholder,
                "placeholder_text_color": TEXT_DIM,
            }
            if var is not None:
                kw["textvariable"] = var
            return ctk.CTkEntry(parent, **kw)
        kw = {"width": max(5, width // 9), "bg": BG_WELL, "fg": TEXT}
        if var is not None:
            kw["textvariable"] = var
        return tk.Entry(parent, **kw)

    def _switch(self, parent, text: str, var: tk.BooleanVar, command: Optional[Callable[[], None]] = None):
        if HAS_CTK:
            kw = {
                "text": text,
                "variable": var,
                "progress_color": ACCENT,
                "button_color": TEXT,
                "fg_color": "#252730",
                "text_color": TEXT_SUB,
                "font": ctk.CTkFont(family="Segoe UI", size=11),
            }
            if command is not None:
                kw["command"] = command
            return ctk.CTkSwitch(parent, **kw)
        kw = {"text": text, "variable": var, "bg": BG_CARD, "fg": TEXT_SUB, "selectcolor": BG_WELL}
        if command is not None:
            kw["command"] = command
        return tk.Checkbutton(parent, **kw)

    def _pref_slider(self, parent, key: str, label: str, lo: float, hi: float, initial: float, step: float) -> tk.DoubleVar:
        r = tk.Frame(parent, bg=BG_CARD)
        r.pack(fill="x", padx=16, pady=4)
        var = tk.DoubleVar(value=initial)
        vs = tk.StringVar(value=self._fmt_num(initial))
        self._pref_slider_vars[key] = vs

        tk.Label(r, text=label, bg=BG_CARD, fg=TEXT_SUB, font=("Segoe UI", 10)).pack(side="left")
        tk.Label(r, textvariable=vs, bg=BG_CARD, fg=ACCENT, font=("Consolas", 10, "bold"), width=6, anchor="e").pack(
            side="right", padx=(8, 0)
        )
        if HAS_CTK:
            steps = max(1, int(round((hi - lo) / step)))
            slider = ctk.CTkSlider(
                r,
                from_=lo,
                to=hi,
                number_of_steps=steps,
                variable=var,
                width=210,
                progress_color=ACCENT,
                fg_color="#252730",
                button_color=TEXT,
                button_hover_color=ACCENT_HOVER,
                command=lambda v, s=vs: s.set(self._fmt_num(float(v))),
            )
            slider.pack(side="right")
            slider.bind("<ButtonRelease-1>", lambda _e: self._save_config_quiet())
        return var
