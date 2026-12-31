"""Interactive frozen-frame ROI drag selector and magnified pixel color eyedropper."""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional, Tuple
import numpy as np
from PIL import Image, ImageTk

from ..capture import Capturer
from ..config import ColorSpec, Rect


def _capture_monitor_rgb(capturer: Capturer) -> Tuple[Rect, np.ndarray]:
    """Capture the primary monitor and return (monitor_rect, RGB numpy array)."""
    screen_rect = capturer.get_primary_screen_rect()
    bgr = capturer.grab(screen_rect)
    rgb = bgr[:, :, ::-1].copy()
    return screen_rect, rgb


class ROISelectorOverlay:
    """
    Fullscreen frozen-screenshot overlay letting the user drag a rectangle to pick an ROI.
    Press Escape or right-click to cancel.
    """

    def __init__(
        self,
        parent: tk.Misc,
        capturer: Capturer,
        title: str,
        on_selected: Callable[[Rect], None],
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        self._parent = parent
        self._on_selected = on_selected
        self._on_cancel = on_cancel
        self._closed = False
        self._screen_rect, rgb = _capture_monitor_rgb(capturer)

        self._win = tk.Toplevel(parent)
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        self._win.geometry(
            f"{self._screen_rect.width}x{self._screen_rect.height}"
            f"+{self._screen_rect.left}+{self._screen_rect.top}"
        )
        self._win.configure(cursor="crosshair")

        # Dimmed copy of the frozen screen so selection pops out clearly
        dimmed = (rgb.astype(np.float32) * 0.55).astype(np.uint8)
        self._bg_img = ImageTk.PhotoImage(Image.fromarray(dimmed))
        self._orig_pil = Image.fromarray(rgb)

        self._canvas = tk.Canvas(
            self._win,
            width=self._screen_rect.width,
            height=self._screen_rect.height,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)
        self._canvas.create_image(0, 0, anchor="nw", image=self._bg_img)

        # Instruction banner (tidecast matte graphite + soft violet)
        banner_w = min(self._screen_rect.width - 36, max(540, len(title) * 9 + 420))
        self._canvas.create_rectangle(
            18, 18, 18 + banner_w, 62, fill="#0D0E11", outline="#A78BFA", width=2
        )
        self._canvas.create_text(
            32,
            40,
            anchor="w",
            text=f"{title}: Drag a box around the region  •  ESC or Right-Click to cancel",
            fill="#F4F5F7",
            font=("Segoe UI", 11, "bold"),
        )

        self._start_xy: Optional[Tuple[int, int]] = None
        self._rect_id: Optional[int] = None
        self._crop_id: Optional[int] = None
        self._crop_photo: Optional[ImageTk.PhotoImage] = None
        self._label_id: Optional[int] = None

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<ButtonPress-3>", lambda _e: self._cancel())
        self._win.bind("<Escape>", lambda _e: self._cancel())
        self._win.focus_force()

    def _on_press(self, event) -> None:
        self._start_xy = (int(event.x), int(event.y))

    def _on_drag(self, event) -> None:
        if self._start_xy is None:
            return
        x0, y0 = self._start_xy
        x1, y1 = int(event.x), int(event.y)
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        w, h = max(1, right - left), max(1, bottom - top)

        # Show bright un-dimmed preview inside the dragged region
        if w >= 2 and h >= 2:
            crop = self._orig_pil.crop((left, top, right, bottom))
            self._crop_photo = ImageTk.PhotoImage(crop)
            if self._crop_id is None:
                self._crop_id = self._canvas.create_image(
                    left, top, anchor="nw", image=self._crop_photo
                )
            else:
                self._canvas.coords(self._crop_id, left, top)
                self._canvas.itemconfigure(self._crop_id, image=self._crop_photo)

        if self._rect_id is None:
            self._rect_id = self._canvas.create_rectangle(
                left, top, right, bottom, outline="#A78BFA", width=2
            )
        else:
            self._canvas.coords(self._rect_id, left, top, right, bottom)
            self._canvas.tag_raise(self._rect_id)

        label_text = f"{w} × {h} px"
        if self._label_id is None:
            self._label_id = self._canvas.create_text(
                left + 6,
                max(12, top - 14),
                anchor="w",
                text=label_text,
                fill="#C4B5FD",
                font=("Consolas", 10, "bold"),
            )
        else:
            self._canvas.coords(self._label_id, left + 6, max(12, top - 14))
            self._canvas.itemconfigure(self._label_id, text=label_text)
            self._canvas.tag_raise(self._label_id)

    def _on_release(self, event) -> None:
        if self._start_xy is None or self._closed:
            return
        self._closed = True
        x0, y0 = self._start_xy
        x1, y1 = int(event.x), int(event.y)
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        width = right - left
        height = bottom - top
        self._win.destroy()
        if width >= 6 and height >= 4:
            abs_rect = Rect(
                left=self._screen_rect.left + left,
                top=self._screen_rect.top + top,
                width=width,
                height=height,
            )
            self._on_selected(abs_rect)
        elif self._on_cancel is not None:
            self._on_cancel()

    def _cancel(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._win.destroy()
        if self._on_cancel is not None:
            self._on_cancel()


class ColorEyedropperOverlay:
    """
    Fullscreen frozen-screenshot eyedropper with an 11x11 zoomed magnifier loupe
    and live RGB/Hex preview. Left-click picks the exact pixel color; ESC cancels.
    """

    def __init__(
        self,
        parent: tk.Misc,
        capturer: Capturer,
        title: str,
        current_tolerance: int,
        on_picked: Optional[Callable[[ColorSpec], None]],
        on_cancel: Optional[Callable[[], None]] = None,
        on_picked_spot: Optional[Callable[[int, int, ColorSpec], None]] = None,
    ) -> None:
        self._on_picked = on_picked
        self._on_picked_spot = on_picked_spot
        self._on_cancel = on_cancel
        self._closed = False
        self._tolerance = current_tolerance
        self._screen_rect, self._rgb = _capture_monitor_rgb(capturer)
        self._h, self._w, _ = self._rgb.shape

        self._win = tk.Toplevel(parent)
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        self._win.geometry(
            f"{self._screen_rect.width}x{self._screen_rect.height}"
            f"+{self._screen_rect.left}+{self._screen_rect.top}"
        )
        self._win.configure(cursor="crosshair")

        self._bg_img = ImageTk.PhotoImage(Image.fromarray(self._rgb))
        self._canvas = tk.Canvas(
            self._win,
            width=self._screen_rect.width,
            height=self._screen_rect.height,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)
        self._canvas.create_image(0, 0, anchor="nw", image=self._bg_img)

        banner_w = min(self._w - 36, max(560, len(title) * 9 + 440))
        self._canvas.create_rectangle(
            18, 18, 18 + banner_w, 62, fill="#0D0E11", outline="#A78BFA", width=2
        )
        self._canvas.create_text(
            32,
            40,
            anchor="w",
            text=f"{title}: Click a pixel to sample color  •  ESC or Right-Click to cancel",
            fill="#F4F5F7",
            font=("Segoe UI", 11, "bold"),
        )

        # Magnifier loupe widgets on canvas
        self._loupe_photo: Optional[ImageTk.PhotoImage] = None
        self._loupe_box = self._canvas.create_rectangle(0, 0, 0, 0, fill="#0D0E11", outline="#A78BFA", width=2)
        self._loupe_img_id = self._canvas.create_image(0, 0, anchor="nw")
        self._loupe_cross = self._canvas.create_rectangle(0, 0, 0, 0, outline="#C4B5FD", width=2)
        self._loupe_swatch = self._canvas.create_rectangle(0, 0, 0, 0, fill="#000000", outline="#F4F5F7")
        self._loupe_text = self._canvas.create_text(
            0, 0, anchor="w", text="", fill="#F4F5F7", font=("Consolas", 10, "bold")
        )

        self._canvas.bind("<Motion>", self._on_motion)
        self._canvas.bind("<ButtonPress-1>", self._on_click)
        self._canvas.bind("<ButtonPress-3>", lambda _e: self._cancel())
        self._win.bind("<Escape>", lambda _e: self._cancel())
        self._win.focus_force()

    def _on_motion(self, event) -> None:
        x = max(0, min(self._w - 1, int(event.x)))
        y = max(0, min(self._h - 1, int(event.y)))
        r, g, b = (int(v) for v in self._rgb[y, x])
        hex_code = f"#{r:02X}{g:02X}{b:02X}"

        # Build 11x11 patch zoomed 10x -> 110x110 loupe
        radius = 5
        zoom = 10
        patch = np.zeros((2 * radius + 1, 2 * radius + 1, 3), dtype=np.uint8)
        y0, y1 = max(0, y - radius), min(self._h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(self._w, x + radius + 1)
        py0 = y0 - (y - radius)
        px0 = x0 - (x - radius)
        patch[py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)] = self._rgb[y0:y1, x0:x1]

        loupe_size = (2 * radius + 1) * zoom
        loupe_pil = Image.fromarray(patch).resize((loupe_size, loupe_size), Image.Resampling.NEAREST)
        self._loupe_photo = ImageTk.PhotoImage(loupe_pil)

        # Position loupe offset from cursor, flipping if near screen edges
        box_w = max(loupe_size + 16, 210)
        box_h = loupe_size + 42
        bx = x + 22 if (x + 22 + box_w) < self._w else max(6, x - 22 - box_w)
        by = y + 22 if (y + 22 + box_h) < self._h else max(6, y - 22 - box_h)

        self._canvas.coords(self._loupe_box, bx, by, bx + box_w, by + box_h)
        self._canvas.coords(self._loupe_img_id, bx + 8, by + 8)
        self._canvas.itemconfigure(self._loupe_img_id, image=self._loupe_photo)

        cx = bx + 8 + radius * zoom
        cy = by + 8 + radius * zoom
        self._canvas.coords(self._loupe_cross, cx, cy, cx + zoom, cy + zoom)

        sy = by + loupe_size + 14
        self._canvas.coords(self._loupe_swatch, bx + 8, sy, bx + 28, sy + 20)
        self._canvas.itemconfigure(self._loupe_swatch, fill=hex_code)
        self._canvas.coords(self._loupe_text, bx + 34, sy + 10)
        self._canvas.itemconfigure(self._loupe_text, text=f"{hex_code} ({r},{g},{b})")

    def _on_click(self, event) -> None:
        if self._closed:
            return
        self._closed = True
        x = max(0, min(self._w - 1, int(event.x)))
        y = max(0, min(self._h - 1, int(event.y)))
        r, g, b = (int(v) for v in self._rgb[y, x])
        abs_x = self._screen_rect.left + x
        abs_y = self._screen_rect.top + y
        spec = ColorSpec(r=r, g=g, b=b, tolerance=self._tolerance)
        self._win.destroy()
        if self._on_picked is not None:
            self._on_picked(spec)
        if self._on_picked_spot is not None:
            self._on_picked_spot(abs_x, abs_y, spec)

    def _cancel(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._win.destroy()
        if self._on_cancel is not None:
            self._on_cancel()


class PointPickerOverlay:
    """
    Fullscreen frozen-screenshot crosshair picker to capture a single click coordinate
    for menu automations (Auto Aquarium, Sell All, Auto Appraise).
    """

    def __init__(
        self,
        parent: tk.Misc,
        capturer: Capturer,
        title: str,
        on_picked: Callable[[int, int], None],
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        self._on_picked = on_picked
        self._on_cancel = on_cancel
        self._closed = False
        self._screen_rect, rgb = _capture_monitor_rgb(capturer)
        self._w, self._h = self._screen_rect.width, self._screen_rect.height

        self._win = tk.Toplevel(parent)
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        self._win.geometry(f"{self._w}x{self._h}+{self._screen_rect.left}+{self._screen_rect.top}")
        self._win.configure(cursor="crosshair")

        dimmed = (rgb.astype(np.float32) * 0.72).astype(np.uint8)
        self._bg_img = ImageTk.PhotoImage(Image.fromarray(dimmed))

        self._canvas = tk.Canvas(self._win, width=self._w, height=self._h, highlightthickness=0, bd=0)
        self._canvas.pack(fill="both", expand=True)
        self._canvas.create_image(0, 0, anchor="nw", image=self._bg_img)

        banner_w = min(self._w - 36, max(560, len(title) * 9 + 440))
        self._canvas.create_rectangle(18, 18, 18 + banner_w, 62, fill="#0D0E11", outline="#A78BFA", width=2)
        self._canvas.create_text(
            32,
            40,
            anchor="w",
            text=f"{title}: Click the exact button position  •  ESC or Right-Click to cancel",
            fill="#F4F5F7",
            font=("Segoe UI", 11, "bold"),
        )
        self._hline = self._canvas.create_line(0, 0, self._w, 0, fill="#A78BFA", dash=(4, 4))
        self._vline = self._canvas.create_line(0, 0, 0, self._h, fill="#A78BFA", dash=(4, 4))
        self._coord_txt = self._canvas.create_text(
            0, 0, anchor="nw", text="", fill="#C4B5FD", font=("Consolas", 10, "bold")
        )

        self._canvas.bind("<Motion>", self._on_motion)
        self._canvas.bind("<ButtonPress-1>", self._on_click)
        self._canvas.bind("<ButtonPress-3>", lambda _e: self._cancel())
        self._win.bind("<Escape>", lambda _e: self._cancel())
        self._win.focus_force()

    def _on_motion(self, event) -> None:
        x, y = int(event.x), int(event.y)
        self._canvas.coords(self._hline, 0, y, self._w, y)
        self._canvas.coords(self._vline, x, 0, x, self._h)
        self._canvas.coords(self._coord_txt, min(self._w - 110, x + 12), max(70, y - 22))
        self._canvas.itemconfigure(self._coord_txt, text=f"({x}, {y})")

    def _on_click(self, event) -> None:
        if self._closed:
            return
        self._closed = True
        abs_x = self._screen_rect.left + int(event.x)
        abs_y = self._screen_rect.top + int(event.y)
        self._win.destroy()
        self._on_picked(abs_x, abs_y)

    def _cancel(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._win.destroy()
        if self._on_cancel is not None:
            self._on_cancel()
