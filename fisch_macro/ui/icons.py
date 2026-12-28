"""3x-supersampled minimalist thin-line vector icons for the tidecast. matte-dark UI."""

from __future__ import annotations

import math
from typing import Tuple
from PIL import Image, ImageDraw


def _hex_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_brand_mark(size: int, bg_hex: str, accent_hex: str = "#A78BFA") -> Image.Image:
    """Minimalist circular crest logo for tidecast. (3x supersampled)."""
    sc = 3
    s = size * sc
    bg = _hex_rgb(bg_hex)
    ac = _hex_rgb(accent_hex)
    dark = (14, 15, 20)

    img = Image.new("RGB", (s, s), bg)
    d = ImageDraw.Draw(img)
    pad = 2 * sc
    d.ellipse([pad, pad, s - pad, s - pad], fill=ac)

    # Crisp negative-space stylized wave + hook silhouette inside circle
    cx, cy = s / 2.0, s / 2.0
    lw = max(2, int(s * 0.095))
    d.arc([s * 0.25, s * 0.25, s * 0.75, s * 0.75], start=20, end=235, fill=dark, width=lw)
    d.line([(s * 0.62, s * 0.24), (s * 0.62, s * 0.56)], fill=dark, width=lw)
    pr = int(s * 0.085)
    d.ellipse([cx - pr - s * 0.08, cy - pr - s * 0.06, cx + pr - s * 0.08, cy + pr - s * 0.06], fill=dark)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def render_line_icon(
    name: str,
    size: int,
    stroke_hex: str,
    bg_hex: str,
    box_bg_hex: str | None = None,
    box_border_hex: str | None = None,
) -> Image.Image:
    """
    Render a razor-sharp thin-line outline icon (3x supersampled).
    When box_bg_hex is provided, renders inside a subtle rounded dark square tile.
    """
    sc = 3
    s = size * sc
    bg = _hex_rgb(bg_hex)
    fg = _hex_rgb(stroke_hex)

    img = Image.new("RGB", (s, s), bg)
    d = ImageDraw.Draw(img)

    if box_bg_hex is not None:
        r = int(s * 0.22)
        outline = _hex_rgb(box_border_hex) if box_border_hex else None
        d.rounded_rectangle(
            [sc, sc, s - sc - 1, s - sc - 1],
            radius=r,
            fill=_hex_rgb(box_bg_hex),
            outline=outline,
            width=sc if outline else 0,
        )
        inset = int(s * 0.22)
    else:
        inset = int(s * 0.12)

    x0, y0, x1, y1 = inset, inset, s - inset, s - inset
    cx, cy = s / 2.0, s / 2.0
    span = x1 - x0
    lw = max(2, int(span * 0.105))

    if name == "session":
        # Minimalist fishing hook + bobber drop
        d.arc([x0 + span * 0.12, y0 + span * 0.26, x1 - span * 0.18, y1 - span * 0.06], start=10, end=210, fill=fg, width=lw)
        d.line([(x1 - span * 0.24, y0 + span * 0.10), (x1 - span * 0.24, y0 + span * 0.62)], fill=fg, width=lw)
        d.ellipse([x1 - span * 0.34, y0 + span * 0.04, x1 - span * 0.14, y0 + span * 0.24], outline=fg, width=lw)
    elif name in ("extra", "totem"):
        # Clean 4-point sparkle star
        pts = [
            (cx, y0 + span * 0.04),
            (cx + span * 0.12, cy - span * 0.12),
            (x1 - span * 0.04, cy),
            (cx + span * 0.12, cy + span * 0.12),
            (cx, y1 - span * 0.04),
            (cx - span * 0.12, cy + span * 0.12),
            (x0 + span * 0.04, cy),
            (cx - span * 0.12, cy - span * 0.12),
        ]
        d.polygon(pts, outline=fg, width=lw)
    elif name == "overlay":
        # Crisp monitor screen + stand
        d.rounded_rectangle(
            [x0 + span * 0.05, y0 + span * 0.10, x1 - span * 0.05, y1 - span * 0.24],
            radius=max(2, int(span * 0.10)),
            outline=fg,
            width=lw,
        )
        d.line([(cx, y1 - span * 0.24), (cx, y1 - span * 0.06)], fill=fg, width=lw)
        d.line([(cx - span * 0.22, y1 - span * 0.06), (cx + span * 0.22, y1 - span * 0.06)], fill=fg, width=lw)
    elif name == "calibration":
        # Open circular scan ring with arrow tip
        d.arc([x0 + span * 0.08, y0 + span * 0.08, x1 - span * 0.08, y1 - span * 0.08], start=35, end=325, fill=fg, width=lw)
        d.ellipse([cx - lw, cy - lw, cx + lw, cy + lw], fill=fg)
    elif name == "profiles":
        # Layered preset cards
        d.rounded_rectangle([x0 + span * 0.08, y0 + span * 0.10, x1 - span * 0.08, y0 + span * 0.42], radius=int(span * 0.08), outline=fg, width=lw)
        d.rounded_rectangle([x0 + span * 0.08, y0 + span * 0.56, x1 - span * 0.08, y1 - span * 0.10], radius=int(span * 0.08), outline=fg, width=lw)
    elif name == "preferences":
        # Minimalist gear wheel
        r_out = span * 0.34
        r_in = span * 0.16
        d.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=fg, width=lw)
        d.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=lw)
        for k in range(8):
            ang = k * (math.pi / 4.0)
            p0 = (cx + math.cos(ang) * (r_out - lw * 0.4), cy + math.sin(ang) * (r_out - lw * 0.4))
            p1 = (cx + math.cos(ang) * (span * 0.46), cy + math.sin(ang) * (span * 0.46))
            d.line([p0, p1], fill=fg, width=lw)
    elif name == "rod":
        # Diagonal fishing rod + line
        d.line([(x0 + span * 0.12, y1 - span * 0.12), (x1 - span * 0.14, y0 + span * 0.14)], fill=fg, width=lw)
        d.line([(x1 - span * 0.14, y0 + span * 0.14), (x1 - span * 0.14, y1 - span * 0.20)], fill=fg, width=max(1, lw - 1))
        d.ellipse([x0 + span * 0.22, y1 - span * 0.34, x0 + span * 0.44, y1 - span * 0.12], outline=fg, width=lw)
    elif name == "camera":
        # Viewfinder camera box
        d.rounded_rectangle([x0 + span * 0.06, y0 + span * 0.22, x1 - span * 0.06, y1 - span * 0.12], radius=int(span * 0.12), outline=fg, width=lw)
        d.ellipse([cx - span * 0.16, cy - span * 0.10, cx + span * 0.16, cy + span * 0.22], outline=fg, width=lw)
        d.line([(cx - span * 0.14, y0 + span * 0.14), (cx + span * 0.14, y0 + span * 0.14)], fill=fg, width=lw)
    elif name == "shield":
        # Clean security / anti-AFK shield
        pts = [
            (cx, y0 + span * 0.06),
            (x1 - span * 0.12, y0 + span * 0.22),
            (x1 - span * 0.16, cy + span * 0.14),
            (cx, y1 - span * 0.06),
            (x0 + span * 0.16, cy + span * 0.14),
            (x0 + span * 0.12, y0 + span * 0.22),
        ]
        d.polygon(pts, outline=fg, width=lw)
    elif name == "webhook":
        # Notification bell
        d.arc([cx - span * 0.24, y0 + span * 0.10, cx + span * 0.24, y0 + span * 0.58], start=180, end=360, fill=fg, width=lw)
        d.line([(cx - span * 0.24, y0 + span * 0.34), (cx - span * 0.32, y1 - span * 0.22), (cx + span * 0.32, y1 - span * 0.22), (cx + span * 0.24, y0 + span * 0.34)], fill=fg, width=lw)
        d.arc([cx - span * 0.10, y1 - span * 0.22, cx + span * 0.10, y1 - span * 0.06], start=0, end=180, fill=fg, width=lw)
    elif name == "gauge":
        # Refresh rate speedometer arc + needle
        d.arc([x0 + span * 0.08, y0 + span * 0.14, x1 - span * 0.08, y1 - span * 0.02], start=180, end=360, fill=fg, width=lw)
        d.line([(cx, cy + span * 0.14), (cx + span * 0.22, cy - span * 0.12)], fill=fg, width=lw)
        d.ellipse([cx - lw, cy + span * 0.14 - lw, cx + lw, cy + span * 0.14 + lw], fill=fg)
    elif name in ("position", "roi"):
        # Four corner viewfinder brackets
        m = span * 0.10
        ln = span * 0.24
        d.line([(x0 + m, y0 + m + ln), (x0 + m, y0 + m), (x0 + m + ln, y0 + m)], fill=fg, width=lw)
        d.line([(x1 - m - ln, y0 + m), (x1 - m, y0 + m), (x1 - m, y0 + m + ln)], fill=fg, width=lw)
        d.line([(x0 + m, y1 - m - ln), (x0 + m, y1 - m), (x0 + m + ln, y1 - m)], fill=fg, width=lw)
        d.line([(x1 - m - ln, y1 - m), (x1 - m, y1 - m), (x1 - m, y1 - m - ln)], fill=fg, width=lw)
    elif name == "opacity":
        # Half-filled contrast circle
        r = span * 0.36
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=fg, width=lw)
        d.pieslice([cx - r, cy - r, cx + r, cy + r], start=270, end=90, fill=fg)
    elif name == "color":
        # Water droplet / color sample
        d.ellipse([cx - span * 0.24, cy - span * 0.06, cx + span * 0.24, y1 - span * 0.08], outline=fg, width=lw)
        d.line([(cx - span * 0.22, cy + span * 0.06), (cx, y0 + span * 0.08), (cx + span * 0.22, cy + span * 0.06)], fill=fg, width=lw)
    elif name == "info":
        r = span * 0.38
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=fg, width=lw)
        d.line([(cx, cy - span * 0.04), (cx, cy + span * 0.20)], fill=fg, width=lw)
        d.ellipse([cx - lw * 0.6, cy - span * 0.22, cx + lw * 0.6, cy - span * 0.14], fill=fg)
    elif name == "check_circle":
        # Large status checkmark circle (matches Calibration / Vision Ready hero)
        r = span * 0.42
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=fg, width=max(3, lw))
        d.line(
            [
                (cx - span * 0.17, cy + span * 0.01),
                (cx - span * 0.03, cy + span * 0.15),
                (cx + span * 0.20, cy - span * 0.13),
            ],
            fill=fg,
            width=max(3, lw),
            joint="curve",
        )

    return img.resize((size, size), Image.Resampling.LANCZOS)
