"""High-FPS screen capture abstraction backed by mss."""

from __future__ import annotations

import threading
from typing import Protocol
import numpy as np

from .config import Rect


class Capturer(Protocol):
    """Protocol for capturing an absolute screen Rect as an HxWx3 BGR uint8 array."""

    def grab(self, rect: Rect) -> np.ndarray:
        ...

    def get_primary_screen_rect(self) -> Rect:
        ...

    def close(self) -> None:
        ...


class MssCapturer:
    """Thread-local mss screen capturer (safe across GUI + worker threads on Windows)."""

    def __init__(self) -> None:
        import mss  # Imported lazily so headless tests can run without display

        self._mss_mod = mss
        self._local = threading.local()

    def _ensure_open(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = self._mss_mod.mss()
            self._local.sct = sct
        return sct

    def grab(self, rect: Rect) -> np.ndarray:
        sct = self._ensure_open()
        raw = sct.grab(rect.to_mss())
        # mss returns BGRA; slice to BGR view without extra conversion overhead
        arr = np.asarray(raw, dtype=np.uint8)
        return arr[:, :, :3]

    def get_primary_screen_rect(self) -> Rect:
        sct = self._ensure_open()
        # monitor[1] is the primary monitor; monitor[0] is the virtual desktop
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        return Rect(
            left=int(mon["left"]),
            top=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
        )

    def close(self) -> None:
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            finally:
                self._local.sct = None
