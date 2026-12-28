"""Global keyboard hotkey listener using pynput."""

from __future__ import annotations

import time
from typing import Callable, Optional

from .config import HotkeyParams


def _normalize_key(key) -> Optional[str]:
    """Normalize a pynput key event to lowercase string like 'f1', 'f2', 'p', etc."""
    name = getattr(key, "name", None)
    if name:
        return str(name).lower()
    char = getattr(key, "char", None)
    if char:
        return str(char).lower()
    return None


class GlobalHotkeyManager:
    """Listens globally for Start/Stop, Pause/Resume, Emergency Stop, and Overlay toggle."""

    def __init__(
        self,
        hotkeys: HotkeyParams,
        on_toggle_start: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        on_emergency_stop: Callable[[], None],
        on_toggle_overlay: Callable[[], None],
        debounce_s: float = 0.35,
    ) -> None:
        self._hotkeys = hotkeys
        self._on_toggle_start = on_toggle_start
        self._on_toggle_pause = on_toggle_pause
        self._on_emergency_stop = on_emergency_stop
        self._on_toggle_overlay = on_toggle_overlay
        self._debounce_s = max(0.0, float(debounce_s))
        self._last_fired: dict[str, float] = {}
        self._listener = None

    def update_hotkeys(self, hotkeys: HotkeyParams) -> None:
        self._hotkeys = hotkeys

    def _allow(self, key_id: str) -> bool:
        now = time.monotonic()
        last = self._last_fired.get(key_id, 0.0)
        if (now - last) < self._debounce_s:
            return False
        self._last_fired[key_id] = now
        return True

    def _dispatch_key_name(self, k: str) -> None:
        hk = self._hotkeys
        if k == hk.emergency_stop.lower():
            self._on_emergency_stop()
        elif k == hk.toggle_start.lower():
            if self._allow("toggle_start"):
                self._on_toggle_start()
        elif k == hk.toggle_pause.lower():
            if self._allow("toggle_pause"):
                self._on_toggle_pause()
        elif k == hk.toggle_overlay.lower():
            if self._allow("toggle_overlay"):
                self._on_toggle_overlay()

    def start(self) -> bool:
        """Start the background listener. Returns False if pynput is unavailable."""
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard
        except Exception:
            return False

        def _on_press(key):
            k = _normalize_key(key)
            if not k:
                return
            self._dispatch_key_name(k)

        self._listener = keyboard.Listener(on_press=_on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
