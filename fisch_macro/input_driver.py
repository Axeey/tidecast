"""Windows Win32 SendInput driver, DPI awareness, window geometry, and mock test driver."""

from __future__ import annotations

import ctypes
import sys
import time
from typing import Optional, Protocol

from .config import Rect


def enable_windows_dpi_awareness() -> None:
    """
    Enable Per-Monitor V2 DPI awareness on Windows 10/11 so screen capture (mss),
    Tkinter overlays, and Win32 window rects share identical physical pixel coordinates.
    """
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class InputDriver(Protocol):
    """Protocol for OS input and target window queries."""

    @property
    def mouse_is_down(self) -> bool:
        ...

    def mouse_down(self) -> None:
        ...

    def mouse_up(self) -> None:
        ...

    def set_mouse_left(self, down: bool) -> None:
        ...

    def set_mouse_right(self, down: bool) -> None:
        ...

    def right_click(self, hold_s: float = 0.025) -> None:
        ...

    def pulse_left_click(self, hold_s: float = 0.020) -> None:
        ...

    def click_at(self, x: int, y: int) -> None:
        ...

    def quick_click_at(self, x: int, y: int, restore_cursor: bool = True) -> None:
        ...

    def move_to(self, x: int, y: int) -> None:
        ...

    def key_down(self, key_name: str) -> None:
        ...

    def key_up(self, key_name: str) -> None:
        ...

    def set_key(self, key_name: str, down: bool) -> None:
        ...

    def tap_key(self, key_name: str, hold_s: float = 0.025) -> None:
        ...

    def scroll_wheel(self, steps: int) -> None:
        ...

    def nudge_mouse(self, dx: int = 2, dy: int = 0) -> None:
        ...

    def release_all(self) -> None:
        ...

    def is_window_focused(self, title_substr: str) -> bool:
        ...

    def is_window_open(self, title_substr: str) -> bool:
        ...

    def focus_window(self, title_substr: str) -> bool:
        ...

    def get_window_rect(self, title_substr: str) -> Optional[Rect]:
        ...

    def get_cursor_pos(self) -> tuple[int, int]:
        ...


class MockInputDriver:
    """No-op recording driver for unit tests and non-Windows dry runs."""

    def __init__(
        self,
        window_rect: Optional[Rect] = None,
        focused: bool = True,
        can_focus: bool = True,
        window_open: bool = True,
    ) -> None:
        self._mouse_down = False
        self._right_mouse_down = False
        self._held_keys: set[str] = set()
        self.focused = focused
        self.can_focus = can_focus
        self.window_open = window_open
        self.window_rect = window_rect or Rect(0, 0, 1920, 1080)
        self.cursor_pos: tuple[int, int] = (500, 500)
        self.events: list[tuple] = []

    @property
    def mouse_is_down(self) -> bool:
        return self._mouse_down

    @property
    def mouse_right_is_down(self) -> bool:
        return self._right_mouse_down

    @property
    def held_keys(self) -> set[str]:
        return set(self._held_keys)

    @property
    def tapped_keys(self) -> list[str]:
        out: list[str] = []
        for ev in self.events:
            if ev[0] in ("tap_key", "key_down"):
                out.append(str(ev[1]).lower())
            elif ev[0] == "right_click":
                out.append("right_click")
            elif ev[0] == "pulse_left_click":
                out.append("click")
        return out

    @property
    def clicks(self) -> list[tuple[int, int]]:
        return [(int(ev[1]), int(ev[2])) for ev in self.events if ev[0] in ("click_at", "quick_click_at")]

    def mouse_down(self) -> None:
        if not self._mouse_down:
            self._mouse_down = True
            self.events.append(("mouse_down",))

    def mouse_up(self) -> None:
        if self._mouse_down:
            self._mouse_down = False
            self.events.append(("mouse_up",))

    def set_mouse_left(self, down: bool) -> None:
        if down:
            self.mouse_down()
        else:
            self.mouse_up()

    def set_mouse_right(self, down: bool) -> None:
        if down and not self._right_mouse_down:
            self._right_mouse_down = True
            self.events.append(("right_down",))
        elif not down and self._right_mouse_down:
            self._right_mouse_down = False
            self.events.append(("right_up",))

    def right_click(self, hold_s: float = 0.025) -> None:
        self.events.append(("right_click",))

    def pulse_left_click(self, hold_s: float = 0.020) -> None:
        was = self._mouse_down
        self.events.append(("pulse_left_click",))
        self._mouse_down = was

    def click_at(self, x: int, y: int) -> None:
        self.cursor_pos = (int(x), int(y))
        self.events.append(("click_at", int(x), int(y)))

    def quick_click_at(self, x: int, y: int, restore_cursor: bool = True) -> None:
        prev = self.cursor_pos
        self.cursor_pos = (int(x), int(y))
        self.events.append(("quick_click_at", int(x), int(y)))
        if restore_cursor:
            self.cursor_pos = prev

    def move_to(self, x: int, y: int) -> None:
        self.cursor_pos = (int(x), int(y))
        self.events.append(("move_to", int(x), int(y)))

    def key_down(self, key_name: str) -> None:
        k = key_name.strip().lower()
        if k not in self._held_keys:
            self._held_keys.add(k)
            self.events.append(("key_down", k))

    def key_up(self, key_name: str) -> None:
        k = key_name.strip().lower()
        if k in self._held_keys:
            self._held_keys.discard(k)
            self.events.append(("key_up", k))

    def set_key(self, key_name: str, down: bool) -> None:
        if down:
            self.key_down(key_name)
        else:
            self.key_up(key_name)

    def tap_key(self, key_name: str, hold_s: float = 0.025) -> None:
        k = key_name.strip().lower()
        if k in ("right_click", "rmb", "mouse2"):
            self.right_click(hold_s=hold_s)
            return
        if k in ("click", "lmb", "mouse1"):
            self.pulse_left_click(hold_s=hold_s)
            return
        self.events.append(("tap_key", key_name))

    def scroll_wheel(self, steps: int) -> None:
        self.events.append(("scroll_wheel", int(steps)))

    def nudge_mouse(self, dx: int = 2, dy: int = 0) -> None:
        self.events.append(("nudge_mouse", int(dx), int(dy)))

    def release_all(self) -> None:
        self.mouse_up()
        self.set_mouse_right(False)
        for k in list(self._held_keys):
            self.key_up(k)

    def is_window_focused(self, title_substr: str) -> bool:
        return self.focused

    def is_window_open(self, title_substr: str) -> bool:
        return self.window_open

    def focus_window(self, title_substr: str) -> bool:
        self.events.append(("focus_window", title_substr))
        if not self.can_focus:
            return False
        self.focused = True
        return True

    def get_window_rect(self, title_substr: str) -> Optional[Rect]:
        return self.window_rect

    def get_cursor_pos(self) -> tuple[int, int]:
        return self.cursor_pos


# --- Windows Win32 SendInput implementation ---

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MAPVK_VK_TO_VSC = 0

# Virtual-key mappings for Roblox UI navigation, hotbar, Special Action Keybinds, and 4-lane rhythm
_VK_MAP: dict[str, int] = {
    "enter": 0x0D,
    "return": 0x0D,
    "space": 0x20,
    "tab": 0x09,
    "esc": 0x1B,
    "shift": 0xA0,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "ctrl": 0xA2,
    "control": 0xA2,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0xA4,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "\\": 0xDC,
    "backslash": 0xDC,
    "/": 0xBF,
    "`": 0xC0,
    ",": 0xBC,
    "comma": 0xBC,
    ".": 0xBE,
    "period": 0xBE,
    **{chr(ord("a") + i): 0x41 + i for i in range(26)},
    **{str(i): 0x30 + i for i in range(10)},
}
_EXTENDED_VKS = {0x25, 0x26, 0x27, 0x28, 0xA3, 0xA5}


if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _anonymous_ = ("union",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]

    class _POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]


class WindowsInputDriver:
    """
    Windows 10/11 hardware-scancode SendInput driver with Roblox hover-nudge
    support and client-area window geometry queries.
    """

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsInputDriver requires Windows (win32).")
        self._user32 = ctypes.windll.user32
        self._mouse_down = False
        self._right_mouse_down = False
        self._held_keys: set[str] = set()

    @property
    def mouse_is_down(self) -> bool:
        return self._mouse_down

    def _send_mouse(self, flags: int, dx: int = 0, dy: int = 0, mouse_data: int = 0) -> None:
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=mouse_data, dwFlags=flags),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def scroll_wheel(self, steps: int) -> None:
        """Scroll mouse wheel (+steps zooms in, -steps zooms out)."""
        direction = 1 if steps >= 0 else -1
        for _ in range(abs(int(steps))):
            self._send_mouse(MOUSEEVENTF_WHEEL, mouse_data=(direction * WHEEL_DELTA) & 0xFFFFFFFF)
            time.sleep(0.025)

    def nudge_mouse(self, dx: int = 2, dy: int = 0) -> None:
        """Send a tiny reversible relative mouse wiggle to keep AFK timer fresh."""
        self._send_mouse(MOUSEEVENTF_MOVE, dx=dx, dy=dy)
        time.sleep(0.02)
        self._send_mouse(MOUSEEVENTF_MOVE, dx=-dx, dy=-dy)

    def mouse_down(self) -> None:
        if not self._mouse_down:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_down = True

    def mouse_up(self) -> None:
        if self._mouse_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self._mouse_down = False

    def set_mouse_left(self, down: bool) -> None:
        if down:
            self.mouse_down()
        else:
            self.mouse_up()

    def set_mouse_right(self, down: bool) -> None:
        if down and not self._right_mouse_down:
            self._send_mouse(MOUSEEVENTF_RIGHTDOWN)
            self._right_mouse_down = True
        elif not down and self._right_mouse_down:
            self._send_mouse(MOUSEEVENTF_RIGHTUP)
            self._right_mouse_down = False

    def right_click(self, hold_s: float = 0.025) -> None:
        self._send_mouse(MOUSEEVENTF_RIGHTDOWN)
        self._right_mouse_down = True
        time.sleep(max(0.012, hold_s))
        self._send_mouse(MOUSEEVENTF_RIGHTUP)
        self._right_mouse_down = False

    def pulse_left_click(self, hold_s: float = 0.020) -> None:
        """Send a crisp left-click pulse while restoring any active M1 hold state cleanly."""
        was_down = self._mouse_down
        if was_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self._mouse_down = False
            time.sleep(max(0.012, hold_s))
        self._send_mouse(MOUSEEVENTF_LEFTDOWN)
        self._mouse_down = True
        time.sleep(max(0.012, hold_s))
        self._send_mouse(MOUSEEVENTF_LEFTUP)
        self._mouse_down = False
        if was_down:
            time.sleep(0.008)
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_down = True

    def move_to(self, x: int, y: int) -> None:
        """Move cursor to (x, y) with a 2px relative nudge + re-anchor so Roblox registers hover without drift."""
        self._user32.SetCursorPos(int(x), int(y))
        self._send_mouse(MOUSEEVENTF_MOVE, dx=2, dy=1)
        time.sleep(0.008)
        self._send_mouse(MOUSEEVENTF_MOVE, dx=-2, dy=-1)
        self._user32.SetCursorPos(int(x), int(y))

    def click_at(self, x: int, y: int) -> None:
        """
        Move to (x, y), nudge so Roblox's 60Hz UI loop registers GuiButton hover state,
        wait one full frame (>17ms), then perform a crisp left click.
        """
        self.move_to(x, y)
        time.sleep(0.022)
        self._send_mouse(MOUSEEVENTF_LEFTDOWN)
        self._mouse_down = True
        time.sleep(0.030)
        self._send_mouse(MOUSEEVENTF_LEFTUP)
        self._mouse_down = False

    def quick_click_at(self, x: int, y: int, restore_cursor: bool = True) -> None:
        """Fast UI click for in-reel targets (e.g. Stellarwave Zodiac icons), restoring cursor cleanly."""
        prev = self.get_cursor_pos() if restore_cursor else None
        was_down = self._mouse_down
        self._user32.SetCursorPos(int(x), int(y))
        self._send_mouse(MOUSEEVENTF_MOVE, dx=1, dy=0)
        time.sleep(0.006)
        if was_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            time.sleep(0.005)
        self._send_mouse(MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.012)
        self._send_mouse(MOUSEEVENTF_LEFTUP)
        if was_down:
            time.sleep(0.004)
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self._mouse_down = True
        else:
            self._mouse_down = False
        if prev is not None:
            self._user32.SetCursorPos(int(prev[0]), int(prev[1]))

    def _resolve_vk(self, key_name: str) -> int:
        k = key_name.strip().lower()
        if k in _VK_MAP:
            return _VK_MAP[k]
        if len(k) == 1:
            vk = self._user32.VkKeyScanW(ord(k)) & 0xFF
            if vk != 0xFF:
                return vk
        raise ValueError(f"Unsupported key name: {key_name!r}")

    def _build_key_input(self, vk: int, key_up: bool = False) -> "_INPUT":
        scan = self._user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC)
        if scan:
            flags = KEYEVENTF_SCANCODE
            if vk in _EXTENDED_VKS:
                flags |= KEYEVENTF_EXTENDEDKEY
            if key_up:
                flags |= KEYEVENTF_KEYUP
            ki = _KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags)
        else:
            flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
            if key_up:
                flags |= KEYEVENTF_KEYUP
            ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags)
        return _INPUT(type=INPUT_KEYBOARD, ki=ki)

    def key_down(self, key_name: str) -> None:
        k = key_name.strip().lower()
        if k in ("right_click", "rmb", "mouse2"):
            self.set_mouse_right(True)
            return
        if k in self._held_keys:
            return
        vk = self._resolve_vk(k)
        inp = self._build_key_input(vk, key_up=False)
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        self._held_keys.add(k)

    def key_up(self, key_name: str) -> None:
        k = key_name.strip().lower()
        if k in ("right_click", "rmb", "mouse2"):
            self.set_mouse_right(False)
            return
        if k not in self._held_keys:
            return
        vk = self._resolve_vk(k)
        inp = self._build_key_input(vk, key_up=True)
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        self._held_keys.discard(k)

    def set_key(self, key_name: str, down: bool) -> None:
        if down:
            self.key_down(key_name)
        else:
            self.key_up(key_name)

    def tap_key(self, key_name: str, hold_s: float = 0.032) -> None:
        k = key_name.strip().lower()
        if k in ("right_click", "rmb", "mouse2"):
            self.right_click(hold_s=hold_s)
            return
        if k in ("click", "lmb", "mouse1"):
            self.pulse_left_click(hold_s=hold_s)
            return
        vk = self._resolve_vk(k)
        down_inp = self._build_key_input(vk, key_up=False)
        up_inp = self._build_key_input(vk, key_up=True)
        self._user32.SendInput(1, ctypes.byref(down_inp), ctypes.sizeof(_INPUT))
        time.sleep(max(0.015, hold_s))
        self._user32.SendInput(1, ctypes.byref(up_inp), ctypes.sizeof(_INPUT))

    def release_all(self) -> None:
        # Always send explicit UP events to guarantee zero stuck buttons/keys
        self._send_mouse(MOUSEEVENTF_LEFTUP)
        self._mouse_down = False
        if self._right_mouse_down:
            self._send_mouse(MOUSEEVENTF_RIGHTUP)
            self._right_mouse_down = False
        for k in list(self._held_keys):
            try:
                self.key_up(k)
            except Exception:
                self._held_keys.discard(k)

    def _get_window_title(self, hwnd: int) -> str:
        length = self._user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        self._user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    def _find_window(self, title_substr: str) -> Optional[int]:
        needle = title_substr.strip().lower()
        if not needle:
            return None

        fg = self._user32.GetForegroundWindow()
        if fg and needle in self._get_window_title(fg).lower():
            return int(fg)

        found_hwnd: list[int] = []
        enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _cb(hwnd, _lparam):
            if self._user32.IsWindowVisible(hwnd):
                title = self._get_window_title(hwnd)
                if needle in title.lower():
                    found_hwnd.append(int(hwnd))
                    return False
            return True

        self._user32.EnumWindows(enum_proc(_cb), 0)
        return found_hwnd[0] if found_hwnd else None

    def is_window_focused(self, title_substr: str) -> bool:
        needle = title_substr.strip().lower()
        if not needle:
            return True
        fg = self._user32.GetForegroundWindow()
        if not fg:
            return False
        return needle in self._get_window_title(fg).lower()

    def is_window_open(self, title_substr: str) -> bool:
        needle = title_substr.strip().lower()
        if not needle:
            return True
        return self._find_window(needle) is not None

    def focus_window(self, title_substr: str) -> bool:
        """Restore (if minimized) and bring the target Roblox window to the foreground."""
        hwnd = self._find_window(title_substr)
        if not hwnd:
            return False
        try:
            SW_RESTORE = 9
            if self._user32.IsIconic(hwnd):
                self._user32.ShowWindow(hwnd, SW_RESTORE)
            fg = self._user32.GetForegroundWindow()
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            fg_tid = self._user32.GetWindowThreadProcessId(fg, None) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(self._user32.AttachThreadInput(cur_tid, fg_tid, True))
            try:
                self._user32.BringWindowToTop(hwnd)
                self._user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    self._user32.AttachThreadInput(cur_tid, fg_tid, False)
            return self.is_window_focused(title_substr)
        except Exception:
            return False

    def get_window_rect(self, title_substr: str) -> Optional[Rect]:
        hwnd = self._find_window(title_substr)
        if not hwnd:
            return None
        crect = _RECT()
        if not self._user32.GetClientRect(hwnd, ctypes.byref(crect)):
            return None
        width = int(crect.right - crect.left)
        height = int(crect.bottom - crect.top)
        if width <= 0 or height <= 0:
            return None
        pt = _POINT(0, 0)
        self._user32.ClientToScreen(hwnd, ctypes.byref(pt))
        return Rect(left=int(pt.x), top=int(pt.y), width=width, height=height)

    def get_cursor_pos(self) -> tuple[int, int]:
        pt = _POINT(0, 0)
        if self._user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return (500, 500)


def create_default_input_driver() -> InputDriver:
    """Create WindowsInputDriver on Windows, or MockInputDriver elsewhere."""
    if sys.platform == "win32":
        return WindowsInputDriver()
    return MockInputDriver()
