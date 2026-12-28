# tidecast. — Screen-Vision Fisch Macro (Windows 10/11)

A clean, purely external **screen-vision & adaptive predictive PD** fishing macro for Windows 10/11 built in Python.  
Operates strictly via high-FPS ROI screen capture (`mss` + `NumPy`) and Windows Win32 `SendInput` hardware scan codes—no memory reading, no DLL injection, and no game-file modification.

---

## Highlights
- **Session Control (`Session`):** Unified 4-stat strip (`Fish Caught`, `Fish Lost`, `Success Rate`, `Session Time`), inline smoothness slider + **`Hybrid` / `Predict` / `Spam`** tracking methods, casting mode (`Timed` / `Visual Perfect`), shake speed (`Ultra`, `Fast`, `Normal`, `Click Vision`), rod slot, and mode (`Fully active` / `Reel only`).
- **Side Automations (`Extra`):** Toggleable **Auto Aquarium**, **Multi-Totem Scheduler** (independent `slot:minutes` timers, e.g. `2:15,4:20`), **Sovereign Recharge**, **Automatic Sell**, **Auto Appraise** (all with 1-click **Pick Point** coordinate calibration), **Auto-Equip Rod**, **Anti-AFK Guard**, **Auto-Camera Zoom**, and **Discord Webhooks**.
- **Floating Click-Through HUD (`Overlay`):** Compact topmost corner HUD card displaying live reel tracking bar, session timer, Aquarium / Auto Sell status, catch stats, active rod, and 4 quick-status pills with configurable FPS (`30 / 60 / 120`), 4-corner placement, and opacity (`50%–100%`).
- **Screen-Vision Calibration (`Calibration`):** Frozen-screen ROI drag selector, 11×11 zoomed pixel color eyedropper, and 1-click button point picker with resolution-independent coordinates.
- **Rod Profiles & Preferences (`Profiles`, `Preferences`):** **10 built-in Fisch rod profiles** (Tryhard, Dusk Wire, Heaven's, Onirifalx, Seraphic, Rod of the Depths, No-Life, Sovereign, Polaris, Balanced) + custom profile save/load/delete, **Invert reel direction**, **Top-left corner panic stop**, adaptive bar-width scaling, Discord webhook tester, and live event console.

---

## Quick Start on Windows 10 / 11

1. Install **Python 3.10+** from [python.org](https://www.python.org/downloads/) (check **"Add python.exe to PATH"**).
2. Double-click **`run_windows.bat`**.

---

## Default Shortcuts

| Key | Action |
|---|---|
| **`F3`** | Start fishing |
| **`F4`** | Stop |
| **`F2`** | Toggle in-game overlay |
| **`F9`** | Emergency kill switch (releases all inputs immediately) |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
