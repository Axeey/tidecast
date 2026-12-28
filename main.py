"""Entry point for Fisch Vision Macro."""

from __future__ import annotations

from pathlib import Path

from fisch_macro.input_driver import enable_windows_dpi_awareness

# Must run before Tkinter or mss initializes so coordinates match 1:1 on scaled displays.
enable_windows_dpi_awareness()

from fisch_macro.capture import MssCapturer
from fisch_macro.config import load_config
from fisch_macro.engine import MacroEngine
from fisch_macro.hotkeys import GlobalHotkeyManager
from fisch_macro.input_driver import create_default_input_driver
from fisch_macro.ui.app import MacroApp


def main() -> None:
    config_path = Path(__file__).resolve().parent / "config.json"
    config = load_config(config_path)

    capturer = MssCapturer()
    input_driver = create_default_input_driver()

    app_holder: list[MacroApp] = []

    def _on_log(msg: str) -> None:
        if app_holder:
            app_holder[0].push_log(msg)

    engine = MacroEngine(
        config=config,
        capturer=capturer,
        input_driver=input_driver,
        on_log=_on_log,
    )

    def _emergency_kill() -> None:
        engine.stop()
        if app_holder:
            app_holder[0].root.after(0, lambda: app_holder[0].push_log("KILL SWITCH triggered — all inputs released."))

    hotkeys = GlobalHotkeyManager(
        hotkeys=config.hotkeys,
        on_toggle_start=lambda: app_holder and app_holder[0].root.after(0, app_holder[0]._handle_toggle_start),
        on_toggle_pause=lambda: app_holder and app_holder[0].root.after(0, app_holder[0]._handle_toggle_pause),
        on_emergency_stop=_emergency_kill,
        on_toggle_overlay=lambda: app_holder and app_holder[0].root.after(0, app_holder[0]._handle_toggle_overlay),
    )

    app = MacroApp(
        config=config,
        config_path=config_path,
        engine=engine,
        capturer=capturer,
        input_driver=input_driver,
        hotkeys=hotkeys,
    )
    app_holder.append(app)
    app.run()


if __name__ == "__main__":
    main()
