"""
Switch scanning: full computer control with one or two buttons.

For people who can't speak and can't point, e.g. late-stage ALS or some
forms of cerebral palsy. Works with anything that sends a key press:
Microsoft Adaptive Buttons, switch interfaces with a 3.5mm switch, a big
USB button, or a double blink (see camera.py).

One-switch (auto) scanning: press to start, the dashboard highlights each
action in turn, press again to choose the highlighted one.
Two-switch scanning: switch 1 steps to the next action, switch 2 chooses.

When the mouse grid is open, the menu becomes the grid squares, so even a
single switch can point anywhere on screen.
"""

import threading
from typing import Optional

import config
from commands import Command

MENU = [
    ("Click", Command("click")),
    ("Double click", Command("double_click")),
    ("Right click", Command("right_click")),
    ("Point with grid", Command("grid", "show")),
    ("Scroll down", Command("scroll", "down", 3)),
    ("Scroll up", Command("scroll", "up", 3)),
    ("Drag (hold / release)", Command("mouse_toggle")),
    ("Keyboard", Command("open_app", "on screen keyboard")),
    ("Zoom in", Command("zoom", "in")),
    ("Zoom out", Command("zoom", "out")),
    ("Undo", Command("hotkey", "ctrl+z")),
]

GRID_MENU = [(f"Square {n}", Command("number", amount=n)) for n in range(1, 10)] + [
    ("Click here", Command("click")),
    ("Double click here", Command("double_click")),
    ("Close grid", Command("grid", "off")),
]


class SwitchScanner:
    def __init__(self, session, presenter, ui, mode: str = "one", auto: bool = True):
        self.session = session
        self.presenter = presenter
        self.ui = ui
        self.mode = mode          # "one" or "two"
        self.auto = auto          # False in tests: call tick() by hand
        self.scanning = False
        self.index = 0
        self.cycles = 0
        self._timer: Optional[threading.Timer] = None
        self._lock = threading.RLock()

    # ---- the two switches -----------------------------------------------

    def press(self):
        """Select switch (the only switch in one-switch mode)."""
        with self._lock:
            if not self.scanning:
                self._start()
                return
            label, cmd = self.items()[self.index]
            self._stop()
        fb = self.session.run_command(cmd, label=f"Switch: {label}")
        self.presenter.present(fb)
        if self.session.controller.grid.active:
            with self._lock:
                self._start()  # keep going until the user clicks or closes the grid

    def next(self):
        """Step switch (two-switch mode)."""
        with self._lock:
            if not self.scanning:
                self._start()
            else:
                self.index = (self.index + 1) % len(self.items())
                self._show()

    # ---- scanning -------------------------------------------------------

    def items(self):
        return GRID_MENU if self.session.controller.grid.active else MENU

    def tick(self):
        with self._lock:
            if not self.scanning:
                return
            self.index += 1
            if self.index >= len(self.items()):
                self.index = 0
                self.cycles += 1
                if self.cycles >= config.SCAN_MAX_CYCLES:
                    self._stop()   # nobody's choosing; stop flashing
                    return
            self._show()
            self._schedule()

    def _start(self):
        self.scanning = True
        self.index = 0
        self.cycles = 0
        self._show()
        self._schedule()

    def _stop(self):
        self.scanning = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.ui.set(scan=None)

    def _schedule(self):
        if self.mode != "one" or not self.auto:
            return
        if self._timer is not None:
            self._timer.cancel()
        interval = self.session.profile.scan_interval
        if self.session.profile.rest_mode:
            interval *= 1.5
        self._timer = threading.Timer(interval, self.tick)
        self._timer.daemon = True
        self._timer.start()

    def _show(self):
        items = self.items()
        label = items[self.index][0]
        upcoming = [items[(self.index + i) % len(items)][0] for i in (1, 2)]
        self.ui.set(scan=(label, upcoming))
        self.presenter.cue("tick")


def listen_for_switch_keys(scanner: SwitchScanner,
                           select_key: str = config.SWITCH_SELECT_KEY,
                           next_key: str = config.SWITCH_NEXT_KEY):
    """Global key listener: the switch works whatever app is in front."""
    from pynput import keyboard

    def name_of(key):
        return getattr(key, "name", None) or getattr(key, "char", None)

    def on_press(key):
        name = name_of(key)
        if name == select_key:
            scanner.press()
        elif name == next_key and scanner.mode == "two":
            scanner.next()

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()
    return listener
