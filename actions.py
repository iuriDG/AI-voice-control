"""
Turns Commands into real mouse/keyboard/system actions.

Every input method (voice, switch, camera, the AI agent) ends up here, so
safety rules such as "confirm before closing a window" apply to all of them.
With dry_run=True nothing touches the OS; actions are only logged (used by
tests and by --dry-run for practising or demoing safely).
"""

import os
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

import config
from commands import HELP_TEXT, Command, parse
from grid import GridState
from user_profile import Profile

IS_WINDOWS = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"

# Commands that are risky to trigger by a misheard word. They need a "yes".
NEEDS_CONFIRMATION = {"close_window": "Close this window? Say yes or no."}

# Commands not worth replaying with "repeat".
NOT_REPEATABLE = {"repeat", "confirm", "help", "sleep", "dashboard", "rest_mode",
                  "learn", "forget", "grid", "number"}

# Spoken in verbose mode for actions that are otherwise just a beep.
DESCRIPTIONS = {
    "click": "Clicked.", "double_click": "Double clicked.", "right_click": "Right clicked.",
    "mouse_down": "Holding.", "mouse_up": "Released.", "mouse_toggle": "Drag toggled.",
    "scroll": "Scrolled.", "key": "Pressed.", "hotkey": "Done.", "type_text": "Typed.",
    "zoom": "Zoom changed.", "move": "Moved.", "dashboard": "Dashboard changed.",
}


@dataclass
class Feedback:
    speech: Optional[str] = None  # spoken + shown on the dashboard; None = just a beep
    ok: bool = True
    sleep: bool = False           # leave voice command mode
    lang: Optional[str] = None    # language of `speech` if not English (LLM replies)


class Controller:
    def __init__(self, profile: Profile, dry_run: bool = False):
        self.profile = profile
        self.dry_run = dry_run
        self.log: list[str] = []
        self.pending: Optional[Command] = None
        self.last: Optional[Command] = None
        self.grid = GridState()
        self.grid_view = None            # set by main: draws the grid overlay
        self.camera_paused = False       # read by camera.py
        self.recenter_requested = False  # read by camera.py
        self.hand_calibration_requested = False  # read by camera.py
        self._mouse_held = False
        self._original_os_speed: Optional[int] = None
        self._gui = None
        if not dry_run:
            import pyautogui
            # pyautogui's fail-safe aborts when the pointer hits a screen
            # corner. Head-mouse users reach corners all the time, so off.
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0.02
            self._gui = pyautogui
            self._original_os_speed = _get_os_cursor_speed()
            self._apply_cursor_speed()

    # ---- public ---------------------------------------------------------

    def execute(self, cmd: Command) -> Feedback:
        if cmd.name == "confirm":
            if self.grid.active and cmd.arg == "no":
                return self._do_grid(Command("grid", "off"))
            return self._confirm(cmd.arg == "yes")
        if self.pending is not None:
            # Anything other than yes/no cancels the pending risky action.
            self.pending = None

        if cmd.name == "repeat":
            if self.last is None:
                return Feedback("There's nothing to repeat yet.", ok=False)
            cmd = self.last

        if cmd.name in NEEDS_CONFIRMATION:
            self.pending = cmd
            return Feedback(NEEDS_CONFIRMATION[cmd.name])

        handler = getattr(self, f"_do_{cmd.name}", None)
        if handler is None:
            return Feedback("I don't know how to do that yet.", ok=False)
        try:
            fb = handler(cmd)
        except Exception as e:  # never let one failed action kill the assistant
            print(f"Action {cmd.name} failed: {e}")
            return Feedback("Sorry, that didn't work.", ok=False)
        if cmd.name not in NOT_REPEATABLE:
            self.last = cmd
        if fb.ok and fb.speech is None and self.profile.verbose:
            fb.speech = DESCRIPTIONS.get(cmd.name)
        return fb

    def pointer_position(self) -> tuple[int, int]:
        if self.dry_run:
            return (0, 0)
        p = self._gui.position()
        return (p[0], p[1])

    def screen_size(self) -> tuple[int, int]:
        if self.dry_run:
            return (1920, 1080)
        s = self._gui.size()
        return (s[0], s[1])

    def position(self) -> tuple[int, int]:
        if self.dry_run:
            return (960, 540)
        p = self._gui.position()
        return (p[0], p[1])

    def move_to(self, x: int, y: int):
        """Used by the camera pointer: absolute move, no logging (30x a second)."""
        if not self.dry_run:
            self._gui.moveTo(x, y, _pause=False)

    def scroll_by(self, notches: int):
        """Used by head scrolling: called often, so no logging or pause.
        Positive = down."""
        if notches and not self.dry_run:
            units = notches * (120 if IS_WINDOWS else 5)
            self._gui.scroll(-units, _pause=False)

    def scroll_lines(self, lines: int):
        """Fine scrolling for hand gestures, one line at a time. Positive = down."""
        if lines and not self.dry_run:
            units = lines * (24 if IS_WINDOWS else 1)  # Windows: 120 units = 5 lines
            self._gui.scroll(-units, _pause=False)

    def shutdown(self):
        """Put the OS pointer speed back the way we found it."""
        if self._original_os_speed is not None:
            _set_os_cursor_speed(self._original_os_speed)

    # ---- helpers --------------------------------------------------------

    def _gui_call(self, fn: str, *args, **kwargs):
        self.log.append(f"{fn}{args}")
        if self.dry_run:
            return
        getattr(self._gui, fn)(*args, **kwargs)

    def _save(self):
        self.profile.save()

    def _confirm(self, yes: bool) -> Feedback:
        if self.pending is None:
            return Feedback()  # stray yes/no, ignore quietly
        cmd, self.pending = self.pending, None
        if not yes:
            return Feedback("Okay, cancelled.")
        fb = getattr(self, f"_do_{cmd.name}")(cmd)
        self.last = cmd
        return fb

    def _apply_cursor_speed(self):
        # Our 1-10 scale maps onto Windows' 1-20 pointer speed.
        self.log.append(f"cursor_speed={self.profile.cursor_speed}")
        if not self.dry_run:
            _set_os_cursor_speed(self.profile.cursor_speed * 2)

    def _show_grid(self):
        if self.grid_view is not None:
            self.grid_view.show(self.grid)

    # ---- pointer --------------------------------------------------------

    def _do_click(self, cmd):
        if self.grid.active:
            # "click" while the grid is up clicks the middle of the chosen square.
            x, y = self.grid.center()
            self._do_grid(Command("grid", "off"))
            self._gui_call("moveTo", x, y)
        self._gui_call("click")
        return Feedback()

    def _do_double_click(self, cmd):
        if self.grid.active:
            x, y = self.grid.center()
            self._do_grid(Command("grid", "off"))
            self._gui_call("moveTo", x, y)
        self._gui_call("doubleClick")
        return Feedback()

    def _do_right_click(self, cmd):
        if self.grid.active:
            x, y = self.grid.center()
            self._do_grid(Command("grid", "off"))
            self._gui_call("moveTo", x, y)
        self._gui_call("rightClick")
        return Feedback()

    def _do_mouse_down(self, cmd):
        self._gui_call("mouseDown")
        self._mouse_held = True
        return Feedback("Holding. Move the pointer, then say release.")

    def _do_mouse_up(self, cmd):
        self._gui_call("mouseUp")
        self._mouse_held = False
        return Feedback()

    def _do_mouse_toggle(self, cmd):
        """Single scan item for drag: hold if released, release if held."""
        return self._do_mouse_up(cmd) if self._mouse_held else self._do_mouse_down(cmd)

    def _do_move(self, cmd):
        step = (cmd.amount or 3) * config.MOVE_STEP_PX
        dx = {"left": -step, "right": step}.get(cmd.arg, 0)
        dy = {"up": -step, "down": step}.get(cmd.arg, 0)
        self._gui_call("moveRel", dx, dy)
        return Feedback()

    def _do_scroll(self, cmd):
        notches = cmd.amount or 3
        # Windows wheel events count in 1/120ths of a notch; macOS counts
        # lines, and one line is too little to notice.
        units = notches * (120 if IS_WINDOWS else 5)
        self._gui_call("scroll", units if cmd.arg == "up" else -units)
        return Feedback()

    def _do_click_element(self, cmd):
        """'click send': find a button/link by its accessible name and click it."""
        import ui_elements
        self.log.append(f"click_element({cmd.arg!r})")
        if self.dry_run:
            return Feedback()
        found = ui_elements.find(cmd.arg)
        if found is None:
            return Feedback(f"I couldn't find {cmd.arg}. Try show grid.", ok=False)
        self._gui.click(*found.center)
        return Feedback()

    # ---- mouse grid (pointing by voice alone) ---------------------------

    def _do_grid(self, cmd):
        if cmd.arg == "show":
            w, h = self.screen_size()
            self.grid.start(w, h)
            self._show_grid()
            return Feedback(None if not self.profile.verbose else
                            "Say a number, then click.")
        self.grid.stop()
        if self.grid_view is not None:
            self.grid_view.hide()
        return Feedback()

    def _do_number(self, cmd):
        if not self.grid.active:
            return Feedback("Say show grid first.", ok=False)
        self.grid.select(cmd.amount)
        x, y = self.grid.center()
        self._gui_call("moveTo", x, y)
        self._show_grid()
        return Feedback()

    # ---- keyboard -------------------------------------------------------

    def _keys_to_user_app(self):
        """Keystrokes must reach the user's app, never our own window."""
        if not self.dry_run:
            import focus
            focus.give_back_from_any_thread()

    def _do_key(self, cmd):
        self._keys_to_user_app()
        self._gui_call("press", cmd.arg)
        return Feedback()

    def _do_hotkey(self, cmd):
        self._keys_to_user_app()
        keys = cmd.arg.split("+")
        if IS_MAC:
            keys = ["command" if k == "ctrl" else k for k in keys]
        self._gui_call("hotkey", *keys)
        return Feedback()

    def _do_type_text(self, cmd):
        self._keys_to_user_app()
        self._gui_call("write", cmd.arg, interval=0.01)
        return Feedback()

    # ---- apps & windows -------------------------------------------------

    def _do_open_app(self, cmd):
        name = cmd.arg.strip()
        aliases = config.APP_ALIASES_MAC if IS_MAC else config.APP_ALIASES
        target = aliases.get(name.lower())
        self.log.append(f"open_app({name!r} -> {target!r})")
        if not self.dry_run:
            if IS_WINDOWS:
                if target:
                    os.startfile(target)
                else:
                    # Unknown name: let Windows search find it.
                    self._gui.press("win")
                    time.sleep(0.6)
                    self._gui.write(name, interval=0.02)
                    time.sleep(0.8)
                    self._gui.press("enter")
            elif IS_MAC:
                if target:
                    subprocess.Popen(["open", "-a", target])
                else:
                    # Unknown name: let Spotlight find it.
                    self._gui.hotkey("command", "space")
                    time.sleep(0.5)
                    self._gui.write(name, interval=0.02)
                    time.sleep(0.8)
                    self._gui.press("enter")
            else:
                subprocess.Popen([target or name])
        return Feedback(f"Opening {name}.")

    def _do_close_window(self, cmd):
        self._gui_call("hotkey", *(("command", "w") if IS_MAC else ("alt", "f4")))
        return Feedback("Closed.")

    # ---- zoom (Windows Magnifier / macOS Zoom) ---------------------------

    def _do_zoom(self, cmd):
        if IS_MAC:
            # macOS Zoom shortcuts; turn on "Use keyboard shortcuts to zoom" in
            # System Settings > Accessibility > Zoom. Option-Cmd-8 toggles zoom.
            keys = {"in": ("option", "command", "="), "out": ("option", "command", "-"),
                    "off": ("option", "command", "8")}[cmd.arg]
        elif IS_WINDOWS or self.dry_run:
            keys = {"in": ("win", "="), "out": ("win", "-"), "off": ("win", "esc")}[cmd.arg]
        else:
            return Feedback("Zoom control isn't supported on this system yet.", ok=False)
        self._gui_call("hotkey", *keys)
        return Feedback("Zoom off." if cmd.arg == "off" else None)

    # ---- settings -------------------------------------------------------

    def _do_cursor_speed(self, cmd):
        p = self.profile
        if cmd.arg == "faster":
            p.cursor_speed += 1
        elif cmd.arg == "slower":
            p.cursor_speed -= 1
        else:
            p.cursor_speed = cmd.amount
        p.cursor_speed = max(1, min(p.cursor_speed, 10))
        self._apply_cursor_speed()
        self._save()
        return Feedback(f"Cursor speed {p.cursor_speed}.")

    def _do_mic_sensitivity(self, cmd):
        p = self.profile
        p.mic_sensitivity += 1 if cmd.arg == "more" else -1
        p.mic_sensitivity = max(1, min(p.mic_sensitivity, 10))
        self._save()
        return Feedback(f"Microphone sensitivity {p.mic_sensitivity}.")

    def _do_rest_mode(self, cmd):
        p = self.profile
        turning_on = cmd.arg == "on"
        if turning_on == p.rest_mode:
            return Feedback(f"Rest mode is already {'on' if turning_on else 'off'}.")
        if turning_on:
            p.speed_before_rest = p.cursor_speed
            p.cursor_speed = max(1, p.cursor_speed - 2)
            msg = ("Rest mode on. I slowed the cursor and I'll wait longer "
                   "for you to finish speaking.")
        else:
            p.cursor_speed = p.speed_before_rest or p.cursor_speed
            msg = "Back to normal mode."
        p.rest_mode = turning_on
        self._apply_cursor_speed()
        self._save()
        return Feedback(msg)

    def _do_verbose(self, cmd):
        self.profile.verbose = cmd.arg == "more"
        self._save()
        return Feedback("I'll describe every action." if self.profile.verbose
                        else "I'll keep it short.")

    def _do_speech_speed(self, cmd):
        p = self.profile
        p.speech_speed += 0.15 if cmd.arg == "faster" else -0.15
        p.speech_speed = round(max(0.6, min(p.speech_speed, 1.6)), 2)
        self._save()
        return Feedback("Is this speed better?")

    def _do_sounds(self, cmd):
        self.profile.sounds = cmd.arg == "on"
        self._save()
        return Feedback(f"Sounds {cmd.arg}.")

    def _do_speech(self, cmd):
        self.profile.speech = cmd.arg == "on"
        self._save()
        # When speech is off this only shows on the dashboard, which is the point.
        return Feedback(f"Voice replies {cmd.arg}.")

    def _do_learn(self, cmd):
        target = cmd.target
        if parse(target, custom_phrases=None, fuzzy=False) is None:
            return Feedback(f"I don't know the command {target}, so I can't link it.", ok=False)
        phrase = cmd.arg.lower().strip()
        self.profile.custom_phrases[phrase] = target
        self._save()
        return Feedback(f"Got it. When you say {phrase}, I'll {target}.")

    def _do_forget(self, cmd):
        phrase = cmd.arg.lower().strip()
        if self.profile.custom_phrases.pop(phrase, None) is None:
            return Feedback(f"I don't have anything saved for {phrase}.", ok=False)
        self._save()
        return Feedback(f"Forgot {phrase}.")

    # ---- camera ---------------------------------------------------------

    def _do_camera(self, cmd):
        self.profile.camera = cmd.arg == "on"
        self._save()
        msg = f"Camera control {cmd.arg}."
        if cmd.arg == "on":
            msg += " Restart me if the camera wasn't running already."
        return Feedback(msg)

    def _do_pointer_mode(self, cmd):
        self.profile.camera_pointer = cmd.arg
        self.recenter_requested = True
        self._save()
        return Feedback({"head": "Head pointer on. Look at the middle of the screen.",
                         "eyes": "Eye pointer on. Look at the middle of the screen.",
                         "scroll": "Head scrolling on. Look at the middle of the screen, "
                                   "then tilt your head down or up to scroll.",
                         "off": "Camera pointer off. Blinks still work."}[cmd.arg])

    def _do_freeze(self, cmd):
        self.camera_paused = cmd.arg == "on"
        return Feedback("Pointer frozen." if self.camera_paused else "Pointer moving.")

    def _do_smoothing(self, cmd):
        p = self.profile
        p.smoothing += 2 if cmd.arg == "more" else -2
        p.smoothing = max(1, min(p.smoothing, 10))
        self._save()
        return Feedback(f"Steadiness {p.smoothing}.")

    def _do_dwell(self, cmd):
        self.profile.dwell_click = cmd.arg == "on"
        self._save()
        return Feedback(f"Dwell clicking {cmd.arg}.")

    def _do_input_mode(self, cmd):
        """What the camera follows: the head, the hand, or both."""
        choice = cmd.arg
        self.profile.camera_pointer = "head" if choice in ("head", "both") else "off"
        self.profile.hand_gestures = choice in ("hand", "both")
        self.camera_paused = False
        self.recenter_requested = True
        self._save()
        return Feedback({
            "head": "Head it is. In 3 seconds, look at the middle of the screen and hold still.",
            "hand": "Hand it is. Point like a finger gun and lower your thumb to click.",
            "both": "Both. In 3 seconds, look at the middle of the screen and hold still.",
        }[choice])

    def _do_calibrate_hand(self, cmd):
        self.hand_calibration_requested = True
        return Feedback("Point your finger at each dot and hold still until the beep.")

    def _do_hands(self, cmd):
        self.profile.hand_gestures = cmd.arg == "on"
        self._save()
        return Feedback("Hand gestures on. Point like a finger gun, lower your thumb to click, pinch and hold to scroll."
                        if self.profile.hand_gestures else "Hand gestures off.")

    def _do_blink(self, cmd):
        self.profile.blink_action = cmd.arg
        self._save()
        return Feedback({"click": "Double blink will click.",
                         "switch": "Double blink will select in the scanning menu.",
                         "off": "Blink actions off."}[cmd.arg])

    def _do_recenter(self, cmd):
        if self.profile.camera_pointer == "off":  # hand only: "calibrate" means the hand
            return self._do_calibrate_hand(cmd)
        self.recenter_requested = True
        return Feedback("Look at the middle of the screen.")

    # ---- misc -----------------------------------------------------------

    def _do_dashboard(self, cmd):
        self.profile.dashboard_visible = cmd.arg == "show"
        self._save()
        return Feedback()

    def _do_help(self, cmd):
        return Feedback(HELP_TEXT)

    def _do_sleep(self, cmd):
        return Feedback("Okay, I'll wait for the wake word.", sleep=True)


# ---- OS pointer speed (Windows only; no-op elsewhere) ---------------------

_SPI_GETMOUSESPEED = 0x0070
_SPI_SETMOUSESPEED = 0x0071
_SPIF_SENDCHANGE = 0x02


def _get_os_cursor_speed() -> Optional[int]:
    if not IS_WINDOWS:
        return None
    import ctypes
    value = ctypes.c_int()
    ctypes.windll.user32.SystemParametersInfoW(_SPI_GETMOUSESPEED, 0, ctypes.byref(value), 0)
    return value.value


def _set_os_cursor_speed(level: int):
    """level is Windows' 1-20 scale. Applies to every pointing device, head mice included."""
    if not IS_WINDOWS:
        return
    import ctypes
    level = max(1, min(int(level), 20))
    ctypes.windll.user32.SystemParametersInfoW(
        _SPI_SETMOUSESPEED, 0, ctypes.c_void_p(level), _SPIF_SENDCHANGE
    )
