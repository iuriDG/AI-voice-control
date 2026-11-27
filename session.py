"""
The decision layer between "what the user did" and "what happens".

Voice, text, switch and camera input all come through here, so the same
safety checks, fatigue tracking and dashboard updates apply to all of them.
No audio or camera code here: it runs the same in every mode and in tests.
"""

import threading
import time
from typing import Callable, Optional

import config
from actions import Controller, Feedback
from commands import Command, drop_repeats, normalize, parse, parse_steps

STOP_DICTATION = {"stop dictation", "end dictation", "stop typing", "dictation off",
                  "finish dictation"}


class Session:
    def __init__(self, controller: Controller, assistant=None, ui=None,
                 clock: Callable[[], float] = time.monotonic,
                 read_screen: Optional[Callable[[], str]] = None):
        self.controller = controller
        self.assistant = assistant
        self.ui = ui
        self.clock = clock
        self.read_screen = read_screen
        self.dictating = False
        self.misses = 0
        self.work_started: Optional[float] = None
        self.last_activity: Optional[float] = None
        self.last_break_reminder: Optional[float] = None
        # Voice, switch and camera run on separate threads.
        self._lock = threading.RLock()

    @property
    def profile(self):
        return self.controller.profile

    # ---- entry points ---------------------------------------------------

    def handle(self, text: str, lang: Optional[str] = None) -> Feedback:
        """Something the user said (or typed in --text mode)."""
        if self.dictating:
            fb = self._dictate(text)
        else:
            text = drop_repeats(text)
            cmd = parse(text, custom_phrases=self.profile.custom_phrases)
            steps = None if cmd else parse_steps(text, self.profile.custom_phrases)
            if cmd is not None:
                fb = self._execute(cmd)
            elif steps:
                fb = self._execute_steps(steps)
            elif self.assistant is None:
                fb = Feedback("I only know the basic commands right now. "
                              "Say help to hear them.", ok=False)
            else:
                fb = self._ask_assistant(text, lang)

        self._track_misses(fb)
        self._check_fatigue(fb)
        self._update_ui(text, fb)
        return fb

    def run_command(self, cmd: Command, label: str) -> Feedback:
        """A command chosen without speech (switch scanning, blinks)."""
        fb = self._execute(cmd)
        self._check_fatigue(fb)
        self._update_ui(label, fb)
        return fb

    def heard_nothing(self) -> Feedback:
        """Speech was detected but transcribed to nothing."""
        fb = Feedback(ok=False)
        self._track_misses(fb)
        self._update_ui("(didn't catch that)", fb)
        return fb

    # ---- internals ------------------------------------------------------

    def _execute(self, cmd: Command) -> Feedback:
        with self._lock:
            if cmd.name == "dictation":
                self.dictating = True
                return Feedback("Dictation on. Everything you say will be typed. "
                                "Say stop dictation when you're done.")
            return self.controller.execute(cmd)

    def _execute_steps(self, steps: list) -> Feedback:
        """Run a chain like "open safari and zoom in" without the AI."""
        fb = Feedback()
        for cmd in steps:
            fb = self._execute(cmd)
            if self.controller.pending is not None or not fb.ok or fb.sleep:
                return fb  # a "yes or no?" question, or a failure: stop here
        return fb

    def _dictate(self, text: str) -> Feedback:
        said = normalize(text)
        if said in STOP_DICTATION:
            self.dictating = False
            return Feedback("Dictation off.")
        if said in ("new line", "next line"):
            return self._execute(Command("key", "enter"))
        if said == "new paragraph":
            self._execute(Command("key", "enter"))
            return self._execute(Command("key", "enter"))
        if said in ("undo", "undo that", "scratch that"):
            return self._execute(Command("hotkey", "ctrl+z"))
        return self._execute(Command("type_text", text.strip() + " "))

    def _ask_assistant(self, text: str, lang: Optional[str]) -> Feedback:
        self._ui(status="THINKING…")

        def execute(commands: list[str]) -> tuple[list[str], bool]:
            results = []
            for raw in commands:
                cmd = parse(raw, fuzzy=False)
                if cmd is None:
                    print(f"AI suggested a command outside the grammar: {raw!r}")
                    results.append(f"'{raw}' is not a valid command")
                    continue
                self._ui(reply=f"Doing: {raw}")
                fb = self._execute(cmd)
                if self.controller.pending is not None:
                    # A risky step needs the user's yes. Stop and ask.
                    results.append(fb.speech or "")
                    return results, True
                results.append(f"{raw}: {fb.speech or ('done' if fb.ok else 'failed')}")
            return results, False

        lang = None if (lang or self.profile.language) in ("en", "auto") else (lang or self.profile.language)
        if lang:
            # The request arrives translated; questions go back in the user's language.
            text += f"\n(Write any ask question in the language with code '{lang}'.)"
        reply = self.assistant.ask(text, execute, self.read_screen)
        return Feedback(reply.text or None, ok=reply.ok, lang=lang)

    def _track_misses(self, fb: Feedback):
        """Several failures in a row usually means noise or a bad mic level."""
        self.misses = 0 if fb.ok else self.misses + 1
        if self.misses >= config.MISSES_BEFORE_HINT:
            self.misses = 0
            hint = ("I'm having trouble understanding. Try a short command like "
                    "click, or say more sensitive if I'm missing your voice. You "
                    "can also teach me your own word for any command.")
            fb.speech = f"{fb.speech} {hint}" if fb.speech else hint

    def _check_fatigue(self, fb: Feedback):
        now = self.clock()
        # A gap of 10+ minutes counts as a break; the work timer restarts.
        if self.last_activity is None or now - self.last_activity > 600:
            self.work_started = now
        self.last_activity = now

        if self.profile.rest_mode:
            return
        limit = config.BREAK_REMINDER_MINUTES * 60
        since_reminder = now - (self.last_break_reminder or self.work_started)
        if now - self.work_started >= limit and since_reminder >= limit:
            self.last_break_reminder = now
            minutes = int((now - self.work_started) // 60)
            note = (f"You've been working for {minutes} minutes. Consider a short "
                    "break, or say rest mode to slow things down.")
            fb.speech = f"{fb.speech} {note}" if fb.speech else note

    def _ui(self, **fields):
        if self.ui is not None:
            self.ui.set(**fields)

    def _update_ui(self, heard: str, fb: Feedback):
        p = self.profile
        mode = "REST" if p.rest_mode else "normal"
        extra = " · DICTATING" if self.dictating else ""
        self._ui(
            heard=f"Heard: {heard}",
            reply=(fb.speech or ("Done ✓" if fb.ok else "Not understood ✗")),
            settings=(f"Cursor {p.cursor_speed}/10 · Mic {p.mic_sensitivity}/10 · "
                      f"Mode {mode}{extra}"),
            visible=p.dashboard_visible,
        )
