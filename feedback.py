"""
How the user is told what happened. Every result is shown three ways,
each of which can be switched on or off to suit the user:

- visual: the dashboard flashes (green ✓ / red ✗ plus text, so it doesn't
  rely on colour alone). Always on, so Deaf users get every result.
- sound: short beeps (on by default, "sounds off").
- speech: spoken replies ("voice off"; "talk more" speaks every action,
  for blind and low-vision users).
"""

import threading

import config


class Presenter:
    def __init__(self, profile, ui, speak=None, beep=None):
        self.profile = profile
        self.ui = ui
        self._speak = speak   # None in --text mode or without audio
        self._beep = beep
        self._lock = threading.Lock()  # one sound at a time across threads

    def present(self, fb):
        self.ui.set(flash="ok" if fb.ok else "error")
        if fb.speech:
            print(f"Assistant: {fb.speech}")
        with self._lock:
            if fb.speech and self.profile.speech and self._speak:
                self.ui.set(status="SPEAKING…")
                speed = self.profile.speech_speed
                if self.profile.rest_mode:
                    speed *= config.REST_MODE_SPEECH_FACTOR
                self._speak(fb.speech, speed=speed, lang=fb.lang or "en")
            elif self.profile.sounds and self._beep:
                self._beep("ok" if fb.ok else "error")

    def cue(self, kind: str):
        """awake / sleep / tick cues."""
        self.ui.set(flash=kind)
        with self._lock:
            if self.profile.sounds and self._beep:
                self._beep(kind)
