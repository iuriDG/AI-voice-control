"""
Per-user accessibility profile, saved to profile.json so settings survive
restarts. Almost everything here can be changed by voice; a carer or
therapist can also edit profile.json directly (e.g. to set up switch or
camera access for someone who can't use voice).
"""

import json
import os
from dataclasses import asdict, dataclass, field

import config


@dataclass
class Profile:
    # Pointer & voice
    cursor_speed: int = config.DEFAULT_CURSOR_SPEED        # 1 (slow) - 10 (fast)
    mic_sensitivity: int = config.DEFAULT_MIC_SENSITIVITY  # 1 (needs loud voice) - 10 (picks up whispers)
    rest_mode: bool = False
    speed_before_rest: int = 0  # remembered so rest mode can be undone
    language: str = "en"        # "en", "es", "fr", ... or "auto"
    custom_phrases: dict = field(default_factory=dict)  # "tap" -> "click"

    # Feedback: pick what works for the user's hearing / vision
    dashboard_visible: bool = True
    sounds: bool = True         # beeps
    speech: bool = True         # spoken replies
    verbose: bool = False       # speak every action (helpful for low vision)
    speech_speed: float = 1.0

    # Switch access (adaptive buttons, switch interfaces)
    switch_mode: str = "off"    # "off", "one" (auto-scan), "two" (step + select)
    scan_interval: float = 1.5  # seconds per item in one-switch scanning

    # Camera
    camera: bool = False
    camera_pointer: str = "off"    # "head", "eyes", "scroll" (tilt to scroll) or "off" (blinks only)
    blink_action: str = "off"      # what a double blink does: "click", "switch", "off"
    smoothing: int = 5             # tremor filter, 1 (responsive) - 10 (very steady)
    dwell_click: bool = False
    hand_map: dict = None          # 9-point curved calibration (see camera.fit_hand_map)
    hand_box: list = None          # calibrated finger reach [left, top, right, bottom]
    hand_gestures: bool = True     # pinch to grab and scroll, double pinch = Enter
    dwell_seconds: float = 1.2

    @classmethod
    def load(cls, path: str = None) -> "Profile":
        path = path or config.PROFILE_PATH
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            print(f"Couldn't read {path}, using default settings.")
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: str = None):
        path = path or config.PROFILE_PATH
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    def speech_threshold(self) -> float:
        """Mic RMS level that counts as speech. Higher sensitivity -> lower threshold."""
        s = max(1, min(self.mic_sensitivity, 10))
        return 0.03 * (0.1 ** ((s - 1) / 9))   # 0.03 at 1 ... 0.003 at 10

    def filter_cutoff(self) -> float:
        """One-Euro filter min cutoff (Hz). More smoothing -> lower cutoff."""
        s = max(1, min(self.smoothing, 10))
        return 3.0 * (0.1 ** ((s - 1) / 9))     # 3 Hz at 1 ... 0.3 Hz at 10
