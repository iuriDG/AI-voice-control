"""
Central config: technical settings. Per-user preferences (speeds, feedback,
switch and camera options) live in profile.json and are changed by voice;
see user_profile.py.
"""

# --- Wake word ---
# Placeholder pretrained keyword. openWakeWord ships a few of these out of
# the box (hey_jarvis, alexa, hey_mycroft) so you get a working loop today.
# Replace with your custom-trained .onnx model path once it exists.
WAKE_WORD_MODEL = "hey_jarvis"
WAKE_WORD_THRESHOLD = 0.5

# --- Audio capture ---
SAMPLE_RATE = 16000          # required by both openWakeWord and Whisper
FRAME_MS = 80                # chunk size fed to the wake word detector

# --- Command mode ---
# After the wake word the assistant stays awake for follow-up commands, so
# the user can say "click", "scroll down", "click" without repeating the
# wake word each time. It goes back to sleep after this much silence.
COMMAND_MODE_TIMEOUT_S = 20
REST_MODE_TIMEOUT_S = 40           # more patience when the user is tired
DICTATION_TIMEOUT_S = 60           # people pause to think while writing
END_OF_SPEECH_SILENCE_S = 0.7      # pause that marks the end of a command
REST_MODE_END_SILENCE_S = 1.2
MAX_UTTERANCE_S = 15
PRE_ROLL_S = 0.3                   # keep audio from just before speech starts

# --- Accessibility defaults (the live values are in profile.json) ---
PROFILE_PATH = "profile.json"
DEFAULT_CURSOR_SPEED = 5           # 1-10
DEFAULT_MIC_SENSITIVITY = 5        # 1-10
BREAK_REMINDER_MINUTES = 45        # fatigue: suggest a break after this long
MISSES_BEFORE_HINT = 3             # after N failed commands in a row, offer help
MOVE_STEP_PX = 40                  # "move left" = 3 steps; "move left 1" = 1 step

# --- Dashboard overlay ---
DASHBOARD_FONT_SIZE = 18
DASHBOARD_BG = "#000000"
DASHBOARD_FG = "#FFFFFF"
DASHBOARD_ACCENT = "#FFD60A"       # yellow on black, contrast ratio > 15:1

# --- Switch access ---
# Keys sent by the switch (Microsoft Adaptive Button, switch interface,
# big USB button...). F8/F9 are rarely used by apps. pynput key names.
SWITCH_SELECT_KEY = "f8"
SWITCH_NEXT_KEY = "f9"             # two-switch mode only
SCAN_MAX_CYCLES = 3                # stop scanning after 3 rounds with no choice

# --- Camera ---
CAMERA_INDEX = 0
CAMERA_SIZE = (640, 480)           # tracking doesn't need more; smaller = smoother
FACE_MODEL_PATH = "face_landmarker.task"
CALIBRATION_DELAY_S = 3.0          # countdown before measuring, to get into position
CALIBRATION_S = 2.0                # then look at the screen centre and hold still this long
CALIBRATION_STILL = 0.04           # moving more than this restarts the measurement
BLINK_CLOSED = 0.5                 # MediaPipe blink score that counts as closed
BLINK_OPEN = 0.3                   # ...and as open again (hysteresis)
# Eyes look partly closed to a laptop camera (it looks up at you, glasses...),
# so the thresholds above are relative to *your* open eyes, learned live:
# closed = your usual level + BLINK_CLOSED_ABOVE, open = usual + BLINK_OPEN_ABOVE.
BLINK_CLOSED_ABOVE = 0.30
BLINK_OPEN_ABOVE = 0.12
LONG_BLINK_S = 2.0                 # eyes shut this long = freeze/unfreeze (looking down
                                   # at your hands can look like closed eyes)
# How far you move to reach the screen edge at cursor speed 5.
HEAD_RANGE = (0.35, 0.25)          # nose offset, in eye-distance units
EYE_RANGE = (0.15, 0.12)           # iris position within the eye
DWELL_RADIUS_PX = 30
# Hand gestures (thumb + index finger pinch)
HAND_MODEL_PATH = "hand_landmarker.task"
HAND_DEBUG = True                  # print pinch measurements (for tuning)
PINCH_CLOSED = 0.25                # fingertip gap / hand size that counts as pinched (lower = stricter)
PINCH_OPEN = 0.40                  # ...and as open again (hysteresis)
PINCH_HOLD_S = 0.6                 # hold this long to grab (scroll); any shorter pinch is a click
PINCH_MIN_S = 0.12                 # shorter "pinches" are tracking flicker, ignored
PINCH_CLICK_ON_PRESS = False       # pinch is for scrolling only; the thumb trigger clicks
# Click = thumb trigger ("finger gun"): index pointing, thumb up; lower the
# thumb against the side of the hand to click. Value = thumb tip distance to
# the index/middle finger base, over hand size: ~0.6+ thumb up, ~0.3 pressed.
CLICK_GESTURE = "thumb"            # "thumb" (finger gun) or "pinch"
THUMB_PRESSED = 0.35               # thumb this close to the hand = click
THUMB_RELEASED = 0.50              # ...and lifted again (re-arms the next click)
THUMB_HOLD_S = 0.06                # very short: clicks feel instant
TWO_HANDS = False                  # one hand points, the other clicks (off: confusing)
PINCH_DOUBLE_GAP_S = 0.0           # 0 = no double pinch (Enter is a fist), so clicks are instant
# Fist = Enter. "Openness" = how far the most-extended fingertip is from the
# wrist, relative to its middle joint: ~1.5 pointing, under 1 in a fist.
FIST_CLOSED = 0.88                 # fist reads ~0.70-0.85, a pinch ~0.95-1.03 (measured)
FIST_OPEN = 1.00                   # ...and opened again (hysteresis)
FIST_HOLD_S = 0.2                  # hold the fist this long (filters flicker)
FIST_PRESSES_ENTER = False         # off: the thumb click does the job; a fist is only kept from counting as a pinch
HAND_CALIBRATE_EVERY_START = True  # the camera angle changes when the lid moves
HAND_SCROLL_GAIN = 40              # lines scrolled for a hand move of the full camera height (lower = slower)
# One finger up (index only) = the pointer follows the fingertip. This part
# of the camera image (left, top, right, bottom, 0..1) maps to the whole
# screen, so you don't have to reach the edges of the picture.
HAND_POINTER_BOX = (0.2, 0.15, 0.8, 0.7)
HAND_POINTER_START_S = 0.15        # finger must be up this long before taking over
# Trackpad-style finger pointer: moves by how far the finger moves, faster
# movement = bigger jumps. Slow = precise (small icons), fast = cross the screen.
# Lower the finger, move the hand back and raise it again to "lift the mouse".
HAND_STILL_PX = 5                  # pointer ignores wobble smaller than this (pixels)
HAND_FILTER_BETA = 0.06            # higher = less lag on fast moves (0.004 = smooth but laggy)
HAND_SMOOTHING_FACTOR = 2.0        # hand pointer smoothing x profile (lower = steadier but laggier)
HAND_MIN_BOX = (0.35, 0.30)        # smallest camera area mapped to the screen (less wobble)
HAND_POINTER_RELATIVE = True       # used only until the hand is calibrated
# Hand calibration ("calibrate hand"; runs by itself the first time): point at
# a dot in each corner and hold still. Then pointing = absolute, like a laser.
HAND_CAL_TIMEOUT_S = 0             # 0 = calibration is required every start (no skipping)
HAND_CAL_MARGIN = 0.06             # dots sit this far in from the screen edges
HAND_CAL_SETTLE_S = 1.0            # time to move to the dot before measuring
HAND_CAL_HOLD_S = 1.0              # hold still this long
HAND_CAL_STILL = 0.03              # fingertip wobble allowed while holding (camera widths)
HAND_GAIN_SLOW = 0.4               # screen widths per camera width, moving slowly
HAND_GAIN_FAST = 2.5               # ...and moving fast
HAND_SPEED_SLOW = 0.08             # camera widths per second counted as "slow"
HAND_SPEED_FAST = 0.8              # ...and as "fast"
HAND_JITTER = 0.002                # ignore fingertip moves smaller than this (camera widths)
HAND_POINTER_REWIND_S = 0.25      # a pinch clicks where the pointer was this long before it
HAND_POINTER_SETTLE_S = 0.4        # keep it still this long after the fingers open
HAND_POINTER_STOP_S = 0.3          # ...and down this long before handing back
HAND_SCROLL_NATURAL = True         # True: move the hand up to scroll down, like grabbing the page
# Head scrolling ("scroll mode"): tilt down/up to scroll. Within the dead
# zone nothing happens; speed grows until DEAD_ZONE + RANGE, then maxes out.
HEAD_SCROLL_DEAD_ZONE = 0.06       # eye-distance units (small nods are ignored)
HEAD_SCROLL_RANGE = 0.20
HEAD_SCROLL_MAX_RATE = 8           # wheel notches per second at full tilt

# --- Apps reachable by "open <name>" ---
# Anything not listed here is found through Windows search instead.
APP_ALIASES = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
    "outlook": "outlook",
    "email": "outlook",
    "mail": "outlook",
    "browser": "msedge",
    "edge": "msedge",
    "chrome": "chrome",
    "teams": "msteams:",
    "file explorer": "explorer.exe",
    "files": "explorer.exe",
    "settings": "ms-settings:",
    "on screen keyboard": "osk.exe",
    "keyboard": "osk.exe",
}

APP_ALIASES_MAC = {
    "notes": "Notes",
    "notepad": "TextEdit",
    "text edit": "TextEdit",
    "calculator": "Calculator",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "outlook": "Microsoft Outlook",
    "email": "Mail",
    "mail": "Mail",
    "browser": "Safari",
    "safari": "Safari",
    "chrome": "Google Chrome",
    "teams": "Microsoft Teams",
    "finder": "Finder",
    "files": "Finder",
    "file explorer": "Finder",
    "settings": "System Settings",
    "calendar": "Calendar",
    "music": "Music",
}

# --- Speech-to-text ---
WHISPER_MODEL_EN = "small.en"      # English-only: most accurate for English
WHISPER_MODEL_MULTI = "small"      # ~100 languages, used when language isn't "en"
WHISPER_COMPUTE_TYPE = "int8"      # fastest on CPU; use "float16" if you have a GPU
# Biases Whisper towards the command vocabulary (e.g. "double click" rather
# than "W click").
WHISPER_HINT = (
    "Click. Double click. Right click. Scroll down. Scroll up. Zoom in. "
    "Zoom out. Open Word. Cursor slower. Show grid. Five. Rest mode. Undo. "
    "Head. Hand. Both. Use my hand."
)

# --- Local AI (Ollama) ---
# Any Ollama model with tool calling works. Bigger = better at multi-step
# tasks, smaller = faster on modest laptops. e.g. "qwen2.5:7b", "llama3.1:8b",
# "llama3.2:3b". Install with: ollama pull <model>
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"       # fits in 8 GB next to Whisper and Kokoro
OLLAMA_TIMEOUT_S = 180             # first request may wait for the model to load
OLLAMA_KEEP_ALIVE = "30m"          # keep the model in memory between requests
OLLAMA_CONTEXT = 2048              # tokens; the prompt is ~400, so this saves RAM
OLLAMA_MAX_TOKENS = 128            # a command list never needs more
AGENT_MAX_STEPS = 8                # tool rounds per request
AGENT_STEP_DELAY_S = 0.8           # let apps react before the next step
SYSTEM_PROMPT = (
    "You are a voice assistant that lets a person control their whole "
    "computer without using their hands. Some users can only speak. "
    "Turn each request into commands from the list below, in order. "
    "Use read screen when you need to know which buttons are available. "
    "Reply only with the commands, never with explanations: the user can "
    "see what happens. If a request is unclear or could lose the user's "
    "work, use ask with one short, friendly question instead of guessing."
)

# --- Text-to-speech ---
KOKORO_MODEL_PATH = "kokoro-v1.0.onnx"
KOKORO_VOICES_PATH = "voices-v1.0.bin"
# language -> (voice, Kokoro language code). See Kokoro-82M/VOICES.md.
KOKORO_VOICES = {
    "en": ("af_heart", "en-us"),
    "es": ("ef_dora", "es"),
    "fr": ("ff_siwis", "fr-fr"),
    "it": ("if_sara", "it"),
    "pt": ("pf_dora", "pt-br"),
    "hi": ("hf_alpha", "hi"),
}
REST_MODE_SPEECH_FACTOR = 0.85     # rest mode speaks a little slower
