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
FACE_MODEL_PATH = "face_landmarker.task"
CALIBRATION_FRAMES = 20            # ~0.7 s of looking at the screen centre
BLINK_CLOSED = 0.5                 # MediaPipe blink score that counts as closed
BLINK_OPEN = 0.3                   # ...and as open again (hysteresis)
# How far you move to reach the screen edge at cursor speed 5.
HEAD_RANGE = (0.35, 0.25)          # nose offset, in eye-distance units
EYE_RANGE = (0.15, 0.12)           # iris position within the eye
DWELL_RADIUS_PX = 30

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
    "Zoom out. Open Word. Cursor slower. Show grid. Five. Rest mode. Undo."
)

# --- Local AI (Ollama) ---
# Any Ollama model with tool calling works. Bigger = better at multi-step
# tasks, smaller = faster on modest laptops. e.g. "qwen2.5:7b", "llama3.1:8b",
# "llama3.2:3b". Install with: ollama pull <model>
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_TIMEOUT_S = 60
AGENT_MAX_STEPS = 8                # tool rounds per request
AGENT_STEP_DELAY_S = 0.8           # let apps react before the next step
SYSTEM_PROMPT = (
    "You are a voice assistant that lets a person control their whole "
    "computer without using their hands. Some users can only speak. "
    "When they ask you to do something on the computer, do it with the "
    "run_command tool; use read_screen first when you need to know what "
    "buttons are available, and after actions to check what happened. "
    "Work step by step and keep going until the task is done. "
    "Commands must use the exact English grammar from the tool description. "
    "Reply in the same language the user spoke, in one or two short plain "
    "sentences with no lists or markdown, because replies are read aloud. "
    "If a request is unclear or could lose the user's work, ask a short "
    "question instead of guessing."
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
