"""
Fixed voice-command grammar.

Short, predictable commands (click, scroll, zoom...) are matched here locally
so they run instantly and work offline. Matching is forgiving on purpose:

1. Personal phrases first: any word the user can say reliably can be taught
   to mean a command ("when I say tap, do click"). Helps people whose speech
   is hard for recognisers to understand.
2. The exact grammar below.
3. Fuzzy matching for short near-misses ("scroll town" -> "scroll down").

Anything still unmatched goes to the local LLM (llm.py), which can translate
free-form or non-English requests into these same commands.
"""

import difflib
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class Command:
    name: str
    arg: Optional[str] = None
    amount: Optional[int] = None
    target: Optional[str] = None   # only for "learn": the command a phrase maps to


NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "a little": 2, "a bit": 2, "a lot": 10, "lots": 10, "more": 5,
}

GRID_NUMBERS = {
    "1": 1, "one": 1, "won": 1, "2": 2, "two": 2, "to": 2, "too": 2,
    "3": 3, "three": 3, "tree": 3, "4": 4, "four": 4, "for": 4,
    "5": 5, "five": 5, "6": 6, "six": 6, "7": 7, "seven": 7,
    "8": 8, "eight": 8, "ate": 8, "9": 9, "nine": 9,
}

KEYS = {
    "enter": "enter", "return": "enter", "tab": "tab", "escape": "esc",
    "backspace": "backspace", "delete": "delete", "space": "space",
    "up": "up", "down": "down", "left": "left", "right": "right",
}

# Phrases people naturally wrap around a command. Stripped before matching.
_FILLER_PREFIX = re.compile(r"^(please|okay|ok|now|and|then|can you|could you)\s+")
_FILLER_SUFFIX = re.compile(r"\s+(please|now|for me)$")

HELP_TEXT = (
    "You can say: click, double click, right click, scroll up or down, "
    "open an app, type something, zoom in or out, cursor faster or slower, "
    "undo, rest mode, talk more, or stop listening. You can also teach me "
    "your own words: say, when I say tap, do click."
)

# Commands the LLM is allowed to request. Kept here so the grammar and the
# tool description can't drift apart.
GRAMMAR_SUMMARY = """\
click | double click | right click | hold | release
scroll up|down [1-10] | page up|down | go to top|bottom
press enter|tab|escape|backspace|delete|space|up|down|left|right
type <text> | undo | redo | copy | paste | select all
open <app name> | switch window | close window
zoom in | zoom out | zoom off
cursor faster | cursor slower | cursor speed <1-10>
more sensitive | less sensitive
talk more | talk less | talk faster | talk slower
sounds on|off | voice on|off
rest mode | normal mode
show grid | <1-9> (grid square) | click <button name> | move left|right|up|down [1-10]
start dictation (then "stop dictation")
use my head|hand|both | camera on|off | head mode | eye mode | scroll mode | pointer off | freeze | unfreeze
steadier | more responsive | dwell on|off | hands on|off | blink click|switch|off | recenter | calibrate hand
show dashboard | hide dashboard | help | stop listening"""

# Short commands eligible for fuzzy matching. Only argument-free ones, so a
# near-miss can never turn into e.g. the wrong app or the wrong text.
_FUZZY_PHRASES = [
    "click", "double click", "right click", "hold", "release",
    "scroll up", "scroll down", "page up", "page down",
    "zoom in", "zoom out", "zoom off", "undo", "redo", "copy", "paste",
    "cursor faster", "cursor slower", "rest mode", "normal mode",
    "help", "repeat", "stop listening", "talk more", "talk less",
    "show grid", "freeze", "unfreeze", "recenter",
]
FUZZY_CUTOFF = 0.75
FUZZY_MAX_WORDS = 3


def input_choice(text: str) -> Optional[str]:
    """Answer to "head, hand, or both?" -> "head", "hand", "both" or None."""
    said = normalize(text).split()
    if len(said) > 5:
        return None  # a long answer is usually Whisper inventing words: ask again
    words = set(said)
    head = bool(words & {"head", "face"})
    hand = bool(words & {"hand", "hands", "finger", "fingers"})
    if "both" in words or (head and hand):
        return "both"
    return "head" if head else "hand" if hand else None


def drop_repeats(text: str) -> str:
    """Whisper sometimes repeats a short command ("Open Chrome. Open Chrome.").
    Collapse a sentence repeated straight after itself."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    kept: list[str] = []
    for s in sentences:
        if not kept or normalize(s) != normalize(kept[-1]):
            kept.append(s)
    return " ".join(kept)


def normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    prev = None
    while prev != text:
        prev = text
        text = _FILLER_PREFIX.sub("", text)
        text = _FILLER_SUFFIX.sub("", text)
    return text


def _amount(word: Optional[str]) -> Optional[int]:
    if not word:
        return None
    word = word.strip()
    if word.isdigit():
        return max(1, min(int(word), 10))
    return NUMBER_WORDS.get(word)


def _short_name(name: str) -> bool:
    """App / button names are short. Longer requests ("open my email and
    reply to Anna") are multi-step tasks for the AI, not names."""
    words = name.split()
    return len(words) <= 4 and "and" not in words and "then" not in words


# (pattern, builder) pairs, checked in order. Each builder gets the match.
_RULES = [
    # Teaching personal phrases. First, so "when I say open..." isn't an app.
    (r"when i say (.+?),? (?:do|means?|that means|i mean) (.+)",
     lambda m: Command("learn", m.group(1).strip(), target=m.group(2).strip())),
    (r"forget (?:the word |the phrase )?(.+)", lambda m: Command("forget", m.group(1).strip())),

    # Dictation: everything said is typed until "stop dictation" (see session.py).
    # Before "start <app>" so it isn't treated as an app name.
    (r"(start )?(dictation|dictating)( mode)?|start typing",
     lambda m: Command("dictation", "on")),


    (r"(left )?click( it| that| here| this)?", lambda m: Command("click")),
    (r"double click( it| that| here| this)?", lambda m: Command("double_click")),
    (r"right click( it| that| here| this)?", lambda m: Command("right_click")),
    # Voice-only pointing: click things by name, or use the numbered grid.
    (r"(show )?(the )?(mouse )?grid", lambda m: Command("grid", "show")),
    (r"(hide|close|cancel) (the )?grid", lambda m: Command("grid", "off")),
    (r"(?:click|choose) (?:on )?(?:the )?(.+?)(?: button| link| tab)?",
     lambda m: Command("click_element", m.group(1)) if _short_name(m.group(1)) else None),
    (r"(?:move|mouse|pointer|cursor) (left|right|up|down)(?: (.+))?",
     lambda m: Command("move", m.group(1), _amount(m.group(2)) or 3)),

    (r"(hold|grab|start drag|press and hold)", lambda m: Command("mouse_down")),
    (r"(release|drop|let go|end drag)", lambda m: Command("mouse_up")),

    (r"scroll (up|down)( (.+))?",
     lambda m: Command("scroll", m.group(1), _amount(m.group(3)) or 3)),
    (r"page (up|down)", lambda m: Command("key", "page" + m.group(1))),
    (r"go to (the )?top", lambda m: Command("hotkey", "ctrl+home")),
    (r"go to (the )?bottom", lambda m: Command("hotkey", "ctrl+end")),

    (r"(press|hit) (\w+)",
     lambda m: Command("key", KEYS[m.group(2)]) if m.group(2) in KEYS else None),
    (r"(undo|undo that)", lambda m: Command("hotkey", "ctrl+z")),
    (r"(redo|redo that)", lambda m: Command("hotkey", "ctrl+y")),
    (r"copy( that| this)?", lambda m: Command("hotkey", "ctrl+c")),
    (r"paste( it| that)?", lambda m: Command("hotkey", "ctrl+v")),
    (r"select all", lambda m: Command("hotkey", "ctrl+a")),

    # Dashboard must come before "open <app>" or "open dashboard" becomes an app.
    (r"(show|open) (the )?dashboard", lambda m: Command("dashboard", "show")),
    (r"(hide|close) (the )?dashboard", lambda m: Command("dashboard", "hide")),
    (r"(?:open|launch|start) (?:my |the |up )?(.+)",
     lambda m: Command("open_app", m.group(1)) if _short_name(m.group(1)) else None),
    (r"switch (window|windows|app|apps)", lambda m: Command("hotkey", "alt+tab")),
    (r"(close|quit) (the )?(window|app|application|this|it)",
     lambda m: Command("close_window")),

    (r"(zoom in|magnify|make it bigger|bigger)", lambda m: Command("zoom", "in")),
    (r"(zoom out|make it smaller|smaller)", lambda m: Command("zoom", "out")),
    (r"(zoom off|(stop|close|exit|turn off) (zoom|zooming|magnifier))",
     lambda m: Command("zoom", "off")),

    (r"(cursor|mouse|pointer) (faster|slower)",
     lambda m: Command("cursor_speed", m.group(2))),
    (r"(faster|slower) (cursor|mouse|pointer)",
     lambda m: Command("cursor_speed", m.group(1))),
    (r"(set )?(cursor|mouse|pointer) speed( to)? (\w+)",
     lambda m: Command("cursor_speed", "set", _amount(m.group(4)))
     if _amount(m.group(4)) else None),

    (r"(more|less) sensitive", lambda m: Command("mic_sensitivity", m.group(1))),

    # Feedback preferences: hearing, vision and cognitive needs differ a lot.
    (r"(talk|speak) (more|less)", lambda m: Command("verbose", m.group(2))),
    (r"(talk|speak) (faster|slower)", lambda m: Command("speech_speed", m.group(2))),
    (r"(sounds?|beeps?) (on|off)", lambda m: Command("sounds", m.group(2))),
    (r"(voice|speech|talking) (on|off)", lambda m: Command("speech", m.group(2))),

    # Camera control
    (r"camera (on|off)", lambda m: Command("camera", m.group(1))),
    (r"(head) (mode|control|pointer|tracking)", lambda m: Command("pointer_mode", "head")),
    (r"(eye|eyes) (mode|control|pointer|tracking)", lambda m: Command("pointer_mode", "eyes")),
    (r"pointer off|blinks only", lambda m: Command("pointer_mode", "off")),
    (r"(scroll|scrolling) (mode|control)|head scroll(ing)?",
     lambda m: Command("pointer_mode", "scroll")),
    (r"(freeze|pause|stop) (the )?(pointer|mouse|cursor)|freeze",
     lambda m: Command("freeze", "on")),
    (r"(unfreeze|resume)( the)?( pointer| mouse| cursor)?",
     lambda m: Command("freeze", "off")),
    (r"(steadier|more steady|smoother|less shaky)", lambda m: Command("smoothing", "more")),
    (r"(more responsive|less smooth|less steady)", lambda m: Command("smoothing", "less")),
    (r"dwell( click| clicking)? (on|off)", lambda m: Command("dwell", m.group(2))),
    (r"(hand|hands|hand gestures?|gestures?) (on|off)", lambda m: Command("hands", m.group(2))),
    (r"(?:use|using|i'm using|i am using) (?:my )?(head|hand|hands|both)(?: mode)?",
     lambda m: Command("input_mode", input_choice(m.group(1)))),
    (r"blink (click|switch|off)", lambda m: Command("blink", m.group(1))),
    (r"(re)?calibrate (my |the )?(hand|finger|fingers)", lambda m: Command("calibrate_hand")),
    (r"(recenter|re center|calibrate|center (the )?pointer)", lambda m: Command("recenter")),

    (r"(rest mode|tired mode|i'm tired|im tired|i am tired)",
     lambda m: Command("rest_mode", "on")),
    (r"(normal mode|exit rest mode|stop rest mode)",
     lambda m: Command("rest_mode", "off")),

    (r"(help|what can i say|commands)", lambda m: Command("help")),
    (r"(repeat|again|do that again|one more time)", lambda m: Command("repeat")),

    # Grid squares. Whisper often hears "for"/"to"/"ate" for short numbers.
    (r"(?:number |square )?(\w+)",
     lambda m: Command("number", amount=GRID_NUMBERS[m.group(1)])
     if m.group(1) in GRID_NUMBERS else None),

    (r"(yes|yeah|yep|confirm|do it|sure)", lambda m: Command("confirm", "yes")),
    (r"(no|nope|cancel|never mind|don't)", lambda m: Command("confirm", "no")),

    (r"(stop listening|go to sleep|sleep|that's all|thats all|goodbye|bye)",
     lambda m: Command("sleep")),
]
_COMPILED = [(re.compile(f"^(?:{p})$"), b) for p, b in _RULES]

# "type ..." keeps the user's original wording, so it's handled before
# normalization strips punctuation and case.
_TYPE_RE = re.compile(r"^\W*(?:please\s+)?type\s+(.+?)\W*$", re.IGNORECASE)


def _match_grammar(text: str) -> Optional[Command]:
    for pattern, build in _COMPILED:
        match = pattern.match(text)
        if match:
            cmd = build(match)
            if cmd is not None:
                return cmd
    return None


def parse(raw: str, custom_phrases: Optional[dict] = None,
          fuzzy: bool = True) -> Optional[Command]:
    """Return a Command for a recognised utterance, or None to hand it to the LLM."""
    if not raw or not raw.strip():
        return None

    text = normalize(raw)

    if custom_phrases:
        mapped = custom_phrases.get(text)
        if mapped:
            # Mapped phrases are plain grammar, never another custom phrase.
            return parse(mapped, custom_phrases=None, fuzzy=False)

    m = _TYPE_RE.match(raw.strip())
    if m:
        return Command("type_text", m.group(1))

    cmd = _match_grammar(text)
    if cmd is not None:
        return cmd

    if fuzzy and 0 < len(text.split()) <= FUZZY_MAX_WORDS:
        close = difflib.get_close_matches(text, _FUZZY_PHRASES, n=1, cutoff=FUZZY_CUTOFF)
        if close:
            return _match_grammar(close[0])
    return None


# ---- several commands in one breath ---------------------------------------
# "open safari and zoom in", "scroll down twice then press enter" are run
# straight away instead of waiting for the AI. Only if *every* part is a
# known command; anything else ("click save and exit") goes to the AI.

_STEP_SPLIT = re.compile(r"\s*(?:,?\s*\band then\b|,?\s*\bthen\b|,?\s*\band\b|,)\s*", re.IGNORECASE)
_REPEAT = re.compile(r"^(.+?)\s+(?:(twice)|(\w+)\s+times)$")
MAX_STEPS = 10


def parse_steps(raw: str, custom_phrases: Optional[dict] = None) -> Optional[list[Command]]:
    """Return the commands for a chain of known commands, or None."""
    if not raw or not raw.strip():
        return None
    parts = [p for p in _STEP_SPLIT.split(raw.strip()) if p.strip()]
    steps: list[Command] = []
    for i, part in enumerate(parts):
        if _TYPE_RE.match(part):
            # Everything after "type" is the text, even if it contains "and".
            # But "type hi and press enter" is ambiguous: let the AI decide.
            if i < len(parts) - 1 and parse(parts[-1], fuzzy=False) is not None:
                return None
            text = re.split(r"\btype\s+", raw, maxsplit=1, flags=re.IGNORECASE)[-1]
            steps.append(Command("type_text", text.strip().rstrip(".")))
            break
        count = 1
        m = _REPEAT.match(normalize(part))
        if m:
            count = 2 if m.group(2) else (_amount(m.group(3)) or 0)
            part = m.group(1) if count else part
            count = count or 1
        cmd = parse(part, custom_phrases=custom_phrases, fuzzy=False)
        if cmd is None:
            return None
        steps.extend([cmd] * count)
    if len(steps) < 2 or len(steps) > MAX_STEPS:
        return None
    return steps
