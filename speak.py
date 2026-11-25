import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro

import config

_kokoro = None


def _get_kokoro():
    global _kokoro
    if _kokoro is None:
        _kokoro = Kokoro(config.KOKORO_MODEL_PATH, config.KOKORO_VOICES_PATH)
    return _kokoro


def speak(text: str, speed: float = 1.0, lang: str = "en"):
    """Synthesizes text and plays it back through the default output device."""
    voice, kokoro_lang = config.KOKORO_VOICES.get(lang, config.KOKORO_VOICES["en"])
    samples, sample_rate = _get_kokoro().create(
        text,
        voice=voice,
        speed=speed,
        lang=kokoro_lang,
    )
    sd.play(samples, sample_rate)
    sd.wait()


# Short tones instead of speech for fast actions like "click": quicker,
# and still confirms to the user that they were heard.
_TONES = {
    "awake": [(660, 0.07), (880, 0.07)],   # rising: listening
    "ok": [(880, 0.05)],                   # single blip: done
    "error": [(330, 0.15)],                # low: not understood / failed
    "sleep": [(880, 0.07), (660, 0.07)],   # falling: stopped listening
    "tick": [(1200, 0.02)],                # scanning moved to the next item
}


def beep(kind: str):
    sr = 22050
    parts = []
    for freq, dur in _TONES[kind]:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        tone = 0.25 * np.sin(2 * np.pi * freq * t)
        fade = min(len(tone) // 4, int(sr * 0.01))
        tone[:fade] *= np.linspace(0, 1, fade)
        tone[-fade:] *= np.linspace(1, 0, fade)
        parts.append(tone)
    sd.play(np.concatenate(parts).astype(np.float32), sr)
    sd.wait()  # finish before the mic opens, so we don't record our own beep
