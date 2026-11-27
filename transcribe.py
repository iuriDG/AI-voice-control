from faster_whisper import WhisperModel

import config

_models = {}


def _get_model(name):
    if name not in _models:
        _models[name] = WhisperModel(
            name,
            device="cpu",
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
    return _models[name]


def transcribe(audio, language="en", translate=False, hint=None):
    """
    audio: float32 numpy array at config.SAMPLE_RATE, mono.
    language: a Whisper language code ("en", "es", ...) or "auto".
    translate: give English text whatever was spoken, so commands in any
               language match the (English) grammar. Never for dictation.
    Returns (text, detected_language).
    """
    lang = None if language == "auto" else language
    english = lang == "en"
    translate = translate and not english
    # The English-only model is more accurate for English; the multilingual
    # one covers ~100 languages.
    model = _get_model(config.WHISPER_MODEL_EN if english else config.WHISPER_MODEL_MULTI)
    segments, info = model.transcribe(
        audio,
        language=lang,
        task="translate" if translate else "transcribe",
        initial_prompt=(hint if hint is not None
                        else config.WHISPER_HINT if english else None),
        vad_filter=True,                   # skip audio that isn't speech at all
        condition_on_previous_text=False,  # stops "Zoom in. Zoom in. Zoom in..." loops
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    if is_hint_echo(text, hint if hint is not None else config.WHISPER_HINT):
        text = ""  # unclear audio: Whisper just repeated its hint
    elif is_repeat_loop(text):
        text = ""  # the same sentence 3+ times: Whisper looping on noise
    return text, (info.language or language)


def is_repeat_loop(text: str, times: int = 3) -> bool:
    """Whisper's other noise glitch: one sentence repeated over and over.
    (Twice can be a real repeat, handled by commands.drop_repeats.)"""
    said = [p.strip(" .!?,").lower() for p in text.replace("!", ".").replace("?", ".").split(".")]
    said = [s for s in said if s]
    run = 1
    for a, b in zip(said, said[1:]):
        run = run + 1 if a == b else 1
        if run >= times:
            return True
    return False


def is_hint_echo(text: str, hint: str) -> bool:
    """Whisper sometimes "hears" its own hint in noise ("Click. Double
    click."). Two or more hint sentences, in order, is an echo, not speech."""
    def sentences(s):
        return [p.strip(" .!?").lower() for p in s.split(".") if p.strip(" .!?")]
    said, hinted = sentences(text), sentences(hint or "")
    if len(said) < 2:
        return False
    joined = "|".join(hinted)
    return "|".join(said) in joined
