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
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    if is_hint_echo(text, hint if hint is not None else config.WHISPER_HINT):
        text = ""  # unclear audio: Whisper just repeated its hint
    return text, (info.language or language)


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
