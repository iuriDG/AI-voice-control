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


def transcribe(audio, language="en"):
    """
    audio: float32 numpy array at config.SAMPLE_RATE, mono.
    language: a Whisper language code ("en", "es", ...) or "auto".
    Returns (text, detected_language).
    """
    lang = None if language == "auto" else language
    english = lang == "en"
    # The English-only model is more accurate for English; the multilingual
    # one covers ~100 languages.
    model = _get_model(config.WHISPER_MODEL_EN if english else config.WHISPER_MODEL_MULTI)
    segments, info = model.transcribe(
        audio,
        language=lang,
        initial_prompt=config.WHISPER_HINT if english else None,
    )
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip(), (info.language or language)
