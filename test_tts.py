import soundfile as sf
from kokoro_onnx import Kokoro
import config

voice, lang = config.KOKORO_VOICES["en"]
kokoro = Kokoro(config.KOKORO_MODEL_PATH, config.KOKORO_VOICES_PATH)
samples, sr = kokoro.create("Testing one two three", voice=voice, lang=lang)
sf.write("test_output.wav", samples, sr)
