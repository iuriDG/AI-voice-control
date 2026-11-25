import collections
import time

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

import config


class WakeWordListener:
    """
    Streams mic audio. listen_for_wake_word() blocks until the wake word
    fires; record_utterance() captures one spoken command, ending when the
    user stops talking.
    """

    def __init__(self):
        self.model = Model(wakeword_models=[config.WAKE_WORD_MODEL])
        self.frame_samples = int(config.SAMPLE_RATE * config.FRAME_MS / 1000)

    def listen_for_wake_word(self):
        print(f"Listening for wake word ({config.WAKE_WORD_MODEL})...")
        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=self.frame_samples,
        ) as stream:
            while True:
                frame, _ = stream.read(self.frame_samples)
                frame = frame.flatten()
                predictions = self.model.predict(frame)
                score = predictions.get(config.WAKE_WORD_MODEL, 0.0)
                if score > config.WAKE_WORD_THRESHOLD:
                    self.model.reset()
                    return

    def record_utterance(self, wait_s, threshold, end_silence_s,
                         max_s=config.MAX_UTTERANCE_S):
        """
        Waits up to wait_s for speech, then records until end_silence_s of
        quiet. Returns float32 mono audio, or None if nobody spoke.

        threshold is the RMS level that counts as speech (see
        Profile.speech_threshold, which the user tunes by voice).
        """
        block = int(config.SAMPLE_RATE * 0.03)  # 30 ms
        pre_roll = collections.deque(
            maxlen=max(1, int(config.PRE_ROLL_S / 0.03))
        )
        frames = []
        started = False
        quiet_s = 0.0
        start = time.monotonic()

        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=block,
        ) as stream:
            while True:
                chunk, _ = stream.read(block)
                chunk = chunk.flatten()
                loud = float(np.sqrt(np.mean(chunk ** 2))) > threshold

                if not started:
                    pre_roll.append(chunk)
                    if loud:
                        started = True
                        frames.extend(pre_roll)
                    elif time.monotonic() - start > wait_s:
                        return None
                    continue

                frames.append(chunk)
                quiet_s = 0.0 if loud else quiet_s + 0.03
                if quiet_s >= end_silence_s or len(frames) * 0.03 >= max_s:
                    break

        return np.concatenate(frames)
