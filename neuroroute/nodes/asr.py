"""ASR perception node: faster-whisper on CPU int8 (avoids CUDA DLL issues on Windows)."""
from __future__ import annotations

from functools import lru_cache

from neuroroute.config import load_config


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel
    a = load_config()["asr"]
    return WhisperModel(a["model"], device=a["device"], compute_type=a["compute_type"])


def decode_audio(path: str, sr: int = 16000):
    """Any container/codec PyAV can read (wav, webm/opus from the mic, mp3…) -> mono float32 @ sr.

    Done here instead of faster-whisper's decoder, which passes an argument PyAV >= 15 removed.
    """
    import av
    import numpy as np
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    with av.open(path, mode="r") as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(path: str) -> str:
    audio = decode_audio(path)
    segments, _info = _model().transcribe(audio, beam_size=1, vad_filter=True, language="en")
    return " ".join(s.text.strip() for s in segments).strip()
