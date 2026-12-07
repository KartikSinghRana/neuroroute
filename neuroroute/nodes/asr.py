"""ASR perception node: faster-whisper on CPU int8 (avoids CUDA DLL issues on Windows)."""
from __future__ import annotations

from functools import lru_cache

from neuroroute.config import load_config


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel
    a = load_config()["asr"]
    return WhisperModel(a["model"], device=a["device"], compute_type=a["compute_type"])


def transcribe(path: str) -> str:
    segments, _info = _model().transcribe(path, beam_size=1, vad_filter=True, language="en")
    return " ".join(s.text.strip() for s in segments).strip()
