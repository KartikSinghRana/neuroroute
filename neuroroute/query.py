"""The normalised input object passed through every pipeline stage."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

OPTION_RE = re.compile(r"(?m)^\s*\(?([A-J])[.)]\s+\S")


@dataclass
class Query:
    text: str
    image_path: str | None = None
    audio_path: str | None = None
    qid: str | None = None
    embedding: list[float] | None = None
    transcript: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def options(self) -> list[str]:
        letters = OPTION_RE.findall(self.text)
        # need a contiguous A, B, (C...) run to count as multiple choice
        run = []
        for ch in letters:
            if ord(ch) - ord("A") == len(run):
                run.append(ch)
        return run if len(run) >= 2 else []

    @property
    def is_mcq(self) -> bool:
        return bool(self.options)

    @property
    def n_options(self) -> int:
        return len(self.options) or 4

    @property
    def modalities(self) -> list[str]:
        m = ["text"]
        if self.image_path:
            m.append("image")
        if self.audio_path:
            m.append("audio")
        return m


def normalise_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()
