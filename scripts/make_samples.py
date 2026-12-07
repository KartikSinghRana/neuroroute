"""Generate the bundled demo samples in web/samples/ (offline, reproducible).

shapes.png    — synthetic image for the vision preset (3 red circles, 2 blue squares, 1 green triangle)
question.wav  — spoken word problem for the audio preset (pyttsx3 → Windows SAPI voice)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from neuroroute.config import ROOT  # noqa: E402

OUT = ROOT / "web" / "samples"
AUDIO_TEXT = ("A bakery sells muffins for 3 dollars and 25 cents each. Maria buys 7 muffins and pays "
              "with a 50 dollar bill. How much change does she get, in dollars?")


def make_image() -> None:
    img = Image.new("RGB", (480, 320), (250, 250, 247))
    d = ImageDraw.Draw(img)
    for x, y in [(60, 60), (200, 200), (380, 80)]:
        d.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(214, 40, 40))
    for x, y in [(250, 50), (90, 210)]:
        d.rectangle((x, y, x + 64, y + 64), fill=(37, 99, 214))
    d.polygon([(380, 200), (430, 290), (330, 290)], fill=(16, 150, 60))
    img.save(OUT / "shapes.png")


def make_audio() -> None:
    import pyttsx3
    eng = pyttsx3.init()
    eng.setProperty("rate", 165)
    path = OUT / "question.wav"
    eng.save_to_file(AUDIO_TEXT, str(path))
    eng.runAndWait()
    print("audio:", path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_image()
    make_audio()
