"""Drive the UI in headless Chromium: run presets end-to-end and save screenshots to docs/img/.

    uv run python scripts/screenshots.py [--presets 1 2 3 4 5 6] [--url http://127.0.0.1:8000/]
Prints, per preset, the path taken and any UI error, so it doubles as the Phase 3 gate check.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "img"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/")
    ap.add_argument("--presets", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--compare", action="store_true", help="also screenshot compare mode on preset 2")
    a = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    ok = True
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1560, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda e: print("PAGE ERROR:", e))
        page.goto(a.url)
        page.wait_for_selector(".preset")
        for i in a.presets:
            page.click(f".preset[data-i='{i - 1}']")
            page.wait_for_function(
                "() => { const s = document.getElementById('status'); return s.textContent.startsWith('Done') || s.classList.contains('err'); }",
                timeout=300_000)
            status = page.inner_text("#status")
            badge = page.inner_text("#answeredBy")
            err = "err" in (page.get_attribute("#status", "class") or "")
            ok &= not err
            print(f"preset {i}: {'ERROR ' if err else ''}{status} | {badge}", flush=True)
            page.wait_for_timeout(600)
            page.screenshot(path=str(IMG / f"playground_preset{i}.png"), full_page=True)
        if a.compare:
            page.click(".preset[data-i='1']")
            page.wait_for_function("() => document.getElementById('status').textContent.startsWith('Done')",
                                   timeout=300_000)
            page.select_option("#mode", "compare")
            page.click("#runBtn")
            page.wait_for_function(
                "() => { const s = document.getElementById('status'); return s.textContent.startsWith('Compare finished') || s.classList.contains('err'); }",
                timeout=300_000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(IMG / "playground_compare.png"), full_page=True)
            print("compare:", page.inner_text("#status"))
        page.click(".tab[data-tab='benchmarks']")
        page.wait_for_timeout(2500)
        page.screenshot(path=str(IMG / "benchmarks.png"), full_page=True)
        page.click(".tab[data-tab='system']")
        page.wait_for_timeout(4000)
        page.screenshot(path=str(IMG / "system.png"), full_page=True)
        b.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
