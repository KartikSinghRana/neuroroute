"""Overnight chain: wait for the running sweep to exit, re-run it to fill gaps/errors, then run the
verifier pass. Launch detached:  python scripts/launch_bg.py chain -- .venv/Scripts/python.exe scripts/after_sweep.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import launch_bg  # noqa: E402

PY = sys.executable


def run(args: list[str]) -> int:
    print(f"[chain] {time.strftime('%H:%M:%S')} running {' '.join(args)}", flush=True)
    rc = subprocess.call([PY, *args], cwd=str(ROOT))
    print(f"[chain] {time.strftime('%H:%M:%S')} exit {rc}", flush=True)
    return rc


def main() -> None:
    pid = launch_bg.read_pid("sweep")
    while pid and launch_bg.pid_alive(pid):
        time.sleep(30)
    print(f"[chain] {time.strftime('%H:%M:%S')} sweep finished", flush=True)
    for _ in range(2):  # fill any gaps / retry error rows
        run(["scripts/sweep.py", "--concurrency", "6"])
    run(["scripts/verify_sweep.py", "--concurrency", "4"])
    print("[chain] done", flush=True)


if __name__ == "__main__":
    main()
