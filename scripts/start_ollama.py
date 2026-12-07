"""(Re)start the Ollama server detached with the env vars from config/neuroroute.yaml.

1. taskkill the tray app and any running server (ignoring "not found"),
2. start `ollama serve` detached via launch_bg (logs/ollama.log),
3. poll GET /api/version and print it.

`--check` only reports whether the server is up and exits 0/1 (used by run.bat).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuroroute.config import load_config  # noqa: E402
import launch_bg  # noqa: E402


def find_ollama_exe(cfg: dict) -> str:
    for cand in cfg.get("ollama_exe_candidates", []):
        p = Path(os.path.expanduser(cand))
        if p.exists():
            return str(p)
    return "ollama"


def version(host: str, timeout: float = 2.0) -> str | None:
    try:
        r = httpx.get(f"{host}/api/version", timeout=timeout)
        r.raise_for_status()
        return r.json().get("version")
    except Exception:
        return None


def missing_models(host: str, cfg: dict) -> list[str]:
    want = [m["tag"] for m in cfg["ladder"].values()] + [cfg["embedder"]]
    try:
        have = {m["name"] for m in httpx.get(f"{host}/api/tags", timeout=5).json().get("models", [])}
    except Exception:
        return want
    have |= {h.removesuffix(":latest") for h in have}
    return [w for w in want if w not in have]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check that the server answers")
    a = ap.parse_args()
    cfg = load_config()
    host = cfg["ollama_host"]
    if a.check:
        v = version(host)
        missing = missing_models(host, cfg) if v else []
        print(f"ollama {'up, version ' + v if v else 'DOWN'}"
              + (f" but missing models {missing} (wrong OLLAMA_MODELS?)" if missing else ""))
        sys.exit(0 if v and not missing else 1)

    for image in ("ollama app.exe", "ollama.exe"):
        subprocess.run(["taskkill", "/IM", image, "/F"], capture_output=True)
    time.sleep(1.5)

    env = {k: str(v) for k, v in cfg["ollama_env"].items()}
    Path(env.get("OLLAMA_MODELS", ".")).mkdir(parents=True, exist_ok=True)
    exe = find_ollama_exe(cfg)
    os.environ.update(env)
    launch_bg.start("ollama", [exe, "serve"], extra_env=env)

    deadline = time.time() + 60
    while time.time() < deadline:
        v = version(host)
        if v:
            print(f"ollama server up, version {v}")
            print("env:", " ".join(f"{k}={v}" for k, v in env.items()))
            return
        time.sleep(1)
    print("ERROR: ollama did not answer within 60 s. Fallback: `setx` each OLLAMA_* var and "
          "relaunch Ollama from the Start menu. See logs/ollama.log")
    sys.exit(1)


if __name__ == "__main__":
    main()
