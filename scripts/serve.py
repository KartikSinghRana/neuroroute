"""Start the NeuroRoute server on 127.0.0.1 and open the browser once it answers."""
from __future__ import annotations

import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.config import load_config  # noqa: E402


def open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            if httpx.get(url + "api/telemetry", timeout=2).status_code == 200:
                webbrowser.open(url)
                print(f"NeuroRoute UI: {url}", flush=True)
                return
        except Exception:
            pass
        time.sleep(0.5)
    print("server did not come up within 60 s — see the messages above", flush=True)


def main() -> None:
    s = load_config()["server"]
    url = f"http://{s['host']}:{s['port']}/"
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("server.app:app", host=s["host"], port=s["port"], log_level="info")


if __name__ == "__main__":
    main()
