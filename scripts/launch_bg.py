"""Detached background job launcher for native Windows (no nohup/&).

Usage:
    python scripts/launch_bg.py <name> -- <command ...>   start a detached job
    python scripts/launch_bg.py --status <name>            show whether it is running + log tail
    python scripts/launch_bg.py --stop <name>              kill the job's process tree

stdout/stderr go to logs/<name>.log, PID to logs/<name>.pid. Jobs survive closing the terminal.
Standard library only, so it works before the venv exists.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000

BASE_ENV = {
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUNBUFFERED": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}


def pid_alive(pid: int) -> bool:
    """Return True if a process with this PID exists (Windows tasklist check)."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stdout
    return f'"{pid}"' in out


def read_pid(name: str) -> int | None:
    p = LOGS / f"{name}.pid"
    if not p.exists():
        return None
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def start(name: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> int:
    """Start `cmd` detached, logging to logs/<name>.log. Returns PID."""
    LOGS.mkdir(parents=True, exist_ok=True)
    old = read_pid(name)
    if old and pid_alive(old):
        print(f"[launch_bg] job '{name}' already running (pid {old})")
        return old
    env = os.environ.copy()
    env.update(BASE_ENV)
    if extra_env:
        env.update(extra_env)
    log_path = LOGS / f"{name}.log"
    log = open(log_path, "ab")
    flags = 0
    if os.name == "nt":
        flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True,
    )
    (LOGS / f"{name}.pid").write_text(str(proc.pid), encoding="utf-8")
    print(f"[launch_bg] started '{name}' pid={proc.pid} log={log_path}")
    return proc.pid


def status(name: str, tail: int = 8) -> bool:
    pid = read_pid(name)
    alive = bool(pid and pid_alive(pid))
    print(f"[launch_bg] '{name}': pid={pid} running={alive}")
    log_path = LOGS / f"{name}.log"
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-tail:]:
            print("   ", line)
    return alive


def stop(name: str) -> None:
    pid = read_pid(name)
    if not pid:
        print(f"[launch_bg] no pid file for '{name}'")
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, 9)
    print(f"[launch_bg] stopped '{name}' (pid {pid})")


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        i = argv.index("--")
        head, cmd = argv[:i], argv[i + 1:]
    else:
        head, cmd = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--status", metavar="NAME")
    ap.add_argument("--stop", metavar="NAME")
    a = ap.parse_args(head)
    if a.status:
        status(a.status)
    elif a.stop:
        stop(a.stop)
    elif a.name and cmd:
        start(a.name, cmd)
    else:
        ap.error("usage: launch_bg.py <name> -- <command ...> | --status NAME | --stop NAME")


if __name__ == "__main__":
    main()
