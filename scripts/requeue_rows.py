"""Drop sweep rows that the current parser would now parse differently, so the sweep re-runs them.

Used once after accepting `ANS:` as an alias of `ANSWER:` (confidence features need the logprobs,
which are not stored, so affected rows are re-executed rather than re-scored). Stop the sweep
first; a backup is written to runs/sweep.jsonl.bak.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.data import SWEEP_PATH  # noqa: E402
from neuroroute.scoring import extract_answer, extract_expr  # noqa: E402


def stale(r: dict) -> bool:
    if r.get("error") is not None or r.get("format_ok"):
        return False
    raw = r.get("raw") or ""
    parsed = extract_expr(raw) if r["config_id"] == "C_small_calc" else extract_answer(raw)
    return parsed is not None


def main() -> None:
    shutil.copy(SWEEP_PATH, SWEEP_PATH.with_suffix(".jsonl.bak"))
    keep, dropped = [], 0
    with open(SWEEP_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if stale(r):
                dropped += 1
            else:
                keep.append(line if line.endswith("\n") else line + "\n")
    with open(SWEEP_PATH, "w", encoding="utf-8") as f:
        f.writelines(keep)
    print(f"dropped {dropped} rows for re-run; kept {len(keep)}")


if __name__ == "__main__":
    main()
