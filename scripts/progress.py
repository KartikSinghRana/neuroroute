"""One-screen sweep summary: coverage, accuracy and error rate per config, plus the log tail."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute import data  # noqa: E402
from neuroroute.config import LOGS, config_ids  # noqa: E402


def main() -> None:
    rows = data.load_sweep()
    nq = len(data.questions())
    nquick = len(data.quick_ids())
    quick = set(data.quick_ids())
    by_c: dict[str, list[dict]] = defaultdict(list)
    for (qid, c), r in rows.items():
        by_c[c].append(r)
    print(f"sweep cache: {len(rows)} rows | pool {nq} q (quick {nquick}) x {len(config_ids())} configs")
    print(f"{'config':16s} {'rows':>5s} {'quick':>6s} {'ok':>5s} {'err':>4s} {'acc':>6s} {'fmt':>6s} "
          f"{'wall_s':>7s}")
    for c in config_ids():
        rs = by_c.get(c, [])
        ok = [r for r in rs if r.get("error") is None]
        nqk = sum(r["qid"] in quick for r in ok)
        acc = sum(r["correct"] for r in ok) / len(ok) if ok else 0
        fmt = sum(bool(r.get("format_ok")) for r in ok) / len(ok) if ok else 0
        wall = sum(r.get("latency_ms", 0) for r in ok) / len(ok) / 1000 if ok else 0
        print(f"{c:16s} {len(rs):5d} {nqk:6d} {len(ok):5d} {len(rs) - len(ok):4d} {acc:6.3f} "
              f"{fmt:6.3f} {wall:7.2f}")
    log = LOGS / "sweep.log"
    if log.exists():
        lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.startswith("[sweep]")]
        print("\nlog tail:")
        for ln in lines[-3:]:
            print("  ", ln)


if __name__ == "__main__":
    main()
