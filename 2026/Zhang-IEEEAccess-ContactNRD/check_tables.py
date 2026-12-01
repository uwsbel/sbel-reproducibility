#!/usr/bin/env python3
"""Recompute the printed values of the paper from the released records (tier T1).

Run `python fetch.py --group t1` first. Each module in checks/ covers one part
of the paper and returns one row for each printed value. The script prints the
rows and ends with PASS or FAIL. No simulation and no GPU are needed.

    python check_tables.py                 # every module
    python check_tables.py --only go2      # one module
    python check_tables.py --failures      # print only the rows that differ
"""
import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checks.common import MissingData  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--failures", action="store_true")
    args = ap.parse_args()

    names = sorted(p.stem for p in (HERE / "checks").glob("*.py") if p.stem not in ("__init__", "common"))
    if args.only:
        names = [n for n in names if n in args.only]
    total = failed = 0
    missing = []
    for name in names:
        mod = importlib.import_module(f"checks.{name}")
        try:
            rows = mod.run(Path(args.data))
        except MissingData as exc:
            missing.append((name, str(exc)))
            print(f"\n== {name}: MISSING {exc} (run: python fetch.py --group t1)")
            continue
        bad = [r for r in rows if not r["ok"]]
        total += len(rows)
        failed += len(bad)
        print(f"\n== {name}: {len(rows) - len(bad)} of {len(rows)} values match")
        for r in rows:
            if args.failures and r["ok"]:
                continue
            mark = "ok  " if r["ok"] else "DIFF"
            print(f"  {mark} {r['where']}: printed {r['printed']}, recomputed {r['recomputed']}  [{r['id']}]")
    print(f"\n{total - failed} of {total} values match; {len(missing)} module(s) without data")
    ok = failed == 0 and not missing and total > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
