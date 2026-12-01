"""Helpers shared by the table checks.

A check compares one printed value of the paper with the value recomputed from
the released records. A recomputed number matches a printed number with d
decimals if they differ by at most half a unit of the last printed digit
(plus 1e-9). Counts and labels must be equal.
"""
import json
from decimal import Decimal
from pathlib import Path


class MissingData(Exception):
    """A record that the check needs is not in the data folder (run fetch.py)."""


def path(data_dir, repo_path):
    p = Path(data_dir) / repo_path
    if not p.exists():
        raise MissingData(repo_path)
    return p


def load_json(data_dir, repo_path):
    with open(path(data_dir, repo_path)) as f:
        return json.load(f)


def _decimals(printed):
    s = printed.replace(",", "").strip()
    if "e" in s.lower():
        raise ValueError(f"use a plain number, not {printed!r}")
    return -Decimal(s).as_tuple().exponent if "." in s else 0


def num(cid, where, printed, value, scale=1.0):
    """Printed number (string, as in the paper, e.g. '0.90', '2,400') against a recomputed value.

    value is multiplied by scale first (e.g. 1000 for m -> mm, 100 for a share -> %).
    """
    d = _decimals(printed)
    p = float(printed.replace(",", ""))
    v = float(value) * scale
    ok = abs(v - p) <= 0.5 * 10 ** (-d) + 1e-9
    return {"id": cid, "where": where, "printed": printed, "recomputed": f"{v:.{d + 2}f}", "ok": ok}


def eq(cid, where, printed, value):
    """Exact equality (counts, labels). printed may be an int or a string; '1,800' == 1800."""
    if isinstance(printed, str) and isinstance(value, (int, float)):
        ok = float(printed.replace(",", "")) == float(value)
    else:
        ok = printed == value
    return {"id": cid, "where": where, "printed": str(printed), "recomputed": str(value), "ok": bool(ok)}
