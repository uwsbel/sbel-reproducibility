#!/usr/bin/env python3
"""Download the pinned files that a check needs and verify their SHA-256 (tier T0).

The file lists are in files/*.json. Each entry names a repository, a pinned
revision, a path, the SHA-256 and the size of one file, and the groups that
need it. Files are stored under data/<path> (or --data DIR).

    python fetch.py --group t1            # files of the table checks
    python fetch.py --group t2-dynamics   # files of one GPU smoke test
    python fetch.py --group all           # every listed file
    python fetch.py --list                # groups and their download sizes
    python fetch.py --group t1 --verify-only

--local-root DIR uses DIR/<path> when it exists (a local copy of the
release) and links it instead of downloading it. The SHA-256 is checked in
every case.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_entries(fragments=()):
    names = {f if f.endswith(".json") else f + ".json" for f in fragments}
    entries = []
    for frag in sorted((HERE / "files").glob("*.json")):
        if names and frag.name not in names:
            continue
        d = json.loads(frag.read_text())
        for e in d["files"]:
            e = dict(e)
            e.setdefault("source", d.get("source", "hf"))
            e.setdefault("repo", d.get("repo", "uwsbel/NeDM"))
            e.setdefault("repo_type", d.get("repo_type", "dataset"))
            e["_fragment"] = frag.name
            entries.append(e)
    seen = {}
    for e in entries:
        key = (e["source"], e["repo"], e["path"])
        if key in seen and seen[key]["sha256"] != e["sha256"]:
            sys.exit(f"conflict: {key} has two SHA-256 values ({seen[key]['_fragment']}, {e['_fragment']})")
        if key in seen:
            seen[key]["groups"] = sorted(set(seen[key]["groups"]) | set(e["groups"]))
        else:
            seen[key] = e
    return list(seen.values())


def local_name(e):
    if e["source"] == "hf":
        return Path(e["path"])
    return Path("github") / e["repo"] / e["path"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(e, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if e["revision"] == "pending":
        raise RuntimeError("not yet released (revision 'pending'); use --local-root")
    if e["source"] == "hf":
        from huggingface_hub import hf_hub_download

        got = hf_hub_download(repo_id=e["repo"], filename=e["path"], repo_type=e["repo_type"],
                              revision=e["revision"])
        tmp = dest.with_suffix(dest.suffix + ".part")
        shutil.copyfile(got, tmp)
        os.replace(tmp, dest)
    elif e["source"] == "github":
        url = f"https://raw.githubusercontent.com/{e['repo']}/{e['revision']}/{e['path']}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
    else:
        raise RuntimeError(f"unknown source {e['source']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", default=[], help="group to fetch (repeatable); 'all' for every file")
    ap.add_argument("--data", default=str(HERE / "data"), help="target folder (default: ./data)")
    ap.add_argument("--local-root", action="append", default=[], help="local copy of the release, mirrors repo paths")
    ap.add_argument("--verify-only", action="store_true", help="do not download; check files already present")
    ap.add_argument("--list", action="store_true", help="list groups with file counts and sizes")
    ap.add_argument("--fragment", action="append", default=[], help="use only files/<NAME>.json (repeatable)")
    args = ap.parse_args()

    entries = load_entries(args.fragment)
    if args.list:
        groups = {}
        for e in entries:
            for g in e["groups"]:
                n, b = groups.get(g, (0, 0))
                groups[g] = (n + 1, b + int(e["bytes"]))
        for g in sorted(groups):
            n, b = groups[g]
            print(f"{g:28s} {n:5d} files {b / 1e6:12.1f} MB")
        pend = sum(1 for e in entries if e["revision"] == "pending")
        print(f"{'all':28s} {len(entries):5d} files {sum(int(e['bytes']) for e in entries) / 1e6:12.1f} MB"
              + (f"  ({pend} not yet released)" if pend else ""))
        return 0
    if not args.group:
        ap.error("give --group (see --list)")

    want = [e for e in entries if "all" in args.group or set(e["groups"]) & set(args.group)]
    if not want:
        sys.exit(f"no files in group(s) {args.group}; see --list")
    data = Path(args.data)
    bad = 0
    for e in want:
        dest = data / local_name(e)
        try:
            if not args.verify_only and not (dest.exists() and sha256(dest) == e["sha256"]):
                src = next((Path(r) / local_name(e) for r in args.local_root if (Path(r) / local_name(e)).exists()), None)
                if src is not None:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.is_symlink() or dest.exists():
                        dest.unlink()
                    dest.symlink_to(src.resolve())
                else:
                    download(e, dest)
            if not dest.exists():
                raise RuntimeError("missing")
            got = sha256(dest)
            if got != e["sha256"]:
                raise RuntimeError(f"sha256 {got[:12]}... != {e['sha256'][:12]}...")
            print(f"OK    {e['path']}")
        except Exception as exc:  # report every file, then fail
            bad += 1
            print(f"FAIL  {e['path']}: {exc}")
    print(f"\n{len(want) - bad} of {len(want)} files OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
