#!/usr/bin/env python3
"""User-run SAM3D minting-stack setup/checks; the report lands in .runtime/sam3d.json.

SAM3D is the optional text/image -> textured-mesh minter behind `gen_asset.py`. It
lives in its OWN conda environment (historically `chrono-agentic`), never in the
PyChrono one, and the pipeline only ever consumes the catalog it appends to.

    check    probe hardware + the selected environment + sources/weights; never installs
    freeze   snapshot the selected environment's exact package set to vendor/sam3d/sam3d-lock.txt
    install  create/extend the env (--env NAME, default chrono-agentic, or --prefix PATH) from the lock (or the upstream manifests with
             --from-upstream), clone the pinned sources, apply the 24 GB patch,
             download weights when HF access is already granted, then check
    verify   run one real image -> mesh mint into an isolated catalog (needs the GPU;
             no API key: the input image is drawn locally)

Hardware gate (mirrors scripts/assets/sam3d_bridge.py): Linux, an NVIDIA GPU with
>= 16 GB, nvcc reachable, ~20 GB free disk. Anything else is "not installable", which
is a normal result: asset_policy falls back to catalog/primitive assets.

Human-only steps stay human: Hugging Face access to two gated Meta repos and
`hf auth login`, plus OPENAI_API_KEY in .env for the text-to-image stage. The
report lists them as next_steps instead of pretending.

Exit codes mirror setup.py: 0 ready, 2 not ready / not installable, 1 error.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from scripts.runtime.runtime import capture, python_command, run, setting

REPORT = ROOT / ".runtime/sam3d.json"
LOCK = ROOT / "vendor/sam3d/sam3d-lock.txt"   # next to what it locks; vendor/ is gitignored
VENDOR = ROOT / "vendor/sam3d/external"
DEFAULT_ENV_NAME = "chrono-agentic"
MIN_VRAM_GB = 16.0     # sam3d_bridge.MIN_VRAM_GB: the SLAT decode cannot fit below this
MIN_DISK_GB = 20       # two source trees + ~16 GB of weights + JIT caches
PYTHON = "3.12"
SOURCES = {  # pinned upstream commits for the reproducible model installation
    "SAM3": ("https://github.com/facebookresearch/sam3.git", "11dec2936de97f2857c1f76b66d982d5a001155d"),
    "sam-3d-objects": ("https://github.com/facebookresearch/sam-3d-objects.git", "81a82373a3a7f4cbb00bd5b32aaf6b4d0f659ddd"),
}
PATCH_MARK = "24GB-card patch"
PATCH_FILE = "sam-3d-objects/sam3d_objects/pipeline/inference_pipeline.py"
PATCH_ANCHOR = '        if "mesh" in outputs:\n            glb = postprocessing_utils.to_glb('
PATCH_BODY = '''        # 24GB-card patch (local vendor tree): texture baking (nvdiffrast) allocates via
        # raw cudaMalloc outside the torch allocator; release torch's cached segments
        # first or the bake OOMs even though the tensors themselves would fit.
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
'''
CHECKPOINTS = ("sam3.pt", "pipeline.yaml", "slat_generator.ckpt", "slat_decoder_mesh.ckpt", "ss_decoder.ckpt")
HF_REPOS = ("facebook/sam3", "facebook/sam-3d-objects")
IMPORTS = ("torch", "torchvision", "pytorch3d", "kaolin", "gsplat", "spconv", "nvdiffrast",
           "trimesh", "coacd", "openai", "huggingface_hub", "sam3", "sam3d_objects")

# The probe that runs INSIDE the selected environment (one child process, JSON out).
ENV_PROBE = r'''
import importlib, json, os, sys
os.environ.setdefault("LIDRA_SKIP_INIT", "1")
for p in (%r, %r):
    sys.path.insert(0, p)
out = {"python": sys.version.split()[0], "imports": {}, "torch": None}
for name in %r:
    try:
        mod = importlib.import_module(name)
        out["imports"][name] = getattr(mod, "__version__", "ok")
    except Exception as exc:
        out["imports"][name] = "ERR " + type(exc).__name__ + ": " + str(exc)[:120]
try:
    import torch
    out["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                    "available": torch.cuda.is_available(),
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
except Exception as exc:
    out["torch"] = {"error": str(exc)[:200]}
print("SAM3D_PROBE=" + json.dumps(out))
'''


# ---------------------------------------------------------------- hardware

def hardware():
    hw = {"platform": platform.system(), "architecture": platform.machine(),
          "gpus": [], "vram_gb": 0.0, "driver": None, "compute_cap": None,
          "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1)}
    smi = capture(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                   "--format=csv,noheader,nounits"], 15)
    if smi["ok"]:
        for line in smi["stdout"].splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 4:
                hw["gpus"].append({"name": parts[0], "vram_gb": round(int(parts[1]) / 1024, 1)})
                hw["driver"], hw["compute_cap"] = parts[2], parts[3]
        if hw["gpus"]:
            hw["vram_gb"] = min(g["vram_gb"] for g in hw["gpus"])
    return hw


def installable(hw):
    if hw["platform"] != "Linux":
        return False, f"SAM3D minting is Linux-only here ({hw['platform']})"
    if not hw["gpus"]:
        return False, "no NVIDIA GPU visible to nvidia-smi"
    if hw["vram_gb"] < MIN_VRAM_GB:
        return False, f"GPU has {hw['vram_gb']:.0f} GB VRAM; minting needs >= {MIN_VRAM_GB:.0f} GB"
    if hw["disk_free_gb"] < MIN_DISK_GB:
        return False, f"{hw['disk_free_gb']} GB free disk; sources + weights need ~{MIN_DISK_GB} GB"
    if not shutil.which("conda"):
        return False, "conda is not on PATH"
    tier = "large" if hw["vram_gb"] >= 40 else "standard"
    return True, f"{hw['gpus'][0]['name']} {hw['vram_gb']:.0f} GB (tier {tier}), driver {hw['driver']}"


# ---------------------------------------------------------------- environment

def resolve_prefix(prefix=None, name=None):
    if prefix is not None:
        prefix = prefix.expanduser().resolve()
        return prefix if (prefix / "conda-meta").is_dir() else None
    name = name or DEFAULT_ENV_NAME
    listing = capture(["conda", "env", "list", "--json"], 30)
    if not listing["ok"]:
        return None
    hits = [Path(p) for p in json.loads(listing["stdout"])["envs"] if Path(p).name == name]
    if len(hits) > 1:
        raise RuntimeError(f"Ambiguous conda environment name {name!r}: {', '.join(map(str, hits))}. Use --prefix.")
    return hits[0] if hits else None


def probe_env(prefix):
    code = ENV_PROBE % (str(VENDOR / "sam-3d-objects"), str(VENDOR / "SAM3"), IMPORTS)
    result = capture(python_command(prefix) + ["-c", code], 180)
    data = None
    for line in result["stdout"].splitlines():
        if line.startswith("SAM3D_PROBE="):
            data = json.loads(line.partition("=")[2])
    nvcc = capture(["conda", "run", "-p", str(prefix), "nvcc", "--version"], 30)
    version = re.search(r"release ([\d.]+)", nvcc["stdout"])
    pip_check = capture(python_command(prefix) + ["-m", "pip", "check"], 120)
    deviations = [line for line in pip_check["stdout"].splitlines() if "has requirement" in line]
    return {"probe": data, "probe_stderr": result["stderr"][-600:] if data is None else "",
            "nvcc": version[1] if version else None,
            "pip_check_deviations": deviations,
            "editable": {name: capture(python_command(prefix) + ["-c",
                         f"import os; os.environ.setdefault('LIDRA_SKIP_INIT', '1'); import {mod}, pathlib; "
                         f"print(pathlib.Path({mod}.__file__).resolve())"], 60)["stdout"].strip()
                         for name, mod in (("SAM3", "sam3"), ("sam-3d-objects", "sam3d_objects"))}}


def sources_state():
    state = {}
    for name, (url, commit) in SOURCES.items():
        path = VENDOR / name
        head = capture(["git", "-C", str(path), "rev-parse", "HEAD"], 15)["stdout"].strip() if path.is_dir() else None
        state[name] = {"present": path.is_dir(), "commit": head, "pinned": head == commit}
    patched = (VENDOR / PATCH_FILE).is_file() and PATCH_MARK in (VENDOR / PATCH_FILE).read_text()
    checkpoints = {name: (VENDOR / "checkpoints" / name).is_file() for name in CHECKPOINTS}
    return {"sources": state, "patch_applied": patched, "checkpoints": checkpoints,
            "checkpoints_complete": all(checkpoints.values())}


def hf_state(prefix):
    who = capture(["conda", "run", "-p", str(prefix), "hf", "auth", "whoami"], 30) if prefix else {"ok": False, "stdout": ""}
    user = re.search(r"user=(\S+)", who["stdout"]) if who["ok"] else None
    return {"logged_in": bool(user), "user": user[1] if user else None}


# ---------------------------------------------------------------- report

def check(prefix=None, name=None):
    hw = hardware()
    can, reason = installable(hw)
    report = {"schema_version": 1, "component": "sam3d",
              "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "hardware": hw, "installable": can, "installable_reason": reason,
              "installed": False, "prefix": None, "execution_prefix": None, "python": None,
              "environment": None, "vendor": sources_state(),
              "secrets": {"openai_api_key": bool(setting("OPENAI_API_KEY")), "hf": None},
              "vram_tier": ("large" if hw["vram_gb"] >= 40 else "standard") if can else None,
              "verified": False, "ready": False, "next_steps": [],
              "notes": ["execution_prefix is how asset_policy.py launches gen_asset.py/decompose_assets.py.",
                        "pip_check_deviations lists pins that differ from the upstream manifests; the working stack "
                        "is defined by the lock file, not by those manifests.",
                        "verified means `verify` completed one real image->mesh mint; imports alone never certify minting.",
                        "SAM3D readiness is independent of the PyChrono report; a missing minter degrades to catalog/primitive assets."]}
    env_prefix = resolve_prefix(prefix, name)
    if env_prefix is None:
        target = f"--prefix {prefix}" if prefix else f"--env {name or DEFAULT_ENV_NAME}"
        if can:
            report["next_steps"].append(f"python3 scripts/runtime/setup_sam3d.py install {target}"
                                        + ("" if LOCK.exists() else " --from-upstream   (no vendor/sam3d/sam3d-lock.txt; run `freeze` on a working machine to get one)"))
        else:
            report["next_steps"].append(f"Not installable here: {reason}. Plans use catalog/primitive assets; no minting.")
        return report
    report["prefix"] = str(env_prefix)
    report["execution_prefix"] = ["conda", "run", "-p", str(env_prefix), "python"]
    report["python"] = str(env_prefix / "bin/python")
    env = probe_env(env_prefix)
    report["environment"] = env
    report["secrets"]["hf"] = hf_state(env_prefix)
    probe = env["probe"] or {}
    imports_ok = probe and all(not str(v).startswith("ERR") for v in probe["imports"].values())
    torch_ok = bool(probe.get("torch", {}).get("available"))
    vendor = report["vendor"]
    report["installed"] = bool(imports_ok and torch_ok and env["nvcc"] and vendor["patch_applied"]
                               and all(s["pinned"] for s in vendor["sources"].values()))
    report["ready"] = bool(report["installed"] and vendor["checkpoints_complete"])
    previous = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if previous.get("prefix") == str(env_prefix) and previous.get("verified") and report["ready"]:
        report["verified"], report["verify"] = True, previous.get("verify")
    # next steps, most causal first
    if not probe:
        report["next_steps"].append(f"The selected Python could not run the probe: {env['probe_stderr'][:200]}")
    else:
        broken = [f"{k} ({v})" for k, v in probe["imports"].items() if str(v).startswith("ERR")]
        if broken:
            report["next_steps"].append("Broken imports in the minting environment: " + "; ".join(broken))
        if not torch_ok:
            report["next_steps"].append("torch cannot see a CUDA device inside the environment; check the torch build (+cu128) against the driver.")
    if not env["nvcc"]:
        report["next_steps"].append(f"nvcc is missing from the environment: conda install -p {env_prefix} -c conda-forge cuda-nvcc cuda-toolkit=12.8")
    for src, state in vendor["sources"].items():
        if not state["present"]:
            report["next_steps"].append(f"Source tree missing: {VENDOR / src} (install clones it at the pinned commit)")
        elif not state["pinned"]:
            report["next_steps"].append(f"{src} is at {state['commit'][:12]}, not the pinned {SOURCES[src][1][:12]}")
    if vendor["sources"]["sam-3d-objects"]["present"] and not vendor["patch_applied"]:
        report["next_steps"].append("24 GB-card patch not applied (install applies it; see README.md#sam3d-setup)")
    if not vendor["checkpoints_complete"]:
        missing = [k for k, v in vendor["checkpoints"].items() if not v]
        if report["secrets"]["hf"]["logged_in"]:
            report["next_steps"].append(f"Weights missing ({', '.join(missing)}): python3 scripts/runtime/setup_sam3d.py install --prefix {env_prefix} downloads them (access to {' and '.join(HF_REPOS)} must already be granted)")
        else:
            report["next_steps"].append(f"Weights missing and no Hugging Face login: request access to {' and '.join(HF_REPOS)}, run `conda run -p {env_prefix} hf auth login`, then rerun install")
    if not report["secrets"]["openai_api_key"]:
        report["next_steps"].append("OPENAI_API_KEY is not in .env: text->image minting is unavailable (image->mesh with --image still works)")
    if report["ready"] and not report["verified"]:
        report["next_steps"].append(f"python3 scripts/runtime/setup_sam3d.py verify --prefix {env_prefix}   (one real mint, several minutes, GPU)")
    return report


# ---------------------------------------------------------------- freeze / install

def freeze(prefix):
    result = capture(python_command(prefix) + ["-m", "pip", "freeze", "--exclude-editable"], 120)
    if not result["ok"]:
        raise RuntimeError("pip freeze failed: " + result["stderr"][-400:])
    torch_line = next((l for l in result["stdout"].splitlines() if l.startswith("torch==")), "")
    cuda_tag = re.search(r"\+cu(\d+)", torch_line)
    header = [f"# SAM3D minting environment lock — frozen {datetime.datetime.now(datetime.timezone.utc).date()} from {prefix}",
              f"# python {PYTHON}; torch wheels from https://download.pytorch.org/whl/cu{cuda_tag[1] if cuda_tag else '128'}",
              "# sam3 and sam3d_objects are editable installs of vendor/sam3d/external (not listed).",
              f"--extra-index-url https://download.pytorch.org/whl/cu{cuda_tag[1] if cuda_tag else '128'}"]
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text("\n".join(header) + "\n" + result["stdout"])
    return LOCK


def apply_patch():
    path = VENDOR / PATCH_FILE
    text = path.read_text()
    if PATCH_MARK in text:
        return False
    if PATCH_ANCHOR not in text:
        raise RuntimeError(f"Cannot locate the patch anchor in {path}; the pinned commit changed?")
    path.write_text(text.replace(PATCH_ANCHOR, PATCH_BODY + PATCH_ANCHOR, 1))
    return True


def install(prefix, from_upstream=False):
    hw = hardware()
    can, reason = installable(hw)
    if not can:
        raise RuntimeError(f"SAM3D is not installable on this machine: {reason}")
    if not (prefix / "conda-meta").is_dir():
        run(["conda", "create", "-y", "-p", str(prefix), "-c", "conda-forge", f"python={PYTHON}",
             "cuda-toolkit=12.8", "cuda-nvcc", "c-compiler", "cxx-compiler", "git"])
    py = python_command(prefix)
    VENDOR.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in SOURCES.items():
        path = VENDOR / name
        if not path.is_dir():
            run(["git", "clone", url, str(path)])
        head = capture(["git", "-C", str(path), "rev-parse", "HEAD"], 15)["stdout"].strip()
        if head != commit:
            run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", commit])
            run(["git", "-C", str(path), "checkout", commit])
    if apply_patch():
        print("setup_sam3d: applied the 24 GB-card patch", file=sys.stderr)
    if LOCK.exists() and not from_upstream:
        run(py + ["-m", "pip", "install", "-r", str(LOCK)])
    else:
        # No verified lock: install the pinned upstream manifests, then the known-good
        # overrides that reconcile them (torch cu128 first so native wheels match it).
        print("setup_sam3d: no lock file — installing from upstream manifests; expect to reconcile pins", file=sys.stderr)
        run(py + ["-m", "pip", "install", "--extra-index-url", "https://download.pytorch.org/whl/cu128",
                  "torch==2.7.1", "torchvision==0.22.1"])
        run(py + ["-m", "pip", "install", "-r", str(VENDOR / "sam-3d-objects/requirements.txt")])
        run(py + ["-m", "pip", "install", "openai", "trimesh", "coacd", "huggingface_hub"])
    for name in SOURCES:
        run(py + ["-m", "pip", "install", "--no-deps", "-e", str(VENDOR / name)])
    if not all((VENDOR / "checkpoints" / c).is_file() for c in CHECKPOINTS):
        if hf_state(prefix)["logged_in"]:
            ckpt = VENDOR / "checkpoints"
            ckpt.mkdir(exist_ok=True)
            run(["conda", "run", "-p", str(prefix), "hf", "download", "facebook/sam3", "sam3.pt", "--local-dir", str(ckpt)])
            staging = VENDOR / "ckpt-dl"
            run(["conda", "run", "-p", str(prefix), "hf", "download", "facebook/sam-3d-objects", "--repo-type", "model",
                 "--max-workers", "1", "--local-dir", str(staging)])
            for item in (staging / "checkpoints").iterdir():
                shutil.copy2(item, ckpt / item.name)
        else:
            print("setup_sam3d: weights not downloaded — no Hugging Face login (see next_steps)", file=sys.stderr)


# ---------------------------------------------------------------- verify

def draw_test_image(path):
    """A shaded wooden-crate-like box on a white ground: enough for SAM3 to mask and SAM3D to lift."""
    from PIL import Image, ImageDraw  # PIL ships with the minting env's torchvision; run there.
    img = Image.new("RGB", (768, 768), (250, 250, 250))
    d = ImageDraw.Draw(img)
    front = [(230, 330), (470, 330), (470, 600), (230, 600)]
    top = [(230, 330), (470, 330), (560, 250), (320, 250)]
    side = [(470, 330), (560, 250), (560, 520), (470, 600)]
    d.polygon(top, fill=(196, 150, 92))
    d.polygon(side, fill=(120, 84, 46))
    d.polygon(front, fill=(160, 115, 66))
    for y in (400, 470, 540):
        d.line([(232, y), (468, y)], fill=(100, 70, 40), width=3)
    d.ellipse([(180, 560), (620, 640)], fill=(215, 215, 215))
    d.polygon(front, outline=(60, 40, 20))
    img.save(path)


def verify(prefix):
    smoke_root = ROOT / ".runtime/sam3d-smoke"
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True)
    image = smoke_root / "input_crate.png"
    draw = capture(python_command(prefix) + ["-c",
            "import sys; sys.path.insert(0, %r); from scripts.runtime.setup_sam3d import draw_test_image; draw_test_image(%r)"
            % (str(ROOT), str(image))], 60)
    if not draw["ok"]:
        return {"ok": False, "stage": "test_image", "detail": draw["stderr"][-400:]}
    key = "sam3dSetupSmokeCrate"
    mint = capture(["conda", "run", "--no-capture-output", "-p", str(prefix), "python",
                    str(ROOT / "scripts/assets/gen_asset.py"), "--prompt", "wooden crate", "--image", str(image),
                    "--key", key, "--asset-root", str(smoke_root), "--keep-glb", "--force"], 1800)
    obj = smoke_root / "generated" / key / f"{key}.obj"
    catalog = smoke_root / "mesh_catalog.json"
    row = None
    if catalog.is_file():
        try:
            row = json.loads(catalog.read_text()).get(key)
        except ValueError:
            row = None
    dims_ok = bool(row and all(float(row.get(k, 0)) > 0 for k in ("nx", "ny", "nz")))
    obj_bytes = obj.stat().st_size if obj.is_file() else 0
    ok = mint["ok"] and obj_bytes > 0 and dims_ok
    if ok:
        shutil.rmtree(smoke_root, ignore_errors=True)  # the report is the evidence; keep the tree only on failure
    return {"ok": ok, "stage": "complete" if ok else ("mint" if not mint["ok"] else "artifacts"),
            "obj": str(obj) if not ok and obj.is_file() else None, "obj_bytes": obj_bytes,
            "catalog_row": row, "returncode": mint["returncode"],
            "kept": None if ok else str(smoke_root),
            "tail": (mint["stdout"] + mint["stderr"])[-1500:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("component", choices=("check", "freeze", "install", "verify"))
    parser.add_argument("--prefix", type=Path, help="conda environment path (install: created if absent)")
    parser.add_argument("--env", help=f"conda environment name (default {DEFAULT_ENV_NAME})")
    parser.add_argument("--from-upstream", action="store_true", help="install: ignore the lock and build from the upstream manifests")
    parser.add_argument("--output", type=Path, default=REPORT, help=f"JSON report path (default {REPORT.relative_to(ROOT)})")
    args = parser.parse_args()
    if args.prefix is not None and args.env:
        parser.error("--prefix cannot be combined with --env")
    if args.component == "install":
        prefix = args.prefix.expanduser().resolve() if args.prefix is not None else None
        if prefix is None:
            name = args.env or DEFAULT_ENV_NAME
            prefix = resolve_prefix(None, name)
            if prefix is None:
                run(["conda", "create", "-y", "-n", name, "-c", "conda-forge", f"python={PYTHON}",
                     "cuda-toolkit=12.8", "cuda-nvcc", "c-compiler", "cxx-compiler", "git"])
                prefix = resolve_prefix(None, name)
        install(prefix, args.from_upstream)
    if args.component == "freeze":
        prefix = resolve_prefix(args.prefix, args.env)
        if prefix is None:
            raise RuntimeError("freeze needs an existing environment (--prefix or --env)")
        print(f"setup_sam3d: wrote {freeze(prefix).relative_to(ROOT)}", file=sys.stderr)
        return 0
    report = check(args.prefix, args.env)
    if args.component == "verify":
        if not report["ready"]:
            raise RuntimeError("verify needs a ready environment first: " + "; ".join(report["next_steps"]))
        report["verify"] = verify(Path(report["prefix"]))
        report["verified"] = report["verify"]["ok"]
        report["next_steps"] = [] if report["verified"] else [f"Mint failed at {report['verify']['stage']}; read verify.tail in the report."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["installable"]:
        status = "NOT INSTALLABLE"
    elif not report["installed"]:
        status = "NOT INSTALLED" if report["prefix"] is None else "NOT READY"
    else:
        status = ("VERIFIED" if report["verified"] else "READY (unverified)") if report["ready"] else "NOT READY"
    print(f"SAM3D: {status} — {report['installable_reason']}" + (f" @ {report['prefix']}" if report["prefix"] else ""), file=sys.stderr)
    for step in report["next_steps"]:
        print("  " + step, file=sys.stderr)
    return 0 if report["ready"] and (args.component != "verify" or report["verified"]) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"setup_sam3d: {exc}", file=sys.stderr)
        sys.exit(1)
