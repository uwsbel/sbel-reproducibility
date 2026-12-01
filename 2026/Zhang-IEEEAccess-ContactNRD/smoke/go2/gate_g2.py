#!/usr/bin/env python3
"""Re-run the acceptance gate of the Go2 NRD (G2 and G3 on the held-out lateral TEST windows) with the base policy in
the loop, from the released code archives and data. This is the G2/G3 TEST block of nrd_v3/gates/run_gates.py
(study_scripts archive), unchanged, without G0, G1, G4, G2/G3 on validation windows and G5, which need 4.7 GB more data.

    python gate_g2.py --study WORK/study_scripts_lateral_stuck_20261108 --src WORK/ppo_snapshot_8e08e2544f0d/src \
                      --data DATA --out OUT [--device cuda]

DATA is the fetch.py data folder (repo paths under it). OUT receives gate_g2_results.json.
The released code has absolute paths of the original machine. This wrapper loads every module from the archives
(it imports them before gatelib can add those paths), sets the data paths, and checks at the end that no module
came from elsewhere.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--study", type=Path, required=True)
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

STUDY = a.study.resolve() / "studies/lateral_stuck_20261108"
GATES, DIAG, SRC = STUDY / "nrd_v3/gates", STUDY / "diag/nrd_lateral_fidelity", a.src.resolve()
G2D = a.data.resolve() / "go2_sand_finetune"
for p in (GATES, DIAG, SRC):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import go2nrd  # noqa: E402,F401  the archive copy, before gatelib adds the original worktree path
import go2nrd.fixed_base.closed_loop as CL  # noqa: E402
import go2nrd.fixed_base.predict_eval  # noqa: E402,F401
import common  # noqa: E402,F401
import open_loop  # noqa: E402,F401
import closed_loop_lateral  # noqa: E402,F401
import gatelib as G  # noqa: E402
import run_gates as RG  # noqa: E402  (MODES)

sys.path[:] = [p for p in sys.path if not p.startswith(str(G.REPO))]    # drop the original-machine paths


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


loader = G2D / "nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt"
teacher_ckpt = G2D / "teacher/model_10000.pt"
G.V2_MANIFEST = G2D / "data/splits/splits_lateral_v2.json"
G.WINDOWS_FILE = G2D / "nrd/gates/windows_v1.json"
spec = json.loads((G2D / "nrd/gates/gates_v1.json").read_text())
if sha256(G.V2_MANIFEST) != G.V2_MANIFEST_SHA:
    sys.exit("splits_lateral_v2.json differs from the gate code's sha256")
if sha256(G.WINDOWS_FILE) != spec["windows"]["sha256"]:
    sys.exit("windows_v1.json differs from the pre-registered sha256")
if sha256(teacher_ckpt) != CL.TEACHER_SHA256:
    sys.exit("teacher checkpoint differs from closed_loop.TEACHER_SHA256")

t_start = time.time()
torch.set_num_threads(4)
dev = a.device
W = json.loads(G.WINDOWS_FILE.read_text())
test = G.test_descriptor()
test["path"] = str(G2D / "data/lateral_crm_v2_test_hip")        # release folder of lateral_stuck_20261108_crm_v2_test_hip
G.verify(test)                                                    # sha256 of unified_data.npz, manifest.json, system.json
M = G.load_models(loader, dev)
teacher = G.load_actor(teacher_ckpt, dev)
descs = {"test": {"lat_v2_test": test}}

R = {"schema": "go2_gate_g2_test_rerun_v1", "checkpoint_sha256": sha256(loader), "windows_sha256": sha256(G.WINDOWS_FILE),
     "torch": torch.__version__, "cuda": torch.version.cuda,
     "device_name": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"}
# ---- verbatim from run_gates.py main(), G2 / G3 block, key = "test" only ----
for key, dset in (("test", "g2_test"),):
    R[dset], R[f"g3_{key}"] = {}, {}
    for h, ws_all in W[dset].items():
        ws = ws_all
        H = ws[0]["horizon_records"] // 2
        par = np.array([w["parent_id"] for w in ws])
        fam = np.array([w["family"] for w in ws])
        ls = np.array([w.get("lift_share", np.nan) for w in ws])
        soft = np.array([w["soft_corner"] for w in ws])
        R[dset][h], R[f"g3_{key}"][h] = {}, {}
        for mode in RG.MODES:
            m = G.loop_metrics(G.run_loop(M, descs[key], ws, teacher, mode, dev), H, dev)
            strata = {"all": None, "nominal": fam == "nominal", "difficult": fam == "difficult",
                      "lift_off": ls == 0, "lift_on": ls >= 0.8, "soft_corner": soft, "other_soil": ~soft}
            blk = {nm: G.ratio_summary(m, par, sel) for nm, sel in strata.items()}
            if H == 200:
                blk["persistence"] = G.persistence(m, ws, par)
                blk["persistence_nominal"] = G.persistence({k: v[fam == "nominal"] for k, v in m.items()},
                                                           [w for w, f in zip(ws, fam) if f == "nominal"],
                                                           par[fam == "nominal"])
            R[dset][h][mode] = blk
            cf = None
            if mode == "teacher_recorded_noise" and (ls >= 0.8).any():
                cf = G.loop_metrics(G.run_loop(M, descs[key], ws, teacher, mode, dev,
                                               noise_fn=G.swing_lift_ctrl(descs[key])), H, dev)
            R[f"g3_{key}"][h][mode] = G.lift_effects(m, ws, par, cf)
# ----
R["timing_s"] = time.time() - t_start
R["gpu_max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev.startswith("cuda") else None
here = [str(a.study.resolve()), str(SRC)]
bad = sorted(n for n, mod in list(sys.modules.items())
             if (n.split(".")[0] in ("go2nrd", "common", "open_loop", "closed_loop_lateral", "gatelib", "run_gates", "scoring"))
             and getattr(mod, "__file__", None) and not any(str(Path(mod.__file__).resolve()).startswith(h) for h in here))
if bad:
    sys.exit(f"modules loaded from outside the archives: {bad}")
R["module_check"] = "all gate and go2nrd modules loaded from the archives"
a.out.mkdir(parents=True, exist_ok=True)
G.K.write_json(a.out / "gate_g2_results.json", R)
mem = f", {R['gpu_max_mem_gb']:.1f} GB GPU memory" if R["gpu_max_mem_gb"] is not None else ""
print(f"wrote {a.out / 'gate_g2_results.json'} in {R['timing_s']:.0f} s on {R['device_name']}{mem}", flush=True)
