#!/usr/bin/env python3
"""Open-loop base-position error of Go2 NRDs on the 245 lateral-hold validation windows (lat_val), 0-4 s.

Same rollout, truth and statistics as go2_sand_finetune/arch_ablation/horizon4s/horizon4s.py (the tool that wrote
horizon4s_errors.json): it imports that file and calls its run_domain() and stats(), with the study code
(branch abl/go2-arch of the Go2 NRD repository, released as code/go2nrd_abl-go2-arch_564680b.tar.gz) on the path.
Only the lat_val domain is run (the paper's Table 3 Go2 rows and Fig. 2(f) use it).

    python -I horizon_smoke.py --data DATA --code CODE_DIR --out OUT.json [--labels FRESH-b go2_1t_s62]
"""
import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

A = "go2_sand_finetune/arch_ablation"
LOADERS = {"FRESH-b": "go2_sand_finetune/nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt",
           **{f"go2_{a}_s{s}": f"{A}/nrd/go2_{a}_s{s}/go2_{a}_s{s}_loader.pt"
              for a in ("3m", "1t", "1m") for s in (61, 62, 63, 64)}}
SOURCES = {"crm_lat_v2_hip": "go2_sand_finetune/data/lateral_crm_v2_hip",
           "crm_lat_v2_cuda": "go2_sand_finetune/data/lateral_crm_v2_cuda"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True, help="unpacked abl/go2-arch tree (go2nrd_abl-go2-arch_564680b)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", default=["FRESH-b", "go2_1t_s62"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    sys.path.insert(0, str(a.code / "arch_ablation" / "gates"))
    import gatelib as G  # noqa: E402  (puts the study's diag/ and src/ on the path)
    spec = importlib.util.spec_from_file_location("horizon4s", a.data / A / "horizon4s" / "horizon4s.py")
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)                       # its own `import gatelib` reuses the module above
    sys.path[:] = [p for p in sys.path if p != str(H.GATES)]   # drop the study's own (absent) path that it adds
    import numpy as np
    import torch

    torch.set_num_threads(4)
    dev = torch.device(a.device)
    windows = json.loads((a.data / A / "horizon4s" / "windows_g1_grid4s.json").read_text())["lat_val"]
    descs = {k: dict(domain=k, path=str(a.data / p)) for k, p in SOURCES.items()}
    out = dict(windows=len(windows), torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", python=platform.python_version(),
               time_s=[round(0.02 * (j + 1), 10) for j in range(windows[0]["horizon_records"] // 2)], models={})
    for label in a.labels:
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        M = G.load_models(a.data / LOADERS[label], dev)
        e, ok, _, fs, dv = H.run_domain(M, descs, windows, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        div = np.logical_or.accumulate(dv, axis=1).sum(0).astype(int).tolist()
        nonfin = np.logical_or.accumulate(~fs, axis=1).sum(0).astype(int).tolist()
        out["models"][label] = dict(windows=int(len(ok)), finite_windows=int(ok.sum()), arch=M["arch"],
                                    diverged_windows_by_step=div, nonfinite_windows_by_step=nonfin,
                                    position_xy_m=H.stats(e["position_xy_m"], ok),
                                    velocity_body_mps=H.stats(e["velocity_body_mps"], ok),
                                    seconds=round(time.time() - t0, 2),
                                    peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)
                                    if dev.type == "cuda" else None)
        print(f"{label}: {int(ok.sum())}/{len(ok)} finite windows, {time.time() - t0:.1f} s", flush=True)
        del M
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
