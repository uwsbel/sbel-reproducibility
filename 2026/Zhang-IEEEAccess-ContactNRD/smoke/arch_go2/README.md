# T2 smoke test `arch_go2`: Go2 open-loop error on the lateral validation windows

**What it checks.** It reruns the open-loop rollouts behind Table 2 (Go2 rows) and Fig. 2(f) for two of the 16 Go2
NRDs: the released 3T seed-62 NRD (FRESH-b, `go2_sand_finetune/nrd/fresh_b/`) and the 1T seed-62 NRD (the 1T policy
NRD, `go2_sand_finetune/arch_ablation/nrd/go2_1t_s62/`). Each NRD runs 200 steps of 20 ms (4 s) from the recorded
state of each of the 245 lateral-hold validation windows, with the recorded joint targets, on the released Chrono
lateral data (`go2_sand_finetune/data/lateral_crm_v2_{hip,cuda}/`). `compare.py` compares the per-step median, mean
and p95 of the horizontal base-position error with the stored record
`go2_sand_finetune/arch_ablation/horizon4s/horizon4s_errors.json`, the source of the printed values.

The driver `horizon_smoke.py` imports the study's own tool (`horizon4s/horizon4s.py` of the record folder) and calls
its `run_domain()` and `stats()` with the study code on the path: branch `abl/go2-arch` (commit `564680b`) of the
Go2 NRD code, released as `go2_sand_finetune/arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz`. The uwsbel/NeDM
GitHub repository is not used: the Go2 NRD code is not in it.

**Run.**

    python fetch.py --group t2-arch_go2 --data DATA
    PYTHON=/path/to/env/bin/python bash smoke/arch_go2/run.sh DATA [CODE_DIR]

`CODE_DIR` is an unpacked `abl/go2-arch` tree; without it, `run.sh` unpacks the fetched archive into
`smoke/work/arch_go2/`. Outputs go to `smoke/work/arch_go2/out/horizon_smoke.json`.

**Pass rule.** For each NRD: 245 of 245 finite windows; no window diverged by 2 s; the medians at 0.2 s and 2 s are
the same as the record at 0.1 mm (the printed precision); the per-step median, mean and p95 over 0-2 s differ from the
record by at most 1 % (relative, `--rtol`). Steps after 2 s are reported, not tested. `compare.py` also prints whether
the run is bit-identical to the record.

**Expected result.** On an NVIDIA GeForce RTX 5090 with the environment below, both NRDs are bit-identical to the record
(medians 5.2297 / 97.0214 mm for FRESH-b and 4.4761 / 127.8950 mm for the 1T after 0.2 s / 2 s; tested 2026-12-01). On
other GPUs or library versions, float32 kernels can change the last bits; open-loop rollouts on sand separate with
time, so small differences grow toward 4 s.

**Cost.** Download 361 MB (lateral data 264.6 + 54.0 MB, two loaders 20.2 MB, code 13.7 MB, records 8.5 MB). GPU:
one CUDA GPU; peak memory allocated by torch 0.18 GiB. Runtime on the RTX 5090: about 6-7 s per NRD, 15 s for
`run.sh` in all.

**Environment.** Python 3.12, torch 2.12.0+cu130 (CUDA 13.0), numpy 2.4; no other package is needed by the code
path (`gatelib`, `go2nrd.fixed_base.predict_eval`, `go2nrd.arch_ablation`).
