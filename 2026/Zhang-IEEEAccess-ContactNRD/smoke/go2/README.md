# T2 smoke test: Go2 NRD acceptance gate

Re-runs the acceptance gate of the released Go2 NRD (FRESH-b, three Transformers) with the base policy in the loop,
on the held-out lateral test windows of Chrono CRM, and compares the result with the released gate record.

It checks the Go2 text of Sec. V-C (share of stalled 4 s windows, NRD 33.2% / Chrono 54.2%) and the gate numbers of
Appendix B-B (gap 0.210, limit 0.239), on 262 windows of 4 s from 30 parents of the 60 held-out test episodes.

```
python fetch.py --group t2-go2          # 11 files, 77.7 MB, HF uwsbel/NeDM @ ee97b73e
bash smoke/go2/run.sh data              # or: PYTHON=/path/to/python STRICT=1 bash smoke/go2/run.sh data
```

## What runs

- `run.sh` unpacks two released code archives into `smoke/work/go2/`: `study_scripts_lateral_stuck_20261108`
  (gate code `nrd_v3/gates/{run_gates,gatelib,scoring}.py` and `diag/nrd_lateral_fidelity/`) and
  `ppo_snapshot_8e08e2544f0d` (the `go2nrd` runtime). The files that the original gate run hashed into its record
  are byte-equal to these copies.
- `gate_g2.py` runs the G2 and G3 TEST block of `run_gates.py` without changes, in both loop modes (recorded actions;
  base policy with the recorded noise), at 1, 2 and 4 s. It loads the NRD loader
  `nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt`, the base policy `teacher/model_10000.pt`, the frozen windows
  `nrd/gates/windows_v1.json` and the test export `data/lateral_crm_v2_test_hip/`. It checks the SHA-256 of the
  windows (against the registered `gates_v1.json`), of the split manifest and of the base policy (against the gate
  code), and of the test export (the gate code's own check). The released code contains absolute paths of the
  original machine; the wrapper loads every module from the archives and stops if a module comes from elsewhere.
- `compare.py` compares all 8,780 numbers of the `g2_test` and `g3_test` blocks with
  `nrd/gates/candidate_runs/FRESH-b/gate_results.json` (the original run of 2026-11-09).
- `NEDM_DIR` is accepted and not used: the Go2 code is in the HF code archives, not in the NeDM git repository.

Not run: G0, G1 and G4 (open-loop and phase-1 windows of `data/rigid_prod_v2` and `data/crm_prod`, 4.0 GB more),
G2/G3 on the validation windows (0.32 GB more) and G5 (needs the ten PPO checkpoints of its policy ranking, which are not in the release). The
unchanged `run_gates.py` needs those files and the path edits listed in `code/REPRODUCE.md`, section 2.

## Expected result

- PASS: same keys and counts, and the paper's gate quantity within half a unit of the printed digit (Chrono 54.2%,
  NRD 33.2%, gap 0.210, 262 windows, 30 parents). `STRICT=1` also requires every number to be bit-for-bit equal.
- On the RTX 5090 (driver 595.99, torch 2.12.0+cu130, numpy 2.4.6, Python 3.12.13) all 8,780 numbers were equal bit
  for bit to the 2026-11-09 record, in two conda environments. Other GPUs and torch versions are untested; small
  differences of the NRD-side numbers are possible there, the Chrono-side numbers are read from the record.

## Resources

- GPU: CUDA, 0.4 GB peak memory. CPU (`DEVICE=cpu`) was not tested.
- Runtime on the RTX 5090: 24 s for the gate block, about 35 s with unpacking and the comparison.
- Download: 77.7 MB (11 files). Unpacked code: about 60 MB in `smoke/work/go2/`.
- Environment: Python 3.12 with torch (CUDA) and numpy; no other package.
