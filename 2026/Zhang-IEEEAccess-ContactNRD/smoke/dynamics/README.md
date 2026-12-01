# T2 smoke test: dynamics of the ball, pool, push-T and G1 NRDs

Re-runs the open-loop test of the released NRDs (Table 2, ball, pool, push-T and G1 rows; Sec. V) with
`nedm.contact_nrd.test` of NeDM `main` at `facaeb67352833d0176c7e1b2d3b6bd1d9a854dc` and compares every value with the
test records.

| Run | NRDs | Test set | Reference record | Tolerance |
|---|---|---|---|---|
| Ball | `contact_nrd/bouncing_ball/models/seed61.pt`, `seed62.pt` | 1,800 shots | `contact_nrd/bouncing_ball/results/test_seed61_seed62.json` | 1e-6 relative, every per-episode value |
| Pool | `contact_nrd/pool/models/seed61.pt`, `seed62.pt` | 4,800 shots | `contact_nrd/pool/results/test_seed61_seed62.json` | 1e-6 relative, every per-episode value |
| Push-T | `contact_nrd/so101_push_t/models/seed61.pt`, `seed62.pt` | 1,000 episodes | `contact_nrd/so101_push_t/results/test_seed61_seed62.json` | 1e-6 relative, every per-episode value |
| Push-T, policy NRD | `so101_push_rl/nrd/rot_sc8_s61/best.pt` | the same 1,000 episodes | `contact_nrd/arch_ablation/so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json` (`released_3t_s61`; summary only) | 1e-4 relative on 6 medians / p95; episodes, events ok and finite equal |
| G1 (`--with-g1`) | `contact_nrd/g1_locomotion/models/seed61.pt`, `seed62.pt` | 3,608 episodes | `contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json` | 1e-6 relative, every value of the record |

Counts, flags, labels, NaN or infinite values, and the SHA-256 of the test data and of the checkpoints in the records
must be equal. The
`data` and `checkpoint` fields (local paths) are not compared. The policy NRD reference was written by the scorer of
the architecture study, not by `nedm.contact_nrd.test`; the re-run agrees with it to about 1e-5 relative (0.44 / 2.35
mm of Sec. V-B). The ball, pool and push-T records are at revision `8eaa4e05` (tag `nrd-access-2026`).

## Run

```
python fetch.py --group t2-dynamics --data DATA                          # 1.25 GB
python fetch.py --group t2-dynamics --group t2-dynamics-g1 --data DATA   # + 2.08 GB for G1
PY=/path/to/python smoke/dynamics/run.sh DATA                            # ball, pool, push-T
PY=/path/to/python smoke/dynamics/run.sh --with-g1 DATA                  # also G1
```

`run.sh DATA [NEDM_DIR]`: without `NEDM_DIR` (argument or environment variable) it fetches `src/` of NeDM at the
pinned commit into `smoke/work/NeDM-facaeb67/` (sparse, blob-filtered git fetch from github.com/uwsbel/NeDM, about
4 MB, no Git LFS). Outputs go to `smoke/work/dynamics/` (or `OUT`). The script ends with the output of `compare.py`:
one PASS/FAIL line per run and PASS or FAIL. `compare.py --data DATA --out OUT [--with-g1]` can be run again on
its own.

## Environment and cost

| Item | Value |
|---|---|
| Python | 3.12 with torch (tested 2.12.0+cu130) and numpy (tested 2.4.6); no other package |
| GPU | CUDA GPU (tested NVIDIA RTX 5090, 32 GB); sampled peak 4.5 GB without G1 and 8.1 GB with G1 (use a GPU with at least 12 GB). The test uses the GPU when torch finds one; a CPU run was not tested here |
| Host memory | 4.7 GB peak (G1 run) |
| Download | 1.25 GB (t2-dynamics); 2.08 GB more for G1 |
| Runtime on the RTX 5090 | ball 19 s, pool 55 s, push-T 20 s, policy NRD 10 s, G1 191 s; total 1.8 min without G1, 5.0 min with G1 (plus download) |

Result on 2026-12-01 (RTX 5090, torch 2.12.0+cu130): PASS. Ball, pool, push-T and G1: every number of both models (46,832 + 259,232 + 22,032 + 226,186 values)
bitwise equal to the records. Policy NRD: 0.44 / 2.35 mm, largest relative difference 8.8e-06 on the six
summary values.

Independent re-run on 2026-12-01 (fresh download from the Hub, fresh sparse NeDM fetch, same GPU and environment): PASS,
every value bitwise equal again; ball 13 s, pool 46 s, push-T 16 s, G1 179 s, policy NRD 10 s, 4 min 26 s in all.
