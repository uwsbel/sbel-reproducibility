# T2 smoke test: SO101 pick-and-place, open-loop NRD test

This test reruns the full open-loop dynamics test of the pick-and-place study on a GPU. It covers 3,050 scripted MuJoCo
episodes in 12 families and both released NRDs:

- `c0_s62`, the base NRD (Sec. V-C);
- `c1_s62`, the policy NRD, in which every teacher and student was trained.

`compare.py` then compares the new record with the released record `results/nrd/sealed_test.json`.

## What it checks

- The test data and the two checkpoints are the released files. The SHA-256 values in the two records must agree.
- The episode and window counts are equal: 3,050 episodes, 27,310 windows and 12,432 event windows. The selected
  families have 2,000 episodes and 19,887 one-second windows.
- The eight cube-position values of the record: median and p95, for 1 s windows and for the whole 4 s rollout, for
  each model. The pick-and-place paragraph of Sec. V-C prints six of them (not the whole-rollout p95). Each new value
  must be within 0.005 mm of the record, which is half a unit of the printed 0.01 mm. If one value is outside this
  limit, the test fails.
- For information, the script also counts the per-episode errors and all numbers of each model record that are
  bit-identical. These counts do not affect PASS or FAIL.

## How to run

```bash
python fetch.py --group t2-pickplace          # 6 files, 381 MB
PYTHON=/path/to/env/bin/python bash smoke/pickplace/run.sh data     # optional 2nd argument: NEDM_DIR
```

You can give a NeDM checkout as the second argument (`NEDM_DIR`). If you do not, `run.sh` does these steps:

1. It clones `uwsbel/NeDM` into `smoke/work/pickplace/` as a partial, sparse clone that holds only `src/` (about 8 MB).
2. It checks out the base commit `dacc64968c006340393f60e7f1e15a2b65fc4aa7`, which is on `main`.
3. It extracts the code overlay `so101_pick_place/code/source.tar.gz` (HF revision `6039542e`) over the clone.

The overlay does not change the test code (`nedm/contact_nrd/{test,data,model}.py`), so the result comes from the base
commit. The test command is:

```bash
PYTHONPATH=src python -P -m nedm.contact_nrd.test --data <DATA>/so101_pick_place/nrd_test \
  --model c1_s62=<DATA>/so101_pick_place/nrd/c1_s62/best.pt c0_s62=<DATA>/so101_pick_place/nrd/c0_s62/best.pt \
  --output sealed_test_rerun.json
```

The outputs go to `smoke/work/pickplace/out/`, or to the folder that `OUT` names. They are
`sealed_test_rerun.json`, which is 14 MB, and the text report `sealed_test_rerun.txt`.

## Requirements and measured cost

| Item | Value |
|---|---|
| GPU | NVIDIA GPU with CUDA. Tested on an RTX 5090 (32 GB) with driver 595.99. |
| GPU memory | About 3 GB for the process, as `nvidia-smi` showed (evaluation batch 2,048). The torch peaks were 2.0 GB allocated and 2.5 GB reserved. A GPU with 4 GB or more should be enough (not tested on a smaller GPU). |
| Host memory | Peak 2.1 GB RSS |
| Runtime on the RTX 5090 | 66 to 73 s for the test, 68 to 76 s for the whole `run.sh` including the clone |
| Download | 381 MB: `nrd_test/unified_data.npz` 345 MB, two `best.pt` files 21.8 MB, `sealed_test.json` 13.7 MB, overlay 0.6 MB, `system.json` |
| Environment | Python 3.12.13, torch 2.12.0+cu130, numpy 2.4.6. The test code imports only torch and numpy. |
| Tolerance | 0.005 mm on each printed value. On the RTX 5090 the result was bit-identical: 106,191 of 106,191 numbers in each model record, and 2,000 of 2,000 per-episode errors. |

On other GPUs or torch builds, expect small floating-point differences. A few episodes in which the contact switches
can differ by more, because one rollout can take another contact branch. The printed values are p50 and p95 over about
20,000 windows, so they should still pass. This has not been tested on any GPU other than the RTX 5090.

## Expected output (RTX 5090)

```
c0_s62: checkpoint sha256 equal; counts episodes 3050, windows 27310, event_windows 12432, selected episodes 2000, selected 1 s windows 19887
  Sec. V-C cube position, 1 s windows, p95: rerun 3.479354 mm, record 3.479354 mm, |diff| 0.00e+00 mm ok (printed 3.48)
  ...
c1_s62: ...
  Sec. V-C cube position, whole 4 s, p95: rerun 11.027570 mm, record 11.027570 mm, |diff| 0.00e+00 mm ok (not printed)
PASS
```
