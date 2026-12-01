# T2 smoke test: pick-and-place architecture study, sealed NRD test of the 1T

This test reruns the open-loop sealed test of one NRD of the architecture study on a GPU. The NRD is the
one-Transformer model with a trained linear path (label `1tlt`). This model is the 1T of the pick-and-place row of
Table tab:architecture. The test uses the released sealed test set `so101_pick_place/nrd_test`, which has 3,050
scripted MuJoCo episodes in 12 families. Seven of these families are scored, and they hold 2,000 episodes.

`compare.py` compares the new record with the stored record
`so101_pick_place/arch_ablation/results/sealed_test_linmap_allsteps_stage2.json`, model `1tlt`.

## What it checks

- The SHA-256 values of the test data and of the checkpoint agree with the record.
- The counts are equal. These are 3,050 episodes, 2,000 selected episodes, 19,887 one-second windows, 6,315 windows
  that start with the cube held, and 2,488,200 parameters.
- The four values of the 1T column of Table tab:architecture must each be within half a unit of their printed digit
  of the record. They are the cube position over 1 s windows (median and p95, 0.31 / 6.35 mm), the held cube angle
  after 1 s (p95, 16.1°) and the held cube position after 1 s (p95, 8.8 mm). If one value is outside this limit,
  the test fails.
- For information, the script also prints how many of the numbers in the model record are bit-identical, and the
  largest relative difference. These numbers do not affect PASS or FAIL.

The 3T, 3M and 1M columns are not rerun here. The 3T column is the released policy NRD `c1_s62`; the `pickplace`
smoke test reruns it. The other NRDs are in `so101_pick_place/arch_ablation/nrd/`, and you can give them to the same
command with `--model NAME=PATH`.

## How to run

```bash
python fetch.py --fragment arch_pickplace --group t2-arch_pickplace       # 5 files, 380 MB
PYTHON=/path/to/env/bin/python bash smoke/arch_pickplace/run.sh data       # optional 2nd argument: NEDM_DIR
```

The code is on the study branch `abl/pp-linmap-allsteps` at commit `b780e6044c9d9e8b477c8cd963e2bbd83b4aa8e3`. This
branch is not on GitHub. The release holds its `git archive`, `so101_pick_place/arch_ablation/code/archives/NeDM_b780e6044c9d.tar.gz`
(3.1 MB). If you do not give `NEDM_DIR`, `run.sh` extracts it into `smoke/work/arch_pickplace/` and runs from there.
The test command is:

```bash
PYTHONPATH=src python -P -m nedm.contact_nrd.arch_ablation.test --data <DATA>/so101_pick_place/nrd_test \
  --model 1tlt=<DATA>/so101_pick_place/arch_ablation/nrd/1tlt_c1_s62/best.pt --output sealed_test_1tlt_rerun.json
```

The outputs go to `smoke/work/arch_pickplace/out/`, or to the folder that `OUT` names. They are
`sealed_test_1tlt_rerun.json` (7 MB) and the text report `sealed_test_1tlt_rerun.txt`.

## Requirements and measured cost

| Item | Value |
|---|---|
| GPU | NVIDIA GPU with CUDA. Tested on an RTX 5090 that other jobs were also using |
| GPU memory | about 2.3 GB for the process (peak of `nvidia-smi`) |
| Runtime | 14 s in total on the RTX 5090: the code fetch took about 1 s and the test about 13 s. This excludes the data download |
| Download | 380 MB: the test set (345 MB, released), the checkpoint (11 MB), the record (20 MB) and the code archive (3.1 MB) |
| Environment | Python 3.12, torch 2.12.0+cu130, numpy (conda env `nedm` of the study); `git` with network access to GitHub |
| Tolerance | Each value must be within half a unit of its printed digit (0.005 mm, 0.05°, 0.05 mm) |
| Result here | PASS. All 105,985 numbers of the model record were bit-identical to the record (2026-12-01) |

On another GPU or another torch build, the numbers can differ in the last digits. The test still passes if the four
table values stay within the tolerance.
