### Sec. VII: policies in the source simulator (Table 4, Table 5)

**Table check (T1, CPU, numpy only, a few seconds):**

```
python fetch.py --group t1
python check_tables.py --only policies          # 187 printed values of Table 4, Table 5 and Sec. VII
```

The paper gives the G1 policy as the mean of the two PPO seeds `fs_cmd_s1` and `fs_cmd_s2`. The check computes each
policy value of Table 5 and each percentile statistic of a cell (footprint error median and p95, pelvis distance p95,
heading error p95) for each seed and compares the mean of the two; with 64 courses per seed and cell, the mean
completion is also the pooled rate. The McNemar bound of the Table 5 caption is checked for each seed. The check also
covers the push-T and G1 numbers that Secs. I and X repeat. The PPO training times, GPUs and step counts of both
systems are in Table 8 (module `discussion`). The G1 final-test folder also holds the same courses run inside the two
G1 NRDs (`nrd_rows.json`, `nrd_steps.json`, `scatter_test/`); the paper does not report them.

| Paper item | Records (HF dataset uwsbel/NeDM unless noted) | Revision |
|---|---|---|
| Table 4, Sec. VII-A outcome (with the combined type), test set and results; push-T numbers of Secs. I and X | `so101_push_rl/results/test_M6_C1f_D2f/score.json` (per-goal rows of the sealed Chrono test; Table 4 uses the rows of C1f, the selected policy), `so101_push_rl/rl_inputs/tasks/eval_ids_test.json`, `rot_tasks_rl_test_rt.json` | 5ea250d5b0c1bc5091778df17af3483ff010e508 |
| Sec. VII-A selection rule (most successes on the trained-start validation goals of the five types; in the record C1f 256, D2f 247, D1f 246 of 272) | `so101_push_rl/results/val_C1f_D1_D2/score.json`, `so101_push_rl/rl_inputs/tasks/eval_ids_val.json` | 5ea250d5 |
| Sec. VII-A task and training (16,384 envs, 48 decisions, 13 stages, 400 + 250 updates, 2,048 starts) | `so101_push_rl/policy/{b1f_fresh_stage12,c1f_selected}/` run files, `so101_push_rl/rl_inputs/provenance/starts_manifest_all.json` | 5ea250d5 |
| Table 5, Sec. VII-B results; G1 numbers of Secs. I and X; "320 courses" of Table 1 | `g1_footstep_rl/results/test/` (rows and steps of s1, s2, H-FS; `meta.json`) | 881735e859493b7176ab6b409e01fc24ae9e9cdb (tag `nrd-access-2026`) |
| Sec. VII-B development numbers | `g1_footstep_rl/results/dev/*/rows.json` | cba82611210e401dc0155cb78fcf456a385ecef4 |
| Sec. VII-B task and training (163 observations, MLP, rules, 16,384 environments, six stages, H-FS 36 settings) | `g1_footstep_rl/policy/fs_cmd_s{1,2}/` (`env_cfg.json`, `curriculum.json`, `policy.pt` tensor shapes), `g1_footstep_rl/results/hfs_tuning/tune.json` | cba82611 |
| Sec. VII-B course cells (F2 step length, plank gaps, ES edge, seeds) | GitHub `uwsbel/NeDM` `src/nedm/g1_footstep_rl/footsteps_task.py` | facaeb67352833d0176c7e1b2d3b6bd1d9a854dc |

**Simulator re-runs (not scripted; tested on an AMD Ryzen 7 5800X).** These run the released policies again in the
source simulators. G1 MuJoCo rows are bitwise equal only on the same CPU type and package versions (torch 2.12.0,
numpy 2.4.6, mujoco 3.15.0, onnxruntime 1.30.0, rsl-rl-lib 2.2.4). Chrono results differ slightly across machines, so
compare outcomes and rates.

(a) G1 policies and H-FS in CPU MuJoCo, course subset (16 + 8 courses, about 15 s). The result is bitwise equal to the
stored rows on that CPU type:

```
git clone https://github.com/uwsbel/NeDM.git && cd NeDM && git checkout facaeb67352833d0176c7e1b2d3b6bd1d9a854dc
python <this folder>/fetch.py --group sim-g1 --data artifacts     # policies, G1 NRD members, final-test + dev rows
PYTHONPATH=src python scripts/g1_footstep_rl/fetch_homie.py       # OpenHomie 33071f79 (git, github.com) + weights
PYTHONPATH=src python scripts/g1_footstep_rl/eval_footsteps_mujoco.py eval \
    --ckpt artifacts/g1_footstep_rl/policy/fs_cmd_s1/policy.pt --levels F1 MP --seeds 6000-6003 1000-1003 \
    --workers 8 --name s1_subset --out OUT/s1_subset
PYTHONPATH=src python scripts/g1_footstep_rl/eval_footsteps_mujoco.py eval \
    --hfs '{"g_v": 0.8, "lookahead": 2, "k_y": 2.0, "v_min": 0.2}' --levels F2 ES --seeds 6000-6003 \
    --workers 8 --name hfs_subset --out OUT/hfs_subset
R=artifacts/g1_footstep_rl/results
python $R/test/scripts/compare_rows.py OUT/s1_subset/rows.json $R/test/FS_cmd_s1_test/rows.json $R/dev/FS_cmd_s1_dev/rows.json
python $R/test/scripts/compare_rows.py OUT/hfs_subset/rows.json $R/test/HFS_test/rows.json
# expected: "rows identical 16, differ 0, ..." and "rows identical 8, differ 0, ..."
```

Python: torch, numpy, mujoco 3.15.0, onnx, onnxruntime 1.30.0, rsl-rl-lib 2.2.4. The clone of NeDM is about 2 GB.

The full Table 5 (about 9 min on 8 CPU cores) uses the same checkout with the files above:

```
CODE=$PWD PY=python T=OUT/test bash artifacts/g1_footstep_rl/results/test/scripts/run_final_test.sh
python artifacts/g1_footstep_rl/results/test/scripts/tabulate.py OUT/test test OUT/test/tables.json
```

On the same CPU type and versions this gives byte-identical rows, steps, NRD rows and steps, snapshots and scatter,
and the same tables.

(b) Push-T in Chrono: the selected policy C1f (Table 4) and the candidate D2f (`policy/d2f_runner_up`, released, not in
the paper), 6 sealed-test goals per policy (12 episodes, about 1 min on 6 CPU workers). Expect no outcome change and
final-pose differences of about 0.1 mm and 0.6 deg (tested: 0 of 12, 0.10 mm, 0.57 deg). A borderline goal can change
its outcome: in a check of the study on two machines, 1 of 28 episodes changed outcome and the final T poses differed
by up to 0.7 mm and 1 deg (NeDM `so101_push_rl/README.md`; not a released record). The Chrono evaluation code is at
NeDM commit 0e1e2c5674f6993c02767d51f5b443111b2814e8 (history of branch `so101-push-rl`). PyChrono 10.0.0, conda
channel projectchrono, tested build py312h98ab86c_1187:

```
git clone https://github.com/uwsbel/NeDM.git && cd NeDM && git checkout 0e1e2c5674f6993c02767d51f5b443111b2814e8
python <this folder>/fetch.py --group sim-pusht --data DATA       # C1f, D2f, RL inputs, released score.json (41 MB)
PY=<python with torch, rsl-rl-lib 2.2.4, numpy> NRD_PYTHON=<python with pychrono 10.0.0> \
    bash so101_push_rl/reproduce.sh eval --steps eval,score --policy c1f_selected,d2f_runner_up \
    --split test --rows 6 --workers 6 --data DATA --out OUT
python - OUT/eval_test/score.json DATA/so101_push_rl/results/test_M6_C1f_D2f/score.json <<'EOF'
import json, sys
new, rel = (json.load(open(p)) for p in sys.argv[1:3])
R = {(r["task"], r["arm"]): r for r in rel["per_task"]}
dp = dy = flips = 0
for r in new["per_task"]:
    s = R[(r["task"], r["arm"])]
    dp, dy = max(dp, abs(r["pos_mm"] - s["pos_mm"])), max(dy, abs(r["yaw_deg"] - s["yaw_deg"]))
    flips += r["success"]["10/3"] != s["success"]["10/3"]
print(f"{len(new['per_task'])} episodes: outcome changes {flips}, max |d pos| {dp:.2f} mm, max |d yaw| {dy:.2f} deg")
EOF
```

The full sealed test is the same command without `--rows 6` (912 goals x the chosen policies). It ran once on a
cluster node with 120 workers in 14 min. Chrono results are not bitwise equal across machines, so compare the
per-type rates with Table 4.
