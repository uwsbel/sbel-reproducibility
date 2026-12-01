### Sec. VII: policies in the source simulator (Table 5, Table 6)

**Table check (T1, CPU, numpy only, a few seconds):**

```
python fetch.py --group t1
python check_tables.py --only policies          # 250 printed values of Table 5, Table 6 and Sec. VII
```

| Paper item | Records (HF dataset uwsbel/NeDM unless noted) | Revision |
|---|---|---|
| Table 5, Sec. VII-A results | `so101_push_rl/results/test_M6_C1f_D2f/score.json` (per-goal rows of the sealed Chrono test), `so101_push_rl/rl_inputs/tasks/eval_ids_test.json`, `rot_tasks_rl_test_rt.json` | 5ea250d5b0c1bc5091778df17af3483ff010e508 |
| Sec. VII-A selection (928 goals, 256/272 vs 247/272) | `so101_push_rl/results/val_C1f_D1_D2/score.json`, `so101_push_rl/rl_inputs/tasks/eval_ids_val.json` | 5ea250d5 |
| Sec. VII-A training (16,384 envs, 48 decisions, 13 stages, 400 + 250 updates, 4.0 h MI350X, 2.56 billion steps) | `so101_push_rl/policy/{b1f_fresh_stage12,c1f_selected,d2f_runner_up}/` run files, `so101_push_rl/release_manifest.json`, `so101_push_rl/rl_inputs/provenance/starts_manifest_all.json` | 5ea250d5 |
| Table 6, Sec. VII-B results and "NRD as a judge" | `g1_footstep_rl/results/test/` (rows, steps, NRD rows and steps of s1, s2, H-FS) | 8eaa4e0540b36158f0f78fbf62eb9b0e40d1ab43 (tag `nrd-access-2026`) |
| Sec. VII-B development numbers | `g1_footstep_rl/results/dev/*/rows.json`, `scatter_dev/scatter.json` | cba82611210e401dc0155cb78fcf456a385ecef4 |
| Sec. VII-B task and training (163 observations, MLP, rules, steps, hours, GPUs, H-FS 36 settings) | `g1_footstep_rl/policy/fs_cmd_s{1,2}/` (`env_cfg.json`, `train_cfg.json`, `curriculum.json`, `policy.pt` tensor shapes), `g1_footstep_rl/release_manifest.json`, `g1_footstep_rl/results/hfs_tuning/tune.json` | cba82611 |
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

The full Table 6 (about 9 min on 8 CPU cores) uses the same checkout with the files above:

```
CODE=$PWD PY=python T=OUT/test bash artifacts/g1_footstep_rl/results/test/scripts/run_final_test.sh
python artifacts/g1_footstep_rl/results/test/scripts/tabulate.py OUT/test test OUT/test/tables.json
```

On the same CPU type and versions this gives byte-identical rows, steps, NRD rows and steps, snapshots and scatter,
and the same tables.

(b) Push-T C1f and D2f in Chrono, 6 sealed-test goals per policy (12 episodes, about 1 min on 6 CPU workers). Expect no
outcome change and final-pose differences of about 0.1 mm and 0.6 deg (tested: 0 of 12, 0.10 mm, 0.57 deg). The
Chrono evaluation code is at NeDM commit 0e1e2c5674f6993c02767d51f5b443111b2814e8 (history of branch
`so101-push-rl`). PyChrono 10.0.0, conda channel projectchrono, tested build py312h98ab86c_1187:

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
per-type rates with Table 5.
