### Discussion (Sec. IX) and Table 9 (tab:compute) - module `discussion`

```
python fetch.py --fragment discussion --group t1
python check_tables.py --only discussion              # 90 values
```

| Paper item | Files (repo path @ revision) | Command |
|---|---|---|
| Table 9 times, ball / pool / push-T NRD, Go2 PPO training s; GPU labels of the push-T and G1 PPO rows | GitHub `uwsbel/NeDM` @ `facaeb67352833d0176c7e1b2d3b6bd1d9a854dc`: `contact_nrd/README.md`, `so101_push_rl/README.md`, `g1_footstep_rl/README.md`, `go2_sand_finetune/README.md` | check_tables (README text) |
| Table 9 G1 NRD; G1 PPO times and steps | HF `uwsbel/NeDM` @ `cba82611210e401dc0155cb78fcf456a385ecef4`: `contact_nrd/g1_locomotion/models/seed6{1,2}_training/train_log.jsonl`, `seed61_training/run_config.json`; `g1_footstep_rl/policy/fs_cmd_s{1,2}/done.json` | check_tables |
| Table 9 push-T PPO time, steps and simulated s; footnote a (7 warm starts) | HF @ `5ea250d5b0c1bc5091778df17af3483ff010e508`: `so101_push_rl/policy/{b1f_fresh_stage12,c1f_selected}/{done,env_cfg}.json`, `so101_push_rl/release_manifest.json` | check_tables |
| Table 9 pick-and-place | HF @ `dcb873bc5da3da8ad5abdec6137c77ef46038f43`: `so101_pick_place/nrd/c0_s62/train_log.jsonl`, `nrd/c1_s62/{complete,run_config}.json`, `teacher/t0_nC1_s62_b/done.json`, `teacher/t{3..6}_*/learning_curve.csv`, `teacher/t{2..6}_*/args.json`, `student/s{0..5}_*/args.json`, `student/s{1..5}_*/curve.csv`, `README.md` | check_tables |
| Table 9 Go2 | HF @ `ee97b73e395e690659a50b45db8a32bda97a9575`: `go2_sand_finetune/nrd/fresh_b/{complete,gpu_preflight_509956}.json`, `policy/v2n_s81/run/{config,complete}.json`, `lsp-ppo-nrdv3_114010.out` | check_tables |
| Sec. IX-C ranges (7.4 M-2.56 B steps, 0.15-51 M s, 245-3,520 s/s) | the Table 9 files above | check_tables |
| E1 (96.5/97.0/97.5, 94.0/97.0, 91.5-94.0, 89.5/93.5, 91.0-92.5 %) | HF `so101_pick_place/discussion/e1_mjwarp_comparison/records/{state,vision}/*_test200.npz` @ `8eaa4e05`; `so101_pick_place/release_manifest.json`, `nrd_data/policy_v3/manifest.json` @ `dcb873bc` | check_tables; rerun below |
| E2 (161,100; 86,200-110,200) | HF `so101_pick_place/discussion/e2_speed/records/mjwarp_grasp_5090_b.json`, `e2_speed/rebench_c1_s62/*.json` @ `8eaa4e05` (NRD: released `so101_pick_place/nrd/c1_s62/original/best.pt`) | check_tables (MuJoCo Warp inputs not released) |
| E3 (19,231; 0.0/7.4/63.3 vs 98.0/98.8/97.7 %; 99.2 %; 90.5 vs 99.25 %; 50 mm) | HF `so101_pick_place/discussion/e3_no_policy_episodes/records/{teacher_dev256,student}/` @ `8eaa4e05`; GitHub `uwsbel/NeDM` @ `3599103704032ba67cb2736ff0aee501f2e537b9` `src/nedm/so101_policy/joint_env.py` | check_tables; rerun below |
| E4 (2,500-4,060 views/s) | HF `so101_pick_place/discussion/e4_render_benchmark/records/bench_gfx950.jsonl` @ `8eaa4e05` | check_tables (rerun needs an MI350X) |
| Sec. IX-D G1 falls (12 to 23 of 36) | HF @ `cba82611`: `contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json` | check_tables |

Tested MuJoCo commands (CPU only, deterministic; not scripted here). Code: GitHub `uwsbel/NeDM` at
`3599103704032ba67cb2736ff0aee501f2e537b9` (branch `so101-pick-place-study`); a Python with torch and one with
mujoco 3.15.0:

```
python -I contact_nrd/so101_grasp/fetch_sources.py          # pinned MuJoCo Menagerie SO101 model
export PYTHONPATH=src NEDM_SO101_OVERLAP_CACHE=$PWD/.overlap_cache
# E1, released first PPO teacher on the 200 test tasks: 194/200 = 97.0 %, arrays equal to the record (about 60 s)
python -P scripts/so101_policy/eval_policy.py run --policy so101_pick_place/teacher/t0_nC1_s62_b/model_00171.pt \
    --tasks so101_pick_place/discussion/e1_mjwarp_comparison/tasks/tasks_test200.npz --n 200 --world mujoco \
    --workers 6 --mj-python <python with mujoco 3.15.0> --out t0_test200.npz
# E3, teacher without the policy episodes on the 256 development tasks: 162/256 = 63.3 %, arrays equal (about 100 s)
python -P scripts/so101_policy/eval_policy.py run \
    --policy so101_pick_place/discussion/e3_no_policy_episodes/teachers/nC1np_s62_c_model_00169.pt \
    --tasks so101_pick_place/discussion/e3_no_policy_episodes/tasks/tasks_gate2.npz --n 256 --world mujoco \
    --workers 6 --mj-python <python with mujoco 3.15.0> --out nC1np_s62_c_gate2.npz
```

Compare with `records/state/nC1_s62_b_test200.npz` and `records/teacher_dev256/nC1np_s62_c_model_00169_gate2.npz`
(fields `success`, `q`, `cube`, `end_xy`). These runs were made on 2026-12-01 by the mapping session from a
`git archive` of the branch (released T0 on the test set: 194/200 bit-identical; T0 on gate2: 253/256; nC1np_s62_c:
162/256 bit-identical); there the Menagerie files were copied from a local checkout and verified with
`fetch_sources.py`, not downloaded by it.
