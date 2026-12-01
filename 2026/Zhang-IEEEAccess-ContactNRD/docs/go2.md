### Go2 on sand (checks/go2.py, smoke/go2, figures/go2)

Released records: HF uwsbel/NeDM, `go2_sand_finetune/` @ `ee97b73e395e690659a50b45db8a32bda97a9575`. Robot records:
`go2_sand_finetune/robot_20261124/` @ `8eaa4e05` (tag `nrd-access-2026`; videos in `video/`). Robot policies: github.com/harryzhang1018/legged_rl_deploy
@ `4797c1b0fc984467056cb2328fc12adcce55bca7`.

| Paper item | Files | Command |
|---|---|---|
| Table 8, Sec. VIII-B held-out suite, Fig. 4 (b) | `eval/eval_suite_v2/{suite_v2.json, RELEASE.json, results/decision_q1.json, results/episodes_q1.json}` | `python fetch.py --group t1`; `python check_tables.py --only go2`; `python figures/go2/fig_go2_heldout_blocks.py --data data` |
| Table 2 Go2 row, Sec. V, App. B-B gate | `nrd/gates/candidate_runs/FRESH-{a,b}/gate_verdict.json`, `nrd/gates/candidate_runs/FRESH-b/gate_results.json`, `nrd/reports/replicate/gate_runs/FRESH-{c,d}/gate_verdict.json`, `nrd/gates/waiver_v1.json`, `data/splits/splits_lateral_v2.json` | `check_tables.py --only go2`; GPU re-run: `python fetch.py --group t2-go2`; `bash smoke/go2/run.sh data` |
| Table 1 Go2 row, Sec. IV | `data/splits/splits_lateral_v2.json`, `data/lateral_crm_v2_test_hip/system.json`, `data/reports/lateral_v2/plan_stats_v2.json` | `check_tables.py --only go2` |
| Sec. VIII-B failure, NRD, fine-tuning | `eval/mechanism/{results.json, data/episodes.json, TABLES.txt}`, `nrd/fresh_b/{complete.json, lineage.json, gpu_preflight_509956.json}`, `policy/v2n_s81/run/{config.json, sacct_114010.txt, lsp-ppo-nrdv3_114010.out}` | `check_tables.py --only go2` |
| App. B-B released policy, rigid and C++ checks | `eval/selection/{selection_v1_result.json, phase4/selection_v2_result.json, phase5/selection_v3_result.json}`, `eval/rigid_check/{results_p2nrd.json, deploy_results_sel1.json}` | `check_tables.py --only go2` |
| Robot: Sec. VIII-B, Fig. 5, Table 4 robot block, abstract, Secs. I, VI, IX, X, Fig. 1 label, Fig. 4 (c) labels, App. B-C | `robot_20261124/{session.json, go2_real_lateral.py, tracker/*.csv, processed/*}`; legged_rl_deploy `policies/go2/{unitree_rl_mjlab, nrd_finetune_lateral_arch{1m,1t,3m,3t}_seed81}/velocity/{policy.onnx, config.yaml}` | `check_tables.py --only go2` (re-runs the tracker processing and compares it bit for bit); `python figures/go2/fig_go2_real.py --data data` |
| Fig. 4 (a), (c) images | not reproducible from released files (render inputs and videos not released) | - |

Tested commands that made the simulation records (not scripted here; code in `go2_sand_finetune/code/` archives,
absolute paths to be replaced as in `code/REPRODUCE.md` section 2):
- Held-out Chrono suite (AMD MI210, HIP Chrono built from github.com/harryzhang1018/chrono `f54254fa9f81` with FSI,
  VEHICLE, ROBOT_MODELS, PARSERS, PYTHON; binary not archived), study scripts `eval_suite_v2/`:
  `python3 run_suite_v2.py stage --tag q1 --candidates candidates_q1.json`;
  `python3 run_suite_v2.py submit --tag q1 --plan r0,r1,r2`; `python3 run_suite_v2.py pull --tag q1`;
  `python3 -B analyze_v2.py --tags q1 --out results/episodes_q1.json`;
  `python3 -B decide_v2.py --episodes results/episodes_q1.json --out results/decision_q1.json --md results/tables_q1.md`.
  One episode (archive `eval_chrono_suite_v2_q1_d407c6940ef1`, `LATSUITE_JSON=suite_v2.json`):
  `python -m latsuite.judge eval --config configs/V2n_s81.yaml --soil medium --episodes N --name X --results-root OUT --workers 1 --backend-opt gpu_admission=false`
  (the config's model_path and the deploy configs of unitree_lowlevel / legged_base must be supplied; not archived).
- MuJoCo rigid dev120 and C++ deploy check (mjlab env, archive `eval_capsule_runtime_eval_v1_30417413`):
  `python -B rigid_check/rigid_check.py all --candidates <candidates.json> --tag <tag>` (tags p2nrd, sel1); one policy (the mapping run re-ran paths 0-5 of each policy within tolerance, max abs diff 0.0035):
  `PYTHONPATH=<capsule>/src:<unitree_rl_mjlab>:<capsule>/sim_eval python -m go2nrd.fixed_base.rigid_judge --policy model_299.pt --out OUT --suite fixed_base_dev120 --episodes 0-5 --trace`.
- Robot: the C++ `legged_rl_deploy` node with the five packages above; the robot-side command lines were not
  recorded.
