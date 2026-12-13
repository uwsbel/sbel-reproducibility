### Go2 on sand (checks/go2.py, smoke/go2, figures/go2)

Released records: HF uwsbel/NeDM, `go2_sand_finetune/` @ `ee97b73e395e690659a50b45db8a32bda97a9575`. Architecture-study
records, among them the released policy (3T, PPO seed 81, role `abl3tctl_s81`, ONNX `3aea21c1`), its PPO run and its
rigid check: `go2_sand_finetune/arch_ablation/` @ `074e8fe0` (tag `nrd-access-2026`). Held-out suite run of the
released policy: `go2_sand_finetune/arch_ablation/heldout_suite/` @ `074e8fe0`;
`go2_sand_finetune/arch_ablation/deploy_rigid/` holds C++ deployment-stack runs in MuJoCo, which the paper does not
report. Robot records: `go2_sand_finetune/robot_20261211/` @ `074e8fe0`.
Robot policies: github.com/harryzhang1018/legged_rl_deploy @ `4797c1b0fc984467056cb2328fc12adcce55bca7`; the 3T package
`nrd_finetune_lateral_arch3t_seed81` is the released policy.

| Paper item | Files | Command |
|---|---|---|
| Table 7, Sec. VIII-B held-out suite, Fig. 4 (b) | `arch_ablation/heldout_suite/{decision_ablq3t.json, episodes_ablq3t.json}`, `eval/eval_suite_v2/suite_v2.json` | `python fetch.py --group t1`; `python check_tables.py --only go2`; `python figures/go2/fig_go2_heldout_blocks.py --data data` |
| Sec. VIII-B rigid ground in MuJoCo | `arch_ablation/selection_suite/rigid_results_ablsel1.json` (role `abl3tctl_s81`) | `check_tables.py --only go2` |
| Sec. V-C Go2 text, Sec. VIII-B 'The NRD', App. B-B gate | `nrd/gates/candidate_runs/FRESH-{a,b}/gate_verdict.json`, `nrd/gates/candidate_runs/FRESH-b/gate_results.json`, `nrd/reports/replicate/gate_runs/FRESH-{c,d}/gate_verdict.json`, `nrd/gates/waiver_v1.json`, `data/splits/splits_lateral_v2.json`, `nrd/fresh_b/{complete.json, lineage.json}`, `data/reports/lateral_v2/plan_stats_v2.json` | `check_tables.py --only go2`; GPU re-run: `python fetch.py --group t2-go2`; `bash smoke/go2/run.sh data` |
| Sec. V-C definition of a stalled 4 s window (used again in Secs. VI-E, VIII-B and App. B-B) | rule: `nrd/gates/gates_v1.json` (`definitions.command`, `definitions.ratio`, rule `G2.P1`), the same bytes as the member `.../nrd_v3/gates/gates_v1.json` of `code/study_scripts_lateral_stuck_20261108.tar.gz`; code: that archive (see below); windows: `nrd/gates/windows_v1.json` (`g2_test.4s`); test episodes: `data/lateral_crm_v2_test_hip/unified_data.npz` | `check_tables.py --only go2` (rows `stall.*`); GPU: `bash smoke/go2/run.sh data` |
| Table 1 Go2 row | `data/splits/splits_lateral_v2.json`, `data/lateral_crm_v2_test_hip/system.json` | `check_tables.py --only go2` |
| Sec. VIII-B failure | `eval/mechanism/{results.json, data/episodes.json, TABLES.txt}` | `check_tables.py --only go2` |
| Sec. VIII-B fine-tuning, App. B-B released policy | `arch_ablation/ppo/go2ppo_3t_ctl_s81/config.json`, `arch_ablation/selection_suite/candidates_abl.json`, `arch_ablation/heldout_suite/{RELEASE.json, logs/sacct_ablq3t.txt}` | `check_tables.py --only go2` |
| Robot: Sec. VIII-B, Fig. 5, Table 3 robot block, abstract, Secs. I, VI-E, IX-D, X, Fig. 1 label, Fig. 4 (c) labels, App. B-C | `robot_20261211/{session.json, go2_real_traverse.py, tracker/*.csv, processed/{summary.json, traverses.csv, *_timeseries.csv, video_sync.json}}`; legged_rl_deploy `policies/go2/{unitree_rl_mjlab, nrd_finetune_lateral_arch{1m,1t,3m,3t}_seed81}/velocity/{policy.onnx, config.yaml}` | `check_tables.py --only go2` (re-runs the tracker processing and compares it bit for bit); `python figures/go2/fig_go2_real.py --data data` |
| Fig. 4 (a), (c) and Fig. 1 images | not reproducible from released files: the render inputs (Chrono CRM showcase recording of Fig. 4 (a) and Fig. 1) are not released. The robot videos are released: `robot_20261211/video/` (one video of each run; frames of Fig. 4 (c) and the robot image of Fig. 1; `robot_20261211/video_sync.py` aligns each video with its tracker file) | - |
| Sec. VIII-B rigid-floor test on the real robot (unscored) | `robot_rigid/video/3t_rigid.mov` (released policy on a rigid floor, SHA-256 `fe30168b...`, 67 MB, no audio), `robot_rigid/video/README.md` | `python fetch.py --group media-go2` (the six robot videos, 267 MB, SHA-256 checked) |

Stalled 4 s window (Sec. V-C). The gate record `nrd/gates/candidate_runs/FRESH-b/gate_results.json` holds the shares
in `g2_test.4s.teacher_recorded_noise.all.stalled`: `true` (Chrono, 0.542), `pred` (NRD, 0.332), `abs_gap` (0.210)
and `n` (262). The rule is the registered gate spec `nrd/gates/gates_v1.json` (SHA-256 `38c85547...`, the record's
`gates_sha256`). It has three parts:
- `definitions.command`: window-mean |vy| >= 0.3 and >= |vx|; every control command of the 1 s lead-in and of the
  window within 0.1 of the window mean.
- `definitions.ratio`: the heading-frame lateral base velocity, signed by the command, averaged over the window and
  divided by |mean vy command|; stalled: ratio < 0.2.
- rule `G2.P1`: `g2_test.4s.teacher_recorded_noise.all.stalled.abs_gap`.

The code that wrote the field is in `code/study_scripts_lateral_stuck_20261108.tar.gz`, under
`study_scripts_lateral_stuck_20261108/studies/lateral_stuck_20261108/`. Each file has the SHA-256 that the record
lists in `code_sha256`:
- `nrd_v3/gates/gatelib.py`: `lateral_windows(desc, slim, horizons_s=(1, 2, 4), first=110, stride=50, lead=100,
  tol=0.1)` selects the windows. Records are 10 ms: starts at 1.1 s + 0.5 s j, a 4 s window is 400 records, and the
  lead-in is 100 records = 1 s. The test is `abs(m[1]) >= 0.3 and abs(m[1]) >= abs(m[0])`, and each of vx, vy (m/s)
  and wz (rad/s) must stay within `tol` of the window mean. `score_windows` computes the ratio of each window for the
  NRD and for Chrono. `ratio_summary` writes `stalled = share_block(t, p, parents, K.STALL)`.
- `diag/nrd_lateral_fidelity/common.py`: `STUCK, STALL = 0.4, 0.2` and `heading_rates`.
- `diag/nrd_lateral_fidelity/open_loop.py`: `window_metrics` (`true_ratio_y`, `pred_ratio_y`).
- `nrd_v3/gates/freeze_windows.py` froze the window list once into `nrd/gates/windows_v1.json` (SHA-256
  `fe496a06...`, the record's `windows_sha256`). `g2_test.4s` has 262 windows from 30 parent episodes; `phys_ratio` is
  the Chrono ratio of each window.

`checks/go2.py` reads the rule from the archive with tarfile and checks these SHA-256 links. It also rebuilds the 262
windows and the Chrono share of 54.2% from the test export with numpy (rows `stall.*`). `smoke/go2` runs `gatelib` on
the GPU and recomputes the NRD and Chrono shares.

Note: the `code_at_registration` hashes in `gates_v1.json` are older than the code that ran. `run_gates.py`,
`gatelib.py` and `scoring.py` were edited after registration, before any new checkpoint existed; rules and windows did
not change (`studies/lateral_stuck_20261108/phase3a_result.json` in the same archive). The record's `code_sha256`
names the code that ran.

The NRD training time and GPU and the PPO time, GPU, steps and simulated time of Table 8 are checked in
`checks/discussion.py`.

Tested commands that made the simulation records (not scripted here; absolute paths to be replaced as in
`go2_sand_finetune/code/REPRODUCE.md` section 2):
- Held-out Chrono suite of the released policy (tag `ablq3t`; AMD MI210). Chrono: the job script
  `eval_suite_v2/cluster/amd_eval_v2.sbatch` loads the HIP Chrono binary of the Go2 study on the cluster
  (`chrono-build-fsi-parsers`; the study code names its AMD HIP build as github.com/harryzhang1018/chrono `f54254fa9f81`
  with FSI, VEHICLE, ROBOT_MODELS, PARSERS, PYTHON; binary not archived). The episode records name the build only as
  `chrono-crm-unknown:5d9b51e0:{9ba15ce1,a3cbc1f3,6ee6dd73}:1ms:mjlab-cc42687e:lat-2b26c4`.
  Suite code: `ppo/judge/tree/studies/lateral_stuck_20261108/eval_suite_v2/` of
  `arch_ablation/code/go2nrd_abl-go2-ppo_365f71e.tar.gz` with its path constants set for the cluster (digest of the
  staged code: `heldout_suite/CODE_DIGEST`); suite `suite_v2.json` (SHA-256 `9f21ffc0...`). The run used the tested
  commands of the earlier study run `ablq1`, given here with its tag and candidates file replaced; `heldout_suite/logs/`
  records each step (stage, submit of 28 jobs, pull, analyze, decide) but not the full command lines:
  `python3 -B run_suite_v2.py stage --tag ablq3t --candidates candidates_3tctl_heldout.json`;
  `python3 -B run_suite_v2.py submit --tag ablq3t --plan r0,r1,r2 --par 4 --time 02:30:00`;
  `python3 -B run_suite_v2.py pull --tag ablq3t`;
  `python3 -B analyze_v2.py --tags ablq3t --out results/episodes_ablq3t.json`;
  `python3 -B decide_v2.py --episodes results/episodes_ablq3t.json --tag ablq3t --baseline-episodes <episodes_q0.json> --baseline-tag q0 --out results/decision_ablq3t.json --md results/tables_ablq3t.md`.
  `stage` refuses a policy that `RELEASE.json` does not list with its ONNX SHA-256; `heldout_suite/RELEASE.json` is the
  amended release list (`RELEASE.before_20261203.json`: before the amendment). `heldout_suite/paper_numbers_ablq3t.py`
  prints the Sec. VIII-B numbers from the two result files.
- MuJoCo rigid dev120 check: the `ablsel1` command in `docs/arch_go2.md` (role `abl3tctl_s81`).
- C++ deployment stack in MuJoCo (not reported in the paper; `unitree_mujoco`, profiles `demo_final` and `stress`, one
  run each, and the same profiles for the base policy `unitree_rl_mjlab`): `deploy_rigid/compare.md` and the run
  records. The `.log` files
  record the deploy config, the profile, the commanded segments and the fall check; the command lines are not recorded.
- Robot: the C++ `legged_rl_deploy` node with the five packages above; the robot-side command lines were not
  recorded.
