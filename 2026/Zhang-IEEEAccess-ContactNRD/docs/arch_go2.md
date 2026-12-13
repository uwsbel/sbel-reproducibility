### Go2 on sand, architecture study (Table 2 Go2 rows, Table 3 Go2 Chrono column, Fig. 2(f), Secs. VI-A/E/F, App. A)

Records: HF dataset uwsbel/NeDM, `go2_sand_finetune/arch_ablation/` (revision `074e8fe0`, tag `nrd-access-2026`) and, from the Go2 release
at revision `ee97b73e395e690659a50b45db8a32bda97a9575`, `go2_sand_finetune/nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt`,
`go2_sand_finetune/nrd/fresh_b/complete.json`, `go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json`
and the lateral data `go2_sand_finetune/data/lateral_crm_v2_{hip,cuda}/unified_data.npz`.

| Result | Files | Command |
|---|---|---|
| Table 2 Go2 rows and note d (means of four training seeds); Sec. VI-E 4.1-4.2 / 4.7-4.8 mm, 125-135 / 86-90 mm and the order change with the horizon; Sec. VI-F 0.95; Fig. 2(f) caption | `arch_ablation/horizon4s/horizon4s_errors.json` | `python fetch.py --group t1 && python check_tables.py --only arch_go2` |
| Sec. VI-E stalled share 25-29 % vs 54.2 %, NRD seed pick, flag agreement 0.86 / 0.96 | `arch_ablation/gates/<NRD>/gate_results.json`, `arch_ablation/gates/flag_agreement/*.json`, `arch_ablation/selection_suite/candidates_abl.json`, `nrd/gates/candidate_runs/FRESH-b/gate_results.json` @ ee97b73e; rule and code of the `stalled` field: `arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz`, members `go2nrd_abl-go2-arch_564680b/arch_ablation/gates/{gates_v1.json, windows_v1.json, gatelib.py, diag/common.py, diag/open_loop.py}` | same (rows `go2.stall.*` for the rule) |
| Table 3 Go2 block, Chrono CRM column (stuck-time ratio, mean [range] of three PPO runs; base 1); Sec. VI-E selection suite (48 episodes, eight commands, two repeats; stuck after a fall, not after a bed exit), only the 1T range apart from the 3T, no fall on rigid ground; Sec. VI-E robot paragraph: stuck-time ratios of the four robot policies (0.25, 0.30, 0.48, 0.25) and the split by the direction of the lateral command (toward +y 0.43-0.68 against 0.21-0.33, toward -y 0.03-0.25 against 0.20-0.39) | `arch_ablation/selection_suite/{aggregate_ablsel1,rigid_results_ablsel1}.json`; for the split, also the commands of the suite: member `.../eval_suite/suite_v1.json` of `code/study_scripts_lateral_stuck_20261108.tar.gz` @ ee97b73e (read with tarfile) | same |
| Sec. VI-A Go2 parameter counts, 3M trunks (two blocks of width 256), 1T shape and seeds; App. A last checkpoint | `arch_ablation/nrd/<NRD>/{complete,export}.json`, `arch_ablation/nrd/go2_3m_s62/go2_3m_s62_loader.pt` (tensor shapes, read without torch), `arch_ablation/nrd/fresh_{a,c,d}/complete.json`, `arch_ablation/gates/<NRD>/gate_results.json`, `nrd/fresh_b/{export/nrd_v3_FRESH-b_loader.pt,complete.json}` @ ee97b73e | same |
| Fig. 2(f) | `arch_ablation/horizon4s/horizon4s_errors.json` | `python fetch.py --group fig-arch_go2 && python figures/arch_go2/fig_architecture_f.py --data data --out fig_architecture_f.pdf` |
| T2: open-loop rollouts of FRESH-b and the 1T seed 62 on the 245 lateral validation windows (bit-identical on an RTX 5090) | `nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt`, `data/lateral_crm_v2_{hip,cuda}/unified_data.npz` @ ee97b73e; `arch_ablation/nrd/go2_1t_s62/`, `arch_ablation/horizon4s/`, `arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz` | `python fetch.py --group t2-arch_go2 && PYTHON=<torch 2.12 CUDA python> bash smoke/arch_go2/run.sh data` (361 MB, about 15 s) |

Stalled 4 s window (Sec. VI-E, defined in Sec. V-C). Each record `arch_ablation/gates/<NRD>/gate_results.json` stores
two fields:
- `g2_test.4s.teacher_recorded_noise.all.stalled`: 262 test windows; `pred` is the NRD share and `true` is Chrono,
  0.542 in all 16 records.
- `g2_val.4s.teacher_recorded_noise.all.stalled`: 245 validation windows; its `abs_gap` picks the PPO NRD of each
  variant.

The gate port of branch `abl/go2-arch` wrote these records. The port is in
`arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz`, under `go2nrd_abl-go2-arch_564680b/arch_ablation/gates/`.
Every record lists the SHA-256 of these members in `gates_sha256`, `windows_sha256` and `code_sha256`:
- `gates_v1.json` and `windows_v1.json`: the same bytes as `nrd/gates/gates_v1.json` and `windows_v1.json` of the Go2
  release.
- `diag/common.py` (`STUCK, STALL = 0.4, 0.2`) and `diag/open_loop.py`: the same bytes as the Go2 release copies.
- `gatelib.py`: the Go2 release `gatelib.py` with other paths, model loaders for 3M/1T/1M, and a one-network branch in
  its loops. `lateral_windows`, `score_windows`, `ratio_summary` and `share_block` are unchanged; the rule is described
  in docs/go2.md.

`checks/arch_go2.py` reads these members with tarfile and checks the links, the rule constants and the 245 validation
windows (rows `go2.stall.*`). The 16 gate runs are not re-run here: `smoke/arch_go2` covers only the open-loop
rollouts.

The full study (all 16 NRDs, 0-4 s, three domains, about 5 min on an RTX 5090) is the released tool `go2_sand_finetune/arch_ablation/horizon4s/horizon4s.py`:
`python -B horizon4s/horizon4s.py run` inside a checkout of branch `abl/go2-arch` (paths in the file are the study's;
`--labels` selects NRDs).

Tested commands of the policy evaluations (not scripted here; from `code/pipeline/go2_pipeline.py`, which ran them).
`WT` = branch `abl/go2-ppo` checkout, `CODE` = branch `abl/go2-arch` checkout, `J` = the judge folder (with
`candidates_abl.json`), `T = $J/tree/studies/lateral_stuck_20261108` (built by `$WT/ppo/judge/setup_tree.sh`).

    # NRD gates, seed pick, flag agreement (go2eval env, local GPU)
    bash $CODE/arch_ablation/score/gate_all.sh runs <runs/a20313afe42bac7a> <gates out>
    python -B $CODE/arch_ablation/score/score_milestone1.py --runs <gates out> --fresh <FRESH gates out> --out milestone1_score.json --md milestone1_score.md
    python -B $CODE/arch_ablation/score/flag_agreement.py <loader> <out.json>
    # PPO, three seeds per variant (Euler, gres gpu:a100:1, one job per run), then ONNX export
    CLUSTER=euler SUBMIT=1 bash $WT/ppo/launch/launch_ppo.sh ppo_picks.json
    python -B $WT/ppo/export_abl.py --nrd-sha256 <loader sha256> 3m_s81=<run> 3m_s82=<run> 3m_s83=<run>
    python -B $WT/ppo/judge/make_candidates.py --exports <exports> --out $J/candidates_abl.json --freshb-3t --control
    # MuJoCo Warp rigid check, 22 roles (unitree_rl_mjlab env), run in $J
    python -B $T/rigid_check/rigid_check.py all --candidates candidates_abl.json --tag ablsel1 --no-baselines --skip-deploy --lock-wait 21600
    # Chrono CRM selection suite on AMD MI210 (HIP Chrono build, 18 jobs, all 22 roles per job), run in $J
    python -B $T/eval_suite/run_suite.py stage  --cluster amd --candidates candidates_abl.json --tag ablsel1
    python -B $T/eval_suite/run_suite.py submit --cluster amd --tag ablsel1 --plan r0 --par 4 --time 03:00:00
    python -B $T/eval_suite/run_suite.py submit --cluster amd --tag ablsel1 --plan r2 --soils medium --par 4 --time 03:00:00
    python -B $T/eval_suite/run_suite.py submit --cluster amd --tag ablsel1 --plan r2 --soils firm --beds relief --par 4 --time 03:00:00
    python -B $T/eval_suite/run_suite.py pull   --cluster amd --tag ablsel1
    python -B $T/eval_suite/analyze.py --tags ablsel1 --clusters amd --out results/episodes_ablsel1.json --md results/episodes_ablsel1.md
    python -B $T/eval_suite/report.py --episodes results/episodes_ablsel1.json --out results/aggregate_ablsel1.json --md results/aggregate_ablsel1.md
    python -B $WT/ppo/judge/abl_select.py --agg ablsel1=results/aggregate_ablsel1.json --candidates candidates_abl.json \
        --out results/selection_ablsel1.json --md results/selection_ablsel1.md --rigid $T/rigid_check/results_ablsel1.json

Each submitted AMD job: `sbatch --parsable [--export=ALL,LAT_EXTRA='--loop-cnt0 2' for plan r2] -J ablC-<plan>-<soil>-<bed><half>
-t 03:00:00 <code>/cluster/amd_eval.sbatch <code> <root>/eval_C/jobs/ablsel1_<plan>_<soil>_<bed>_<half>.jobs 4`. The suite
code is the released archive `go2_sand_finetune/code/eval_chrono_suite_v1_p2nrd_699bc991a430.tar.gz` (suite_v1.json
SHA-256 e6482ca2...), with path constants changed (`ppo/judge/PATCHES.diff` in `abl/go2-ppo`). Chrono: AMD HIP CRM
builds named in the records only as `chrono-crm-unknown:5d9b51e0:{c07e343e,87a50932,b98d7bc3}:...`; the held-out suite
ran with the same binary (`chrono-build-fsi-parsers`, which the study code names as github.com/harryzhang1018/chrono
`f54254fa9f81`, see docs/go2.md). Chrono CRM runs are not bit-deterministic: the base policy, run again in the held-out
suite, differs from its earlier job set by up to 3.0 s of stuck time per realistic block and 5.8 s on soft sand
(`heldout_suite/decision_ablq3t.json`, `teacher_vs_baseline`), so a rerun reproduces the table only within such a spread.
