### Go2 on sand, architecture study (Table 3 Go2 rows, Table 4 Go2 simulation rows, Fig. 2(f), Secs. VI-A/E/F, App. A)

Records: HF dataset uwsbel/NeDM, `go2_sand_finetune/arch_ablation/` (revision `8eaa4e05`, tag `nrd-access-2026`) and, from the Go2 release
at revision `ee97b73e395e690659a50b45db8a32bda97a9575`, `go2_sand_finetune/nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt`,
`go2_sand_finetune/nrd/fresh_b/complete.json`, `go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json`
and the lateral data `go2_sand_finetune/data/lateral_crm_v2_{hip,cuda}/unified_data.npz`.

| Result | Files | Command |
|---|---|---|
| Table 3 Go2 rows and note d; Sec. VI-E 4.1-4.2 / 4.7-4.8 mm, 125-135 / 86-90 mm; Sec. VI-F 0.95; Fig. 2(f) caption | `arch_ablation/horizon4s/horizon4s_errors.json` | `python fetch.py --group t1 && python check_tables.py --only arch_go2` |
| Sec. VI-E stalled share 25-29 % vs 54.2 %, NRD seed pick, flag agreement 0.86 / 0.96 | `arch_ablation/gates/<NRD>/gate_results.json`, `arch_ablation/gates/flag_agreement/*.json`, `arch_ablation/selection_suite/candidates_abl.json`, `nrd/gates/candidate_runs/FRESH-b/gate_results.json` @ ee97b73e | same |
| Table 4 Go2 rows, note c, base policy; Sec. VI-E early ends (40/24 vs 10/13, 75/58 vs 28/22, 39/46, seed 81: 4/1/16/10), no rigid fall | `arch_ablation/selection_suite/{aggregate_ablsel1,rigid_results_ablsel1,candidates_abl}.json`; note c identity: `policy/v2n_s81/deploy/legged_rl_deploy_package/policy.onnx` and `nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt` @ ee97b73e | same |
| Sec. VI-A Go2 sizes and seeds; App. A last checkpoint | `arch_ablation/nrd/<NRD>/{complete,export}.json`, `arch_ablation/nrd/fresh_{a,c,d}/complete.json`, `arch_ablation/gates/<NRD>/gate_results.json`, `nrd/fresh_b/{export/nrd_v3_FRESH-b_loader.pt,complete.json}` @ ee97b73e | same |
| Fig. 2(f) | `arch_ablation/horizon4s/horizon4s_errors.json` | `python fetch.py --group fig-arch_go2 && python figures/arch_go2/fig_architecture_f.py --data data --out fig_architecture_f.pdf` |
| T2: open-loop rollouts of FRESH-b and the 1T seed 62 on the 245 lateral validation windows (bit-identical on an RTX 5090) | `nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt`, `data/lateral_crm_v2_{hip,cuda}/unified_data.npz` @ ee97b73e; `arch_ablation/nrd/go2_1t_s62/`, `arch_ablation/horizon4s/`, `arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz` | `python fetch.py --group t2-arch_go2 && PYTHON=<torch 2.12 CUDA python> bash smoke/arch_go2/run.sh data` (361 MB, about 15 s) |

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
builds named in the records only as `chrono-crm-unknown:5d9b51e0:{c07e343e,87a50932,b98d7bc3}:...`; the Chrono commit is
an open question. Chrono CRM runs are not bit-deterministic (one policy moved 0.197-0.221 across job sets), so a
rerun reproduces the table only within that spread.
