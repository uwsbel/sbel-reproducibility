### Architecture study, pick-and-place (Table 3 row, Table 4 rows, Fig. 2(e), Sec. VI-A/D/F, Appendix A)

Records: Hugging Face dataset `uwsbel/NeDM`, folder `so101_pick_place/arch_ablation/` (revision `8eaa4e05`, tag `nrd-access-2026`;
469 MB, README and MANIFEST.sha256 inside), plus the released 3T files of `so101_pick_place/` at revision
`dcb873bc5da3da8ad5abdec6137c77ef46038f43`. Code: `git archive` tarballs of the tips of the study branches `abl/pp-*` (not public on GitHub) in
`so101_pick_place/arch_ablation/code/archives/`.

| Paper item | Files (repo path @ revision) | Command |
|---|---|---|
| Table 3, pick-and-place, 3T column | `so101_pick_place/results/nrd/sealed_test.json` @ dcb873bc (model `c1_s62`) | `python check_tables.py --only arch_pickplace` |
| Table 3, 3M / 1T / 1M columns; Sec. VI-D 6,315 windows, 3.2-20.2 deg, 12.7-22.4 deg | `so101_pick_place/arch_ablation/results/sealed_test_{stage2,linmap_stage2,linmap_allsteps_stage2}.json` @ `8eaa4e05` | same |
| Sec. VI-A parameters (2.6 %, within 1 %) | same three records (`models.<k>.parameters`) | same |
| Sec. VI-F 3.3, 2.9, 2.8 times | `.../results/sealed_test_stage2.json`, `.../results/sealed_test_3t_control.summary.json`, `.../horizon/horizon_errors.json` @ `8eaa4e05` | same |
| Table 4, pick-and-place rows 3T, 3M, 1T, 1M (trained path) | `.../eval/chrono/results.json` @ `8eaa4e05` (per-task records in `.../eval/{mujoco,chrono}/`) | same |
| Table 4, 1M without linear path; Sec. VI-D 31-33, 35-47, 167-208, 172-209, no lift | `.../eval/own_nrd/own_nrd_success.json` @ `8eaa4e05` | same |
| Sec. VI-D 7.5-9.6 deg | `.../eval/own_nrd/episodes/mj__1m_{a,b,c}.npz` @ `8eaa4e05` | same |
| Sec. VI-D 26-35 deg, within three tasks, 250-252, expert 255 | `.../eval/chrono/results.json` @ `8eaa4e05` | same |
| Sec. VI-D 28.5-33.1, 3.5-5.5, 17.8 deg | `.../mechanism/metrics.json` @ `8eaa4e05` | same |
| Sec. VI-D about 6 mm and 1 mm | `.../mechanism/3m_verify/v8_jump.json` @ `8eaa4e05` (inputs `v4_forced_A_*.npz` and the 3T MuJoCo records; `v8_jump.py`, numpy only) | same |
| Appendix A (seven data policies, two in an NRD; selection on validation, no contact/lift/drop terms) | `so101_pick_place/nrd_data/policy_v3/manifest.json` @ dcb873bc; `.../nrd/{3m,1tlt,1mlt}_c1_s62/complete.json` @ `8eaa4e05` | same |
| Fig. 2(e) | `.../horizon/horizon_errors.json`, `.../horizon/horizon_errors_linmap_allsteps.json` @ `8eaa4e05` | `python fetch.py --group fig-arch_pickplace` then `python figures/arch_pickplace/fig_architecture_e.py --data data` |
| GPU re-run (T2) of the 1T | `so101_pick_place/nrd_test/{unified_data.npz,system.json}` @ dcb873bc; `.../nrd/1tlt_c1_s62/best.pt`, `.../results/sealed_test_linmap_allsteps_stage2.json`, `.../code/archives/NeDM_b780e6044c9d.tar.gz` @ `8eaa4e05` | `python fetch.py --group t2-arch_pickplace` then `bash smoke/arch_pickplace/run.sh data` (RTX 5090: 14 s, 2.3 GB) |

Tested MuJoCo / Chrono commands (not scripted here). They are the commands of the study; the MuJoCo command was
rerun on 2026-12-01 for the released 3T teacher (run b) and gave 253 of 256, bit-identical to the stored record, in
about 1 min on 6 CPU workers. Run them from the repository root of the named branch, with `PYTHONPATH=src`, after
`python -I contact_nrd/so101_grasp/fetch_sources.py` (MuJoCo Menagerie files, about 27 MB):

```bash
# MuJoCo, CPU, deterministic (branch abl/pp-policy f20a081f9 for 3T, 3M, 1M; abl/pp-policy-lt 21e7b1b79 for 1tlt, 1mlt)
python -P scripts/so101_policy/eval_policy.py run --policy <teacher>/tA_<label>_s62_<run>_model_00171.pt \
  --tasks so101_pick_place/arch_ablation/tasks/tasks_gate2.npz --n 256 --world mujoco --workers 6 \
  --mj-python <python of a MuJoCo 3.15.0 env> --out tA_<label>_s62_<run>_final_gate2.npz

# Chrono, CPU (branch abl/pp-chrono-eval, freeze commit fb20345b5a8b69fb01ba3a408839114e6aa8fe8a; about 43 min per teacher)
python -P scripts/so101_policy/eval_policy.py run --policy <teacher>.pt \
  --tasks so101_pick_place/arch_ablation/tasks/tasks_gate2.npz --n 256 --world chrono --workers 8 \
  --chrono-python <python of PyChrono 10.0.0, conda build py312h98ab86c_1187> --out tA_<label>_s62_<run>_chrono_gate2.npz
python -P scripts/so101_policy/eval_policy.py report --runs tA_<label>_s62_<run>_chrono_gate2.npz \
  --ref tA_<label>_s62_<run>_final_gate2.npz --out report.json --md report.md

# Own NRD, GPU (code: git archive of abl/pp-policy-lin 1685772c3, or abl/pp-policy-lt 21e7b1b79 for 1tlt / 1mlt)
python -P so101_pick_place/arch_ablation/eval/own_nrd/d1_closed.py --wt <extracted code archive> \
  --policy <teacher>.pt --ckpt <NRD best.pt of the same label; 3T: so101_pick_place/nrd/c1_s62/original/best.pt> --out out.npz
```

The Chrono parameter table is `so101_pick_place/arch_ablation/chrono_world/scene_v2.json` (sha256 a4e8926b...);
`eval/chrono/FREEZE.md` gives the gates and settings (NSC, 0.5 ms step, exact contacts). The Chrono git commit of the
conda build is not recorded.
