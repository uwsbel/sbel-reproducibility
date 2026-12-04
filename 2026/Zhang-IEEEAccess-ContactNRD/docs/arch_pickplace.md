### Architecture study, pick-and-place (Table 2 row, Table 3 rows, Fig. 2(e), Sec. VI-A/D/F, Appendix A)

Records: Hugging Face dataset `uwsbel/NeDM`, folder `so101_pick_place/arch_ablation/` (revision `881735e8`, tag `nrd-access-2026`;
469 MB, README and MANIFEST.sha256 inside), plus the released 3T files of `so101_pick_place/` at revision
`dcb873bc5da3da8ad5abdec6137c77ef46038f43`. Code: `git archive` tarballs of the tips of the study branches `abl/pp-*` (not public on GitHub) in
`so101_pick_place/arch_ablation/code/archives/`. The 1T and 1M of the paper are the models with a trained linear path
(labels `1tlt`, `1mlt`). The folder also holds one-network models without a linear path (`1t`, `1m`) and with a fixed
one (`1tlf`, `1mlf`), and a second training run of the 3T (`3t_control`); the paper does not report them.

| Paper item | Files (repo path @ revision) | Command |
|---|---|---|
| Table 2, pick-and-place, 3T column; caption (the 3T is the policy NRD) | `so101_pick_place/results/nrd/sealed_test.json` @ dcb873bc (model `c1_s62`); the same 3T checkpoint in the two study records below | `python check_tables.py --only arch_pickplace` |
| Table 2, 3M / 1T / 1M columns; Sec. VI-D 3.2, 4.8, 16.1, 20.2 deg and "does not separate"; Sec. I and Sec. X 3.2, 16.1, 20.2 deg | `so101_pick_place/arch_ablation/results/sealed_test_{stage2,linmap_allsteps_stage2}.json` @ `881735e8` | same |
| Sec. VI-A parameters (within 3 %, 2.40-2.53 M, 1T 2.6 %, within 1 %) | same two records (`models.<k>.parameters`) | same |
| Sec. VI-F (3M less accurate than the 3T; 2.8 times after 4 s) | `.../results/sealed_test_stage2.json`, `.../horizon/horizon_errors.json` @ `881735e8` | same |
| Table 3, pick-and-place rows 3T, 3M, 1T, 1M; Sec. VI-D 251-253, at most 5, 0-29, 240 and 228, five lifting teachers 26-35 deg, twelve teachers within three tasks, expert 255; Sec. I, Sec. X and abstract (251-253 of 256, at most 29, at most 5) | `.../eval/chrono/results.json` @ `881735e8` (per-task records in `.../eval/{mujoco,chrono}/`) | same |
| Table 3 caption (15 mm and 15 deg); Sec. VI-D: third 1T teacher never lifted the cube, the 3T row uses the policy NRD | `.../eval/own_nrd/own_nrd_success.json` @ `881735e8`; `so101_pick_place/nrd/c1_s62/complete.json` @ dcb873bc | same |
| Sec. VI-D 28.5-33.1 and 3.5-5.5 deg | `.../mechanism/metrics.json` @ `881735e8` | same |
| Sec. VI-D about 6 mm and 1 mm | `.../mechanism/3m_verify/v8_jump.json` @ `881735e8` (inputs `v4_forced_A_*.npz` and the 3T MuJoCo records; `v8_jump.py`, numpy only) | same |
| Appendix A (seven data policies, two in an NRD; selection on validation, no contact/lift/drop terms) | `so101_pick_place/nrd_data/policy_v3/manifest.json` @ dcb873bc; `.../nrd/{3m,1tlt,1mlt}_c1_s62/complete.json` @ `881735e8` | same |
| Fig. 2(e) | `.../horizon/horizon_errors.json`, `.../horizon/horizon_errors_linmap_allsteps.json` @ `881735e8` | `python fetch.py --group fig-arch_pickplace` then `python figures/arch_pickplace/fig_architecture_e.py --data data` |
| GPU re-run (T2) of the 1T | `so101_pick_place/nrd_test/{unified_data.npz,system.json}` @ dcb873bc; `.../nrd/1tlt_c1_s62/best.pt`, `.../results/sealed_test_linmap_allsteps_stage2.json`, `.../code/archives/NeDM_b780e6044c9d.tar.gz` @ `881735e8` | `python fetch.py --group t2-arch_pickplace` then `bash smoke/arch_pickplace/run.sh data` (RTX 5090: 14 s, 2.3 GB) |

Tested MuJoCo / Chrono commands (not scripted here). They are the commands of the study; the MuJoCo command was
rerun on 2026-12-01 for the released 3T teacher (run b) and gave 253 of 256, bit-identical to the stored record, in
about 1 min on 6 CPU workers. Run them from the repository root of the named branch, with `PYTHONPATH=src`, after
`python -I contact_nrd/so101_grasp/fetch_sources.py` (MuJoCo Menagerie files, about 27 MB):

```bash
# MuJoCo, CPU, deterministic (branch abl/pp-policy f20a081f9 for 3T, 3M; abl/pp-policy-lt 21e7b1b79 for 1tlt, 1mlt)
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
