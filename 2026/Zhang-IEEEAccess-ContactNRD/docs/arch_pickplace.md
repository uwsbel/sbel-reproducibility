### Architecture study, pick-and-place (Table 2 row, Table 3 rows, Fig. 2(e), Sec. VI-A/D/F, Appendix A)

Records: Hugging Face dataset `uwsbel/NeDM`, folder `so101_pick_place/arch_ablation/` (revision `ad2172e1`, tag `nrd-access-2026`;
469 MB, README and MANIFEST.sha256 inside), plus the released 3T files of `so101_pick_place/` at revision
`dcb873bc5da3da8ad5abdec6137c77ef46038f43`. Code: `git archive` tarballs of the tips of the study branches `abl/pp-*` (not public on GitHub) in
`so101_pick_place/arch_ablation/code/archives/`. The 1T and 1M of the paper are the models with a trained linear path
(labels `1tlt`, `1mlt`). The folder also holds one-network models without a linear path (`1t`, `1m`) and with a fixed
one (`1tlf`, `1mlf`), and a second training run of the 3T (`3t_control`); the paper does not report them.

| Paper item | Files (repo path @ revision) | Command |
|---|---|---|
| Table 2, pick-and-place, 3T column; caption (the 3T is the policy NRD) | `so101_pick_place/results/nrd/sealed_test.json` @ dcb873bc (model `c1_s62`); the same 3T checkpoint in the two study records below | `python check_tables.py --only arch_pickplace` |
| Table 2, 3M / 1T / 1M columns; Sec. VI-D 3.2, 4.8, 16.1, 20.2 deg and "does not separate"; Sec. I 3.2 and 16.1 deg; Sec. X 3.2, 16.1, 20.2 deg | `so101_pick_place/arch_ablation/results/sealed_test_{stage2,linmap_allsteps_stage2}.json` @ `ad2172e1` | same |
| Sec. VI-A parameters (within 3 %, 2.40-2.53 M, 1T 2.6 %, within 1 %) | same two records (`models.<k>.parameters`) | same |
| Sec. VI-A 3M trunks (two blocks of width 256) | `.../nrd/3m_c1_s62/best.pt` @ `ad2172e1` (tensor shapes only, read without torch) | same |
| Sec. VI-F (3M less accurate than the 3T; 2.8 times after 4 s) | `.../results/sealed_test_stage2.json`, `.../horizon/horizon_errors.json` @ `ad2172e1` | same |
| Table 3, pick-and-place rows 3T, 3M, 1T, 1M; Sec. VI-D 251-253, at most 5, 0-29, 240 and 228, five lifting teachers 26-35 deg, twelve teachers within three tasks, expert 255; Sec. I, Sec. X and abstract (251-253 of 256, at most 5) | `.../eval/chrono/results.json` @ `ad2172e1` (per-task records in `.../eval/{mujoco,chrono}/`) | same |
| Sec. VI-D, second computer (3T and 3M: the same tasks; three of the six one-network teachers one to three tasks more, at most 31); Sec. I, Sec. X and abstract "about 30 at most" (29 in Table 3, 31 on the second computer) | `.../eval/mujoco/{3t,3m,1tlt,1mlt}/tA_<label>_s62_<run>_final_gate2.npz` @ `ad2172e1`; `.../eval/mujoco_second_computer/tA_<label>_s62_<run>_final_gate2.npz` @ revision `pending` (not yet released; per-task records, field `success`); `so101_pick_place/release_manifest.json` @ dcb873bc (SHA-256 of the released 3T run-b teacher `teacher/t0_nC1_s62_b/model_00171.pt`, which the second computer evaluated) | same (`fetch.py --local-root` with a local copy until the release); `python fetch.py --group mujoco2-arch_pickplace` fetches the whole second-computer folder and the 12 records it is compared with |
| Table 3 caption (15 mm and 15 deg); Sec. VI-D: third 1T teacher never lifted the cube, the 3T row uses the policy NRD | `.../eval/own_nrd/own_nrd_success.json` @ `ad2172e1`; `so101_pick_place/nrd/c1_s62/complete.json` @ dcb873bc | same |
| Sec. VI-D 28.5-33.1 and 3.5-5.5 deg | `.../mechanism/metrics.json` @ `ad2172e1` | same |
| Sec. VI-D about 6 mm and 1 mm | `.../mechanism/3m_verify/v8_jump.json` @ `ad2172e1` (inputs `v4_forced_A_*.npz` and the 3T MuJoCo records; `v8_jump.py`, numpy only) | same |
| Appendix A (seven data policies, two in an NRD; selection on validation, no contact/lift/drop terms) | `so101_pick_place/nrd_data/policy_v3/manifest.json` @ dcb873bc; `.../nrd/{3m,1tlt,1mlt}_c1_s62/complete.json` @ `ad2172e1` | same |
| Fig. 2(e) | `.../horizon/horizon_errors.json`, `.../horizon/horizon_errors_linmap_allsteps.json` @ `ad2172e1` | `python fetch.py --group fig-arch_pickplace` then `python figures/arch_pickplace/fig_architecture_e.py --data data` |
| GPU re-run (T2) of the 1T | `so101_pick_place/nrd_test/{unified_data.npz,system.json}` @ dcb873bc; `.../nrd/1tlt_c1_s62/best.pt`, `.../results/sealed_test_linmap_allsteps_stage2.json`, `.../code/archives/NeDM_b780e6044c9d.tar.gz` @ `ad2172e1` | `python fetch.py --group t2-arch_pickplace` then `bash smoke/arch_pickplace/run.sh data` (RTX 5090: 14 s, 2.3 GB) |

Tested MuJoCo / Chrono commands (not scripted here). They are the commands of the study; the MuJoCo command was
rerun on 2026-12-01 for the released 3T teacher (run b) and gave 253 of 256, bit-identical to the stored record, in
about 1 min on 6 CPU workers. Run them from the repository root of the named branch, with `PYTHONPATH=src`, after
`python -I contact_nrd/so101_grasp/fetch_sources.py` (MuJoCo Menagerie files, about 27 MB):

```bash
# MuJoCo, CPU; bit-identical on one computer, not across computers (branch abl/pp-policy f20a081f9 for 3T, 3M; abl/pp-policy-lt 21e7b1b79 for 1tlt, 1mlt)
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

The MuJoCo evaluation gives the same record when it is run again on one computer (the 3T run b above was
bit-identical), but it is not bit-identical across computers. The same twelve evaluations on a second computer gave
the same task outcomes for all six 3T and 3M teachers (256 of 256 tasks each). They changed the counts of three one-network teachers: 1T run b 16 to
17, 1T run c 28 to 31 (four tasks gained, one lost), 1M run a 15 to 16. The second computer used Ubuntu 24.04 with
conda-forge Python 3.12.16, mujoco 3.15.0 and numpy 2.5.5; its records are in
`so101_pick_place/arch_ablation/eval/mujoco_second_computer/`. The records of Table 3 were made with Python 3.12.14,
mujoco 3.15.0 and numpy 2.5.3 (pip) on an AMD Ryzen 7 5800X. Except in the 1T run a, which never lifts the cube, the
trajectories first differ 1.0-1.3 s into an episode. The final position error of the 3T teachers changes by at most
2.3 mm. On another computer, a 1T or 1M teacher can therefore differ from Table 3 by a few tasks. The T1 rows
`pp_sc_*` and `pp_best_one[...]` recompute the task counts of this paragraph from the 24 per-task records. The
first-difference times and the 2.3 mm come from the `q`, `cube` and `end_xy` arrays of the same records and from
`compare.txt`. No T1 row checks them.

The Chrono parameter table is `so101_pick_place/arch_ablation/chrono_world/scene_v2.json` (sha256 a4e8926b...);
`eval/chrono/FREEZE.md` gives the gates and settings (NSC, 0.5 ms step, exact contacts). The Chrono git commit of the
conda build is not recorded.
