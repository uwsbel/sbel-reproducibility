### SO101 pick-and-place (Table 6, Fig. 3, Sec. VIII-A, Appendix B-A, pick-and-place row of Table 1, Sec. V-C)

All records are public:

- HF dataset `uwsbel/NeDM`, folder `so101_pick_place/`, data revision `dcb873bc5da3da8ad5abdec6137c77ef46038f43`.
  Use this revision, not `main`: `README.md` changed after it, so the 503-file manifest does not match `main`.
- Code overlay `so101_pick_place/code/source.tar.gz` at revision `6039542eea5eb96bd925f64dcdaf94d647d5d67c`. Apply
  it over the NeDM commit `dacc64968c006340393f60e7f1e15a2b65fc4aa7` (GitHub `uwsbel/NeDM`, branch `main`).

`files/pickplace.json` lists each file with its SHA-256.

| Paper item | Files (`so101_pick_place/` @ `dcb873bc` unless noted) | Command |
|---|---|---|
| Table 6 (tab:pickplace); Sec. VIII-A Outcome, Robot test, Results and Selection text; Fig. 3 (c) counts and caption (112 px); "36 of 50" in the abstract, Sec. I and Sec. X | `results/robot/results.json`, `results/robot/stress_episodes.json`, `robot/logs/eval_20261027_{145520,150916,151136,151953,153045,153943}/session.json` | `python check_tables.py --only pickplace` (T1) |
| Appendix B-A (app:sel-arm) | `results/robot/results.json`, `results/sim_checks/{v12_tb10_s1210_it1000.json, LAB_PICK_RULE_v13.md, LAB_PLAN_v13.md}`, `code/source.tar.gz` @ `6039542e` (online config of the student) | T1 |
| Sec. VIII-A training chain (37,500; 12 families; 10,000; 26,763; 19,231; 7 policies; 2.5 s; 98°; 10 mm; 224 px; 2 × ResNet18; chunk 10, 5 executed; 2 teleoperation recordings) | `nrd_data/{production_plus/{manifest,production_manifest,extra_manifest},noisy_v1/manifest,expert_v2/manifest,policy_v3/manifest}.json`, `code/source.tar.gz` @ `6039542e` (configs), `release_manifest.json` | T1 |
| Table 1 (tab:cases), pick-and-place row; Sec. IV-A pick-and-place paragraph; Sec. IV-B (test count, four-state history, windows every 0.5 s for 1 s) | the manifests above, `nrd_test/{manifest,system}.json`, `nrd/{c0_s62,c1_s62}/run_config.json`, `results/nrd/sealed_test.json` | T1 |
| Sec. V-C, pick-and-place paragraph (2,000 episodes, 7 families; 1 s windows median 0.16 / 0.22 mm and p95 3.48 / 4.13 mm; whole 4 s median 1.20 / 1.37 mm) | `results/nrd/sealed_test.json` (whole 4 s values recomputed from `per_episode`; 1 s windows from the stored summary), `nrd_test/system.json` | T1 |
| The same values, rerun on the GPU | `nrd_test/{unified_data.npz,system.json}`, `nrd/c0_s62/best.pt`, `nrd/c1_s62/best.pt`, `results/nrd/sealed_test.json`, `code/source.tar.gz` @ `6039542e` | `python fetch.py --group t2-pickplace` (381 MB); `PYTHON=<env with torch> bash smoke/pickplace/run.sh data` (T2; NVIDIA GPU with about 3 GB free; 66 to 73 s on an RTX 5090; bit-identical there) |
| Fig. 3 (whole figure) | `results/robot/results.json` + `robot/logs/eval_20261027_145520/ep_02`, `eval_20261027_145520/ep_05`, `eval_20261027_153045/ep_04`, `eval_20261027_153943/ep_04` (`episode_live.npz` each) | `python fetch.py --group fig-pickplace` (36.5 MB); `python figures/pickplace/fig_pickplace.py --data data --out out` (needs matplotlib and pillow; `--panel c` needs only `results.json`) |

Limits:

- The cube and plate positions and the plate side of the 50 stress trials were estimated from images and joint
  readings by a script that is not released. The placement and failure labels are the operator's.
- "Cubes close to the base" (Sec. VIII-A Results) has no threshold in the paper. The check splits the cubes at 190 mm
  from the base axis (1 of 7 placed within it, 35 of 43 farther); any split between 188.8 and 191.2 mm gives the same
  groups.
- The value "24,576 NRD episodes" can be checked only from `teacher/t1_expert_data/*.npz` (833 MB, 3 × 8,192
  episodes):

  ```python
  import numpy as np
  print(sum(len(np.load(f"so101_pick_place/teacher/t1_expert_data/{n}.npz", mmap_mode="r")["end"])
            for n in ("e0_n1", "e1_n2", "e2_n15")))
  ```

- Rebuild of the robot tables from the raw logs (not run here):

  ```bash
  python scripts/so101_pick_place/download.py --groups robot,results        # about 1.17 GB
  python scripts/so101_pick_place/robot/build_results.py --logs artifacts/so101_pick_place/robot/logs \
    --stress artifacts/so101_pick_place/results/robot/stress_episodes.json --out <DIR>
  ```

  Both scripts are in the code overlay. The release's own smoke record says the rebuilt `results.json` is equal to the
  released one, except for the source paths it names, with 36/50 stress placements. That script only copies the
  positions from `stress_episodes.json`.

**MuJoCo and hardware runs** are not scripted here. They need a NeDM checkout at `dacc6496` with the overlay, the
artifacts from `scripts/so101_pick_place/download.py --groups student,teacher,nrd,rl_inputs,results`, and the MuJoCo
Menagerie SO101 files from `python contact_nrd/so101_grasp/fetch_sources.py` (pinned Menagerie commit
`0059d4335f8156206f63a35662313385f7ad6d74`). The environment needs torch, mujoco 3.15.0, warp-lang 1.13.0 and
newton 1.2.0.

- Appendix B-A, "3.5% on the nominal simulated table" (gate G1). This evaluates the released student in CPU MuJoCo with
  Newton ray-traced images. It needs an NVIDIA GPU and 8 CPU workers, and takes about 2.4 min per set on an RTX 5090.
  The command was tested on 2026-12-01:

  ```bash
  NEDM_SO101_DYN='' PYTHONPATH=src python -B scripts/so101_pick_place/check/check_eval.py eval \
    --student artifacts/so101_pick_place/student/s5_v12_tb10_s1210/it_01000.pt --tag g1_dev100_tb10 --arm own \
    --tasks artifacts/so101_pick_place/rl_inputs/tasks/dev100.npz --plane sim --horizon 1500 --hold-cap-s 20 \
    --roll-hi-deg 98 --workers 8 --out g1_dev100.npz
  # the same with rl_inputs/tasks/home_dev100.npz (tag g1_homedev100_tb10)
  ```

  The result was 4/100 on dev100 and 2/100 on home_dev100. The stored values are 4 and 3 (mean 3.5%), from a run on
  AMD. The rerun mean is 3.0%, so the result agrees to within one task per set.
  - The wrapper `ONLY=g1_dev100,g1_homedev100 WORKERS=8 bash scripts/so101_pick_place/check/run_gates.sh run
    v12_tb10_s1210_it1000 artifacts/so101_pick_place/student/s5_v12_tb10_s1210/it_01000.pt <root>` runs the same
    evaluations; it was not tested.
  - The "94 places" G3 check (`ONLY=g3_p3`) was not rerun.
- Real arm (Table 6). Use the released robot bundle `bundle/so101_hw_v13_tb10.tar.gz`, not a bundle
  rebuilt from the overlay: a rebuild differs from it in 14 code files. On the robot computer, run
  `cd so101_hw_v13_tb10 && ./robot_test.sh eval 4`, which runs one 4-episode round. The bundle's `robot_test.sh` and
  `MANIFEST.txt` describe the setup.
