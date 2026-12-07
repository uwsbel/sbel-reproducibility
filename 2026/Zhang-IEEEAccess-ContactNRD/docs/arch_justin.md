### Architecture study: ball, pool, push-T, G1 (Table 2, Fig. 2 (a)-(d), Sec. VI, Appendix A)

Records (Hugging Face dataset `uwsbel/NeDM`):

| Paper item | Files (repo path @ revision) |
|---|---|
| Table 2 ball, pool, push-T rows (median / p95, rest rows); Fig. 2 (a)-(c); Sec. VI-B, VI-C, VI-F | `contact_nrd/arch_ablation/{bouncing_ball,pool,so101_push_t}/horizon_errors.json` @ `3d6517d81d96cd3945de9c34eac42c5681a462c1` |
| Table 2 G1 1 s p95 row; Sec. VI-E | `contact_nrd/arch_ablation/g1_locomotion/test_scores_g1_locomotion_{3m,1t,1m}_s61.json`, `.../other_results/test_scores_g1_locomotion_3t_s61.json` @ `3d6517d8` |
| Sec. VI-A matching (2.40-2.53 M, within 1%), 150,000 updates and stages, seeds (3T two in ball, pool, G1; the push-T 3T one model: `runs` of the `horizon_errors.json` files), 3M two blocks of width 256, 1T six layers; Table 2 note a marks; Appendix A push-T validation (1T, 1M, 3M) and G1 validation order | `contact_nrd/arch_ablation/<case>/runs/<case>_{3m,1t,1m}_s61/{cfg.yaml,metrics.jsonl}`, `.../runs/<case>_{1t,1m}_s61/manifest.json`, `contact_nrd/arch_ablation/<case>/checkpoints/<case>_{3m,1t}_s61.pt`, `contact_nrd/arch_ablation/g1_locomotion/horizon_errors.json` @ `3d6517d8`; `contact_nrd/g1_locomotion/models/seed61_training/{complete.json,run_config.json}` @ `cba82611210e401dc0155cb78fcf456a385ecef4` |
| Appendix A push-T 3T (144,112 training episodes; validation 37.7 / 1.53 mm on 2,500) | `so101_push_rl/nrd/rot_sc8_s61/{run_config.json,best.pt}` @ `5ea250d5b0c1bc5091778df17af3483ff010e508` |
| Fig. 2 (c): half of all test episodes have had the arm-T contact at 1.54 s | `contact_nrd/so101_push_t/test/{unified_data.npz,system.json}` @ `d68fa3c4` (contact labels of the test set) |
| Table 2 pool side-share row and note b; Sec. VI-B shares and shifts | `contact_nrd/arch_rescore/ballpool/out/pool_rollouts_local.npz` @ `ad2172e1` (tag `nrd-access-2026`) |
| Table 2 G1 whole-episode row; Fig. 2 (d); Sec. VI-E (1T below the 3T from 0.2 s on, ratios); Sec. VI-F (3M less accurate on G1) | `contact_nrd/arch_rescore/pusht_g1/out/horizon_g1.npz` @ `ad2172e1` (tag `nrd-access-2026`) |

The abstract, Sec. I and Sec. X repeat pool values of Sec. VI (83-84%, 50%, 0.0004 mm; Sec. I also 4,800 shots and
0.04-0.18 mm); the checks compare each of them with the same records.

Commands:

    python fetch.py --fragment arch_justin --group t1          # 57 files, 292.8 MB
    python check_tables.py --only arch_justin                  # 155 values, about 1 s
    python figures/arch_justin/plot_fig2_ad.py --data data --out fig2_ad.pdf    # needs matplotlib

The models of the table columns are released; the checks read only the tensor shapes of the 3M and 1T
(no torch). 3M, 1T, 1M in `contact_nrd/arch_ablation/<case>/checkpoints/` @ `3d6517d8`; 3T in `contact_nrd/<case>/models/seed6{1,2}.pt`
(@ `d68fa3c4d91539bc6a079f4b2f3ff5c27d825101`, G1 @ `cba82611`) and `so101_push_rl/nrd/rot_sc8_s61/best.pt`
(@ `5ea250d5`). Rescoring them, and the drivers in `contact_nrd/arch_rescore/`, need the NeDM scripts of commit
`a8d0924dd78673deec4b65e5e733a4e7c682c931` and NRDLab commit `c64aa8648a12ef3736e85166c66001c2ce178e06`,
which is private; this folder therefore has no GPU re-run for these systems. No MuJoCo or Chrono run is used
in this part.

Not checked here: "causal" and "eight heads" of the 1T (Sec. VI-A). The released checkpoints do not
record the head count, and it cannot be read from the tensor shapes; the model block of the released `cfg.yaml` (heads 4,
layers 4, width 128) holds template values that do not describe the trained 1T. The six layers are checked from the
checkpoint shapes.
