### Dynamics of the ball, pool, push-T and G1 systems (Table 1 rows; Sec. IV-A, IV-B, V)

| Paper item | Files (uwsbel/NeDM path @ revision) | Command |
|---|---|---|
| Table 1, ball / pool / push-T / G1 rows (simulator, physics step, states, pairs, actions, episode counts, new test seeds) | contact_nrd/release_manifest.json @ cba82611; contact_nrd/{bouncing_ball,pool,so101_push_t}/test/system.json @ d68fa3c4; contact_nrd/g1_locomotion/test/system.json @ cba82611; so101_push_rl/release_manifest.json and so101_push_rl/results/test_M6_C1f_D2f/summary.json @ 5ea250d5 | `python fetch.py --group t1` then `python check_tables.py --only dynamics` |
| Sec. IV-A scene numbers and state sizes per body kind; Sec. IV-B G1 windows | the system.json files above; contact_nrd/release_manifest.json @ cba82611 | same |
| Sec. V opening (two NRDs per system, trained with different seeds); Sec. V-A; Sec. V-B (incl. 181 / 819, 44-55 mm near miss) | contact_nrd/{bouncing_ball,pool,so101_push_t}/results/test_seed61_seed62.json @ 881735e8; contact_nrd/so101_push_t/test/unified_data.npz @ d68fa3c4 (episode types) | same |
| Sec. V-B policy NRD 0.44 / 2.35 mm; 144,112 episodes | contact_nrd/arch_ablation/so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json @ 3d6517d8; so101_push_rl/release_manifest.json @ 5ea250d5 | same |
| Sec. V-C, G1 paragraph | contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json @ cba82611 | same |
| T2 re-run of the Sec. V-A, V-B values (ball, pool, push-T, policy NRD) | contact_nrd/{case}/test/{system.json,unified_data.npz}, contact_nrd/{case}/models/seed6{1,2}.pt @ d68fa3c4; so101_push_rl/nrd/rot_sc8_s61/best.pt @ 5ea250d5; reference records above (1.25 GB) | `python fetch.py --group t2-dynamics --data DATA`; `PY=python smoke/dynamics/run.sh DATA` (GPU, about 2 min) |
| T2 re-run of the Sec. V-C G1 values | contact_nrd/g1_locomotion/test/{system.json,unified_data.npz}, models/seed6{1,2}.pt, results/sealed_test_seed61_seed62.json @ cba82611 (2.08 GB more) | `python fetch.py --group t2-dynamics --group t2-dynamics-g1 --data DATA`; `smoke/dynamics/run.sh --with-g1 DATA` (about 5 min) |

The paper gives each value of Sec. V as a range over the two NRDs of a system and does not name them; the checks
and records name them by their released files `seed61.pt` and `seed62.pt`. The 3T column of Table 2
(tab:architecture) is checked in `arch_justin`: for the ball and pool it shows `seed61.pt`, for push-T the policy
NRD (`so101_push_rl/nrd/rot_sc8_s61`). The pick-and-place and Go2 paragraphs of Sec. V-C are checked in `pickplace`
and `go2`.

Code: NeDM `main` at facaeb67352833d0176c7e1b2d3b6bd1d9a854dc, `src/nedm/contact_nrd/test.py`; the single test
command of one case is

```
PYTHONPATH=src python -m nedm.contact_nrd.test --data contact_nrd/<case>/test \
    --model seed61=contact_nrd/<case>/models/seed61.pt seed62=contact_nrd/<case>/models/seed62.pt \
    --output test_seed61_seed62.json
```

No MuJoCo or Chrono run is part of this module (the NRD test is a pure torch rollout on recorded test episodes).
