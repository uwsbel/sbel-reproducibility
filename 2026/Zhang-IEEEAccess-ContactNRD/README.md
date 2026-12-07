# Contact-aware neural reduced dynamics: reproducibility checks

This folder holds the checks behind the tables and figures of the paper

> H. Zhang et al., *Contact-Aware Neural Reduced Dynamics for Robot Policy Learning*, submitted to IEEE Access, 2026.

The paper trains neural reduced dynamics (NRD) models of six contact-rich systems (a bouncing ball, two pool balls,
an SO101 arm that pushes a T, a Unitree G1 humanoid that walks, an SO101 arm that picks and places a cube, and a
Unitree Go2 on sand), trains policies inside them, and tests the policies in the source simulator and on two robots.

The data, models, policies and records are too large for this repository. They are on Hugging Face and GitHub, at
pinned revisions. This folder lists each file with its SHA-256, downloads only the files that a check needs, and
recomputes the printed values from them.

## Where the material is

| What | Where |
|---|---|
| Data sets, NRD checkpoints, policy checkpoints, evaluation records, robot records | Hugging Face dataset [`uwsbel/NeDM`](https://huggingface.co/datasets/uwsbel/NeDM). Files released for this paper are at tag `nrd-access-2026` (commit `ad2172e1c264f0549f1d5a3099bb1081bdba9018`). Earlier study releases keep their own pins (below). |
| Training and evaluation code | GitHub [`uwsbel/NeDM`](https://github.com/uwsbel/NeDM), tag `nrd-access-2026` (= `main` at `facaeb67352833d0176c7e1b2d3b6bd1d9a854dc`); tag `nrd-access-2026-pusht-eval` (`0e1e2c5674f6993c02767d51f5b443111b2814e8`, push-T Chrono evaluation); tag `nrd-access-2026-pickplace-study` (`3599103704032ba67cb2736ff0aee501f2e537b9`, Discussion E1-E4 code) |
| Code that is not on GitHub | as `git archive` tarballs on Hugging Face: pick-and-place overlay `so101_pick_place/code/source.tar.gz`; Go2 study `go2_sand_finetune/code/`; architecture studies `so101_pick_place/arch_ablation/code/`, `go2_sand_finetune/arch_ablation/code/` |
| Go2 robot policies (ONNX) | GitHub [`harryzhang1018/legged_rl_deploy`](https://github.com/harryzhang1018/legged_rl_deploy) at `4797c1b0fc984467056cb2328fc12adcce55bca7`; the released Go2 policy of the paper is `nrd_finetune_lateral_arch3t_seed81` (ONNX `3aea21c1`, the 3T policy of the architecture study) |
| File list with SHA-256 and revision | `files/*.json` in this folder (449 files; 21 released records that no check reads are in no group, and only `--group all` fetches them; group `media-go2` holds the six Go2 robot videos, group `mujoco2-arch_pickplace` the MuJoCo evaluation of the pick-and-place teachers on a second computer and the 12 records it is compared with) |

Pinned revisions of the Hugging Face files:

| Hugging Face folder | Revision |
|---|---|
| `contact_nrd/` (ball, pool, push-T data, models) | `d68fa3c4d91539bc6a079f4b2f3ff5c27d825101` |
| `contact_nrd/g1_locomotion/`, `g1_footstep_rl/` | `cba82611210e401dc0155cb78fcf456a385ecef4` |
| `so101_push_rl/` | `5ea250d5b0c1bc5091778df17af3483ff010e508` |
| `so101_pick_place/` | `dcb873bc5da3da8ad5abdec6137c77ef46038f43` (code overlay `6039542eea5eb96bd925f64dcdaf94d647d5d67c`) |
| `go2_sand_finetune/` | `ee97b73e395e690659a50b45db8a32bda97a9575` |
| `contact_nrd/arch_ablation/` (3M, 1T, 1M models of ball, pool, push-T, G1) | `3d6517d81d96cd3945de9c34eac42c5681a462c1` |
| New for this paper: `contact_nrd/{bouncing_ball,pool,so101_push_t}/results/`, `contact_nrd/arch_rescore/`, `g1_footstep_rl/results/test/`, `go2_sand_finetune/arch_ablation/` (with `heldout_suite/`, the held-out Chrono suite of the released Go2 policy, and `deploy_rigid/`), `go2_sand_finetune/robot_20261124/`, `go2_sand_finetune/robot_rigid/`, `so101_pick_place/arch_ablation/` (with `eval/mujoco_second_computer/`, the MuJoCo evaluation of the twelve pick-and-place teachers on a second computer), `so101_pick_place/discussion/` | `ad2172e1c264f0549f1d5a3099bb1081bdba9018` (tag `nrd-access-2026`) |

Each new folder on Hugging Face has a `README.md` (what each file is, how it was made) and a `MANIFEST.sha256`.

## Three levels of checks

| Level | What it does | Needs | Size, time |
|---|---|---|---|
| T0 | `fetch.py` downloads the pinned files and checks the SHA-256 of each | Python, `huggingface_hub` | as below |
| T1 | `check_tables.py` recomputes 1,116 printed values of the paper from the released records and prints PASS or FAIL. No simulation. | Python, numpy | 312 files, 0.79 GB; about 1 min after the download |
| T2 | `smoke/<part>/run.sh` runs the test of released NRDs again on a GPU and compares every number with the stored record | NVIDIA GPU, torch with CUDA | 0.08 to 3.3 GB and 15 s to 5 min per part |

Policy runs in MuJoCo and Chrono are not scripted here. `docs/<part>.md` gives the exact commands that were tested,
with their run times and how close a rerun came.

### Quick start (T0 + T1)

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py --group t1          # 312 files, 0.79 GB, into ./data
python check_tables.py              # ends with "1116 of 1116 values match" and PASS
```

`python fetch.py --list` lists all groups and their sizes. `--fragment <part>` restricts a download to the files of
one part, `--local-root DIR` uses a local copy of the release, and `--verify-only` checks files already present.
`python check_tables.py --only <part>` runs one part; `--failures` prints only differing values. A printed value
matches when the recomputed value differs from it by at most half a unit of its last printed digit; counts and labels
must be equal.

### GPU smoke tests (T2)

| Part | What runs | Download | Time on an RTX 5090 | Result there |
|---|---|---|---|---|
| `smoke/dynamics` | open-loop test of the released ball, pool and push-T NRDs (both seeds) and of the push-T policy NRD; `--with-g1` adds G1 | 1.25 GB (+2.08 GB for G1) | about 2 min (5 min with G1) | bit-identical to the records |
| `smoke/pickplace` | open-loop test of the released base NRD and policy NRD on 3,050 episodes | 0.38 GB | about 70 s | bit-identical |
| `smoke/go2` | acceptance gate of the released Go2 NRD with the base policy in the loop (262 windows) | 0.08 GB | about 25 s | bit-identical |
| `smoke/arch_pickplace` | open-loop test (3,050 episodes) of the pick-and-place one-Transformer NRD (architecture study) | 0.38 GB | about 15 s | bit-identical |
| `smoke/arch_go2` | 4 s open-loop rollouts of the Go2 3T and 1T NRDs on 245 lateral windows | 0.36 GB | about 15 s | bit-identical |

```bash
python fetch.py --group t2-pickplace
PYTHON=/path/to/python-with-torch bash smoke/pickplace/run.sh data
```

Each `smoke/<part>/README.md` gives the commit of the code that the script fetches, the environment (tested: Python
3.12, torch 2.12.0+cu130, numpy 2.4) and the tolerance. Other GPUs and torch versions can change the last bits; the
comparison then reports the largest relative difference.

## Paper items and parts

| Paper item | Part (`checks/`, `docs/`, `smoke/`) |
|---|---|
| Table 1 (study cases) | `dynamics`, `pickplace`, `go2`, `policies` |
| Sec. V (open-loop errors on the test episodes) | `dynamics` (ball, pool, push-T, G1), `pickplace` (pick-and-place), `go2` (Go2) |
| Table 2 and Fig. 2 (architecture study), Sec. VI, Appendix A | `arch_justin` (ball, pool, push-T, G1), `arch_pickplace`, `arch_go2` |
| Table 3 (policies of the architecture variants) | `arch_pickplace`, `arch_go2`; robot rows: `go2` |
| Tables 4 and 5, Sec. VII (push-T and G1 policies) | `policies` |
| Table 6, Fig. 3, Sec. VIII-A, Appendix B-A (pick-and-place) | `pickplace` |
| Table 7, Figs. 4(b) and 5, Sec. VIII-B, Appendix B-B and B-C (Go2) | `go2` |
| Table 8 and Sec. IX (compute, E1-E3) | `discussion` |

Plot scripts for Figs. 2, 3, 4(b) and 5 are in `figures/<part>/` (they need matplotlib; Fig. 3 also pillow). The
commands are in `docs/<part>.md`.

## Simulators

| Results | Simulator |
|---|---|
| Ball, pool, push-T data; push-T policy test (Table 4) | PyChrono 10.0.0 (conda channel `projectchrono`) |
| Pick-and-place Chrono column of Table 3 | PyChrono 10.0.0, conda build `py312h98ab86c_1187` (the Chrono git commit of the build is not recorded) |
| Go2 held-out Chrono CRM suite (Table 7) | Chrono built for AMD HIP from github.com/harryzhang1018/chrono `f54254fa9f81cfe00f4f9581607d0c11594d2cbd` (FSI, VEHICLE, ROBOT_MODELS, PARSERS, PYTHON); the binary is not archived |
| Go2 Chrono selection suite (Table 3) | the same AMD HIP Chrono build as the held-out suite (same job script); the records name it only as `chrono-crm-unknown:5d9b51e0:<digest>`, where the last digest changes with the soil |
| G1 data and policy tests; pick-and-place data and MuJoCo columns | MuJoCo 3.15 |
| Go2 rigid-ground data and checks; E1, E2 | MuJoCo Warp 3.15.0 |

Chrono contact results are not bit-identical across machines and builds. A rerun of a Chrono column matches the paper
only within the spread stated in `docs/<part>.md`. The CPU MuJoCo evaluation of the pick-and-place teachers gives the
same records when it is run again on one computer. It does not give the same records on a different computer. On a
second computer, the 3T and 3M teachers solved the same tasks, and three one-network teachers solved one to three tasks
more (`docs/arch_pickplace.md`).

## Limits

- The 3M, 1T and 1M models of the ball, pool, push-T and G1 systems were trained and scored with NRDLab, a code base
  that is not public. T1 checks their rows from the released score and error-against-time files; there is no GPU
  rerun of these models.
- The cross-machine check of 28 push-T episodes (docs/policies.md) is a note of the study, not a released record.
- Fig. 1 and the images in Figs. 4(a) and 4(c) are illustrations; they are not regenerated here.
- The cube and plate positions of the pick-and-place robot test (`stress_episodes.json`) were estimated from images
  and joint readings; the estimation script is not released.
- Some released records keep the absolute paths and host names of the machines on which they were made.
- `docs/<part>.md` lists further limits of each part.

## Files in this folder

| Path | Content |
|---|---|
| `fetch.py` | T0: download and SHA-256 check |
| `check_tables.py`, `checks/` | T1: one module per part; `checks/common.py` holds the comparison rule |
| `files/` | one file list per part (repository, revision, path, SHA-256, size, groups) |
| `smoke/` | T2: one folder per part (`run.sh`, `compare.py`, `README.md`) |
| `figures/` | plot scripts |
| `docs/` | for each part: paper item, files, command, tested simulator commands |

## Citation

```bibtex
@misc{ZhangContactNRDmetadata,
  author       = {Zhang, Harry and Negrut, Dan},
  title        = {{Contact-Aware Neural Reduced Dynamics: Public Metadata}},
  note         = {Simulation-Based Engineering Laboratory, University of Wisconsin-Madison},
  year         = {2026},
  howpublished = {\url{https://github.com/uwsbel/sbel-reproducibility/tree/master/2026/Zhang-IEEEAccess-ContactNRD}}
}
```

Code and scripts in this folder: BSD-3-Clause (see the repository `LICENSE`).
