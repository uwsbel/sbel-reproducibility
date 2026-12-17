# Ablation: what each part of the pipeline adds on PhyWorldBench

Three arms, 40 PhyWorldBench tasks, one run per arm and task, each video scored four times by
gpt-4o-mini. Everything here is reproduced by `reproduce.sh`.

| File | What it does |
|---|---|
| `tasks.csv` | the 40 tasks, their tier and the evidence that placed them |
| `ablation.py` | the three arms, the batch, and the export of the delivered videos |
| `pwb.py` | the PhyWorldBench interface: standards, judge prompt, frames, metrics |
| `evaluate.py` | one scoring of every video, and the report over the scorings |
| `reproduce.sh` | the whole ablation, from the runs to the report |

## Tasks

40 tasks of the PWB160 set in three tiers. A tier is defined by which part of the pipeline
should matter, not by the PhyWorldBench category; the evidence for each task is in `tasks.csv`.

| Tier | Tasks | What it holds |
|---|---:|---|
| easy | 10 | One subject: uniform or kinematic motion, a single bounce, a static shadow. The Gemini baseline passed and the pipeline was accepted on its first iteration. |
| medium | 15 | Rigid bodies and joints with collisions, several stages, friction decay, or standards that compare (faster, gradually, than). |
| hard | 15 | Solver knowledge: SPH liquids, FEA elasticity and fracture, vehicles. The pipeline had been accepted on each in PWB160, so each is achievable. |

Left out: tasks whose standards contradict themselves (041, 069, 221, 261, 274), the four marked
"boundary, unproven", and the tasks every PWB160 run failed (107, 179, 200).

Each request is the PhyWorldBench Physics prompt (`NNN-2` in
`prompt/phyworldbench/upstream/prompt_index_to_prompt.json`, the `physics_prompt` column).

## Arms

All three use claude-opus-5, the same `Config` pinned in `ablation.py` (build effort medium, at
most 6 launches, at most $25 a run), `./asset` for Chrono models and generated meshes, and
Blender for every frame. A run is stopped after 4 hours.

- **full:** the pipeline as it is.
- **noknow:** the same loop, but the builder and the judge get no skills, no `./rag` and no
  `./advise` (the measured contact tables). The script stops if any of these is still
  mentioned in their prompts.
- **single:** one agent with the knowledge (skills, `./rag`, `./advise`) and `./asset`, with
  no spec, checks, judge or self-review. `./run` runs its `simulation.py` under the worker and
  has Blender draw its camera; the first run that makes a video is delivered. Runs that crash
  or save no frame may be fixed and repeated within the launch cap.

## Scoring

Each video is shown to the judge as its eight graded frames, with the official one-step prompt
and standards. One scoring asks gpt-4o-mini three times per video and takes the per-field
majority; a pass is SA AND PC. A run that delivered no video fails. The scoring was done four
times. A task's score in an arm is its pass rate over the four scorings, and arms are compared
by the per-task difference of these rates, with a task bootstrap 95% interval and a two-sided
sign-flip test.

## Results

From `outputs/abl40/pwb_gpt4omini_3v/REPORT.md`:

| Arm | Passes per scoring | Mean | Majority | Mean easy / medium / hard | SA mean | PC mean | Accepted / cap / blocked / failed | Cost |
|---|---|---:|---:|---|---:|---:|---|---:|
| full | 21 / 24 / 23 / 23 | 22.75 | 23 | 6.25 / 7.75 / 8.75 | 32.75 | 23.25 | 31 / 8 / 1 / 0 | $319 |
| noknow | 20 / 20 / 17 / 20 | 19.25 | 20 | 6.25 / 7.50 / 5.50 | 30.00 | 19.75 | 30 / 6 / 2 / 2 | $352 |
| single | 12 / 14 / 13 / 11 | 12.50 | 11 | 6.00 / 4.00 / 2.50 | 26.75 | 12.75 | 40 / 0 / 0 / 0 | $80 |

| Comparison | All 40 | Easy | Medium | Hard |
|---|---|---|---|---|
| full − single | +0.26 [+0.07, +0.44], p = 0.012 | +0.03, p = 1.0 | +0.25, p = 0.19 | +0.42 [+0.12, +0.68], p = 0.027 |
| full − noknow | +0.09 [−0.06, +0.24], p = 0.29 | 0.00, p = 1.0 | +0.02, p = 1.0 | +0.22 [−0.05, +0.48], p = 0.18 |
| noknow − single | +0.17 [+0.03, +0.31], p = 0.029 | +0.03, p = 1.0 | +0.23, p = 0.09 | +0.20, p = 0.13 |

- **The loop (checks and judge) is what separates the arms.** Full and noknow both beat single,
  by 0.26 and 0.17 of a task per task. The gap is nil on the easy tier and grows with the tier.
- **The knowledge shows on the hard tier,** where full leads noknow by 0.22 per task (8.75 against
  5.50 tasks); the interval still includes zero.
- **Scoring noise is about ±2 tasks per arm.** The four scorings of the same videos differ by up
  to 3 passes, and 6 to 10 tasks per arm change verdict between scorings. One scoring is not
  enough to compare arms.

### How the skills were changed, and what that means for the results

The noknow run comes from commit 8b60713. Full and single were run after the framing and
water skills were changed (commit 823f228), from what the noknow run showed: on nine tasks noknow
passed where full at 8b60713 did not (005, 031, 052, 071, 088, 121, 177, 248, 278). The
eight graded frames of full against noknow showed:

| Task | Full at 8b60713 | Cause |
|---|---|---|
| 031 | a fixed side view of a full-length lane; the ball small, its spin unseen | fixed-camera advice, setting at real size |
| 248 | a fall seen from above, foreshortened | no advice on viewing a fall |
| 278 | a wide shot in which the snapping rods are thin lines | the coverage check measures the grips; FEA rods are not entities |
| 088 | the main camera on empty ground | framing |
| 071 | dark water over a dark bed, invisible | "clear water lightly tinted" |
| 121 | each grain in `must_see`, so grains scaled up to cubes to pass the coverage check | no rule for many small pieces |
| 177 | a flashlight sliding along the floor, hardly visible | the builder's reading |

823f228 changes the render skill's shot advice (frame the path, size the setting to the event,
look across a fall, carry the camera on a long path, frame the part that changes), the water
note (a distinct colour over a much lighter bed), `spec.py` (`must_see` lists subjects seen one
by one; small pieces are seen together) and the fsi skill (a container that holds bodies is not a
`ChCollisionShapeCylindricalShell`). Noknow's prompts carry none of the skills, so it was not
rerun; of these changes only the `must_see` sentence of `spec.py` reaches its prompt.

Because the changes were written from those nine tasks, the comparison on the other 31 is the
fair one:

| Comparison | The 31 other tasks | The nine tasks |
|---|---|---|
| full − single | +0.24 [+0.06, +0.43], p = 0.022 | +0.31, p = 0.38 |
| full − noknow | +0.17 [+0.02, +0.33], p = 0.058 | −0.19, p = 0.33 |
| noknow − single | +0.07 [−0.06, +0.22], p = 0.39 | +0.50, p = 0.031 |

On the 31 tasks full leads both other arms (16.75 tasks, against 11.50 for noknow and 9.25
for single). The nine are noknow's best tasks by selection.

### Open

- **088:** the advice to carry the camera on a long path made the board sit still in every
  graded frame, so its slowing and stop do not show. An event that ends at rest needs a fixed
  camera that sees the stop.
- **121:** the grains now keep their size, but they land in tidy rows instead of scattering.
- **180:** the builder put the lamp under the fan blades, so the blades never block it.
- Thin moving water is still faint in Blender (071 passed in some scorings only).
- The judge accepted every one of the failures above.
- A further change has to be tested on tasks it was not written from, with more than one run per task.

### gpt-4o as the judge

One scoring with gpt-4o (the upstream judge) at 3 votes passed 27 to 30 tasks in every arm, with
no difference between them. It answers Yes to Objects and Event almost always (97% and 94% of
votes, against 90% and 74% for gpt-4o-mini) and passed videos whose subject is missing from
the frames. gpt-4o-mini is the judge here. gpt-4o costs about a third as much per scoring
(about $6 against $19 for these 119 videos), since gpt-4o-mini counts each image as about 33
times as many tokens.

## Records

- Runs: `history/abl40_ARM_pwb_NNN_r1/`. `run.json` records the arm, task, tier, the pinned
  `Config`, the models, the commit and whether the tree was clean, and the environment (Chrono,
  Python, Blender, GPU and driver). `calls.jsonl` keeps every model call with its cost, and every
  iteration its code, `spec.json`, telemetry, frames and evidence.
- Noknow ran clean at 8b60713. Full and single ran at 8b60713 with the changes of 823f228
  uncommitted, so their `run.json` says `clean: false`. The GPU lock on simulations, removed in
  823f228, was still held by the first runs of that batch; it changes only how long a run waits.
- Videos and scores: `outputs/abl40/` (`index.csv`, `ARM/`, `frames/`,
  `pwb_gpt4omini_3v/scoringK/` with each judgment, `per_run.csv` and `manifest.json`; `REPORT.md`
  and `per_task.csv` over the four scorings). The video page is `outputs/abl40/page/index.html`.

## Reproducing

```
export OPENAI_API_KEY=...
docs/ablation_tiered/reproduce.sh
```

It runs the three arms on all 40 tasks (`ablation.py run --prefix abl40`), then four scorings
(`evaluate.py --scoring K --run`), and prints the report. Every step resumes: a finished run is
skipped, and a stored judgment is reused while the video, the prompt and the model still match,
so rebuilding the report (`evaluate.py` with no arguments) never calls the API. Commit before
running: a run records `clean: false` if `infra/`, `skills/` or `ablation.py` differ from the commit.

What the record cannot make repeat exactly, so a rerun is a new sample and not a replay:

- **The builder and the judge** (Claude) are sampled.
- **Generated meshes** come from a sampled text-to-image call followed by SAM3D.
- **Scheduling.** The batch runs its jobs in one seeded shuffle, but runs that overlap share
  the GPU and finish in different orders.
- **The PhyWorldBench judge** is sampled too; that is why there are four scorings.

### The benchmark interface (`pwb.py`)

`evaluate.py` takes everything about PhyWorldBench from `pwb.py`, and `pwb.py` reads only the
upstream files in `prompt/phyworldbench/upstream/`. Nothing outside this repository is read.

| What | Where it comes from | How it is held fixed |
|---|---|---|
| Standards (Objects, Event, Key_Standards) and the prompts `NNN-1/2/3` | `prompts-with-standard-and-index.json`, `prompt_index_to_prompt.json` from [g-jing/phy-world-bench](https://github.com/g-jing/phy-world-bench) at `499da63` | sha256 of both files checked on import; a changed file stops the evaluation |
| Judge prompt | upstream `evaluate_videos.py`, `get_gpt_description(..., 'one_step')`, copied verbatim | sha256 of all 350 prompts in `tests/test_pwb.py` |
| Frames | upstream `sample_video_frames.py`: frame `int(i*N/8)`, i = 0..7 | checked pixel for pixel against the upstream cv2 sampler on 488 frames |
| Metrics | SA = Objects AND Event, PC = every Key_Standard, SA_and_PC = both | `pwb.metrics` |
| Task prompts of the ablation | `tasks.csv` (`physics_prompt` = `NNN-2`, `simple_prompt` = `NNN-1`) | `tests/test_pwb.py` checks every row against upstream |

Where this differs from upstream:

- **Judge.** Upstream calls gpt-4o once per video. Here it is gpt-4o-mini with 3 votes and a
  per-field majority, repeated over four scorings (`--model`, `--votes`, `--scoring`). The API's
  default sampling is used, as upstream.
- **Model version.** Each judgment records the version the API resolved (for example
  `gpt-4o-mini-2024-07-18`). To pin it, pass that name as `--model`.
- **Incomplete answers.** An answer that leaves out a field is asked once more, with the
  first answer shown, and the record keeps both. An answer that is not valid JSON is retried.

### Scoring a set of videos

`evaluate.py --dir FOLDER --scoring K --run` scores the videos listed in `FOLDER/index.csv`
(columns `arm`, `task` as `pwb_NNN_...`, `tier`, `repeat`, `video`, `status`, `cost_usd`;
`ablation.py collect` writes it). The eight frames of each video are kept in `FOLDER/frames/`
and shared by every scoring. Each judgment is kept with the video's sha256, the prompt's
sha256, the resolved model, the token usage and the raw answer.
