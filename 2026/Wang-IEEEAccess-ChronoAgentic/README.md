# chrono-agentic

Turn a natural-language description into a **PyChrono 10.0** simulation. A script
runs the loop; two model roles do the work that needs judgment:

- the **builder** writes `simulation.py` (the physics), `look.py` (surfaces, light and
  cameras; changing only this re-renders without solving again) and a short `spec.json`;
- deterministic checks read the solver's own telemetry (every body and camera is
  recorded automatically) and reject gross faults before any model looks;
- a fresh, independent **judge** compares the result with the request, using the
  numbers for what happened and a few key frames for what is visible;
- a **viewer** who gets only the eight graded frames, and none of the numbers, says
  whether the video shows each thing asked for. The numbers can prove the physics; they
  cannot pass the picture.

See [docs/ablation_tiered/README.md](docs/ablation_tiered/README.md) for the ablation
design and evidence, and [docs/pwb160/reproduce.sh](docs/pwb160/reproduce.sh) for
reproducing the PWB160 benchmark runs.

<a id="setup"></a>
## Environment setup (Linux)

Run the following commands yourself from the repository root. Prerequisites:

- **Conda** and **git** (with internet access during initial setup to install packages
  and clone Chrono RAG).
- **Claude Code CLI (`claude`)** on `PATH`, signed in with your Claude account.
  All builder, judge, and viewer model calls run via the headless `claude -p` CLI —
  **do not** configure `ANTHROPIC_API_KEY` unless you explicitly intend to override
  your CLI account login. Verify before running:

```bash
claude --version
```

Use Python 3.12 or newer, matching your PyChrono build. The check in step 5 picks
an **output profile** for your hardware:

| Machine | Output profile | What a run delivers |
| --- | --- | --- |
| Linux + NVIDIA GPU, PyChrono 10.0 with OptiX sensor | `render` | Sensor-camera video, numeric data, video review |
| Apple Silicon macOS, Metal-enabled PyChrono build | `render` | Same, rendered with Metal (no NVIDIA needed) |
| Linux or macOS without a working sensor renderer | `physics` | Numeric data plus diagrams (`plots/*.png`), diagram review |
| Windows | use WSL2 (Ubuntu) | `render` with an NVIDIA GPU and the WSL CUDA driver, otherwise `physics` |

The default `--profile auto` selects `render` when the sensor smoke test passes and
falls back to `physics` otherwise, keeping the failed render evidence in the report.
Use `--profile render` to require video (the check then fails instead of falling
back), or `--profile physics` to run camera-free on a GPU machine. In the physics
profile the simulation builds no camera and the judge reviews the telemetry and
diagrams instead of key frames. The sensor module is not needed.

### 1. Select a Conda environment

List your environments and set the full path of the one you want to use:

```bash
conda env list
export CHRONO_SETUP_PREFIX="/absolute/path/to/envs/chrono"
```

Replace the example path with your actual environment path. If you already have
PyChrono 10.0 with the required sensor backend, continue to step 3.

### 2. Install PyChrono

For a new **Linux x86-64** environment, the repository's tested Python 3.13 recipe is:

```bash
conda create -p "$CHRONO_SETUP_PREFIX" python=3.13
conda install -p "$CHRONO_SETUP_PREFIX" --override-channels \
  -c projectchrono/label/release -c conda-forge \
  "pychrono=10.0.0=py313h98ab86c_0" "cuda-version=12.8"
```

Skip environment creation if the selected environment already exists. This package
requires Python 3.13; its sensor (OptiX) module needs a compatible NVIDIA driver, while
the physics profile only needs the core `pychrono` module to import. Other Python versions need
a matching PyChrono package. Compatible source builds should retain their own
Conda activation hooks.

### 3. Install project dependencies

```bash
conda install -p "$CHRONO_SETUP_PREFIX" -c conda-forge "ffmpeg>=7"
conda run -p "$CHRONO_SETUP_PREFIX" python -m pip install -e ".[assets,dev]"
```

This installs the core Python dependencies (`numpy`, `matplotlib`, `pillow`, `requests`),
mesh-asset utilities (`scipy`, `trimesh`, `coacd`, `opencv-python`), and test tools
(`pytest`). If you only need the minimal core without mesh assets or tests, run
`pip install -e .` instead.

### 4. Configure Chrono RAG

```bash
python3 scripts/runtime/setup.py configure --prefix "$CHRONO_SETUP_PREFIX"
```

The command configures Chrono RAG for API lookup in the same environment,
then tests physics, sensor rendering, and video encoding. Initial RAG setup may
take time. PyChrono and GPU drivers must already be installed.

RAG dependencies live under `vendor/`: `chrono-rag/` contains the retrieval tool,
and `chrono-source-10.0.0/` holds Chrono sources only when a local index build is
needed. The setup command reuses and migrates an older `.runtime/chrono-rag-source-10.0.0/`
checkout when building locally.

### 5. Confirm the environment is ready

Continue when the command reports **READY**. The saved
`.runtime/capabilities.json` should contain `ready: true` and
`missing_requirements: []`, and it records the selected `output_profile` with its
reason. A `render` profile also needs `render_status: verified`.

To repeat validation without installing anything:

```bash
python3 scripts/runtime/setup.py check --prefix "$CHRONO_SETUP_PREFIX" \
  --smoke-test --output .runtime/capabilities.json
```

If validation fails, follow the printed `next_steps` and rerun it. Refresh the
report after changing the environment, PyChrono build, or GPU driver; chrono-agentic
uses this report to select the simulation runtime. `setup.py` also checks whether
`claude` is available on `PATH` and prints a warning if it is missing.

### 6. Blender 4.5 (recommended for final renders; required for benchmark reproduction)

For higher-quality Cycles renders (and required by `docs/ablation_tiered/reproduce.sh`
and `docs/pwb160/reproduce.sh`), install **Blender 4.5.3** for Linux x86-64 into
`.runtime/blender-4.5.3/` (or put `blender` 4.5 on `PATH`):

```bash
mkdir -p .runtime
curl -L https://download.blender.org/release/Blender4.5/blender-4.5.3-linux-x64.tar.xz \
  | tar -xJ -C .runtime
mv .runtime/blender-4.5.3-linux-x64 .runtime/blender-4.5.3
export CHRONO_AGENTIC_BLENDER="$PWD/.runtime/blender-4.5.3/blender"
"$CHRONO_AGENTIC_BLENDER" --background --version
```

Without Blender configured, single runs still work using Chrono's native OptiX camera
renderer, while the ablation/PWB160 batch scripts require Blender.

<a id="sam3d-setup"></a>

### 7. SAM3D (optional: generate 3D assets)

This step is **strictly optional** and not required to reproduce core simulations or
benchmark runs: without SAM3D, scenes automatically use Chrono's built-in mesh models
and geometric primitives.

SAM3D needs an NVIDIA GPU with at least **16 GB VRAM** (24 GB is the tested setup),
about **20 GB free disk**, and a separate Conda environment named `chrono-agentic`.
The installer supplies Python 3.12, CUDA build tools, and the model sources.
Keep this environment separate from PyChrono. Existing meshes and primitives
remain available without SAM3D.

**Check the machine and request model access.**

```bash
python3 scripts/runtime/setup_sam3d.py check --env chrono-agentic
```

If it reports `NOT INSTALLABLE`, read the printed reason. Otherwise, request access
to both [Meta SAM3](https://huggingface.co/facebook/sam3) and
[Meta SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) with your
Hugging Face account and wait for approval.

**Install the model environment.** For reproducible setup, copy
`vendor/sam3d/sam3d-lock.txt` from a verified installation to the same path here
before running:

```bash
python3 scripts/runtime/setup_sam3d.py install --env chrono-agentic
```

The lock file is not included in a fresh clone. Without it, the installer uses
upstream dependencies, whose conflicting versions may need manual repair;
follow any errors and the checker's `next_steps` before continuing.

**Log in and download weights.** The first installation may report missing weights
until you authenticate. After both model access requests are approved, run:

```bash
conda run --no-capture-output -n chrono-agentic hf auth login
python3 scripts/runtime/setup_sam3d.py install --env chrono-agentic
```

For text-to-3D generation, add your `OPENAI_API_KEY` to the repository's `.env`,
preserving existing environment settings. Image-to-3D verification does not need
the OpenAI key.

**Verify a real mesh and save the working dependency versions.**

```bash
python3 scripts/runtime/setup_sam3d.py verify --env chrono-agentic
```

Continue only when it prints **SAM3D: VERIFIED** and saves `verified: true` in
`.runtime/sam3d.json`. Then create a lock file for future installations:

```bash
python3 scripts/runtime/setup_sam3d.py freeze --env chrono-agentic
```

After configuring either optional component, rerun the validation command in
step 5 to refresh `.runtime/capabilities.json`.

### Troubleshooting

Fix the first reported failure, then repeat the relevant validation command.

| Problem | What to check |
| --- | --- |
| Conda environment name is ambiguous | Select its full path with `--prefix`. |
| `No module named 'pychrono'` | Install the Python bindings in the selected environment; a package named `chrono` alone is insufficient. |
| `undefined symbol` during import | Check native-library compatibility and source-build activation paths before investigating rendering. |
| CUDA package conflict | The Linux recipe above requires Conda's `cuda-version=12.8`; the CUDA version displayed by the driver is separate. |
| Sensor imports but rendering fails | Check GPU access and driver/build compatibility in `diagnostics.runtime_smoke` (or `diagnostics.render_smoke` after an auto fallback); imports alone do not verify rendering. |
| Report says `output_profile: physics` on a GPU machine | The render smoke test failed and auto fell back to diagrams. Fix rendering, then rerun with `--profile render` to require video. |
| `claude: command not found` or auth failure | Install the Claude Code CLI (`claude`), add it to `PATH`, and sign in via the CLI (do not rely on `ANTHROPIC_API_KEY`). If your account does not have access to the default model (`claude-opus-5`), pass `--builder-model` and `--judge-model`. |
| `Expected one visible OptiX GPU, found 0` | Check `CHRONO_AGENTIC_GPU` (default `0`). On multi-GPU machines, set it to the index of a free NVIDIA GPU. |
| `No module named 'pytest'` | Install dev dependencies with `conda run -p "$CHRONO_SETUP_PREFIX" python -m pip install -e ".[dev]"`. |
| SAM3D weights return 401/403 | Confirm access to both model repositories and log in with the approved Hugging Face account. |
| SAM3D dependency or GPU-memory failure | Use a verified dependency lock and follow `next_steps`; 16 GB is the minimum, while 24 GB is the tested configuration. |

## Usage

```bash
bin/chrono-agentic run "A marble rolls along a flat table."
bin/chrono-agentic run "A marble rolls along a flat table." --max-iterations 4
bin/chrono-agentic check <workspace>     # what the builder's ./check runs
bin/chrono-agentic status history/<run>
bin/chrono-agentic verify history/<run>/iteration_NNN
```

To prepare a fresh timestamped demo directory under `history/` (or re-run from a saved
demo in `history/` or a `.txt` file under `prompt/`), use `bin/generate`:

```bash
bin/generate "A marble rolls along a flat table."
bin/generate "A marble rolls along a flat table." --max-iterations 4
bin/generate history/my_demo --max-iterations 4
```

Each invocation creates a fresh `history/<name>_<timestamp>/` with a prompt copy.
A saved demo supplies its request and available assets. The new run starts from
scratch with the current runtime and default review settings. Earlier iterations
and results stay in place. Use `bin/chrono-agentic run` for additional configuration.

Simulations run on one GPU, `CHRONO_AGENTIC_GPU` (default `0`).

Every option of `Config` in `infra/orchestrator.py` is also a flag, for example
`--builder-model`, `--judge-model`, `--judge-effort high`, `--max-iterations 4`,
`--self-check false`, `--polish true` (after acceptance, offer the judge's suggestions
for a better picture to the builder once; off by default because it lowered the blind
score). The default builder and judge model is `claude-opus-5`; override both flags if
your Claude CLI account uses a different model.

### What a run leaves behind

```
history/<run>/
  run.json        request, criteria, config, status, cost, accepted or best iteration,
                  and the ledger: one line per attempt, the repair memory the builder sees
  calls.jsonl     every model call: role, effort, tokens, cost, seconds, and `time`: its seconds by what
                  the model wrote (thinking, text, each tool) and which command ran
  calls/          NNN_role.jsonl: the stream of each call, every message with its second `t`
  iteration_NNN/  simulation.py, look.py, spec.json, run.log, data/, plots/, cam/*.mp4 (one per
                  camera), video.mp4 (the cameras combined, in the accepted iteration),
                  telemetry.npz, evidence/ (summary, telemetry plot, key frames),
                  record.json (checks, judge verdict, artifact hashes once accepted)
```

A run ends `accepted` or `cap_reached` (with `best_iteration` and
its open defects), or `blocked` (with the reason). A launch the judge accepts is accepted;
a revision the builder made during its self-check is then not launched.

### Tests

Requires the `[dev]` dependencies from step 3 (`pip install -e ".[dev]"`):

```bash
"$(python3 -c "import json;print(json.load(open('.runtime/capabilities.json'))['python'])")" -m pytest -q tests
```

The tests that launch PyChrono use only `CHRONO_AGENTIC_GPU` (default `0`).

## License

MIT License. Copyright (c) 2026 chrono-agentic contributors.
The full license text is included in the repository's `LICENSE` file.

## Acknowledgments

- **Project Chrono / PyChrono** provides the simulation engine (BSD-3-Clause).
- **chrono-rag**, from the Simulation-Based Engineering Laboratory, provides
  Chrono API retrieval (BSD-3-Clause).

Third-party components and generated assets retain their own license terms.
Mesh binaries are not distributed with this repository.

### Contact tables

`python -m infra.calibrate` sweeps three small scenes (a dropped ball, a rolling ball, a
sliding box) over the contact setting, the contact system and the time step, and keeps
what was measured in `infra/maps/contact.json`: 2380 cases, under a minute. The builder
reads them with `./advise bounce|roll|slide ...` in its workspace, which answers for the
system and step of its own script and costs no solve. Run the calibration again after
changing the PyChrono build.

### Blender final renders

Put Blender 4.5 on PATH or set `CHRONO_AGENTIC_BLENDER` to its executable. With the
render profile, the worker exports the solved scene with Chrono's own Blender exporter
(`ChBlender`) into the iteration's `blender_export/`: every body's shapes, materials and
pose in each frame. Blender rebuilds it with the add-on that ships with PyChrono, so the
picture always shows the bodies that were solved. Nothing is written for Blender: beside
the bodies the worker keeps what `look.py` told the Chrono camera (lights, ambient light,
background, how often each texture repeats) and which liquids the solve recorded, in
`blender_export/scene.json`, and `infra/sim/blender_render.py` turns that into Blender
lights, a world and one smooth surface per liquid (`infra/sim/water_surface.py`). The
lights are matched to the Chrono camera on surfaces lit squarely; tests compare the two
pictures on grey cards. The controller runs Blender after the solver exits and physics
checks pass, under the same configured GPU lock. The bridge uses Cycles and requires one
visible OptiX device. `./check` draws its preview frame in Blender too, and no launch starts before the builder
has read the preview of its current files.
Blender errors and progress are recorded in the iteration's `blender.log`. A revised
`look.py` is rendered from the saved motion in a new iteration.

### Reproducing benchmark and ablation runs

Make sure Blender 4.5.3 is installed (step 6) and `claude` is signed in. To smoke-test
a single PhyWorldBench task from the ablation table:

```bash
CHRONO_AGENTIC_GPU=0 \
CHRONO_AGENTIC_BLENDER="$PWD/.runtime/blender-4.5.3/blender" \
  "$(python3 -c "import json;print(json.load(open('.runtime/capabilities.json'))['python'])")" \
  docs/ablation_tiered/ablation.py run --arms full --tasks pwb_005
```

Full batch reproduction scripts:

- **40-task ablation + evaluation** (requires `OPENAI_API_KEY` in `.env` for GPT scoring):
  `docs/ablation_tiered/reproduce.sh`
- **160-task PWB160 generation**: `docs/pwb160/reproduce.sh`
