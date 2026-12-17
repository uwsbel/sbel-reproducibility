#!/usr/bin/env python3
"""The ablation in one script: the three arms, the batch and the video export.

    docs/ablation_tiered/ablation.py run         every arm on every task of tasks.csv, then export
    docs/ablation_tiered/ablation.py --dry       list what would run, in the order it would run
    docs/ablation_tiered/ablation.py run --arms full --tasks pwb_005 pwb_131
    docs/ablation_tiered/ablation.py collect     export the videos of the runs that exist
    docs/ablation_tiered/ablation.py status      how far the batch is (works while it runs)

Each request is the task's PhyWorldBench Physics prompt (`physics_prompt` in tasks.csv, or in the
table `--table` names), run `--repeats` times per arm (default once).

Arms (all use the same model, the same pinned `CONFIG`, the same launch cap, `./asset`
for Chrono models and generated 3D meshes, and the same renderer: Blender draws every frame,
from the poses and the scene the bridge records, so the batch refuses to start without it):

    full     the pipeline as it is (`infra.orchestrator.Run`).
    noknow   the same loop, but neither the builder nor the judge is given the knowledge:
             no skills, no `./rag`, no `./advise` (the measured contact tables).
    single   one bare agent with the knowledge (skills, `./rag`, `./advise`) and `./asset`, and
             nothing else of the pipeline but the bridge's drawing calls: its own short prompt,
             one `simulation.py`, and a `./run` command that runs it on the GPU under the
             worker (with no checks), has Blender draw its camera and encodes the video. No
             spec, checks, skeleton, evidence, judge or review of its own: the first run that
             makes a video ends the run and is accepted. Runs that crash or save no frame may
             be fixed and repeated within the launch cap.

What `noknow` changes is listed below as text edits of the pipeline's own prompts, so a prompt
that has since changed stops the run instead of silently drifting; a final check stops it if
any skill path, `./rag` or `./advise` is left.

Runs land in `history/PREFIX_ARM_pwb_NNN_rK`, logs in `.runtime/PREFIX/`, the delivered videos
in `outputs/PREFIX/ARM/` with `outputs/PREFIX/index.csv` (one row per arm, task and repeat, no
scores). All jobs run in one seeded shuffle so the arms share the GPU and the time of day;
`--file-order` starts them in the table's order instead.
Finished runs are skipped, so the same command resumes a batch; what an unfinished run left
behind is moved to `.runtime/PREFIX/replaced/` first. The GPU is `CHRONO_AGENTIC_GPU`. Every
run records the git commit, whether the tree was clean, and the versions of Chrono, Python,
Blender and the GPU driver.
"""
import argparse
import csv
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == '__main__':   # everything runs on the interpreter that has PyChrono
    PYTHON = json.loads((ROOT / '.runtime/capabilities.json').read_text())['python']
    if Path(sys.executable).resolve() != Path(PYTHON).resolve():
        os.execv(PYTHON, [PYTHON, *sys.argv])
sys.path.insert(0, str(ROOT))

from infra import controller, media, models, runtime  # noqa: E402
from infra.orchestrator import Config, Run  # noqa: E402

SCRIPT = Path(__file__).resolve()
SEED = 40
MODEL = 'claude-opus-5'             # builder and judge
CONFIG = dict(                      # pinned: a changed default in infra/ must not change the arms
    build_effort='medium', repair_effort='low', escalated_effort='high', judge_effort='medium',
    viewer=True, viewer_effort='medium', max_iterations=6, max_preflight_rounds=3, self_check=True,
    judge=True, polish=False, split_build=False, max_checks=8, max_previews=2, max_crashes=3,
    max_cost_usd=25.0)
LAUNCHES = CONFIG['max_iterations']  # full simulations one run may make, in every arm
TASKS = HERE / 'tasks.csv'
LAUNCHING = '.running'              # in the single agent's run directory while a simulation runs: its pid
REPORT = 'run.md'                   # what the last simulation left
LAUNCH_WAIT = 540                   # seconds one `./run` call waits (a Bash call may last 600)
FPS = 30                            # frames per simulated second the single agent is asked to save
MIN_FRAMES = FPS                    # a video: the script exited cleanly and saved at least one second
CAMERA = 'main'                     # the single agent's camera, the one whose video is delivered
LEFT_BY_A_RUN = ('cam', 'blender_export', 'poses.npz', 'telemetry.npz', 'fluid_particles.npz',
                 'exit.json', 'run.log', 'blender.log', 'video.mp4')   # in the workspace, emptied first


# -- prompts: the pipeline's own, edited ---------------------------------------------------

def edited(text, edits):
    """Apply (old, new) replacements; each `old` must be in the text exactly once."""
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f'ablation: the pipeline prompt no longer contains exactly once: {old[:90]!r}')
        text = text.replace(old, new)
    return text


def cut(text, first, last):
    """Remove the text from `first` up to and including `last`; each must be there exactly once."""
    for marker in (first, last):
        if text.count(marker) != 1:
            raise SystemExit(f'ablation: the pipeline prompt no longer contains exactly once: {marker[:90]!r}')
    start = text.index(first)
    return text[:start] + text[text.index(last, start) + len(last):]


def unknowing(text, what):
    """Stop if any knowledge is left in a noknow prompt."""
    for left in (str(models.SKILLS), './rag', './advise'):
        if left in text:
            raise SystemExit(f'ablation: the noknow {what} prompt still mentions {left}')
    return text


def noknow_builder_system(profile):
    """The builder prompt without the skills, `./rag`, `./advise` and the skill paths."""
    s = models.SKILLS
    text = edited(models.builder_system(profile), [
        ('  `./rag "<query>"` searches the PyChrono 10.0 source, and the skills explain how the\n'
         '  pieces fit.\n', ''),
        ('- The shell runs only `./check`, `./rag`, `./py`, `./advise`, `./asset` and `ls`; any',
         '- The shell runs only `./check`, `./py`, `./asset` and `ls`; any'),
        (f'For a vehicle on a road, start from\n  `{s}/feature/vehicle/driver/reference/follow_road.py` '
         '(a path-following\n  driver, runs as is) and give the entity',
         'For a vehicle on a road, write a path-following\n  driver and give the entity'),
        ('work out from the physics, the skills and\n  `./advise` the numbers',
         'work out from the physics the numbers'),
        (' The render\nskill below lists what the renderer can do with light, surfaces, cameras and meshes;\n'
         'choose from it what this scene would really look like.\n',
         ' Choose the light,\nsurfaces, cameras and meshes this scene would really have.\n'),
        (f' Start from\n  `{s}/feature/fsi/reference/dam_break.py`, which runs as is, and read\n'
         f'  `{s}/feature/fsi/SKILL.md` before changing its numerics. Step with\n', ' Step with\n'),
        ("from the recorded markers;\n"
         f"  `{s}/feature/fsi/reference/blender_water.md` says what it shows and what to build\n"
         "  around it: liquid standing in a basin is drawn as a height field, a pour, stream or\n"
         "  drain needs `surface='volume'`, and a syrup or paint `opaque=True`. The worker",
         "from the recorded markers. The worker"),
        (f' Read\n  `{s}/feature/fea/SKILL.md` first: it chooses the element (ANCF cable, beam,\n'
         '  shell, tetrahedral solid) and the solver and timestepper that go with it. A beam',
         ' A beam'),
        ('started from\n'
         f'  `{s}/feature/fea/reference/shell_plank.py`, which runs as is, and shown with\n',
         'shown with\n'),
        ('display bodies named with a leading underscore, as\n'
         f'  `{s}/feature/fea/reference/headless_render.md` describes, and write the\n',
         'display bodies named with a leading underscore, and write the\n'),
        (f': start from\n  `{s}/feature/fea/reference/crush_zone.py`, which runs as is, read\n'
         f'  `{s}/feature/fea/reference/crush_zone.md` for its numbers, and show it with\n',
         ': show it with\n'),
        ('  link that is removed when the solved bending moment there reaches the material\'s, as\n'
         f'  `{s}/feature/fea/reference/penalty_and_fracture.md` (sections 3, 4 and 7)\n'
         '  describes. A stiff',
         '  link that is removed when the solved bending moment there reaches the material\'s. A stiff'),
    ])
    text = cut(text, '- What a contact setting does depends on the contact system',
               'sliding friction does what it says in both.\n')
    start = text.index('## Skills\n\nThe PyChrono API facts below')
    text = text[:start] + text[text.rindex('## Your final answer'):]
    return unknowing(text, 'builder')


def noknow_judge_system(full=models.judge_system):
    """The judge prompt without the simulator notes (contact, rolling and render skills)."""
    text = edited(full(), [
        ("parameter's meaning and units in the simulator notes below: several PyChrono",
         "parameter's meaning and units: several PyChrono"),
        ('what this renderer can draw, which the render notes below\nlist. A liquid',
         'what this renderer can draw. A liquid'),
        ('Go through the\nrender notes below (light, surfaces, cameras, meshes) and ask',
         'Go through light,\nsurfaces, cameras and meshes and ask'),
    ])
    return unknowing(text[:text.index('## Simulator notes')].rstrip() + '\n', 'judge')


SINGLE_SYSTEM = """\
You write a PyChrono 10.0 simulation of the user's request and produce a video of it.
Work only in the current directory. Nobody reviews the result.

- Write `simulation.py`. It simulates the requested event and films it with one camera
  named `{camera}` at {fps} frames per simulated second. Blender draws the frames, from the
  poses of the bodies and the camera, their visual shapes and materials, and the lights and
  background set on the sensor manager's scene. Use these calls of the module
  `pipeline_runtime` (`import pipeline_runtime as rec`), and no other part of it:

    manager = sens.ChSensorManager(system)        # lights and background on manager.scene
    rec.camera(manager, parent_body, '{camera}', rec.look_at(eye, target), fps={fps})
    manager = rec.gate_manager(manager, system=system, fps={fps}, defer=True)
    ...  step the system, calling manager.Update() after each step ...
    rec.physics_ready()                           # after the last step
    rec.first_frame_done()                        # last line: the recorded frames are drawn

  `rec.view(low, high, direction)` gives a pose that frames a box; `rec.rig(system)` a body
  that only carries a camera; `rec.paint(body, material)`, `rec.fluid(...)`, `rec.shell(...)`
  and `rec.crumple(...)` show a body's material, an SPH liquid, an FEA shell and a crushed
  vehicle end as the skills describe. A body is seen only through its visual shapes.
- The video is graded from eight frames spread evenly over it (frames floor(i*N/8) of N)
  and nothing else. Every phrase of the request that names an outcome must show in them,
  in the reading a viewer would take from its words. So the video lasts at least three
  seconds and holds its end state still for the last quarter or more.
- `./run` (give the Bash call a timeout of 600000 ms) runs `simulation.py` on the GPU, has
  Blender draw its frames, prints the end of the output and encodes the camera into
  `video.mp4` at {fps} frames a second. If it says the simulation is still running, call
  `./run` again to keep waiting. You cannot run Python any other way.
- The first run that makes a video is delivered, and then no run is left: make that run the
  one you mean. A run that crashes or saves no frame makes no video; fix the script and run
  again. You have {runs} runs (each says how many are left).
- `./rag "<query>"` searches the PyChrono 10.0 source and documentation.
- `./advise` says what a contact setting does, from measured tables:

    ./advise bounce 0.6 3.0       the restitution that returns 60% of the speed of a body arriving at 3 m/s
    ./advise roll 0.11 3.0 6.0    the rolling friction that stops a ball of radius 0.11 m at 3 m/s after 6 m
    ./advise slide 2.0 1.5        the friction that stops a body sliding at 2 m/s after 1.5 m

- `./asset` writes a 3D mesh for an object to `assets/NAME/NAME.obj`, in metres and at the
  height asked: a model that ships with Chrono (`./asset find WORD` lists them), or one
  generated from a description:

    ./asset find tire
    ./asset tire 0.6 vehicle/hmmwv/hmmwv_tire_left.obj bench 0.9 "a wooden park bench"

- Notes on PyChrono APIs ("skills") are in `{skills}` (read-only). Read the ones that apply:

{index}

  The skills were written for a larger system. Ignore what they say about plans, specs,
  checks and reviews: none of that exists here. Of `pipeline_runtime`, only the
  calls listed above exist.

Return the JSON object requested: `status` is "ready" when a video was made, or "blocked"
if none could be; `notes` is one to three sentences on what the simulation does.
"""


def single_system():
    """The bare agent's whole prompt: the task, `./run`, `./rag` and where the skills are."""
    registry = json.loads((models.SKILLS / 'registry.json').read_text())['skills']
    index = '\n'.join(f'  - `{models.SKILLS}/{name}/SKILL.md`: {entry["description"]}'
                      for name, entry in sorted(registry.items()))
    return SINGLE_SYSTEM.format(fps=FPS, runs=LAUNCHES, skills=models.SKILLS, index=index, camera=CAMERA)


# -- the arms -------------------------------------------------------------------------------

class NoKnowledge(Run):
    """The full loop; neither model role is given skills or the RAG command."""

    def builder(self, text, effort, images=(), cwd=None):
        """`Run.builder` with the noknow prompt and tools; its preview bookkeeping is kept."""
        for helper in ('rag', 'advise'):
            (self.workspace / helper).unlink(missing_ok=True)
        result = models.call(
            role='builder', system=noknow_builder_system(self.profile), text=text, images=images,
            schema=models.BUILDER_RESULT, cwd=cwd or self.workspace, model=self.config.builder_model,
            effort=effort, tools=models.BUILDER_TOOLS, calls_log=self.calls,
            allowed=[tool for tool in models.BUILDER_ALLOWED if './rag' not in tool and './advise' not in tool])
        self.log(f'builder ({effort}): {result["status"]}: {result["notes"]}')
        if cwd in (None, self.workspace) and models.read_previews(models.last_stream(self.calls, 'builder'),
                                                                  self.workspace):
            self.previewed = controller.pictured(self.workspace)
        return result

    def judge(self, it, summary, unseen=()):
        full = models.judge_system      # only the judge call reads it, and judge calls never overlap
        models.judge_system = lambda: noknow_judge_system(full)
        try:
            return super().judge(it, summary, unseen)
        finally:
            models.judge_system = full


class Single(Run):
    """One bare agent call. Of the pipeline it uses only the model call and the bookkeeping."""

    def run(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        models.make_workspace(self.workspace, self.profile)     # ./rag, ./advise and ./asset as in the pipeline
        for name in ('check', 'py'):         # the single agent has its own ./run, and no ./py
            (self.workspace / name).unlink()
        run = f'exec "{sys.executable}" "{SCRIPT}" launch "{self.workspace}" "{self.dir}" "$@"'
        (self.workspace / 'run').write_text(f'#!/bin/sh\n{run}\n')
        (self.workspace / 'run').chmod(0o755)
        self.save()
        answer = models.call(
            role='agent', system=single_system(), text=self.request, schema=models.BUILDER_RESULT,
            cwd=self.workspace, model=self.config.builder_model, effort=self.config.build_effort,
            tools=models.BUILDER_TOOLS, add_dirs=[models.SKILLS], calls_log=self.calls,
            allowed=['Read', 'Write', 'Edit', 'Glob', 'Grep', 'Bash(./run)', 'Bash(./run stop)',
                     'Bash(./rag *)', 'Bash(./advise *)', 'Bash(./asset *)'])
        self.note(f'agent: {answer["status"]}: {answer["notes"]}')
        while launching(self.dir):    # the agent answered without waiting for its last run
            time.sleep(5)
        made = [it.name for it in sorted(self.dir.glob('iteration_*')) if (it / 'video.mp4').is_file()]
        if not made:        # accepted is the first video, whatever the agent answered
            return self.finish('blocked', reason=answer['notes'])
        return self.finish('accepted', accepted_iteration=made[0])


ARMS = {'full': Run, 'noknow': NoKnowledge, 'single': Single}


# -- the single agent's ./run ------------------------------------------------------------------

def launching(run_dir):
    """The pid of the run's simulation that is still going, else None. The pid is kept in the
    run directory, which the agent cannot write, so a simulation is never lost sight of."""
    try:
        pid = int((Path(run_dir) / LAUNCHING).read_text())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    return pid


def launch(workspace, run_dir, action='', wait=LAUNCH_WAIT):
    """Start the next run of the workspace's `simulation.py`, or keep waiting for the one that
    is going, or (`action` "stop") end it; return what to print."""
    workspace, run_dir = Path(workspace).resolve(), Path(run_dir).resolve()
    if action == 'stop':
        if not launching(run_dir):
            return 'No simulation is running.'
        stop(launching(run_dir))        # the simulation is in the group of its `execute`
        (run_dir / LAUNCHING).unlink(missing_ok=True)
        its = sorted(run_dir.glob('iteration_*'))
        controller.update_record(its[-1], phase='stopped')
        return f'Stopped. That run made no video. Runs left: {LAUNCHES - len(its)}.'
    if not launching(run_dir):
        if not (workspace / 'simulation.py').is_file():
            return 'Nothing was run (this used no run): write simulation.py first.'
        made = len(list(run_dir.glob('iteration_*')))
        if any((it / 'video.mp4').is_file() for it in run_dir.glob('iteration_*')):
            return 'A video was made and is delivered; no run is left. Answer now.'
        if made >= LAUNCHES:
            return f'No run is left ({LAUNCHES} were made). Answer now.'
        it = run_dir / f'iteration_{made:03d}'
        it.mkdir(parents=True)
        shutil.copy2(workspace / 'simulation.py', it / 'simulation.py')
        (workspace / REPORT).unlink(missing_ok=True)
        with open(it / 'launch.log', 'wb') as log:      # detached: a solve may outlast this call
            proc = subprocess.Popen([sys.executable, str(SCRIPT), 'execute', str(it), str(workspace)],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (run_dir / LAUNCHING).write_text(str(proc.pid))
    deadline = time.time() + wait
    while launching(run_dir) and not (workspace / REPORT).is_file() and time.time() < deadline:
        time.sleep(2)
    if (workspace / REPORT).is_file():
        return (workspace / REPORT).read_text()
    if launching(run_dir):
        return ('The simulation is still running. Call `./run` again to keep waiting (that uses no '
                'further run), or `./run stop` to end it without a video.')
    return 'The run stopped without a result.'


def execute(it, workspace):
    """Run the workspace's `simulation.py` once under the worker, with no checks, have Blender
    draw what it recorded (when Blender is configured; the tests use the Chrono camera) and
    encode the camera `CAMERA`, else the only camera it filmed."""
    it, workspace = Path(it), Path(workspace)
    for name in LEFT_BY_A_RUN:
        path = workspace / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    started = time.time()
    done = controller.run_worker(workspace, '--unchecked')
    lines = [f'python simulation.py ended with exit code {done["exit_code"]}. Its output ends:',
             (workspace / 'run.log').read_text(errors='replace')[-3000:]]
    pngs = []
    try:
        if done['exit_code']:         # a crash is no video, whatever it recorded
            raise media.MediaError(f'simulation.py crashed (exit code {done["exit_code"]}), so this run has no video.')
        if (workspace / 'blender_export').is_dir():
            controller.render_blender(workspace)
            lines.append('Blender drew the recorded frames.')
        filmed = sorted(d for d in (workspace / 'cam').glob('*') if d.is_dir()) if (workspace / 'cam').is_dir() else []
        shown = [d for d in filmed if d.name == CAMERA] or filmed[:1]
        pngs = [p for p in media.ordered_pngs(shown[0]) if os.path.getsize(p)] if shown else []
        if not pngs:
            lines.append(f'No frame was drawn for a camera named {CAMERA!r}, so this run has no video '
                         '(were rec.camera, rec.gate_manager, rec.physics_ready and rec.first_frame_done called?).')
        elif len(pngs) < MIN_FRAMES:
            lines.append(f'Only {len(pngs)} frames were drawn, less than one second at {FPS} frames a '
                         f'second, so this run has no video.')
        else:
            media.encode(pngs, it / 'video.mp4', FPS)
            shutil.copy2(it / 'video.mp4', workspace / 'video.mp4')
            lines.append(f'{len(pngs)} frames of camera {shown[0].name!r}: video.mp4 lasts {len(pngs) / FPS:.1f} s.')
    except media.MediaError as exc:
        lines.append(str(exc))
    for name in ('run.log', 'blender.log'):
        if (workspace / name).is_file():
            shutil.copy2(workspace / name, it / name)
    controller.update_record(it, phase='executed' if (it / 'video.mp4').is_file() else 'crashed',
                             exit_code=done['exit_code'], frames=len(pngs),
                             gpu=runtime.gpu(), seconds=round(time.time() - started, 1))
    lines.append('This video is delivered; no run is left. Answer now.' if (it / 'video.mp4').is_file()
                 else f'Runs left: {LAUNCHES - len(list(it.parent.glob("iteration_*")))}.')
    (workspace / REPORT).write_text('\n'.join(lines) + '\n')
    (it.parent / LAUNCHING).unlink(missing_ok=True)


# -- one run, and the batch -------------------------------------------------------------------

def table():
    """The task table's rows (tasks.csv unless --table names another) by task name, in file order."""
    with open(TASKS, newline='') as handle:
        return {row['task']: row for row in csv.DictReader(handle)}


def run_name(prefix, arm, task, rep):
    return f'{prefix}_{arm}_{task[:7]}_r{rep}'


def source():
    """The commit the runs use and whether infra/, skills/ and this script match it."""
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'infra', 'skills', str(SCRIPT)],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'commit': commit, 'clean': not dirty}


def environment():
    """What outside the repository shapes a run: Chrono, Blender, the GPU and its driver."""
    def first_line(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[0]
        except (OSError, IndexError, subprocess.TimeoutExpired):
            return None
    capabilities = controller.read_json(ROOT / '.runtime' / 'capabilities.json')
    return {'chrono': capabilities.get('chrono_version'), 'python': sys.version.split()[0],
            'blender': first_line([os.environ.get('CHRONO_AGENTIC_BLENDER', 'blender'), '--version']),
            'gpu': first_line(['nvidia-smi', '-i', str(runtime.gpu()), '--query-gpu=name,driver_version',
                               '--format=csv,noheader'])}


def one(arm, task, rep, prefix, model, tasks):
    global TASKS
    TASKS = Path(tasks)
    row = table()[task]
    run = ARMS[arm](row['physics_prompt'], ROOT / 'history' / run_name(prefix, arm, task, int(rep)),
                    Config(builder_model=model, judge_model=model, **CONFIG))
    run.state.update(arm=arm, task=task, tier=row['tier'], repeat=int(rep), prompt='physics', git=source(),
                     environment=environment())
    print(json.dumps({'run': str(run.dir), 'status': run.execute()}))


def stop(pid):
    try:
        os.killpg(int(pid), signal.SIGKILL)
    except (OSError, ValueError, TypeError):   # already gone, or there was none
        pass


def job(arm, task, rep, args, logs):
    """One run in its own process group, killed after `args.hours`; returns its progress line."""
    name = run_name(args.prefix, arm, task, rep)
    if QUOTA:
        return f'{name}: not started, the account is out of model calls'
    run_dir, workspace = ROOT / 'history' / name, ROOT / '.runtime/workspace' / name
    for left in (run_dir, workspace):       # an earlier attempt that never finished
        if left.exists():
            aside = logs / 'replaced' / f'{left.parent.name}_{name}_{datetime.now():%Y%m%d_%H%M%S}'
            aside.parent.mkdir(exist_ok=True)
            shutil.move(left, aside)
    started = time.time()
    with open(logs / f'{name}.log', 'wb') as log:
        command = [sys.executable, '-u', str(SCRIPT), 'one', arm, task, str(rep), args.prefix, args.model, str(TASKS)]
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        RUNNING[proc.pid] = run_dir
        try:
            code = proc.wait(timeout=args.hours * 3600)
            reason = f'the run process exited with code {code}; see {logs.name}/{name}.log'
        except subprocess.TimeoutExpired:
            reason = f'stopped after {args.hours:g} h'
        finally:
            stop(proc.pid)
            stop(launching(run_dir))
            RUNNING.pop(proc.pid, None)
    state = controller.read_json(run_dir / 'run.json')
    if 'finished_at' not in state and not INTERRUPTED:  # killed or crashed: failed, like any arm
        run_dir.mkdir(parents=True, exist_ok=True)
        state.update(status='failed', reason=reason, finished_at=controller.now(),
                     cost_usd=round(models.spent(run_dir / 'calls.jsonl'), 4))
        (run_dir / 'run.json').write_text(json.dumps(state, indent=1, sort_keys=True) + '\n')
    if cut_off(state):
        QUOTA.append(name)
        return f'{name}: cut off by the account\'s usage limit; it is redone when the batch is resumed'
    return f'{name}: {state.get("status")}, ${state.get("cost_usd")}, {(time.time() - started) / 60:.0f} min'


RUNNING = {}    # pid of each run in progress -> its run directory, for an interrupted batch
INTERRUPTED = []    # non-empty once the batch was interrupted: its runs stay unfinished, to be redone
OUT_OF_QUOTA = ("You've hit your", 'usage limit', 'rate limit')   # a model call refused by the account
QUOTA = []      # non-empty once a run was cut off by the account's limit: start no more runs


def cut_off(state):
    """Whether a run ended because the account ran out of model calls, not because of the arm."""
    return state.get('status') == 'failed' and any(m in (state.get('reason') or '') for m in OUT_OF_QUOTA)


def selected(args):
    """The (arm, task, repeat) jobs in their fixed shuffled order, narrowed to what was asked for."""
    rows = table()
    jobs = [(arm, task, rep) for task in rows for arm in ARMS for rep in range(1, args.repeats + 1)]
    if not args.file_order:
        random.Random(SEED).shuffle(jobs)
    wanted = [t for t in rows if not args.tasks or any(t.startswith(w) for w in args.tasks)]
    return [job for job in jobs if job[0] in args.arms and job[1] in wanted]


def batch(args):
    jobs = selected(args)
    def done(arm, task, rep):   # finished, and not cut off by the account's usage limit
        state = controller.read_json(ROOT / 'history' / run_name(args.prefix, arm, task, rep) / 'run.json')
        return 'finished_at' in state and not cut_off(state)
    todo = [(arm, task, rep) for arm, task, rep in jobs if not done(arm, task, rep)]
    print(f'{len(jobs)} runs selected, {len(todo)} to do as history/{args.prefix}_ARM_pwb_NNN; '
          f'model {args.model}')
    if args.dry:
        print('\n'.join(run_name(args.prefix, arm, task, rep) for arm, task, rep in todo))
        return
    if not runtime.blender() or runtime.output_profile() != 'render':   # one renderer for every arm
        raise SystemExit('ablation: every arm renders with Blender; set CHRONO_AGENTIC_BLENDER '
                         '(.runtime/blender-4.5.3/blender) on a machine with the render profile')
    if not source()['clean']:
        print('warning: infra/, skills/ or this script differ from the commit; runs record clean=false')
    if subprocess.run(['nvidia-smi', '-i', runtime.gpu()], capture_output=True).returncode:
        raise SystemExit(f'no GPU {runtime.gpu()} here; set CHRONO_AGENTIC_GPU')
    logs = ROOT / '.runtime' / args.prefix
    logs.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        try:
            futures = [pool.submit(job, arm, task, rep, args, logs) for arm, task, rep in todo]
            for count, done in enumerate(as_completed(futures), 1):
                print(f'[{count}/{len(todo)}] {done.result()}', flush=True)
        except KeyboardInterrupt:
            INTERRUPTED.append(True)
            pool.shutdown(cancel_futures=True, wait=False)
            for pid, run_dir in list(RUNNING.items()):
                stop(pid)
                stop(launching(run_dir))
            raise SystemExit('interrupted; the same command resumes')
    collect(args)
    if QUOTA:
        raise SystemExit(f'stopped: the account reached its usage limit ({len(QUOTA)} run(s) cut off); '
                         'the same command redoes them once it resets')


def status(args):
    """Where the batch stands: finished runs by status, runs started and not finished, runs not
    started, the money spent, and a rough time left at `--jobs` runs at a time."""
    now = datetime.now(timezone.utc)
    finished, started, waiting = [], [], 0
    for arm, task, rep in selected(args):
        run_dir = ROOT / 'history' / run_name(args.prefix, arm, task, rep)
        state = controller.read_json(run_dir / 'run.json')
        if 'finished_at' in state and not cut_off(state):
            finished.append(state)
        elif 'started_at' in state:
            started.append((run_dir, state))
        else:
            waiting += 1
    total = len(finished) + len(started) + waiting
    counts = {}
    for state in finished:
        counts[state.get('status')] = counts.get(state.get('status'), 0) + 1
    spent = sum(float(state.get('cost_usd') or 0) for state in finished)
    spent += sum(models.spent(run_dir / 'calls.jsonl') for run_dir, _ in started)
    walls = [minutes(state) for state in finished if minutes(state) != '']
    kinds = ', '.join(f'{n} {s}' for s, n in sorted(counts.items(), key=str))
    print(f'{now.astimezone():%Y-%m-%d %H:%M}  {args.prefix}: {len(finished)}/{total} finished'
          + (f' ({kinds})' if kinds else '') + f', {len(started)} started, {waiting} not started; ${spent:.0f} spent')
    if finished:
        videos = sum(delivered(ROOT / 'history' / run_name(args.prefix, s['arm'], s['task'], s['repeat']))[1]
                     is not None for s in finished)
        print(f'  {videos} of the finished runs made a video')
    for run_dir, state in started:
        age = (now - datetime.fromisoformat(state['started_at'])).total_seconds() / 60
        print(f'  started  {run_dir.name}: {age:.0f} min, {len(list(run_dir.glob("iteration_*")))} iterations, '
              f'${models.spent(run_dir / "calls.jsonl"):.1f}')
    if walls:
        mean = sum(walls) / len(walls)
        ahead = waiting * mean + sum(max(mean - (now - datetime.fromisoformat(s['started_at'])).total_seconds() / 60, 0)
                                     for _, s in started)
        print(f'  mean run {mean:.0f} min; about {ahead / args.jobs / 60:.1f} h left at {args.jobs} at a time')


# -- export -----------------------------------------------------------------------------------

def delivered(run_dir):
    """The iteration a run delivered and its video: the accepted one, else the best one, else
    the last iteration that has a video. (None, None) when the run made no video."""
    state = controller.read_json(Path(run_dir) / 'run.json')
    named = state.get('accepted_iteration') or state.get('best_iteration')
    for it in [Path(run_dir) / named] if named else sorted(Path(run_dir).glob('iteration_*'), reverse=True):
        videos = [it / 'video.mp4'] if (it / 'video.mp4').is_file() else sorted(it.glob('cam/*.mp4'))
        if videos:
            return it, videos[0]
    return None, None


def minutes(state):
    if 'started_at' not in state or 'finished_at' not in state:
        return ''
    spent = datetime.fromisoformat(state['finished_at']) - datetime.fromisoformat(state['started_at'])
    return round(spent.total_seconds() / 60, 1)


def collect(args):
    """Copy each run's delivered video to outputs/PREFIX/ARM/TASK.mp4 and write index.csv.

    A run that has not finished, or that the account's usage limit cut off, is not a result:
    it is left out of the index until it is redone."""
    out = ROOT / 'outputs' / args.prefix
    rows, missing = [], []
    tasks = table()
    for arm, task, rep in sorted(selected(args)):
        run_dir = ROOT / 'history' / run_name(args.prefix, arm, task, rep)
        state = controller.read_json(run_dir / 'run.json')
        if 'finished_at' not in state or cut_off(state):
            missing.append((arm, task, rep))
            continue
        it, video = delivered(run_dir)
        target = out / arm / f'{task}_r{rep}.mp4'
        if video:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(video, target)
        rows.append({'arm': arm, 'task': task, 'tier': tasks[task]['tier'], 'repeat': rep,
                     'prompt': tasks[task]['physics_prompt'],
                     'video': str(target.relative_to(ROOT)) if video else '',
                     'run': str(run_dir.relative_to(ROOT)), 'iteration': it.name if it else '',
                     'status': state.get('status', ''), 'launches': len(list(run_dir.glob('iteration_*'))),
                     'cost_usd': state.get('cost_usd', ''), 'wall_min': minutes(state)})
    out.mkdir(parents=True, exist_ok=True)
    index = out / 'index.csv'
    key = lambda row: (row['arm'], row['task'], int(row['repeat']))   # noqa: E731
    # a batch narrowed to some arms or tasks updates their rows and keeps every other one
    kept = {key(row): row for row in (csv.DictReader(index.open()) if index.is_file() else [])}
    kept.update({key(row): row for row in rows})
    for gone in missing:
        kept.pop(gone, None)
    rows = [kept[k] for k in sorted(kept)]
    if not rows:
        print('no finished runs to index yet')
        return
    with open(index, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{sum(bool(row["video"]) for row in rows)} videos of {len(rows)} runs in {out.relative_to(ROOT)}/'
          + (f'; {len(missing)} run(s) unfinished or cut off, left out' if missing else ''))


def main():
    global TASKS
    internal = {'one': one, 'execute': execute, 'launch': lambda *a: print(launch(*a))}
    if len(sys.argv) > 1 and sys.argv[1] in internal:
        return internal[sys.argv[1]](*sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', nargs='?', choices=('run', 'collect', 'status'), default='run')
    parser.add_argument('--prefix', default='abl40', help='run-name prefix (default abl40)')
    parser.add_argument('--arms', nargs='+', choices=list(ARMS), default=list(ARMS))
    parser.add_argument('--tasks', nargs='+', help='only these tasks, by id prefix (pwb_005)')
    parser.add_argument('--repeats', type=int, default=1, help='runs per arm of every task (default 1)')
    parser.add_argument('--model', default=MODEL, help=f'builder and judge model (default {MODEL})')
    parser.add_argument('--jobs', type=int, default=3, help='runs at a time (default 3)')
    parser.add_argument('--hours', type=float, default=4, help='wall-clock limit of one run (default 4)')
    parser.add_argument('--table', type=Path, default=TASKS,
                        help='task table with columns task, tier, physics_prompt (default tasks.csv here)')
    parser.add_argument('--file-order', action='store_true',
                        help="start the runs in the table's order instead of the seeded shuffle")
    parser.add_argument('--dry', action='store_true', help='list what would run and start nothing')
    args = parser.parse_args()
    TASKS = args.table.resolve()
    return {'run': batch, 'collect': collect, 'status': status}[args.command](args)


if __name__ == '__main__':
    main()
