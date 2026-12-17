"""The only code that launches simulations, owns iteration state and accepts results.

- Simulations run pinned to the configured GPU, without a lock; only mesh generation
  takes one (`gpu_slot`).
- Iterations are immutable: inputs are copied in and hashed, a launched iteration is
  never relaunched, and a changed input is refused.
- Acceptance records the hash of every artifact; `verify` re-checks them.

- An iteration whose `simulation.py`, assets and spec entities equal an earlier one's is
  not solved again: the worker renders it from that iteration's recorded poses.

One iteration (`history/<run>/iteration_NNN/`) holds the inputs `simulation.py`,
`look.py` and `spec.json` (plus `assets/`), `run.log`, the script's outputs (`data/`,
`plots/`, `cam/`), `telemetry.npz`, `poses.npz`, `evidence/` and `record.json`.
"""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from infra import checks, media, runtime, spec as spec_module
from infra.sim.pipeline_runtime import POSES

ROOT = runtime.ROOT
INPUTS = ('simulation.py', 'spec.json')
LOOK = 'look.py'          # how the scene looks; optional, and never a reason to solve again
PICTURED = (*INPUTS, LOOK, 'assets', 'look_assets')   # every file the first frame is drawn from
PREVIEW = 'preview'       # the first frame of each camera, left in the workspace by every check
CHECKS_LEFT = '.checks_left'   # ./check runs left before the controller renews them; absent = no limit
NO_ROUTE = ('a vehicle is driven here but no entity has a `route`: give the vehicle the line it must '
            'travel along, so that leaving the road is measured')

NO_STANDS = ('a URDF robot is simulated here but no entity has `stands`: list the trunk of every robot that '
             'walks or stands on legs, with the times it must be up, so that a fall is measured. For a robot '
             'without legs (an arm, a rover) give one of its bodies `stands` with empty `windows`')


class ControllerError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(root, relative_to=None):
    base = Path(relative_to or root)
    return {str(p.relative_to(base)): sha256(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def record(it):
    return read_json(Path(it) / 'record.json')


_RECORDS = threading.Lock()     # the judge and the viewer of one run write side by side


def update_record(it, **fields):
    with _RECORDS:
        value = {**record(it), **fields}
        path = Path(it) / 'record.json'
        path.with_suffix('.tmp').write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
        os.replace(path.with_suffix('.tmp'), path)
    return value


# -- iterations ---------------------------------------------------------------------

def new_iteration(run_dir, workspace):
    """Copy the builder's current inputs into the next immutable iteration."""
    run_dir, workspace = Path(run_dir).resolve(), Path(workspace).resolve()
    missing = [name for name in INPUTS if not (workspace / name).is_file()]
    if missing:
        raise ControllerError(f'the builder did not write {", ".join(missing)}')
    it = run_dir / f'iteration_{len(list(run_dir.glob("iteration_*"))):03d}'
    it.mkdir(parents=True)
    for name in (*INPUTS, LOOK):
        if (workspace / name).is_file():
            shutil.copy2(workspace / name, it / name)
    for folder in ('assets', 'look_assets'):
        if (workspace / folder).is_dir():
            shutil.copytree(workspace / folder, it / folder)
    inputs = {name: digest for name, digest in tree_hashes(it).items()}
    update_record(it, phase='prepared', created_at=now(), inputs=inputs)
    return it


def changed_inputs(it):
    return [name for name, digest in record(it).get('inputs', {}).items()
            if not (Path(it) / name).is_file() or sha256(Path(it) / name) != digest]


def ensure_inputs_unchanged(it):
    for name in changed_inputs(it):
        raise ControllerError(f'{Path(it).name}: input {name} changed after it was recorded')


# -- running the worker ---------------------------------------------------------------

@contextmanager
def gpu_slot(use='meshes'):
    """Hold the configured GPU for one mesh generation at a time. Nothing else locks it."""
    lock = ROOT / '.runtime' / f'gpu{runtime.gpu()}.{use}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


LOG_LIMIT = 50 * 1024 * 1024     # run.log keeps the first and the last half of this


def keep_ends(stream, path, limit=LOG_LIMIT):
    """Copy a process's output to `path`, keeping its first and its last `limit` / 2 bytes."""
    half, written, tail, dropped = limit // 2, 0, bytearray(), 0
    with open(path, 'wb') as log:
        for chunk in iter(lambda: stream.read1(1 << 16), b''):
            if written < half:
                head = chunk[:half - written]
                log.write(head)
                log.flush()
                written += len(head)
                chunk = chunk[len(head):]
            tail += chunk
            if len(tail) > half:
                dropped += len(tail) - half
                del tail[:len(tail) - half]
        if dropped:
            log.write(f'\n[... {dropped} bytes of output left out ...]\n'.encode())
        log.write(tail)


def run_worker(directory, *extra, timeout=None):
    """Run the worker on `directory`, for as long as it takes or at most `timeout` seconds;
    return its exit record."""
    command = [runtime.python(), '-m', 'infra.sim.worker', str(directory), *extra]
    if runtime.blender() and runtime.output_profile() == 'render':
        command.append('--blender')            # Blender draws the frames, not the Chrono camera
    env = runtime.worker_env()
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    copier = threading.Thread(target=keep_ends, args=(proc.stdout, Path(directory) / 'run.log'))
    copier.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        proc.wait()
        copier.join()
        return {'exit_code': 1, 'error': f'the run did not finish in {timeout:g} s and was stopped; '
                                         'check for a stalled solver or GPU'}
    copier.join()
    exit_path = Path(directory) / 'exit.json'
    result = read_json(exit_path) or {'exit_code': proc.returncode, 'error': 'the worker vanished: '
                                      + (Path(directory) / 'run.log').read_text(errors='replace')[-2000:]}
    exit_path.unlink(missing_ok=True)
    return result


# -- preflight: spec, static check, smoke run -------------------------------------------

def preflight(workspace, profile, run_dir=None):
    """Cheap checks before a full launch. Returns every defect found.

    With `run_dir`, a workspace whose motion an iteration of that run has already solved is
    checked over the whole of that motion, not only its first steps.
    """
    workspace = Path(workspace).resolve()
    try:
        scene = spec_module.load(workspace / 'spec.json')
    except (OSError, ValueError) as exc:
        return [checks.finding('spec', 'spec.json', 'defect', f'unreadable: {exc}')]
    found = [checks.finding('spec', 'spec.json', 'defect', p)
             for p in spec_module.check_spec(scene, workspace, profile)]
    found += [checks.finding('static', name, 'defect', p)
              for name in ('simulation.py', LOOK) if (workspace / name).is_file()
              for p in checks.lint_source((workspace / name).read_text())]
    source = (workspace / 'simulation.py').read_text()
    drives = 'pychrono.vehicle' in source
    if drives and not any('route' in e for e in scene.get('entities', []) if isinstance(e, dict)):
        found.append(checks.finding('spec', 'spec.json', 'defect', NO_ROUTE))
    entities = [e for e in scene.get('entities', []) if isinstance(e, dict)]
    if 'ChParserURDF' in source and not any('stands' in e for e in entities):
        found.append(checks.finding('spec', 'spec.json', 'defect', NO_STANDS))
    if found:
        return found
    return checks.defects(smoke_run(workspace, scene, run_dir and solved_earlier(run_dir, workspace)))


@contextmanager
def scratch_run(workspace, *how, timeout=None):
    """Run the worker on a scratch copy of the workspace; yield the copy and the worker's result."""
    scratch = ROOT / '.runtime' / 'smoke' / uuid.uuid4().hex[:12]
    scratch.mkdir(parents=True)
    try:
        for name in PICTURED:
            if (workspace / name).is_dir():
                shutil.copytree(workspace / name, scratch / name)
            elif (workspace / name).is_file():
                shutil.copy2(workspace / name, scratch / name)
        yield scratch, run_worker(scratch, *how, timeout=timeout)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _broken(result):
    return [checks.finding('smoke_run', 'simulation.py', 'defect',
                           'failed during construction or the solve:\n' + result.get('error', '')[-2500:])]


SMOKE_TIMEOUT = 600       # seconds a short solve may take before it counts as hung


def smoke_run(workspace, scene, earlier=None):
    """Run a scratch copy without rendering; check construction, naming and the cameras.

    Normally that is the first 0.5 to 1 seconds. When `earlier` already solved this
    motion it is replayed instead, which checks the cameras over all of it. In both cases
    the first frame of each camera is left in `workspace/preview/` for the builder, drawn
    by Blender when the launch will be; a scene Blender cannot draw is a defect.
    """
    # Free motion and path followers need time to develop measurable displacement.
    moving = any('route' in e or (e['moves'] and not e.get('rests_on')) for e in scene['entities'])
    seconds = min(scene['duration'], 1.0 if moving else 0.5)
    how = ('--replay', str(earlier), '--preview') if earlier else ('--smoke-seconds', str(seconds))
    with scratch_run(workspace, *how, timeout=None if earlier else SMOKE_TIMEOUT) as (scratch, result):
        if result.get('exit_code'):
            _keep_first_frames(scratch / 'cam', workspace / PREVIEW)
            return result.get('findings') or _broken(result)
        picture = []
        if (scratch / 'blender_export').is_dir():       # the first frame as the launch will draw it
            try:
                render_blender(scratch)
            except media.MediaError as exc:
                picture = [checks.finding('blender', LOOK, 'defect', str(exc))]
        _keep_first_frames(scratch / 'cam', workspace / PREVIEW)
        return picture + checks.run_checks(scratch / 'telemetry.npz', scene, full_run=bool(earlier))


def _keep_first_frames(source, target):
    """Replace `target` with the first frame of each camera in `source`."""
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for camera in source.glob('*/'):
        frames = media.ordered_pngs(camera)
        if frames:
            shutil.copyfile(frames[0], target / f'{camera.name}.png')


def take_check(workspace):
    """Use up one of the `./check` runs the builder may make before they are renewed; how many
    are left, or None when no limit is set. Raises, using none up, when none is left."""
    counter = Path(workspace) / CHECKS_LEFT
    if not counter.is_file():
        return None
    left = int(counter.read_text())
    if left <= 0:
        raise ControllerError('no ./check is left for now: answer now with the best '
                              'version you have')
    counter.write_text(str(left - 1))
    return left - 1


def pictured(workspace):
    """One digest of every file the first frame is drawn from, to tell whether a preview is current."""
    workspace, digest = Path(workspace), hashlib.sha256()
    for name in PICTURED:
        path = workspace / name
        files = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
        for file in (f for f in files if f.is_file()):
            digest.update(f'{file.relative_to(workspace)}\0{sha256(file)}\0'.encode())
    return digest.hexdigest()


# -- execution -------------------------------------------------------------------------

def motion_inputs(directory):
    """What decides the motion: `simulation.py`, the assets and the spec without its cameras."""
    directory = Path(directory)
    files = [directory / 'simulation.py', *sorted(p for p in directory.glob('assets/**/*') if p.is_file())]
    scene = read_json(directory / 'spec.json')
    return ({str(p.relative_to(directory)): sha256(p) for p in files},
            {key: value for key, value in scene.items() if key != 'cameras'})


def replayable(source):
    return (source / POSES).is_file()


def solved_earlier(run_dir, directory):
    """The latest iteration of the run, other than `directory`, that solved the same motion and
    kept its poses, if any. `directory` is a later iteration or the builder's workspace."""
    wanted, directory = motion_inputs(directory), Path(directory).resolve()
    for other in sorted(Path(run_dir).glob('iteration_*'), reverse=True):
        if other.resolve() != directory and replayable(other) and motion_inputs(other) == wanted:
            return other
    return None


def render_blender(it):
    executable = runtime.blender()
    if not executable:
        raise media.MediaError('Blender missing: configure CHRONO_AGENTIC_BLENDER')
    command = [executable, '--background', '--factory-startup', '--python-exit-code', '1',
               '--python', str(ROOT / 'infra/sim/blender_render.py')]
    with (it / 'blender.log').open('wb') as log:
        try:
            env = runtime.worker_env({'CHRONO_AGENTIC_BLENDER_IMPORTER': str(runtime.blender_importer())})
            done = subprocess.run(command, cwd=it, env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        except OSError as exc:
            raise media.MediaError(f'Blender launch failed: {exc}') from exc
    if done.returncode:
        detail = (it / 'blender.log').read_text(errors='replace')[-1500:]
        raise media.MediaError(f'Blender render failed: {detail}')


def execute(it, scene, *, replay_from=None, unchecked=False):
    """Launch the iteration once and record what happened.

    `unchecked` allows a fallback video despite final review defects. Live physics
    failures still stop the solve, and all findings are recorded."""
    it = Path(it).resolve()
    ensure_inputs_unchanged(it)
    if record(it).get('phase') != 'prepared':
        raise ControllerError(f'{it.name} was already launched; iterations are never relaunched')
    earlier = Path(replay_from).resolve() if replay_from is not None else solved_earlier(it.parent, it)
    if earlier is not None and ((not replayable(earlier))
                                or motion_inputs(earlier) != motion_inputs(it)):
        raise ControllerError('replay source has no poses or different motion inputs')
    update_record(it, phase='running', started_at=now(), gpu=runtime.gpu(),
                  replayed=earlier.name if earlier else None)
    started = time.time()
    args = ['--replay', str(earlier)] if earlier else []
    if unchecked:
        args.append('--unchecked')
    result = run_worker(it, *args)
    worker_seconds = round(time.time() - started, 2)
    rewritten = changed_inputs(it)
    if rewritten:      # the iteration could never be accepted: its inputs would not match their record
        result = {**result, 'exit_code': result.get('exit_code') or 1,
                  'error': f'simulation.py rewrote its own input(s) while it ran: {", ".join(rewritten)}. '
                           'Inputs must stay as written; put a file the script generates under data/ instead'}
    render_seconds = None
    findings = result.get('findings') or checks.run_checks(it / 'telemetry.npz', scene)
    try:
        if (not result['exit_code'] and (it / 'blender_export').is_dir()
                and (unchecked or not checks.defects(findings))):
            render_start = time.monotonic()
            try:
                render_blender(it)
            finally:
                render_seconds = round(time.monotonic() - render_start, 2)
        made = media.assemble_videos(it)
    except media.MediaError as exc:
        made, result = {}, {**result, 'exit_code': result.get('exit_code') or 1, 'error': str(exc)}
    if result.get('rejected_by_checks'):
        phase = 'rejected_by_checks'
    elif result.get('exit_code'):
        phase = 'crashed'
    elif checks.defects(findings) and not (unchecked and made.get('videos')):
        phase = 'rejected_by_checks'      # the script never called physics_ready
    elif runtime.output_profile() == 'render' and not made.get('videos'):
        phase, result['error'] = 'crashed', 'render profile but no camera frames were saved'
    else:
        phase = 'executed'
    return update_record(it, phase=phase, finished_at=now(), seconds=round(time.time() - started, 1),
                         error=result.get('error', '')[-4000:], checks=findings, media=made,
                         worker_seconds=worker_seconds, blender_seconds=render_seconds)


def build_evidence(it, scene):
    """Telemetry plot, the frames a viewer sees, a sheet per stage of the process (key frames at
    the telemetry's events when there is none) and subject close-ups for an executed iteration;
    `picture` lists what those frames show to be broken."""
    it = Path(it).resolve()
    out = it / 'evidence'
    out.mkdir(exist_ok=True)
    telemetry = checks.Telemetry(it / 'telemetry.npz') if (it / 'telemetry.npz').is_file() else None
    plot = media.telemetry_plot(telemetry, scene, out / 'telemetry.png') if telemetry else None
    filmed = bool(record(it).get('media', {}).get('videos'))
    stages = media.process_frames(it, scene, out) if filmed else []
    sheets = media.key_frames(it, telemetry, scene, out) if filmed and not stages else []
    viewer, picture = media.viewer_frames(it, scene, out) if filmed else (None, [])
    crops, measured = media.closeups(it, telemetry, scene, out) if filmed and telemetry else ([], {})
    evidence = {'telemetry_plot': plot and str(Path(plot).relative_to(it)),
                'viewer_frames': viewer and dict(viewer, sheet=str(Path(viewer['sheet']).relative_to(it)),
                                                 stills=[str(Path(p).relative_to(it))
                                                         for p in viewer['stills']]),
                'picture': picture,
                'key_frames': [dict(s, sheet=str(Path(s['sheet']).relative_to(it))) for s in sheets],
                'process_frames': [dict(s, sheet=str(Path(s['sheet']).relative_to(it))) for s in stages],
                'closeups': [str(Path(c).relative_to(it)) for c in crops], 'image': measured,
                'plots': sorted(str(p.relative_to(it)) for p in it.glob('plots/*.png'))}
    update_record(it, evidence=evidence)
    return evidence


# -- acceptance --------------------------------------------------------------------------

def artifact_hashes(it):
    return {name: digest for name, digest in tree_hashes(it).items() if name != 'record.json'}


def deliver(it):
    """Combine an iteration's cameras into `video.mp4`, the first camera of the spec as the main picture."""
    cameras = spec_module.load(Path(it) / 'spec.json').get('cameras', [])
    return media.combine(it, [camera['name'] for camera in cameras])


def accept(it):
    """Accept an executed iteration: make the delivered video, hash everything."""
    ensure_inputs_unchanged(it)
    if record(it).get('phase') != 'executed':
        raise ControllerError(f'{Path(it).name} cannot be accepted from phase {record(it).get("phase")}')
    deliver(it)
    update_record(it, phase='accepted', accepted_at=now(), artifacts=artifact_hashes(it))


def verify(it):
    """Recompute every artifact hash of an accepted iteration; return the mismatches."""
    stored = record(it).get('artifacts')
    if not stored:
        return [f'{Path(it).name} is not accepted']
    current = artifact_hashes(it)
    return sorted(name for name in stored.keys() | current.keys() if stored.get(name) != current.get(name))
