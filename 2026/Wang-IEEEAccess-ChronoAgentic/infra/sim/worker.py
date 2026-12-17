"""Run one iteration's `simulation.py` exactly once, inside the PyChrono process.

Usage (controller only): python -m infra.sim.worker ITERATION
                                 [--smoke-seconds S | --preview [--replay EARLIER] [--no-frame]] [--blender]
                                 [--unchecked]

The worker records telemetry, runs the script, and at `physics_ready` runs the
deterministic checks on that telemetry; defects stop the run before any rendering.
It always writes `exit.json` last. `--smoke-seconds` makes a smoke run: it stops cleanly
after S seconds of simulated time and renders the first frame of each camera.
`--unchecked` skips final checks at `physics_ready`. Live checks still apply to
scenes with a spec. The single-agent ablation has no spec.

`--replay EARLIER` renders again without solving: `EARLIER` is an iteration with the
same `simulation.py`, so its motion is this one's. Every solver step is replaced by
moving the bodies to the poses that run recorded, and its body telemetry and numeric
output are kept; only the cameras and what they see are new. With `--preview` it stops
before rendering, like a smoke run, so the cameras can be checked over the whole motion
in a second.
"""
import argparse
import faulthandler
import json
import os
import runpy
import shutil
import sys
import traceback
from pathlib import Path

from infra.sim.fluid_cache import PARTICLES
from infra.sim import gpu_binding

SIM = Path(__file__).resolve().parent


class SmokeDone(BaseException):
    """Raised to end a run that is only a check: after a smoke run's steps, or before rendering."""


class ChecksFailed(BaseException):
    def __init__(self, findings):
        self.findings = findings
        from infra import checks
        super().__init__('; '.join(f'{f["target"]}: {f["detail"]}' for f in checks.defects(findings)))


def monitor_solve(recorder, args):
    if args.replay or args.preview or not Path('spec.json').is_file():
        return
    seconds = args.smoke_seconds
    from infra import checks
    scene = json.loads(Path('spec.json').read_text())
    monitor = checks.PhysicsMonitor(scene)
    recorder.stop_at = seconds

    def check_contacts(depths):
        failed = monitor.penetration(depths)
        if failed:
            raise ChecksFailed(failed)

    def sample(t, row):
        if len(recorder.times) == 1:
            failed = monitor.construction(recorder.system)
            if failed:
                raise ChecksFailed(failed)
        failure = monitor.sample(t, row, recorder.samples[0])
        if failure:
            raise ChecksFailed([failure])
        if seconds and t >= seconds:
            raise SmokeDone()

    recorder.on_contacts = check_contacts
    recorder.on_sample = sample


def replay_steps(earlier):
    """Replace every solver step by the poses `earlier` recorded at the camera rate."""
    import numpy as np
    import pychrono as chrono
    import pipeline_runtime
    import telemetry
    with np.load(earlier / pipeline_runtime.POSES) as stored:
        times, frames = stored['times'], stored['frames']
        rows = {key: k for k, key in enumerate(stored['keys'].tolist())}
        pipeline_runtime.crushed_before = {name[len('crumple_'):]: stored[name] for name in stored.files
                                           if name.startswith('crumple_')}
    shown = {}

    def replayed(system_of):
        def step(owner, h):
            system = system_of(owner)
            system.SetChTime(system.GetChTime() + h)
            frame = max(0, int(np.searchsorted(times, system.GetChTime() + 1e-9, side='right')) - 1)
            if shown.get(id(owner)) == frame:
                return
            shown[id(owner)] = frame
            for body, key in zip(system.GetBodies(), pipeline_runtime.body_keys(system)):
                if key in rows:
                    pose = frames[frame, rows[key]]
                    body.SetPos(chrono.ChVector3d(*map(float, pose[:3])))
                    body.SetRot(chrono.ChQuaterniond(*map(float, pose[3:])))
        return step

    for cls, method, system_of in telemetry.steppers():
        setattr(cls, method, replayed(system_of))
    pipeline_runtime.replaying = True


def keep_solved(earlier):
    """After a replay: the bodies' telemetry and the numeric output are the earlier run's."""
    import numpy as np
    with np.load(earlier / 'telemetry.npz') as old, np.load('telemetry.npz') as new:
        nearest = np.clip(np.searchsorted(new['times'], old['times']), 0, len(new['times']) - 1)
        merged = {**{name: old[name] for name in old.files},
                  'camera_names': new['camera_names'], 'cameras': new['cameras'][nearest]}
    np.savez('telemetry.tmp.npz', **merged)
    os.replace('telemetry.tmp.npz', 'telemetry.npz')
    for name in ('data', 'plots'):
        if (earlier / name).is_dir():
            shutil.copytree(earlier / name, name, dirs_exist_ok=True)


def stop_for_preview():
    raise SmokeDone()


def at_physics_ready(args, flush):
    """Short scenes can reach physics_ready before the smoke deadline."""
    if args.smoke_seconds or args.preview:
        return stop_for_preview
    return flush if args.unchecked else lambda: check_physics(flush)


def check_physics(flush):
    """The `physics_ready` hook: flush telemetry and fail the run on any defect."""
    from infra import checks
    flush()
    scene = json.loads(Path('spec.json').read_text())
    findings = checks.run_checks('telemetry.npz', scene)
    if checks.defects(findings):
        raise ChecksFailed(findings)
    print('[worker] physics checks passed; rendering', flush=True)


def restore_particles(args):
    shown = not args.preview or (args.blender and not args.no_frame)
    if args.replay and shown and (args.replay / PARTICLES).is_file():
        shutil.copyfile(args.replay / PARTICLES, PARTICLES + '.tmp')
        os.replace(PARTICLES + '.tmp', PARTICLES)


def what_to_keep(pipeline_runtime, args, full_run):
    """Tell the bridge what this kind of run records and who draws its frames."""
    # Blender draws every frame that is shown, the first frame of a check included.
    pipeline_runtime.blender_capture = args.blender and not args.no_frame
    if pipeline_runtime.blender_capture:
        pipeline_runtime.watch_scene()
    pipeline_runtime.record_particles = full_run or pipeline_runtime.blender_capture
    pipeline_runtime.first_particles_only = not full_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('iteration')
    parser.add_argument('--smoke-seconds', type=float)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--no-frame', action='store_true')
    parser.add_argument('--blender', action='store_true')
    parser.add_argument('--unchecked', action='store_true')
    args = parser.parse_args()
    gpu_binding.protect()
    faulthandler.enable(all_threads=True)
    iteration = os.path.realpath(args.iteration)
    os.chdir(iteration)
    sys.path[:0] = [str(SIM), iteration]
    import pipeline_runtime
    import telemetry
    full_run = not (args.smoke_seconds or args.preview)
    what_to_keep(pipeline_runtime, args, full_run)
    print(f'[worker] pid={os.getpid()} CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}',
          flush=True)
    result = {'exit_code': 0, 'error': '', 'rejected_by_checks': False}
    if args.replay:
        replay_steps(args.replay)
    recorder = telemetry.start('telemetry.npz')
    # Only the script's own calls count: the deferred render and a replay move bodies themselves.
    recorder.solving = lambda: not (pipeline_runtime.placing or pipeline_runtime.replaying)
    pipeline_runtime.on_track = recorder.tracks.__setitem__
    pipeline_runtime.read_cameras = recorder.camera_poses

    def flush():
        recorder.flush()
        if args.replay and os.path.isfile('telemetry.npz'):
            keep_solved(args.replay)
    try:
        monitor_solve(recorder, args)
        restore_particles(args)
        pipeline_runtime.on_physics_ready = at_physics_ready(args, flush)
        sys.argv = ['simulation.py']
        runpy.run_path('simulation.py', run_name='__main__')
    except SmokeDone:
        print('[worker] stopped before rendering', flush=True)
        if not args.no_frame:
            pipeline_runtime.preview()
    except ChecksFailed as exc:
        result.update(exit_code=1, error=f'physics checks failed: {exc}', rejected_by_checks=True,
                      findings=exc.findings)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            code = exc.code if isinstance(exc.code, int) else 1
            result.update(exit_code=code, error=f'SystemExit: {exc.code}')
    except BaseException:
        result.update(exit_code=1, error=traceback.format_exc()[-8000:])
    finally:
        Path(PARTICLES + '.tmp').unlink(missing_ok=True)
        try:
            flush()
        except Exception as exc:   # telemetry must never hide the script's own result
            print(f'[worker] telemetry flush failed: {exc}', file=sys.stderr)
        if result['error']:
            print(result['error'], file=sys.stderr, flush=True)
        print(f'[worker] exit={result["exit_code"]}', flush=True)
        Path('exit.json').write_text(json.dumps(result))
    sys.exit(result['exit_code'])


if __name__ == '__main__':
    main()
