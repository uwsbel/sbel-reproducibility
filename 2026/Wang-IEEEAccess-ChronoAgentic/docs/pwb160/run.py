"""Run all PWB160 scenarios through the current pipeline, on CHRONO_AGENTIC_GPU (default 0).

    python3 docs/pwb160/run.py --dry-run
    python3 docs/pwb160/run.py
    python3 docs/pwb160/run.py --resume --dry-run
    python3 docs/pwb160/run.py --resume
    python3 docs/pwb160/run.py --variant simple

Rerun the same command to skip terminal runs and restart interrupted demos in
fresh history directories. Logs and exact prompt files live in .runtime/pwb160_opus5_<variant>_gpu<id>/.
With --resume, keep accepted demos with a nonempty video in the accepted iteration.
Retry each remaining demo once per invocation with a fresh workspace.
Both roles use Claude Opus 5 with uncapped model spending and the normal iteration limits.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'claude-opus-5'
PROMPTS = ROOT / 'prompt/phyworldbench/upstream/prompt_index_to_prompt.json'


def cases(variant):
    index = json.loads(PROMPTS.read_text())
    ids = [task.split('_')[1] for task in (HERE / 'tasks.txt').read_text().splitlines()]
    if len(ids) != 160 or len(set(ids)) != 160:
        raise ValueError('Expected 160 distinct PWB160 scenarios')
    suffix = {'simple': '1', 'physics': '2'}[variant]
    return {i: index[f'{i}-{suffix}'] for i in ids}


def run_state(directory):
    try:
        return json.loads((directory / 'run.json').read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def accepted_video(directory, state):
    iteration = state.get('accepted_iteration')
    if state.get('status') != 'accepted' or not iteration:
        return False
    folder = directory / iteration
    videos = [folder / 'video.mp4', *(folder / 'cam').glob('sensor_*.mp4')]
    return any(video.is_file() and video.stat().st_size > 0 for video in videos)


def next_run(base, resume):
    """Preserve prior attempts and reuse a completed result when it meets the selected mode."""
    attempt = 1
    while True:
        name = base if attempt == 1 else f'{base}_attempt{attempt}'
        directory = ROOT / 'history' / name
        if not directory.exists():
            return name, None
        state = run_state(directory)
        if state.get('finished_at') and (not resume or accepted_video(directory, state)):
            return name, state['status']
        attempt += 1


def check_gpu(gpu):
    """Check the same device mask the worker will use before spending on model calls."""
    if not gpu.isascii() or not gpu.isdecimal():
        sys.exit('CHRONO_AGENTIC_GPU must be a single GPU index')
    interpreter = json.loads((ROOT / '.runtime/capabilities.json').read_text())['python']
    probe = subprocess.run([interpreter, '-m', 'infra.sim.gpu_binding'], cwd=ROOT,
                           env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu})
    if probe.returncode:
        sys.exit(f'GPU {gpu} failed the CUDA/OptiX preflight. Batch stopped before the next model call.')


def run_batch(batch, prompts, logs, lock, resume):
    counts = Counter()
    for position, (ident, prompt) in enumerate(prompts.items(), 1):
        name, status = next_run(f'{batch}_pwb_{ident}', resume)
        if status is None:
            check_gpu(os.environ.get('CHRONO_AGENTIC_GPU', '0'))
            request = logs / f'{name}.txt'
            request.write_text(prompt + '\n')
            log = logs / f'{name}.log'
            print(f'[{position}/160] Starting {name}  {log}', flush=True)
            with log.open('a') as stream:
                result = subprocess.run(
                    [ROOT / 'bin/chrono-agentic', 'run', request, '--name', name,
                     '--builder-model', MODEL, '--judge-model', MODEL],
                    cwd=ROOT,
                    stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),),
                )
            directory = ROOT / 'history' / name
            state = run_state(directory)
            status = state.get('status')
            if status == 'failed' and 'failed to authenticate' in state.get('reason', '').lower():
                sys.exit(f'{name}: Claude login expired or failed. Sign in and use --resume. See {log}')
            if resume and status == 'accepted' and not accepted_video(directory, state):
                status = 'missing video'
            if not state.get('finished_at'):
                status = f'incomplete (exit {result.returncode})'
        counts[status] += 1
        print(f'[{position}/160] {name}  {status}', flush=True)
    print(', '.join(f'{count} {status}' for status, count in counts.items()))
    return int(counts['accepted'] != len(prompts))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', choices=('simple', 'physics'), default='physics')
    parser.add_argument('--resume', action='store_true', help='retry demos without an accepted video')
    parser.add_argument('--dry-run', action='store_true', help='print the selected prompts and exit')
    args = parser.parse_args()
    prompts = cases(args.variant)
    batch = f'pwb160_opus5_{args.variant}_gpu{os.environ.get("CHRONO_AGENTIC_GPU", "0")}'
    if args.dry_run:
        for ident, prompt in prompts.items():
            name = f'{batch}_pwb_{ident}'
            if args.resume:
                name, status = next_run(name, resume=True)
                if status:
                    continue
            print(f'{name}\t{prompt}')
        return 0
    logs = ROOT / '.runtime' / batch
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'batch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f'{batch} is already running')
        return run_batch(batch, prompts, logs, lock, args.resume)


if __name__ == '__main__':
    sys.exit(main())
