import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'docs/pwb160/run.py'
spec = importlib.util.spec_from_file_location('pwb160_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_resume_preserves_attempts_and_requires_video(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    base = tmp_path / 'history/demo'
    for folder, status in [(base, 'budget_reached'), (base.with_name('demo_attempt2'), 'accepted')]:
        folder.mkdir(parents=True)
        state = {'finished_at': 'now', 'status': status, 'accepted_iteration': 'iteration_001'}
        (folder / 'run.json').write_text(json.dumps(state))
    assert runner.next_run('demo', False) == ('demo', 'budget_reached')
    assert runner.next_run('demo', True) == ('demo_attempt3', None)
    video = folder / 'iteration_001/cam/sensor_main.mp4'
    video.parent.mkdir(parents=True)
    video.touch()
    assert runner.next_run('demo', True) == ('demo_attempt3', None)
    video.write_bytes(b'video')
    assert runner.next_run('demo', True) == ('demo_attempt2', 'accepted')


def test_auth_failure_stops_before_next_demo(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'check_gpu', lambda gpu: None)

    def fail_auth(command, **kwargs):
        name = command[command.index('--name') + 1]
        folder = tmp_path / 'history' / name
        folder.mkdir(parents=True)
        state = {'status': 'failed', 'reason': 'criteria call failed: Failed to authenticate',
                 'finished_at': 'now'}
        (folder / 'run.json').write_text(json.dumps(state))

    monkeypatch.setattr(runner.subprocess, 'run', fail_auth)
    with (tmp_path / 'lock').open('w') as lock, pytest.raises(SystemExit, match='--resume'):
        runner.run_batch('demo', {'001': 'first', '002': 'second'}, tmp_path, lock, True)
    assert not (tmp_path / 'demo_pwb_002.txt').exists()
