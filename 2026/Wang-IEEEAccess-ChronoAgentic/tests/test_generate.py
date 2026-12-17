"""Exercise the slash command's single-demo entry point without launching models."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def generate(tmp_path):
    binary = tmp_path / 'bin'
    binary.mkdir()
    shutil.copy(Path(__file__).parents[1] / 'bin/generate', binary)
    runner = binary / 'chrono-agentic'
    runner.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> invoked\nexit 1\n')
    runner.chmod(0o755)

    def invoke(*args):
        return subprocess.run([binary / 'generate', *args], cwd=tmp_path, capture_output=True, text=True)

    return invoke


def test_history(generate, tmp_path):
    demo = tmp_path / 'history/example'
    demo.mkdir(parents=True)
    record = demo / 'run.json'
    record.write_text(json.dumps({'request': 'A rolling ball.'}))
    assert generate('history/example', '--max-iterations', '2').returncode == 1
    command, prompt, flag, name, limit, count = (tmp_path / 'invoked').read_text().splitlines()
    assert (command, flag, limit, count) == ('run', '--name', '--max-iterations', '2')
    assert name != 'example'
    assert Path(prompt) == demo.parent / name / 'prompt.txt'
    assert Path(prompt).read_text().strip() == 'A rolling ball.'
    assert list(demo.iterdir()) == [record]


def test_archived_demo(generate, tmp_path):
    archive = tmp_path / '.runtime/old'
    demo = archive / 'history/match'
    (demo / 'iteration_000').mkdir(parents=True)
    (demo / 'iteration_000/prompt.txt').write_text('Use Policy/walk.onnx and assets/robot/model.')
    (archive / 'Policy').mkdir()
    (archive / 'Policy/walk.onnx').write_bytes(b'policy')
    (archive / 'assets/robot').mkdir(parents=True)
    (archive / 'assets/robot/model').write_bytes(b'robot')
    (tmp_path / 'history').mkdir()
    (tmp_path / 'history/archive').symlink_to(demo.parent)
    assert generate('history/archive/match').returncode == 1
    _, prompt, _, name = (tmp_path / 'invoked').read_text().splitlines()
    assert 'assets/Policy/walk.onnx' in Path(prompt).read_text()
    assets = tmp_path / '.runtime/workspace' / name / 'assets'
    assert (assets / 'Policy/walk.onnx').read_bytes() == b'policy'
    assert (assets / 'robot/model').read_bytes() == b'robot'


@pytest.mark.parametrize('args', [
    ('history/missing',), ('history/',), ('history/a', 'history/b'), ('history/../other',),
    ('request', '--judge', 'false'), ('request', '--max-iterations', '0'),
])
def test_invalid(generate, tmp_path, args):
    (tmp_path / 'other').mkdir()
    (tmp_path / 'other/prompt.txt').write_text('outside')
    assert generate(*args).returncode == 2
    assert not (tmp_path / 'invoked').exists()


def test_fresh_requests(generate, tmp_path):
    prompt = tmp_path / 'prompt/example.txt'
    prompt.parent.mkdir()
    text = '让球滚下斜坡。' * 80
    prompt.write_text(text)
    for value in [text, 'prompt/example.txt', 'prompt/example.txt']:
        assert generate(value).returncode == 1
    copies = list((tmp_path / 'history').glob('*/prompt.txt'))
    assert len(copies) == 3
    assert all(p.read_text() == text for p in copies)


def test_snapshot_assets(generate, tmp_path):
    demo = tmp_path / 'history/example'
    assets = demo / 'iteration_002/assets'
    assets.mkdir(parents=True)
    (assets / 'map').write_text('original')
    (demo / 'prompt.txt').write_text('Drive on assets/map.')
    assert generate('example').returncode == 1
    copied, = (tmp_path / '.runtime/workspace').glob('*/assets/map')
    assert copied.read_text() == 'original'
    copied.write_text('changed')
    assert (assets / 'map').read_text() == 'original'


def test_linked_asset_cannot_escape_snapshot(generate, tmp_path):
    demo = tmp_path / 'history/example'
    assets = demo / 'assets'
    assets.mkdir(parents=True)
    (demo / 'prompt.txt').write_text('Drive.')
    (assets / 'link').symlink_to(tmp_path)
    assert generate('history/example').returncode == 2
    assert not (tmp_path / 'invoked').exists()
    assert list(demo.parent.iterdir()) == [demo]
    assert not list((tmp_path / '.runtime/workspace').iterdir())
