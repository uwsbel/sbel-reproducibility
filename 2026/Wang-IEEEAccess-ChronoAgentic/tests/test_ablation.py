"""The ablation arms (docs/ablation_tiered/ablation.py) with stubbed model calls.

The run tests launch the real skeleton on the configured GPU, as test_orchestrator does.
"""
import csv
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

from infra import models, orchestrator
from test_orchestrator import FakeModels

pytest.importorskip('pychrono')
SCRIPT = Path(__file__).resolve().parents[1] / 'docs/ablation_tiered/ablation.py'
spec = importlib.util.spec_from_file_location('ablation', SCRIPT)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


class Recording(FakeModels):
    """Also keeps what each call was given besides its message."""

    def __call__(self, *, system='', allowed=(), add_dirs=(), **kwargs):
        result = super().__call__(**kwargs)
        # the judge and the self-check overlap, so the last call is not always this one
        mine = [c for c in self.calls if c['role'] == kwargs['role'] and 'system' not in c][-1]
        mine.update(system=system, allowed=list(allowed), add_dirs=list(add_dirs))
        return result


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator.runtime, 'output_profile', lambda: 'render')

    def build(arm, fake):
        monkeypatch.setattr(models, 'call', fake)
        run = ablation.ARMS[arm]('A ball rolls across the ground.', tmp_path / 'run', log=lambda line: None)
        run.workspace = tmp_path / 'workspace'
        return run
    return build


def test_the_tiered_tasks_have_physics_prompts():
    rows = ablation.table()
    assert len(rows) == 40
    tiers = [row['tier'] for row in rows.values()]
    assert (tiers.count('easy'), tiers.count('medium'), tiers.count('hard')) == (10, 15, 15)
    upstream = json.loads((SCRIPT.parents[2] / 'prompt/phyworldbench/upstream/prompt_index_to_prompt.json').read_text())
    assert all(row['physics_prompt'] == upstream[f"{row['id']}-2"] for row in rows.values())
    assert orchestrator.Config(**ablation.CONFIG).build_effort == 'medium'


def test_no_knowledge_prompts_carry_no_skill_and_no_rag():
    builder = ablation.noknow_builder_system('render')
    assert str(models.SKILLS) not in builder and 'skill' not in builder.lower()
    assert './rag' not in builder and './advise' not in builder and './asset' in builder
    assert 'import pipeline_runtime as rec' in builder and '## Your final answer' in builder   # bridge kept
    assert len(builder) < len(models.builder_system('render')) - 10000
    judge = ablation.noknow_judge_system()
    assert 'Rolling and spinning friction are lengths' not in judge and 'notes below' not in judge
    assert 'Accept only when every criterion is satisfied' in judge


def test_single_agent_prompt_has_the_knowledge_and_nothing_of_the_pipeline():
    system = ablation.single_system()
    assert './run' in system and './rag' in system and f'{models.SKILLS}/baseline/render/SKILL.md' in system
    assert './advise' in system and './asset' in system and 'first run that makes a video is delivered' in system
    assert 'import pipeline_runtime as rec' in system and 'rec.first_frame_done()' in system   # Blender draws
    # every arm knows how the video is graded: what full adds is how it checks, not what it is told
    assert 'floor(i*N/8)' in system and 'floor(i*N/8)' in models.builder_system('render')
    for word in ('spec.json', './check', './sweep', 'look.py', 'judge', 'rec.param'):
        assert word not in system
    assert len(system) < 12000


def test_no_knowledge_arm_runs_the_full_loop_without_skills(make):
    fake = Recording()
    run = make('noknow', fake)
    assert run.execute() == 'accepted'
    assert fake.roles() == {'criteria': 1, 'assets': 1, 'builder': 2, 'judge': 1, 'viewer': 1}
    for call in fake.of('builder'):
        assert call['add_dirs'] == [] and 'Bash(./rag *)' not in call['allowed']
        assert 'Bash(./advise *)' not in call['allowed'] and 'Bash(./asset *)' in call['allowed']
        assert call['system'] == ablation.noknow_builder_system('render')
    assert fake.of('judge')[0]['system'] == ablation.noknow_judge_system()
    assert str(models.SKILLS) not in fake.of('viewer')[0]['system']      # the viewer has the frames and no notes
    assert not (run.workspace / 'rag').exists() and not (run.workspace / 'advise').exists()
    assert (run.workspace / 'check').exists() and (run.workspace / 'asset').exists()
    assert 'Rolling and spinning friction' in models.judge_system()     # the pipeline's own is untouched


DRAWS_FRAMES = """
import numpy as np
from matplotlib.image import imsave
import pipeline_runtime as rec
frames = rec.frame_dir('main', fps=30)
for k in range(30):
    imsave(f'{frames}/frame_{k:04d}.png', np.full((64, 96, 3), k / 30.0))
print('thirty frames')
"""


def test_single_agent_delivers_its_first_video_and_runs_no_more(make):
    seen = {}

    def agent(*, role, cwd, calls_log, allowed, add_dirs, **kwargs):
        assert role == 'agent' and add_dirs == [models.SKILLS]
        bash = [tool for tool in allowed if tool.startswith('Bash')]
        assert bash == ['Bash(./run)', 'Bash(./run stop)', 'Bash(./rag *)', 'Bash(./advise *)', 'Bash(./asset *)']
        with open(calls_log, 'a') as handle:
            handle.write(json.dumps({'role': role, 'cost_usd': 0.5}) + '\n')
        run_dir = Path(cwd).parent / 'run'
        seen['refused'] = ablation.launch(cwd, run_dir)
        (Path(cwd) / 'simulation.py').write_text('raise SystemExit("boom")')
        seen['crashed'] = ablation.launch(cwd, run_dir)
        (Path(cwd) / 'simulation.py').write_text('import time\ntime.sleep(600)')
        seen['slow'] = ablation.launch(cwd, run_dir, wait=3)
        (Path(cwd) / 'running').write_text('')      # nothing in the workspace hides a simulation
        seen['again'] = ablation.launch(cwd, run_dir, wait=1)
        simulation = ablation.launching(run_dir)
        seen['stopped'] = ablation.launch(cwd, run_dir, 'stop')
        time.sleep(0.5)
        group = subprocess.run(['pgrep', '-g', str(simulation), '-r', 'R,S,D'],
                               capture_output=True, text=True)
        seen['gone'] = ablation.launching(run_dir) is None and not group.stdout.split()
        (Path(cwd) / 'running').unlink()
        seen['nothing'] = ablation.launch(cwd, run_dir, 'stop')
        (Path(cwd) / 'simulation.py').write_text(DRAWS_FRAMES + 'raise SystemExit(1)\n')
        seen['crashed_with_frames'] = ablation.launch(cwd, run_dir)
        (Path(cwd) / 'simulation.py').write_text(DRAWS_FRAMES.replace('range(30)', 'range(4)'))
        seen['short'] = ablation.launch(cwd, run_dir)
        (Path(cwd) / 'simulation.py').write_text(DRAWS_FRAMES)
        seen['report'] = ablation.launch(cwd, run_dir)
        seen['after'] = ablation.launch(cwd, run_dir)
        return {'status': 'blocked', 'notes': 'thirty grey frames'}     # what it answers does not matter

    run = make('single', agent)
    assert run.execute() == 'accepted'
    assert sorted(p.name for p in run.workspace.iterdir() if p.is_file() and p.suffix == '') == [
        'advise', 'asset', 'rag', 'run']
    assert 'write simulation.py first' in seen['refused']
    assert 'boom' in seen['crashed'] and 'no video' in seen['crashed'] and 'Runs left: 5.' in seen['crashed']
    assert 'still running' in seen['slow'] and './run stop' in seen['again']
    assert 'Runs left: 4.' in seen['stopped'] and seen['gone']
    assert seen['nothing'] == 'No simulation is running.'
    assert 'crashed (exit code 1)' in seen['crashed_with_frames'] and 'Runs left: 3.' in seen['crashed_with_frames']
    assert 'Only 4 frames' in seen['short'] and 'Runs left: 2.' in seen['short']
    assert 'thirty frames' in seen['report'] and "30 frames of camera 'main'" in seen['report']
    assert 'no run is left' in seen['report'] and 'no run is left' in seen['after']
    assert len(list(run.dir.glob('iteration_*'))) == 5      # nothing ran after the video
    assert not any((run.dir / f'iteration_00{k}/video.mp4').exists() for k in (2, 3))
    assert json.loads((run.dir / 'iteration_001/record.json').read_text())['phase'] == 'stopped'
    state = json.loads((run.dir / 'run.json').read_text())
    assert state['status'] == 'accepted' and state['accepted_iteration'] == 'iteration_004'
    assert state['cost_usd'] == 0.5 and state['model_calls'] == 1
    it, video = ablation.delivered(run.dir)
    assert it.name == 'iteration_004' and video.name == 'video.mp4' and video.stat().st_size > 0
    assert (it / 'simulation.py').read_text() == DRAWS_FRAMES


def test_single_agent_that_never_made_a_video_is_blocked(make):
    def agent(*, calls_log, **kwargs):
        Path(calls_log).write_text(json.dumps({'role': 'agent', 'cost_usd': 0.1}) + '\n')
        return {'status': 'ready', 'notes': 'nothing run'}
    run = make('single', agent)
    assert run.execute() == 'blocked' and ablation.delivered(run.dir) == (None, None)


def test_jobs_keep_one_shuffled_order_whatever_is_selected():
    def args(**given):
        return type('Args', (), {'arms': list(ablation.ARMS), 'tasks': None, 'repeats': 1, 'file_order': False, **given})
    everything = ablation.selected(args())
    assert len(everything) == 3 * 40 and everything != sorted(everything)
    assert ablation.selected(args(arms=['single'])) == [j for j in everything if j[0] == 'single']
    marble = ablation.selected(args(tasks=['pwb_005']))
    assert {t for _, t, _ in marble} == {'pwb_005_marble_rolls_along_flat_table'} and len(marble) == 3
    assert len(ablation.selected(args(repeats=2))) == 2 * 3 * 40


def test_another_table_runs_its_tasks_in_file_order(monkeypatch):
    table = ablation.ROOT / 'docs/pwb160/tasks.csv'
    monkeypatch.setattr(ablation, 'TASKS', table)
    args = type('Args', (), {'arms': ['full'], 'tasks': None, 'repeats': 1, 'file_order': True})
    jobs = ablation.selected(args)
    assert [t for _, t, _ in jobs] == list(ablation.table()) and len(jobs) == 160


def test_a_narrowed_collect_keeps_the_other_rows_and_leaves_out_runs_cut_off_by_the_usage_limit(tmp_path,
                                                                                               monkeypatch):
    monkeypatch.setattr(ablation, 'ROOT', tmp_path)

    def args(tasks):
        return type('Args', (), {'arms': ['full'], 'tasks': tasks, 'repeats': 1, 'file_order': False, 'prefix': 'demo'})

    def finish(task, **state):
        run = tmp_path / 'history' / ablation.run_name('demo', 'full', task, 1)
        (run / 'iteration_000/cam').mkdir(parents=True)
        (run / 'iteration_000/video.mp4').write_bytes(b'video')
        (run / 'run.json').write_text(json.dumps({'finished_at': 'now', 'accepted_iteration': 'iteration_000',
                                                  **state}))
    finish('pwb_038', status='accepted')
    finish('pwb_053', status='accepted')
    ablation.collect(args(['pwb_038', 'pwb_053']))
    finish('pwb_015', status='failed', reason="builder call failed: You've hit your 5-hour limit")
    finish('pwb_236', status='cap_reached')
    ablation.collect(args(['pwb_015', 'pwb_236']))          # a later batch of two other tasks
    index = list(csv.DictReader((tmp_path / 'outputs/demo/index.csv').open()))
    assert sorted(row['task'][:7] for row in index) == ['pwb_038', 'pwb_053', 'pwb_236']
    state = {'status': 'failed', 'finished_at': 'now', 'reason': "builder call failed: You've hit your 5-hour limit"}
    assert ablation.cut_off(state) and not ablation.cut_off(dict(state, reason='3 launches crashed'))
