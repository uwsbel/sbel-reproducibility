"""The orchestration loop with stubbed model calls.

The happy-path tests run the real skeleton on the configured GPU (a few seconds each);
the bookkeeping tests replace the controller and never touch the GPU.
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from infra import orchestrator
from infra.orchestrator import Config

pytest.importorskip('pychrono')
TEMPLATES = Path(orchestrator.__file__).parent / 'templates'


def tool(name, **given):
    return {'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': name, 'input': given}]}}


class FakeModels:
    """Plays every model role. `judge_verdicts` and `builder_statuses` are consumed in order;
    a verdict of 'suggest' accepts and suggests a better floor. Unless `looks` is False, the
    builder runs `./check` and reads its preview in every call, as it is asked to."""

    def __init__(self, judge_verdicts=('accept',), builder_statuses=(), meshes=(), looks=True):
        self.judge_verdicts = list(judge_verdicts)
        self.builder_statuses = list(builder_statuses)
        self.meshes = list(meshes)
        self.looks = looks
        self.viewer_sees = []        # whether the viewer of the frames sees the criterion, per launch; then True
        self.calls = []

    def __call__(self, *, role, text, calls_log, effort, cwd=None, images=(), tools=(), **kwargs):
        self.calls.append({'role': role, 'effort': effort, 'text': text, 'images': list(images),
                           'tools': list(tools)})
        if role == 'builder' and self.looks:
            frame = Path(cwd) / 'preview/main.png'
            frame.parent.mkdir(exist_ok=True)
            frame.touch()
            number = len(Path(calls_log).read_text().splitlines()) + 1
            stream = Path(calls_log).parent / 'calls' / f'{number:03d}_builder.jsonl'
            stream.parent.mkdir(exist_ok=True)
            stream.write_text(''.join(json.dumps(e) + '\n' for e in
                                      (tool('Bash', command='./check'), tool('Read', file_path=str(frame)))))
        with open(calls_log, 'a') as handle:
            handle.write(json.dumps({'role': role, 'cost_usd': 0.25}) + '\n')
        if role == 'criteria':
            return {'criteria': ['A ball rolls across the ground.']}
        if role == 'assets':
            return {'objects': self.meshes}
        if role == 'viewer':
            met = self.viewer_sees.pop(0) if self.viewer_sees else True
            return {'event': True, 'criteria': [{'number': 1, 'met': met,
                                                 'seen': 'the ball is in the same place in every frame'}]}
        if role == 'builder':
            if not (Path(cwd) / 'simulation.py').exists():
                shutil.copy(TEMPLATES / 'skeleton.py', Path(cwd) / 'simulation.py')
                shutil.copy(TEMPLATES / 'skeleton_look.py', Path(cwd) / 'look.py')
                shutil.copy(TEMPLATES / 'skeleton_spec.json', Path(cwd) / 'spec.json')
            status = self.builder_statuses.pop(0) if self.builder_statuses else 'ready'
            return {'status': status, 'notes': f'{role} {status}'}
        verdict = self.judge_verdicts.pop(0)
        criteria = [{'criterion': 'A ball rolls across the ground.', 'status': 'satisfied', 'evidence': 'x'}]
        defects = [] if verdict != 'reject' else [
            {'category': 'appearance', 'summary': 'ball too dark', 'evidence': 'frame 3', 'blocking': True}]
        suggestions = [{'change': 'texture the floor', 'evidence': 'frame 1'}] if verdict == 'suggest' else []
        return {'verdict': 'reject' if defects else 'accept', 'criteria': criteria, 'defects': defects,
                'suggestions': suggestions}

    def roles(self):
        """How often each role was called (calls that run side by side have no fixed order)."""
        return Counter(call['role'] for call in self.calls)

    def of(self, role):
        return [call for call in self.calls if call['role'] == role]


@pytest.fixture
def run_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator.runtime, 'output_profile', lambda: 'render')

    def make(models, **config):
        monkeypatch.setattr(orchestrator.models, 'call', models)
        run = orchestrator.Run('A ball rolls across the ground.', tmp_path / 'run',
                               Config(**{'split_build': False, **config}), log=lambda line: None)
        run.workspace = tmp_path / 'workspace'
        return run
    return make


def state(run):
    return json.loads((run.dir / 'run.json').read_text())


def test_accepts_on_first_clean_iteration(run_factory):
    models = FakeModels()
    run = run_factory(models)
    assert run.execute() == 'accepted'
    assert models.roles() == {'criteria': 1, 'assets': 1, 'builder': 2, 'judge': 1, 'viewer': 1}
    record = json.loads((run.dir / 'iteration_000/record.json').read_text())
    assert record['phase'] == 'accepted' and record['judge']['verdict'] == 'accept'
    assert record['viewer']['criteria'][0]['met']
    assert 'cam/sensor_main.mp4' in record['artifacts']
    saved = state(run)
    assert saved['status'] == 'accepted' and saved['accepted_iteration'] == 'iteration_000'
    assert saved['cost_usd'] == 1.5 and saved['model_calls'] == 6
    assert len(saved['criteria']) == 1 + len(orchestrator.models.COMMON_CRITERIA['render'])   # one derived plus the common ones


def test_builder_is_given_the_criteria_and_judge_gets_everything_inline(run_factory):
    models = FakeModels()
    run = run_factory(models)
    run.execute()
    build, self_check = models.of('builder')
    assert 'Acceptance criteria' in build['text'] and 'A ball rolls across the ground.' in build['text']
    assert [p.name for p in self_check['images']] == ['viewer_main.png', 'process_0.png',
                                                     'closeup_main_ball.png', 'closeup_main_table.png',
                                                     'telemetry.png']
    assert 'blown out' in self_check['text']                   # measured in the frames
    assert 'Frames a viewer sees viewer_main.png' in self_check['text']   # the grader's eight frames, named
    assert 'Stage 0 process_0.png: "the ball rolls along the table"' in self_check['text']   # judged per stage
    assert 'ChBodyEasySphere' in self_check['text']            # current files are inline
    judge = models.of('judge')[0]
    assert judge['tools'] == []                                # the judge cannot open anything
    assert 'Deterministic checks' in judge['text'] and '"duration": 3.0' in judge['text']
    assert 'first_frame_main.png' in [p.name for p in judge['images']]
    assert 'builder ready' not in judge['text']                # none of the builder's notes


def test_judge_rejection_goes_back_to_builder_with_defects(run_factory):
    models = FakeModels(judge_verdicts=['reject', 'accept'])
    run = run_factory(models)
    assert run.execute() == 'accepted'
    repair = models.of('builder')[2]
    assert 'ball too dark' in repair['text'] and 'Earlier attempts' in repair['text']
    assert 'Suggestions from the judge' not in repair['text']   # this verdict had none
    assert (run.dir / 'iteration_001').is_dir()
    ledger = '\n'.join(state(run)['ledger'])
    assert 'judge rejected' in ledger and 'repair: builder ready' in ledger


def test_self_check_revision_also_gets_the_defects_the_judge_found_in_that_run(run_factory):
    models = FakeModels(judge_verdicts=['reject', 'accept'], builder_statuses=['ready', 'revised', 'ready'])
    run = run_factory(models)
    assert run.execute() == 'accepted'
    _, _, repair, _ = models.of('builder')                     # build, self-check, repair, self-check
    assert 'ball too dark' in repair['text'] and 'before your last revision' in repair['text']
    assert state(run)['accepted_iteration'] == 'iteration_001'


def test_the_judge_accepting_ends_the_run_whatever_the_self_check_revised(run_factory):
    models = FakeModels(judge_verdicts=['accept'], builder_statuses=['ready', 'revised'])
    run = run_factory(models)
    assert run.execute() == 'accepted'
    assert state(run)['accepted_iteration'] == 'iteration_000' and not (run.dir / 'iteration_001').exists()
    assert 'revision after it is not launched' in ' '.join(state(run)['ledger'])


def test_without_a_judge_a_self_check_revision_is_launched(run_factory):
    models = FakeModels(judge_verdicts=[], builder_statuses=['ready', 'revised', 'ready'])
    run = run_factory(models, judge=False)
    assert run.execute() == 'accepted'
    assert state(run)['accepted_iteration'] == 'iteration_001' and models.roles().get('judge') is None


def test_planned_meshes_are_fetched_while_the_builder_writes(run_factory, monkeypatch):
    tire = {'name': 'tire', 'height': 0.6, 'source': 'chrono', 'model': 'vehicle/hmmwv/hmmwv_tire_left.obj'}
    models = FakeModels(meshes=[tire])
    run = run_factory(models)
    monkeypatch.setattr(orchestrator.assets, 'prepare',
                        lambda workspace, objects: f'./asset {objects[0]["name"]}')
    run.execute()
    build = models.of('builder')[0]['text']
    assert '## Meshes' in build and './asset tire' in build


def test_suggestions_are_offered_once_and_a_revision_must_pass_the_judge(run_factory):
    models = FakeModels(judge_verdicts=['suggest', 'suggest'], builder_statuses=['ready', 'ready', 'revised'])
    run = run_factory(models, polish=True)
    assert run.execute() == 'accepted'
    polish = models.of('builder')[2]
    assert 'texture the floor' in polish['text'] and 'optional' in polish['text']
    assert state(run)["accepted_iteration"] == "iteration_001"   # judged again, not offered more
    assert models.roles() == {'criteria': 1, 'assets': 1, 'builder': 3, 'judge': 2, 'viewer': 2}


def test_suggestions_are_not_offered_unless_asked_for(run_factory):
    models = FakeModels(judge_verdicts=['suggest'])
    run = run_factory(models)
    assert run.execute() == 'accepted'
    assert models.roles()['builder'] == 2 and state(run)['accepted_iteration'] == 'iteration_000'


def test_revision_of_the_look_alone_is_rendered_from_the_solve_it_already_has(run_factory):
    class Repaint(FakeModels):
        def __call__(self, *, role, cwd=None, **kwargs):
            result = super().__call__(role=role, cwd=cwd, **kwargs)
            if role == 'builder' and result['status'] == 'revised':
                look = Path(cwd) / 'look.py'
                look.write_text(look.read_text().replace('(0.5, 0.33, 0.18)', '(0.2, 0.3, 0.6)'))
            return result
    run = run_factory(Repaint(judge_verdicts=[], builder_statuses=['ready', 'revised']), judge=False)
    assert run.execute() == 'accepted'
    first, second = (json.loads((run.dir / name / 'record.json').read_text())
                     for name in ('iteration_000', 'iteration_001'))
    assert first['replayed'] is None and second['replayed'] == 'iteration_000'
    assert second['phase'] == 'accepted' and 'cam/sensor_main.mp4' in second['artifacts']


def test_builder_may_decline_the_suggestions(run_factory):
    models = FakeModels(judge_verdicts=['suggest'], builder_statuses=['ready', 'ready', 'ready'])
    run = run_factory(models, polish=True)
    assert run.execute() == 'accepted'
    assert state(run)['accepted_iteration'] == 'iteration_000' and not (run.dir / 'iteration_001').exists()
    assert 'suggestions: builder ready' in state(run)['ledger'][-1]


def test_a_rejected_revision_keeps_the_accepted_run(run_factory):
    models = FakeModels(judge_verdicts=['suggest', 'reject'], builder_statuses=['ready', 'ready', 'revised'])
    run = run_factory(models, polish=True)
    assert run.execute() == 'accepted'
    assert state(run)['accepted_iteration'] == 'iteration_000' and (run.dir / 'iteration_001').is_dir()


def test_a_builder_that_did_not_read_its_preview_is_shown_it_before_the_launch(run_factory):
    class Relights(FakeModels):
        """Brightens the light the first time it is shown the frames, then accepts them."""
        def __call__(self, *, role, text, cwd=None, **kwargs):
            if role == 'builder' and 'Before this launch' in text and not hasattr(self, 'relit'):
                self.relit = look = Path(cwd) / 'look.py'
                look.write_text(look.read_text() + '\n# a brighter light\n')
            return super().__call__(role=role, text=text, cwd=cwd, **kwargs)
    models = Relights(looks=False)
    run = run_factory(models)
    assert run.execute() == 'accepted'
    build, shown, again, self_check = models.of('builder')
    assert 'Before this launch' in shown['text'] and [p.name for p in shown['images']] == ['main.png']
    assert 'regular grid' in shown['text']
    assert 'Before this launch' in again['text']             # the changed look is shown once more
    assert 'Before this launch' not in self_check['text']    # it changed nothing the second time
    assert '# a brighter light' in (run.dir / 'iteration_000/look.py').read_text()
    assert sum(line.startswith('preview: ') for line in state(run)['ledger']) == 2


def test_a_builder_that_read_its_preview_is_not_shown_it_again(run_factory):
    models = FakeModels()
    run_factory(models).execute()
    assert not any('Before this launch' in call['text'] for call in models.of('builder'))


def test_the_first_frames_are_shown_at_most_max_previews_times_before_a_launch(run_factory):
    class Restless(FakeModels):
        """Changes the light every time it is shown the frames."""
        def __call__(self, *, role, text, cwd=None, **kwargs):
            if role == 'builder' and 'Before this launch' in text:
                look = Path(cwd) / 'look.py'
                look.write_text(look.read_text() + '\n# another light\n')
            return super().__call__(role=role, text=text, cwd=cwd, **kwargs)
    models = Restless(looks=False)
    run = run_factory(models, max_previews=2, max_preflight_rounds=5)
    assert run.execute() == 'accepted'
    assert sum('Before this launch' in call['text'] for call in models.of('builder')) == 2
    assert 'preview: shown 2 times since the last launch; launching as it is' in state(run)['ledger']


def test_the_checks_are_renewed_by_a_launch_not_by_a_builder_call(run_factory):
    class Counts(FakeModels):
        def __call__(self, *, role, cwd=None, **kwargs):
            if role == 'builder':
                counter = Path(cwd) / orchestrator.controller.CHECKS_LEFT
                self.seen = getattr(self, 'seen', []) + [counter.read_text()]
                counter.write_text('0')                          # this call uses all of them
            return super().__call__(role=role, cwd=cwd, **kwargs)
    models = Counts(judge_verdicts=['reject', 'accept'])
    run_factory(models, max_checks=5).execute()
    # the build; after the first launch the self-check, then the repair with nothing left;
    # after the second launch the self-check
    assert models.seen == ['5', '5', '0', '5']


def test_split_build_drafts_then_tunes_the_motion_and_makes_the_picture_side_by_side(run_factory):
    class Splits(FakeModels):
        def __call__(self, *, role, text, cwd=None, **kwargs):
            result = super().__call__(role=role, text=text, cwd=cwd, **kwargs)
            cwd = Path(cwd) if cwd else None
            if role == 'builder' and 'Make the picture' in text:
                self.studio = cwd
                look = cwd / 'look.py'
                look.write_text(look.read_text().replace('(0.5, 0.33, 0.18)', '(0.2, 0.3, 0.6)'))
                (cwd / 'simulation.py').write_text('raise SystemExit("not the picture call\'s to change")')
            if role == 'builder' and 'Make its motion meet the criteria' in text:
                script = cwd / 'simulation.py'
                script.write_text(script.read_text().replace('SetFriction(0.4)', 'SetFriction(0.45)'))
            return result
    models = Splits()
    run = run_factory(models, split_build=True)
    assert run.execute() == 'accepted'
    # draft, tune, picture, the merged picture shown before the launch, self-check
    assert models.roles()['builder'] == 5
    assert models.studio != run.workspace and (models.studio / 'check').read_text().count(str(models.studio))
    launched = run.dir / 'iteration_000'
    assert '(0.2, 0.3, 0.6)' in (launched / 'look.py').read_text()             # the picture call's look
    assert 'SetFriction(0.45)' in (launched / 'simulation.py').read_text()     # the tuner's motion
    assert 'Picture: builder ready' in state(run)['ledger'][0]


def test_blocked_builder_ends_the_run(run_factory):
    run = run_factory(FakeModels(builder_statuses=['blocked']))
    assert run.execute() == 'blocked'


# -- bookkeeping without the GPU ----------------------------------------------------------

@pytest.fixture
def no_gpu(monkeypatch):
    """A controller whose every launch ends with the same deterministic defect."""
    from infra import controller, models
    defect = {'check': 'support', 'target': 'ball', 'status': 'defect', 'detail': 'sinks into ground'}
    counter = {'n': 0}

    def new_iteration(run_dir, workspace):
        it = Path(run_dir) / f'iteration_{counter["n"]:03d}'
        counter['n'] += 1
        it.mkdir(parents=True)
        return it

    monkeypatch.setattr(controller, 'preflight', lambda *a, **k: [])
    monkeypatch.setattr(controller, 'new_iteration', new_iteration)
    monkeypatch.setattr(controller, 'execute', lambda it, scene, **k: {
        'phase': 'rejected_by_checks', 'checks': [defect], 'error': ''})
    monkeypatch.setattr(controller, 'record', lambda it: {'phase': 'rejected_by_checks'})
    monkeypatch.setattr(models, 'numeric_summary', lambda it, scene, info: 'summary')


def test_effort_escalates_when_a_defect_survives_two_repairs(run_factory, no_gpu):
    models = FakeModels()
    run = run_factory(models, max_iterations=4)
    assert run.execute() == 'cap_reached'
    efforts = [call['effort'] for call in models.of('builder')]
    assert efforts == ['low', 'low', 'low', 'high']   # no repair after the last launch


def test_a_run_ends_after_max_crashes_crashed_launches(run_factory, no_gpu, monkeypatch):
    from infra import controller
    monkeypatch.setattr(controller, 'execute', lambda it, scene, **k: {
        'phase': 'crashed', 'checks': [], 'error': 'A particle density is NaN'})
    monkeypatch.setattr(controller, 'record', lambda it: {'phase': 'crashed'})
    run = run_factory(FakeModels(), max_iterations=6, max_crashes=3)
    assert run.execute() == 'blocked'
    assert state(run)['reason'] == '3 launches crashed' and len(list(run.dir.glob('iteration_*'))) == 3


def test_a_run_stops_launching_once_it_has_spent_max_cost(run_factory, no_gpu):
    run = run_factory(FakeModels(), max_iterations=6, max_cost_usd=1.0)
    assert run.execute() == 'cap_reached'
    assert len(list(run.dir.glob('iteration_*'))) < 6


def test_a_broken_picture_goes_back_to_the_builder_without_a_judge(run_factory, monkeypatch):
    """A frame of one flat colour among those a viewer sees cannot be accepted by anyone."""
    from infra import media
    real, seen = media.viewer_frames, []

    def flat_once(it, scene, out_dir):
        sheet, found = real(it, scene, out_dir)
        seen.append(it)
        if len(seen) == 1:
            found = [{'check': 'picture', 'target': 'main', 'status': 'defect',
                      'detail': 'frame 64 (t=3.20s) is one flat colour'}]
        return sheet, found
    monkeypatch.setattr(media, 'viewer_frames', flat_once)
    models = FakeModels()
    run = run_factory(models)
    assert run.execute() == 'accepted'
    assert models.roles()['judge'] == 1                       # the broken run never reached the judge
    repair = models.of('builder')[2]
    assert 'one flat colour' in repair['text'] and 'viewer_main.png' in [p.name for p in repair['images']]


def test_a_criterion_the_viewer_did_not_see_goes_back_even_when_the_judge_accepts(run_factory):
    """The viewer gets the eight graded frames, the request and the task's own criteria, and
    none of the telemetry; a criterion it does not see is a blocking defect whatever the judge,
    who has the numbers, decides."""
    models = FakeModels(judge_verdicts=['accept', 'accept'])
    models.viewer_sees = [False]
    run = run_factory(models)
    assert run.execute() == 'accepted'
    viewer = models.of('viewer')[0]
    assert len(viewer['images']) == 8 and 'A ball rolls across the ground.' in viewer['text']
    assert 'simulation.py' not in viewer['text'] and 'Summary of the run' not in viewer['text']
    repair = models.of('builder')[2]
    assert '[viewer] picture: not visible in the eight graded frames: "A ball rolls across the ground."' in repair['text']
    assert 'the ball is in the same place in every frame' in repair['text']
    assert 'viewer rejected' in '\n'.join(state(run)['ledger'])
    assert models.roles()['judge'] == 2 and models.roles()['viewer'] == 2


def test_a_criterion_about_the_telemetry_is_left_to_the_judge(run_factory, monkeypatch):
    """No still shows a car braking: the viewer is not asked, and the judge still is."""
    run = run_factory(FakeModels())
    asked = []
    monkeypatch.setattr(orchestrator.controller, 'record', lambda it: {'evidence': {'viewer_frames': {'stills': ['a.png']}}})
    monkeypatch.setattr(orchestrator.controller, 'update_record', lambda it, **fields: None)
    monkeypatch.setattr(orchestrator.models, 'call', lambda **kw: asked.append(kw['text']) or {
        'event': True, 'criteria': [{'number': 1, 'met': True, 'seen': 'a lap'}]})
    run.criteria = ['The car drives a lap.', 'In the telemetry: it brakes into the bends.',
                    *orchestrator.models.COMMON_CRITERIA[run.profile]]
    assert run.view('iteration_000') == []
    assert 'drives a lap' in asked[0] and 'brakes' not in asked[0]


def test_without_the_viewer_the_judge_alone_gates(run_factory):
    models = FakeModels(judge_verdicts=['accept'])
    models.viewer_sees = [False]
    run = run_factory(models, viewer=False)
    assert run.execute() == 'accepted' and not models.of('viewer')


def test_judge_prompt_carries_parameter_semantics():
    system = orchestrator.models.judge_system()
    assert 'Rolling and spinning friction are lengths' in system
    assert 'check the\nparameter\'s meaning and units' in system


def test_failed_model_call_ends_the_run_with_a_status(run_factory):
    def failing(**kwargs):
        raise orchestrator.models.ModelError('builder call failed (error_during_execution): boom')
    run = run_factory(failing)
    assert run.execute() == 'failed'
    assert 'call failed' in state(run)['reason'] and state(run)['finished_at']


def fake_claude(monkeypatch, streams):
    """Each `claude -p` started prints the next of `streams`, a list of messages."""
    import io
    import json
    import types

    def started(args, **kwargs):
        lines = ''.join(json.dumps(message) + '\n' for message in streams.pop(0))
        return types.SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(lines), wait=lambda: 0)
    monkeypatch.setattr(orchestrator.models.subprocess, 'Popen', started)


def test_answer_outside_the_schema_is_asked_for_once_more(tmp_path, monkeypatch):
    fake_claude(monkeypatch, [
        [{'type': 'result', 'is_error': True, 'subtype': 'error_max_structured_output_retries'}],
        [{'type': 'result', 'structured_output': {'criteria': ['c']}, 'total_cost_usd': 0.1}]])
    log = tmp_path / 'calls.jsonl'
    output = orchestrator.models.call(role='judge', system='s', text='t', schema={}, model='m', effort='low',
                                      calls_log=log)
    assert output == {'criteria': ['c']} and len(log.read_text().splitlines()) == 2


def test_the_stream_of_every_call_is_kept_with_the_time_of_each_message(tmp_path, monkeypatch):
    import json
    said = {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'done'}]}}
    fake_claude(monkeypatch, [[said, {'type': 'result', 'structured_output': {'criteria': ['c']}}]])
    log = tmp_path / 'calls.jsonl'
    orchestrator.models.call(role='judge', system='s', text='t', schema={}, model='m', effort='low',
                             calls_log=log)
    kept = [json.loads(line) for line in (tmp_path / 'calls/001_judge.jsonl').read_text().splitlines()]
    assert [m['type'] for m in kept] == ['assistant', 'result'] and all('t' in m for m in kept)
    assert list(json.loads(log.read_text())['time']) == ['model: text']


def test_the_time_of_a_call_is_split_by_what_the_model_wrote_and_which_command_ran():
    def wrote(t, **block):
        return {'t': t, 'type': 'assistant', 'message': {'content': [block]}}

    def ran(t, call):
        result = {'type': 'tool_result', 'tool_use_id': call}
        return {'t': t, 'type': 'user', 'message': {'content': [result]}}
    events = [{'t': 1.0, 'type': 'system'},
              wrote(5.0, type='thinking'),
              wrote(8.0, type='tool_use', id='a', name='Edit', input={}),
              ran(8.5, 'a'),
              wrote(10.0, type='tool_use', id='b', name='Bash', input={'command': './sweep speed=1,2'}),
              {'t': 20.0, 'type': 'rate_limit_event'},
              {'t': 21.0, 'type': 'system', 'subtype': 'permission_denied', 'message': 'denied'},
              ran(70.0, 'b'),
              wrote(71.0, type='tool_use', id='c', name='Bash', input={'command': 'ls -l'}),
              ran(71.5, 'c'),
              wrote(74.0, type='text'),
              {'t': 74.1, 'type': 'result'}]
    assert orchestrator.models.where_time_went(events) == {
        'model: thinking': 5.0, 'model: Edit': 3.0, 'tool: Edit': 0.5, 'model: ./sweep': 1.5,
        'tool: ./sweep': 60.0, 'model: shell': 1.0, 'tool: shell': 0.5, 'model: text': 2.5}

def test_a_preview_counts_as_read_only_after_the_last_check_and_before_any_edit(tmp_path):
    workspace = tmp_path / 'ws'
    (workspace / 'preview').mkdir(parents=True)
    for name in ('main.png', 'side.png'):
        (workspace / 'preview' / name).touch()
    main, side = (str(workspace / 'preview' / name) for name in ('main.png', 'side.png'))

    def read(*events):
        stream = tmp_path / 'stream.jsonl'
        stream.write_text(''.join(json.dumps(e) + '\n' for e in events))
        return orchestrator.models.read_previews(stream, workspace)
    check = tool('Bash', command='./check')
    assert read(check, tool('Read', file_path=main), tool('Read', file_path='preview/side.png'))
    assert not read(check, tool('Read', file_path=main))                          # one camera unseen
    assert not read(tool('Read', file_path=main), tool('Read', file_path=side), check)   # read before
    assert not read(check, tool('Read', file_path=main), tool('Read', file_path=side),
                    tool('Edit', file_path='look.py'))                            # edited after
    elsewhere = str(tmp_path / 'studio/preview/main.png')
    assert not read(check, tool('Read', file_path=elsewhere), tool('Read', file_path=side))
    assert not orchestrator.models.read_previews(None, workspace)


def test_what_the_viewer_marks_unmet_or_leaves_out_is_not_seen():
    criteria = ['The car reaches the block.', 'Its front end is visibly shorter afterwards.', 'The block stays put.']
    seen = {'event': True, 'criteria': [{'number': 1, 'met': True, 'seen': 'the car touches the block from frame 3'},
                                        {'number': 2, 'met': False, 'seen': 'the nose looks the same before and after'}]}
    missing = orchestrator.models.unseen(criteria, seen)
    assert [m['number'] for m in missing] == [2, 3]
    assert 'the nose looks the same' in missing[0]['detail'] and criteria[1] in missing[0]['detail']
    assert criteria[2] in missing[1]['detail'] and 'gave no account' in missing[1]['seen']
    assert orchestrator.models.unseen(criteria[:1], dict(seen, event=False))[0]['number'] == 0


def test_the_judge_explains_what_the_viewer_did_not_see_and_the_builder_gets_it(run_factory):
    class Explaining(FakeModels):
        def __call__(self, **kwargs):
            result = super().__call__(**kwargs)
            if kwargs['role'] == 'judge':
                result['gaps'] = [{'number': 1, 'telemetry': 'the ball rolls 2 m in 3 s.',
                                   'picture': 'the camera rides with the ball, so it stays mid-frame.',
                                   'fix': 'use a fixed camera beside the path.'}]
            return result
    models = Explaining(judge_verdicts=['accept', 'accept'])
    models.viewer_sees = [False]
    run = run_factory(models)
    assert run.execute() == 'accepted'
    judge = models.of('judge')[0]
    assert 'What the viewer did not see' in judge['text'] and 'same place in every frame' in judge['text']
    assert 'What the viewer did not see' not in models.of('judge')[1]['text']
    repair = models.of('builder')[2]
    assert 'the camera rides with the ball' in repair['text'] and 'use a fixed camera beside the path' in repair['text']


def test_a_run_with_no_video_launches_once_unchecked_and_delivers_that(run_factory, no_gpu, monkeypatch):
    """Every checked launch is rejected: the run still delivers a video, from one more launch
    with no checks, its defects left open."""
    from infra import controller
    defect = {'check': 'support', 'target': 'ball', 'status': 'defect', 'detail': 'sinks into ground'}
    calls, delivered = [], []

    def execute(it, scene, **kwargs):
        calls.append(kwargs.get('unchecked', False))
        return {'phase': 'executed' if kwargs.get('unchecked') else 'rejected_by_checks',
                'checks': [defect], 'error': ''}
    monkeypatch.setattr(controller, 'execute', execute)
    monkeypatch.setattr(controller, 'deliver', lambda it: delivered.append(Path(it).name))
    run = run_factory(FakeModels(), max_iterations=2)
    assert run.execute() == 'cap_reached'
    assert calls == [False, False, True]
    assert state(run)['best_iteration'] == 'iteration_002' == delivered[0]
    assert state(run)['open_defects'][0]['detail'] == 'sinks into ground'


def test_a_preflight_repair_has_checks_to_test_itself_with(run_factory, no_gpu, monkeypatch):
    from infra import controller
    found = [[{'check': 'support', 'target': 'cup', 'status': 'defect', 'detail': 'sinks'}]] * 2
    monkeypatch.setattr(controller, 'preflight', lambda *a, **k: found.pop() if found else [])
    seen = []

    class Counts(FakeModels):
        def __call__(self, *, role, cwd=None, **kwargs):
            if role == 'builder':
                counter = Path(cwd) / controller.CHECKS_LEFT
                seen.append(counter.read_text())
                counter.write_text('0')
            return super().__call__(role=role, cwd=cwd, **kwargs)
    run_factory(Counts(), max_checks=5, max_iterations=1).execute()
    assert seen[:3] == ['5', '5', '5']          # the build and both repairs


def test_preflight_that_never_clears_still_delivers_an_unchecked_video(run_factory, no_gpu, monkeypatch):
    from infra import controller
    monkeypatch.setattr(controller, 'preflight', lambda *a, **k: [
        {'check': 'camera_coverage', 'target': 'main:twig', 'status': 'defect', 'detail': 'only 31 px'}])
    monkeypatch.setattr(controller, 'execute', lambda it, scene, **k: {
        'phase': 'executed' if k.get('unchecked') else 'rejected_by_checks', 'checks': [], 'error': ''})
    monkeypatch.setattr(controller, 'deliver', lambda it: None)
    run = run_factory(FakeModels(), max_preflight_rounds=2)
    assert run.execute() == 'blocked'
    assert state(run)['reason'] == 'preflight defects remain after repairs'
    assert state(run)['best_iteration'] == 'iteration_000'
