"""The PhyWorldBench interface of the evaluation (docs/ablation_tiered/pwb.py)."""
import hashlib
import importlib.util
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / 'docs/ablation_tiered'
spec = importlib.util.spec_from_file_location('pwb', DOCS / 'pwb.py')
pwb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pwb)

# sha256 of every official one-step prompt, {id: prompt} as sorted JSON. Fixed when the prompt was
# first taken from upstream evaluate_videos.py; every judgment so far was asked with these prompts.
ALL_PROMPTS = 'a8eb6ae0429c9dae847824bc09139f5ecce929792ac0a7ffa328f9ea5d060984'


def test_all_350_scenarios_with_their_standards():
    assert sorted(pwb.STANDARDS) == list(range(1, 351))
    assert all(pwb.standards(i)['Key_Standards'] and isinstance(pwb.standards(i)['Key_Standards'], list)
               for i in pwb.STANDARDS)
    assert pwb.PROMPTS['089-2'].startswith('A ball loses energy with each bounce')


def test_prompts_are_the_official_ones():
    prompts = json.dumps({i: pwb.prompt(i) for i in pwb.STANDARDS}, sort_keys=True)
    assert hashlib.sha256(prompts.encode()).hexdigest() == ALL_PROMPTS
    text = pwb.prompt(89)
    assert text.startswith('Suppose you are an expert in judging and evaluating the quality of AI-generated videos.')
    assert '"a bouncy ball"' in text and '"bounces freely"' in text
    assert "'Each successive bounce of the ball is visibly lower than the previous one.'" in text


def test_frames_are_the_upstream_eight():
    assert pwb.frame_indices(20) == [0, 2, 5, 7, 10, 12, 15, 17]
    assert pwb.frame_indices(96) == [int(i * 96 / 8) for i in range(8)]


def test_verdicts_and_metrics():
    verdict = {'Objects': 'Yes', 'Event': 'Yes', 'Standard_1': 'Yes', 'Standard_2': 'No'}
    assert pwb.fields(89) == list(verdict)
    assert pwb.valid(verdict, 89)
    assert not pwb.valid({**verdict, 'Standard_2': 'maybe'}, 89)
    assert not pwb.valid({k: v for k, v in verdict.items() if k != 'Standard_2'}, 89)
    assert pwb.metrics(verdict) == {'SA': True, 'PC': False, 'SA_and_PC': False}


def test_a_changed_upstream_file_stops_the_evaluation(tmp_path, monkeypatch):
    for name in pwb.SOURCE['files']:
        (tmp_path / name).write_bytes((pwb.UPSTREAM / name).read_bytes())
    (tmp_path / 'prompt_index_to_prompt.json').write_text('{}')
    monkeypatch.setattr(pwb, 'UPSTREAM', tmp_path)
    try:
        pwb._checked('prompt_index_to_prompt.json')
    except RuntimeError as error:
        assert 'not the upstream file' in str(error)
    else:
        raise AssertionError('a changed file was read')


def test_the_evaluation_needs_nothing_outside_the_repository():
    for name in ('evaluate.py', 'pwb.py'):
        assert '/home/' not in (DOCS / name).read_text()


def test_the_ablation_asks_the_upstream_prompts():
    import csv
    for row in csv.DictReader((DOCS / 'tasks.csv').open()):
        assert row['physics_prompt'] == pwb.PROMPTS[row['id'] + '-2'], row['id']
        assert row['simple_prompt'] == pwb.PROMPTS[row['id'] + '-1'], row['id']


def test_scorings_are_kept_apart_and_reported_together(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('evaluate', DOCS / 'evaluate.py')
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    monkeypatch.setattr(evaluate, 'ROOT', tmp_path)
    rows = [('full', 'pwb_005_marble', 'easy'), ('single', 'pwb_005_marble', 'easy'),
            ('full', 'pwb_089_ball', 'medium'), ('single', 'pwb_089_ball', 'medium')]
    with (tmp_path / 'index.csv').open('w') as handle:
        handle.write('arm,task,tier,repeat,video,status,cost_usd\n')
        for arm, task, tier in rows:
            (tmp_path / f'{arm}{task}.mp4').write_bytes(f'{arm}{task}'.encode())
            handle.write(f'{arm},{task},{tier},1,{arm}{task}.mp4,accepted,1.0\n')
    items = evaluate.items(tmp_path)
    for k in (1, 2):
        scoring = evaluate.Scoring(tmp_path, 'gpt-4o-mini', 3, k)
        for item in items:
            verdict = {f: 'Yes' if item['arm'] == 'full' else 'No' for f in pwb.fields(item['id'])}
            for vote in (1, 2, 3):
                evaluate.save(scoring.path(item, vote), {
                    'sha256': item['sha256'], 'model': 'gpt-4o-mini-2024-07-18', 'verdict': verdict,
                    'prompt_sha256': hashlib.sha256(pwb.prompt(item['id']).encode()).hexdigest()})
        assert scoring.save_runs(items) == 0
    report = evaluate.report(tmp_path, 'gpt-4o-mini', 3, items).read_text()
    assert '| full | 2 / 2 | 2.00 | 2 |' in report and '| single | 0 / 0 | 0.00 | 0 |' in report
    assert (tmp_path / 'pwb_gpt4omini_3v/scoring2/per_run.csv').is_file()
