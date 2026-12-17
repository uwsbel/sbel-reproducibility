#!/usr/bin/env python3
"""Score the ablation's delivered videos with the official PhyWorldBench rubric.

    python3 docs/ablation_tiered/evaluate.py --scoring 1 --run    one scoring of every video (billable, OPENAI_API_KEY)
    python3 docs/ablation_tiered/evaluate.py --model gemini-3.1-flash-lite --scoring 1 --run
                                                                  the same with Gemini (billable, GOOGLE_API_KEY)
    python3 docs/ablation_tiered/evaluate.py                      the report over the scorings made so far

The benchmark (standards, the official one-step prompt, the frames, the metrics) comes only from
`pwb.py`, which reads the upstream files kept in this repository and checks their hashes. Each
video is shown to a GPT judge as eight frames at floor(i*N/8), and to a Gemini judge as the whole
MP4 sampled at 24 fps. One scoring asks the judge VOTES times per video
and takes the per-field majority: SA = Objects AND Event, PC = every key standard, a pass is SA
AND PC. A run that delivered no video fails. Every judgment records the model version the API
resolved, the video's sha256 and the prompt's sha256, and is reused only while all three match.

A scoring is one such pass over every video, kept in DIR/pwb_MODEL_VOTESv/scoringK/. The scorings
are independent repeats of the same judgment, so the report takes each task's pass rate over the
scorings as its score, and compares arms by the per-task difference of these rates (task
bootstrap 95% interval, two-sided sign-flip test).
"""
import argparse
import base64
import csv
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DIR = ROOT / 'outputs' / 'abl40'
ARMS = ('full', 'noknow', 'single')
PAIRS = (('full', 'single'), ('full', 'noknow'), ('noknow', 'single'))
TIERS = ('easy', 'medium', 'hard')
METRICS = ('SA', 'PC', 'SA_and_PC')
STOP = threading.Event()

sys.path.insert(0, str(HERE))
import pwb  # noqa: E402
FRAMES = pwb.FRAMES
GEMINI_FPS = 24


class Scoring:
    """One scoring of the videos listed in DIR/index.csv by MODEL with VOTES votes."""

    def __init__(self, folder, model, votes, number):
        self.dir, self.model, self.votes = folder, model, votes
        self.root = folder / f'pwb_{model.replace("-", "").replace(".", "")}_{votes}v'
        self.out = self.root / f'scoring{number}'

    def path(self, item, vote):
        return self.out / 'judgments' / item['arm'] / f'{tag(item)}_vote{vote}.json'

    def compatible(self, record, item):
        return (record.get('sha256') == item['sha256']
                and (record.get('model') == self.model or record.get('model', '').startswith(self.model + '-20'))
                and record.get('prompt_sha256') == sha(pwb.prompt(item['id']).encode())
                and pwb.valid(record.get('verdict'), item['id']))

    def records(self, item):
        found = []
        for vote in range(1, self.votes + 1):
            path = self.path(item, vote)
            if path.exists() and self.compatible(record := json.loads(path.read_text()), item):
                found.append(record)
        return found

    def verdicts(self, rows):
        """(arm, task) -> metrics by majority; all False with no video; None while votes are pending."""
        result = {}
        for item in rows:
            key = item['arm'], item['task']
            if not item['video']:
                result[key] = {**{m: False for m in METRICS}, 'verdict': {}, 'split': []}
                continue
            records = self.records(item)
            if len(records) < self.votes:
                result[key] = None
                continue
            fields = records[0]['verdict']
            verdict = {k: 'Yes' if sum(r['verdict'][k] == 'Yes' for r in records) * 2 > self.votes else 'No'
                       for k in fields}
            result[key] = {**pwb.metrics(verdict), 'verdict': verdict,
                           'split': [k for k in fields if len({r['verdict'][k] for r in records}) > 1]}
        return result

    def save_runs(self, rows):
        scored = self.verdicts(rows)
        with (self.out / 'per_run.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['arm', 'tier', 'task', 'run_status', *METRICS, 'no_video',
                                                        'failed_fields', 'split_fields'])
            writer.writeheader()
            for item in rows:
                v = scored[item['arm'], item['task']] or {}
                writer.writerow({'arm': item['arm'], 'tier': item['tier'], 'task': item['task'],
                                 'run_status': item['run_status'], **{m: v.get(m, '') for m in METRICS},
                                 'no_video': not item['video'],
                                 'failed_fields': '; '.join(k for k, x in v.get('verdict', {}).items() if x == 'No'),
                                 'split_fields': '; '.join(v.get('split', []))})
        return sum(v is None for v in scored.values())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tag(item):
    return f'{item["id"]:03d}_r{item["repeat"]}'


def items(folder):
    rows = []
    for row in csv.DictReader((folder / 'index.csv').open()):
        video = ROOT / row['video'] if row['video'] else None
        rows.append({'arm': row['arm'], 'task': row['task'], 'id': int(row['task'][4:7]), 'tier': row['tier'],
                     'repeat': int(row['repeat']), 'video': str(video) if video else None,
                     'sha256': sha(video.read_bytes()) if video else None, 'run_status': row['status'],
                     'cost_usd': float(row['cost_usd'] or 0)})
    return rows


def frames(folder, item):
    """The eight graded frames of a video, extracted once and shared by every scoring."""
    out = folder / 'frames' / item['arm'] / tag(item)
    pngs = sorted(out.glob('frame_*.png'))
    if len(pngs) == FRAMES:
        return pngs
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                            'stream=nb_read_frames', '-of', 'json', item['video']], capture_output=True, text=True, check=True)
    count = int(json.loads(probe.stdout)['streams'][0]['nb_read_frames'])
    if count < FRAMES:
        raise RuntimeError(f'{item["video"]} has {count} frames')
    select = '+'.join(f'eq(n,{i})' for i in pwb.frame_indices(count))
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', item['video'], '-vf', f"select='{select}'", '-fps_mode', 'vfr',
                    '-frames:v', str(FRAMES), str(out / 'frame_%03d.png')], check=True)
    pngs = sorted(out.glob('frame_*.png'))
    assert len(pngs) == FRAMES, out
    return pngs


def gemini(model):
    return model.startswith('gemini')


def shown(model):
    return {'video_fps': GEMINI_FPS} if gemini(model) else {'frames': FRAMES}


def ask(scoring, item, turns, key):
    """The judge's text, resolved model and usage; turns are (role, text), the first shown with the video."""
    if gemini(scoring.model):
        video = base64.b64encode(Path(item['video']).read_bytes()).decode()
        contents = [{'role': 'user', 'parts': [{'text': turns[0][1]},
                                               {'inlineData': {'mimeType': 'video/mp4', 'data': video},
                                                'videoMetadata': {'fps': GEMINI_FPS}}]}]
        contents += [{'role': 'model' if role == 'assistant' else 'user', 'parts': [{'text': text}]}
                     for role, text in turns[1:]]
        response = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{scoring.model}:generateContent',
                                 headers={'x-goog-api-key': key}, json={'contents': contents}, timeout=(30, 240))
        if response.status_code != 200:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:400]}')
        raw = response.json()
        text = ''.join(p.get('text', '') for p in raw['candidates'][0]['content']['parts'] if not p.get('thought'))
        return text, raw.get('modelVersion', ''), raw.get('usageMetadata')
    images = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()}}
              for p in frames(scoring.dir, item)]
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': turns[0][1]}] + images}]
    messages += [{'role': role, 'content': text} for role, text in turns[1:]]
    response = requests.post('https://api.openai.com/v1/chat/completions', timeout=(30, 180),
                             headers={'Authorization': f'Bearer {key}'},
                             json={'model': scoring.model, 'messages': messages})
    if response.status_code != 200:
        raise RuntimeError(f'HTTP {response.status_code}: {response.text[:400]}')
    raw = response.json()
    return raw['choices'][0]['message']['content'], raw.get('model', ''), raw.get('usage')


def judge(scoring, item, vote, key):
    prompt = pwb.prompt(item['id'])
    errors, turns = [], [('user', prompt)]
    expected = pwb.fields(item['id'])
    for attempt in range(8):
        if STOP.is_set():
            raise RuntimeError('stopped')
        try:
            text, model, usage = ask(scoring, item, turns, key)
            verdict = json.loads(text[text.index('{'):text.rindex('}') + 1])
            missing = [k for k in expected if k not in verdict]
            if missing and len(turns) == 1:
                turns = turns + [('assistant', text),
                                 ('user', f'Your answer leaves out {", ".join(missing)}. '
                                  'Reply with the complete JSON object, every key from Objects to '
                                  f'{expected[-1]}, each "Yes" or "No".')]
                raise ValueError(f'missing {missing}: asked again')
            verdict = {k: verdict.get(k) for k in expected}
            if not pwb.valid(verdict, item['id']):
                raise ValueError(f'invalid verdict: {text[:300]}')
            record = {'arm': item['arm'], 'id': item['id'], 'repeat': item['repeat'], 'vote': vote, 'video': item['video'],
                      'sha256': item['sha256'], 'model': model, **shown(scoring.model), 'verdict': verdict,
                      'text': text, 'usage': usage, 'prompt_sha256': sha(prompt.encode()),
                      'attempt': attempt + 1, 'prior_errors': errors, 'asked_again': len(turns) > 1,
                      'at': datetime.now(timezone.utc).isoformat()}
            save(scoring.path(item, vote), record)
            return record
        except Exception as exc:     # noqa: BLE001
            errors.append(str(exc))
            if any(f'HTTP {n}' in str(exc) for n in (400, 401, 403, 404)):
                break
            if 'asked again' not in str(exc):
                time.sleep(min(60, 2 ** (attempt + 2)))
    raise RuntimeError('; '.join(errors))


def credentials(model):
    names = ('GOOGLE_API_KEY', 'GEMINI_API_KEY') if gemini(model) else ('OPENAI_API_KEY',)
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    for line in (ROOT / '.env').read_text().splitlines():
        name, sep, value = line.removeprefix('export ').partition('=')
        if sep and name.strip() in names:
            return shlex.split(value, comments=True)[0]
    raise SystemExit(f'{names[0]} not set')


def run(scoring, rows):
    key = credentials(scoring.model)
    jobs = [(item, vote) for item in rows if item['video'] for vote in range(1, scoring.votes + 1)
            if not (scoring.path(item, vote).exists()
                    and scoring.compatible(json.loads(scoring.path(item, vote).read_text()), item))]
    print(f'{len(jobs)} {scoring.model} calls pending', flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(judge, scoring, item, vote, key): (item, vote) for item, vote in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            item, vote = futures[future]
            try:
                record = future.result()
                print(f'{count}/{len(jobs)} {item["arm"]} {tag(item)} vote{vote} {pwb.metrics(record["verdict"])}', flush=True)
            except Exception as exc:     # noqa: BLE001
                failures.append({'arm': item['arm'], 'task': item['task'], 'vote': vote, 'error': str(exc)})
                save(scoring.out / 'errors.json', failures)
                print(f'FAILED {item["arm"]} {tag(item)} vote{vote}: {str(exc).replace(key, "[key]")}', flush=True)
                if any(f'HTTP {n}' in str(exc) for n in (401, 403, 404, 429)) and 'quota' in str(exc):
                    STOP.set()


def source():
    """The commit this evaluation runs from and whether evaluate.py, pwb.py and the upstream files match it."""
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', str(HERE / 'evaluate.py'), str(HERE / 'pwb.py'),
                            str(pwb.UPSTREAM)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'commit': commit, 'clean': not dirty}


def bootstrap(values, draws=20000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[int(.025 * draws)], means[int(.975 * draws)]


def sign_flip(values, draws=200000, seed=0):
    """Two-sided p of the mean of `values` under random signs (exact up to 16 nonzero values)."""
    values = [v for v in values if v]
    if not values:
        return 1.0
    observed = abs(sum(values))
    if len(values) <= 16:
        hits = sum(abs(sum(v if mask >> k & 1 else -v for k, v in enumerate(values))) >= observed - 1e-12
                   for mask in range(2 ** len(values)))
        return hits / 2 ** len(values)
    rng = random.Random(seed)
    hits = sum(abs(sum(v if rng.random() < .5 else -v for v in values)) >= observed - 1e-12 for _ in range(draws))
    return (hits + 1) / (draws + 1)


def report(folder, model, votes, rows):
    """REPORT.md and per_task.csv over every complete scoring in the model's folder."""
    root = Scoring(folder, model, votes, 1).root
    numbers = sorted(int(p.name.removeprefix('scoring')) for p in root.glob('scoring*') if p.is_dir())
    scorings = [Scoring(folder, model, votes, k) for k in numbers]
    results = [s.verdicts(rows) for s in scorings]
    complete = [(k, r) for k, r in zip(numbers, results) if all(v is not None for v in r.values())]
    if not complete:
        return
    numbers, results = [k for k, _ in complete], [r for _, r in complete]
    arms = [a for a in ARMS if any(item['arm'] == a for item in rows)]
    tasks = sorted({item['task'] for item in rows})
    tier = {item['task']: item['tier'] for item in rows}
    cost = {a: sum(item['cost_usd'] for item in rows if item['arm'] == a) for a in arms}
    status = {(item['arm'], item['task']): item['run_status'] for item in rows}

    def rate(arm, task, metric='SA_and_PC'):
        return sum(r[arm, task][metric] for r in results) / len(results)

    seen = f'video at {GEMINI_FPS} fps' if gemini(model) else f'{FRAMES} frames'
    lines = [f'# Ablation: PhyWorldBench scores ({model}, {votes} votes, {seen}, '
             f'{len(results)} scorings: {", ".join(map(str, numbers))})', '',
             'A task\'s score is its pass rate (SA AND PC) over the scorings; "majority" counts the tasks '
             'passed in more than half of them.', '',
             '| Arm | passes per scoring | mean | majority | mean easy / medium / hard | SA mean | PC mean | '
             'accepted / cap / blocked / failed | no video | cost $ |',
             '|---|---|---:|---:|---|---:|---:|---|---:|---:|']
    for a in arms:
        per = [sum(r[a, t]['SA_and_PC'] for t in tasks) for r in results]
        tiers = ' / '.join(f'{sum(rate(a, t) for t in tasks if tier[t] == x):.2f}' for x in TIERS)
        runs = ' / '.join(str(sum(status[a, t] == s for t in tasks))
                          for s in ('accepted', 'cap_reached', 'blocked', 'failed'))
        lines.append(f'| {a} | {" / ".join(map(str, per))} | {sum(per) / len(per):.2f} | '
                     f'{sum(rate(a, t) > .5 for t in tasks)} | {tiers} | '
                     f'{sum(rate(a, t, "SA") for t in tasks):.2f} | {sum(rate(a, t, "PC") for t in tasks):.2f} | '
                     f'{runs} | {sum(not item["video"] for item in rows if item["arm"] == a)} | '
                     f'{cost[a]:.0f} |')
    lines += ['', 'Per-task difference in pass rate (first arm minus second), task bootstrap 95% interval, '
              'two-sided sign-flip test:', '',
              '| Pair | Tasks | tasks | mean difference | 95% interval | better / worse | p |',
              '|---|---|---:|---:|---|---|---:|']
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        for name, chosen in (('all', TIERS),) + tuple((x, (x,)) for x in TIERS):
            diffs = [rate(a, t) - rate(b, t) for t in tasks if tier[t] in chosen]
            if not diffs:
                continue
            low, high = bootstrap(diffs)
            lines.append(f'| {a} − {b} | {name} | {len(diffs)} | {sum(diffs) / len(diffs):+.2f} | '
                         f'[{low:+.2f}, {high:+.2f}] | {sum(d > 0 for d in diffs)} / {sum(d < 0 for d in diffs)} | '
                         f'{sign_flip(diffs):.3f} |')
    flips = {a: sum(len({r[a, t]['SA_and_PC'] for r in results}) > 1 for t in tasks) for a in arms}
    lines += ['', 'Tasks whose verdict differs between scorings: '
              + ', '.join(f'{a} {flips[a]}' for a in arms) + '.']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    with (root / 'per_task.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['task', 'tier'] + [f'{a}_passes' for a in arms] + ['scorings'])
        for t in tasks:
            writer.writerow([t, tier[t]] + [sum(r[a, t]['SA_and_PC'] for r in results) for a in arms] + [len(results)])
    return root / 'REPORT.md'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dir', type=Path, default=DEFAULT_DIR,
                        help=f'folder with index.csv (default {DEFAULT_DIR.relative_to(ROOT)})')
    parser.add_argument('--model', default='gpt-4o-mini', help='judge model (default gpt-4o-mini)')
    parser.add_argument('--votes', type=int, default=3, help='judgments per video in one scoring (default 3)')
    parser.add_argument('--scoring', type=int, help='the scoring to make or complete (1, 2, ...)')
    parser.add_argument('--run', action='store_true', help='send the pending judgments to the judge (billable)')
    args = parser.parse_args()
    if args.votes % 2 == 0:
        raise SystemExit('--votes must be odd')
    folder = args.dir.resolve()
    rows = items(folder)
    if args.scoring:
        scoring = Scoring(folder, args.model, args.votes, args.scoring)
        if args.run:
            input_ = ({'video': 'whole MP4 inline', 'video_fps': GEMINI_FPS} if gemini(args.model) else
                      {'frames': FRAMES, 'frame_indices': 'floor(i*N/8), i=0..7'})
            save(scoring.out / 'manifest.json', {'judge_model': args.model, 'votes_per_video': args.votes, **input_,
                                                 'prompt': 'official one_step', 'pwb': pwb.SOURCE,
                                                 'evaluator': source(), 'videos': rows})
            run(scoring, rows)
        print(f'scoring {args.scoring}: {scoring.save_runs(rows)} videos pending')
    path = report(folder, args.model, args.votes, rows)
    if path:
        print(path.read_text())


if __name__ == '__main__':
    main()
