#!/usr/bin/env python3
"""Score the PhyWorldBench video-model generations for the PWB160 Physics prompts (NNN-2).

    python3 docs/pwb160/evaluate_videomodels.py                 report what is scored and what is pending
    python3 docs/pwb160/evaluate_videomodels.py --run --limit 10   score 10 videos (billable, OPENAI_API_KEY)
    python3 docs/pwb160/evaluate_videomodels.py --run           score everything pending (billable)
    python3 docs/pwb160/evaluate_videomodels.py --model gemini-3.1-flash-lite --run --limit 10
                                                                Gemini: whole MP4 at --fps 24 (GOOGLE_API_KEY)

Videos: VIDEOS/<model>/<NNN>-2.mp4 from the PhyWorldBench HF release, ten models, the 160 scenarios of
tasks.txt. Protocol: the same as docs/ablation_tiered/evaluate.py, and taken from its pwb.py: the
official one-step prompt and standards, eight frames at floor(i*N/8), VOTES judgments per video and
a per-field majority. SA = Objects AND Event, PC = all key standards, Joint = SA AND PC.
A Gemini judge (--model gemini-*) sees the whole MP4 at videoMetadata.fps=24 and default media
resolution instead of eight frames, as outputs/pwb160_gemini25pro_24fps did.
Each judgment records the resolved model, the video's sha256 and the prompt's sha256, and is reused
only while all three still match, so a rerun resumes where the last one stopped.
"""
import argparse
import base64
import csv
import hashlib
import json
import math
import os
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
sys.path.insert(0, str(ROOT / 'docs' / 'ablation_tiered'))
import pwb  # noqa: E402

VIDEOS = Path(os.environ.get('PWB_VIDEOS_DIR', 'phyworldbench_hf/by_model'))
MODELS = ('cogvideo', 'gen-3', 'hunyuan', 'kling', 'LTX-video', 'luma', 'open-sora', 'open-sora-plan', 'pika', 'sora')
VARIANT = 2      # Physics prompt
FIELDS = ('SA', 'PC', 'SA_and_PC')
PRICE = {'gpt-4o-mini': (0.15, 0.60), 'gpt-4o': (2.50, 10.00),   # USD per million input / output tokens
         'gemini-3.1-flash-lite': (0.25, 1.50)}                      # Gemini output includes thinking tokens
GEMINI_OUT_GUESS = 1000   # output + thinking tokens per Gemini call, for the estimate only
STOP = threading.Event()
LOCK = threading.Lock()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def task_ids():
    ids = [int(line.split('_')[1]) for line in (HERE / 'tasks.txt').read_text().splitlines() if line.strip()]
    if len(ids) != 160 or len(set(ids)) != 160:
        raise SystemExit('tasks.txt: expected 160 distinct scenarios')
    return ids


def items(models):
    rows, missing = [], []
    for model in models:
        for i in task_ids():
            video = VIDEOS / model / f'{i:03d}-{VARIANT}.mp4'
            if not video.is_file():
                missing.append(str(video))
                continue
            rows.append({'model': model, 'id': i, 'video': str(video.resolve())})
    if missing:
        raise SystemExit(f'{len(missing)} videos missing, first: {missing[0]}')
    return rows


def video_sha(item, cache):
    """sha256 of the video, cached by path, size and mtime (1600 files, ~20 GB)."""
    st = os.stat(item['video'])
    key = f'{item["video"]}|{st.st_size}|{st.st_mtime_ns}'
    if key not in cache:
        cache[key] = sha(Path(item['video']).read_bytes())
    return cache[key]


def frames(out, item):
    """The eight graded frames of a video, extracted once."""
    folder = out / 'frames' / item['model'] / f'{item["id"]:03d}-{VARIANT}'
    pngs = sorted(folder.glob('frame_*.png'))
    if len(pngs) == pwb.FRAMES:
        return pngs
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                            'stream=nb_read_frames', '-of', 'json', item['video']], capture_output=True, text=True, check=True)
    count = int(json.loads(probe.stdout)['streams'][0]['nb_read_frames'])
    if count < pwb.FRAMES:
        raise RuntimeError(f'{item["video"]} has {count} frames')
    select = '+'.join(f'eq(n,{i})' for i in pwb.frame_indices(count))
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', item['video'], '-vf', f"select='{select}'", '-fps_mode', 'vfr',
                    '-frames:v', str(pwb.FRAMES), str(folder / 'frame_%03d.png')], check=True)
    pngs = sorted(folder.glob('frame_*.png'))
    if len(pngs) != pwb.FRAMES:
        raise RuntimeError(f'{folder}: {len(pngs)} frames extracted')
    save(folder / 'source.json', {'video': item['video'], 'frames': count, 'indices': pwb.frame_indices(count)})
    return pngs


def image_tokens(width, height, model):
    """OpenAI high-detail image tokens: fit in 2048 square, shortest side to 768, 512 px tiles."""
    scale = min(1.0, 2048 / max(width, height))
    width, height = width * scale, height * scale
    scale = min(1.0, 768 / min(width, height))
    tiles = math.ceil(width * scale / 512) * math.ceil(height * scale / 512)
    base, tile = (2833, 5667) if model == 'gpt-4o-mini' else (85, 170)
    return base + tile * tiles


class Scoring:
    def __init__(self, out, model, votes, fps):
        self.out, self.model, self.votes, self.fps = out, model, votes, fps
        self.gemini = model.startswith('gemini')

    def path(self, item, vote):
        return self.out / 'judgments' / item['model'] / f'{item["id"]:03d}-{VARIANT}_vote{vote}.json'

    def compatible(self, record, item):
        return (record.get('sha256') == item['sha256']
                and (record.get('model') == self.model or record.get('model', '').startswith(self.model + '-20'))
                and (not self.gemini or record.get('fps') == self.fps)
                and record.get('prompt_sha256') == sha(pwb.prompt(item['id']).encode())
                and pwb.valid(record.get('verdict'), item['id']))

    def record(self, item, vote):
        path = self.path(item, vote)
        if path.exists():
            record = json.loads(path.read_text())
            if self.compatible(record, item):
                return record
        return None

    def verdict(self, item):
        records = [self.record(item, v) for v in range(1, self.votes + 1)]
        if None in records:
            return None
        keys = records[0]['verdict']
        verdict = {k: 'Yes' if sum(r['verdict'][k] == 'Yes' for r in records) * 2 > self.votes else 'No' for k in keys}
        return {**pwb.metrics(verdict), 'verdict': verdict,
                'split': [k for k in keys if len({r['verdict'][k] for r in records}) > 1],
                'usage': [usage(r.get('usage')) for r in records]}


def usage(raw):
    """OpenAI or Gemini usage as prompt / completion tokens (Gemini thinking counts as completion)."""
    raw = raw or {}
    if 'promptTokenCount' in raw:
        return {'prompt_tokens': raw.get('promptTokenCount', 0) or 0,
                'completion_tokens': (raw.get('candidatesTokenCount', 0) or 0) + (raw.get('thoughtsTokenCount', 0) or 0)}
    return {'prompt_tokens': raw.get('prompt_tokens', 0) or 0, 'completion_tokens': raw.get('completion_tokens', 0) or 0}


def judge_gemini(scoring, item, vote, key):
    prompt = pwb.prompt(item['id'])
    video = Path(item['video']).read_bytes()
    if sha(video) != item['sha256']:
        raise RuntimeError(f'{item["video"]} changed since it was hashed')
    payload = {'contents': [{'role': 'user', 'parts': [
        {'text': prompt},
        {'inlineData': {'mimeType': 'video/mp4', 'data': base64.b64encode(video).decode()},
         'videoMetadata': {'fps': scoring.fps}}]}]}
    errors, expected = [], pwb.fields(item['id'])
    for attempt in range(8):
        if STOP.is_set():
            raise RuntimeError('stopped')
        try:
            response = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{scoring.model}:generateContent',
                                     headers={'x-goog-api-key': key}, json=payload, timeout=(30, 240))
            if response.status_code != 200:
                raise RuntimeError(f'HTTP {response.status_code}: {response.text[:400]}')
            raw = response.json()
            text = '\n'.join(p.get('text', '') for c in raw.get('candidates', [])
                             for p in c.get('content', {}).get('parts', []) if not p.get('thought'))
            answer = json.loads(text[text.index('{'):text.rindex('}') + 1])
            verdict = {k: answer.get(k) for k in expected}
            if not pwb.valid(verdict, item['id']):
                raise ValueError(f'invalid verdict: {text[:300]}')
            record = {'video_model': item['model'], 'id': item['id'], 'variant': VARIANT, 'vote': vote,
                      'video': item['video'], 'sha256': item['sha256'], 'model': raw.get('modelVersion', ''),
                      'fps': scoring.fps, 'verdict': verdict, 'text': text, 'usage': raw.get('usageMetadata'),
                      'prompt_sha256': sha(prompt.encode()), 'attempt': attempt + 1, 'prior_errors': errors,
                      'at': datetime.now(timezone.utc).isoformat()}
            save(scoring.path(item, vote), record)
            return record
        except Exception as exc:     # noqa: BLE001
            errors.append(str(exc))
            if any(f'HTTP {n}' in str(exc) for n in (400, 401, 403, 404)) or 'prepayment credits' in str(exc).lower():
                break
            time.sleep(min(60, 2 ** (attempt + 2)))
    raise RuntimeError('; '.join(errors))


def judge(scoring, item, vote, key):
    if scoring.gemini:
        return judge_gemini(scoring, item, vote, key)
    prompt = pwb.prompt(item['id'])
    content = [{'type': 'text', 'text': prompt}] + [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()}}
        for p in frames(scoring.out, item)]
    errors, messages = [], [{'role': 'user', 'content': content}]
    expected = pwb.fields(item['id'])
    for attempt in range(8):
        if STOP.is_set():
            raise RuntimeError('stopped')
        try:
            response = requests.post('https://api.openai.com/v1/chat/completions', timeout=(30, 180),
                                     headers={'Authorization': f'Bearer {key}'},
                                     json={'model': scoring.model, 'messages': messages})
            if response.status_code != 200:
                raise RuntimeError(f'HTTP {response.status_code}: {response.text[:400]}')
            raw = response.json()
            text = raw['choices'][0]['message']['content']
            verdict = json.loads(text[text.index('{'):text.rindex('}') + 1])
            missing = [k for k in expected if k not in verdict]
            if missing and len(messages) == 1:
                # A model that leaves out the last standard answers it when asked once more.
                messages = messages + [{'role': 'assistant', 'content': text},
                                       {'role': 'user', 'content': f'Your answer leaves out {", ".join(missing)}. '
                                        'Reply with the complete JSON object, every key from Objects to '
                                        f'{expected[-1]}, each "Yes" or "No".'}]
                raise ValueError(f'missing {missing}: asked again')
            verdict = {k: verdict.get(k) for k in expected}
            if not pwb.valid(verdict, item['id']):
                raise ValueError(f'invalid verdict: {text[:300]}')
            record = {'video_model': item['model'], 'id': item['id'], 'variant': VARIANT, 'vote': vote,
                      'video': item['video'], 'sha256': item['sha256'], 'model': raw.get('model', ''),
                      'frames': pwb.FRAMES, 'verdict': verdict, 'text': text, 'usage': raw.get('usage'),
                      'prompt_sha256': sha(prompt.encode()), 'attempt': attempt + 1, 'prior_errors': errors,
                      'asked_again': len(messages) > 1, 'at': datetime.now(timezone.utc).isoformat()}
            save(scoring.path(item, vote), record)
            return record
        except Exception as exc:     # noqa: BLE001
            errors.append(str(exc))
            if any(f'HTTP {n}' in str(exc) for n in (400, 401, 403, 404)) or 'insufficient_quota' in str(exc):
                break
            if 'asked again' not in str(exc):
                time.sleep(min(60, 2 ** (attempt + 2)))
    raise RuntimeError('; '.join(errors))


def credentials(gemini):
    names = ('GOOGLE_API_KEY', 'GEMINI_API_KEY') if gemini else ('OPENAI_API_KEY',)
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    env = ROOT / '.env'
    if env.exists():
        for line in env.read_text().splitlines():
            name, sep, value = line.strip().removeprefix('export ').partition('=')
            if sep and name.strip() in names:
                return shlex.split(value, comments=True)[0]
    raise SystemExit(f'{" or ".join(names)} not set')


def pending(scoring, rows):
    return [(item, vote) for item in rows for vote in range(1, scoring.votes + 1) if not scoring.record(item, vote)]


def estimate(scoring, jobs):
    """Expected input tokens and cost of the pending calls, from each video's resolution."""
    sizes, tokens = {}, 0
    if scoring.gemini:   # ~70 tokens per sampled frame at default media resolution, 32 per second of audio
        for item, _ in jobs:
            if item['video'] not in sizes:
                probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                                        item['video']], capture_output=True, text=True, check=True)
                sizes[item['video']] = float(probe.stdout.strip())
            tokens += sizes[item['video']] * (scoring.fps * 71 + 32) + 280
        price_in, price_out = PRICE.get(scoring.model, (float('nan'), float('nan')))
        return tokens, tokens / 1e6 * price_in + len(jobs) * GEMINI_OUT_GUESS / 1e6 * price_out
    for item, _ in jobs:
        if item['video'] not in sizes:
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                    'stream=width,height', '-of', 'csv=p=0', item['video']],
                                   capture_output=True, text=True, check=True)
            sizes[item['video']] = tuple(int(x) for x in probe.stdout.strip().split(',')[:2])
        tokens += pwb.FRAMES * image_tokens(*sizes[item['video']], scoring.model) + 300
    price_in, price_out = PRICE.get(scoring.model, (float('nan'), float('nan')))
    return tokens, tokens / 1e6 * price_in + len(jobs) * 60 / 1e6 * price_out


def run(scoring, jobs, workers):
    key = credentials(scoring.gemini)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(judge, scoring, item, vote, key): (item, vote) for item, vote in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            item, vote = futures[future]
            name = f'{item["model"]} {item["id"]:03d}-{VARIANT} vote{vote}'
            try:
                record = future.result()
                u = usage(record.get('usage'))
                print(f'{count}/{len(jobs)} {name} {pwb.metrics(record["verdict"])} '
                      f'in={u["prompt_tokens"]} out={u["completion_tokens"]}', flush=True)
            except Exception as exc:     # noqa: BLE001
                with LOCK:
                    failures.append({'video_model': item['model'], 'id': item['id'], 'vote': vote, 'error': str(exc)})
                    save(scoring.out / 'errors.json', failures)
                print(f'FAILED {name}: {exc}', flush=True)
                if 'insufficient_quota' in str(exc) or 'prepayment credits' in str(exc).lower() or any(f'HTTP {n}' in str(exc) for n in (401, 403)):
                    STOP.set()
    return failures


def report(scoring, rows):
    by_model, lines = {}, []
    usage = {'prompt_tokens': 0, 'completion_tokens': 0}
    with (scoring.out / 'per_video.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['video_model', 'id', 'category', *FIELDS, 'failed_fields',
                                                    'split_fields', 'sha256'])
        writer.writeheader()
        for item in rows:
            v = scoring.verdict(item)
            stats = by_model.setdefault(item['model'], {'scored': 0, **{f: 0 for f in FIELDS}})
            if v is None:
                continue
            stats['scored'] += 1
            for f in FIELDS:
                stats[f] += v[f]
            for u in v['usage']:
                for k in usage:
                    usage[k] += u.get(k, 0) or 0
            writer.writerow({'video_model': item['model'], 'id': f'{item["id"]:03d}',
                             'category': pwb.standards(item['id'])['category'], **{f: v[f] for f in FIELDS},
                             'failed_fields': '; '.join(k for k, x in v['verdict'].items() if x == 'No'),
                             'split_fields': '; '.join(v['split']), 'sha256': item['sha256']})
    price_in, price_out = PRICE.get(scoring.model, (float('nan'), float('nan')))
    spent = usage['prompt_tokens'] / 1e6 * price_in + usage['completion_tokens'] / 1e6 * price_out
    seen = f'whole MP4 at {scoring.fps} fps' if scoring.gemini else f'{pwb.FRAMES} frames'
    lines += [f'# PWB160 video models, Physics prompt ({scoring.model}, {seen}, {scoring.votes} votes)', '',
              'Official PhyWorldBench one-step prompt and standards; '
              + (f'the whole MP4 at videoMetadata.fps={scoring.fps}, default media resolution'
                 if scoring.gemini else 'eight frames at floor(i*N/8)') + '; per-field majority '
              f'over {scoring.votes} votes. SA = Objects AND Event, PC = all key standards, Joint = SA AND PC. '
              f'Videos: `{VIDEOS}/<model>/NNN-{VARIANT}.mp4`, the 160 scenarios of docs/pwb160/tasks.txt.', '',
              '| Model | Scored | SA | PC | SA AND PC |', '|---|---:|---:|---:|---:|']
    ranked = sorted(by_model.items(), key=lambda kv: -(kv[1]['SA_and_PC'] / kv[1]['scored'] if kv[1]['scored'] else -1))
    for model, s in ranked:
        n = s['scored']
        cell = (lambda k: f'{s[k]}/{n} ({100 * s[k] / n:.1f}%)') if n else (lambda k: '—')
        lines.append(f'| {model} | {n}/160 | {cell("SA")} | {cell("PC")} | {cell("SA_and_PC")} |')
    lines += ['', f'Token usage of the scored judgments: {usage}, about ${spent:.2f} at the list price '
              f'(${price_in}/M in, ${price_out}/M out).']
    (scoring.out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    save(scoring.out / 'summary.json', {'judge_model': scoring.model, 'votes': scoring.votes,
                                        **({'fps': scoring.fps} if scoring.gemini else {'frames': pwb.FRAMES}),
                                        'variant': VARIANT, 'by_model': by_model, 'usage': usage,
                                        'usd_list_price': round(spent, 2)})
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default='gpt-4o-mini', help='judge model (default gpt-4o-mini)')
    parser.add_argument('--votes', type=int, default=3)
    parser.add_argument('--models', nargs='+', default=list(MODELS), choices=MODELS, help='video models to score')
    parser.add_argument('--limit', type=int, help='score at most this many pending videos (all their votes)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fps', type=int, default=24, help='Gemini videoMetadata.fps (default 24)')
    parser.add_argument('--run', action='store_true', help='send pending calls to OpenAI (billable)')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    gemini = args.model.startswith('gemini')
    name = args.model.replace('-', '').replace('.', '') + (f'_{args.fps}fps' if gemini else '')
    out = args.out or ROOT / 'outputs' / f'pwb160_videomodels_{name}_{args.votes}v'
    scoring = Scoring(out, args.model, args.votes, args.fps)
    rows = items(args.models)
    cache_path = out / 'sha256_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for item in rows:
        item['sha256'] = video_sha(item, cache)
    save(cache_path, cache)

    jobs = pending(scoring, rows)
    if args.limit is not None:
        keep = []
        for item, _ in jobs:
            if item not in keep:
                keep.append(item)
        keep = keep[:args.limit]
        jobs = [(item, vote) for item, vote in jobs if item in keep]
    tokens, usd = estimate(scoring, jobs)
    print(f'{len(rows)} videos, {len(rows) * args.votes} judgments; {len(jobs)} {args.model} calls pending '
          f'(~{tokens / 1e6:.1f}M input tokens, ~${usd:.2f} at list price)', flush=True)
    save(out / 'manifest.json', {'judge_model': args.model, 'votes': args.votes,
                                 **({'fps': args.fps, 'video_input': 'whole MP4 inline, default media resolution'}
                                    if gemini else {'frames': pwb.FRAMES}),
                                 'variant': VARIANT, 'videos_root': str(VIDEOS), 'video_models': args.models,
                                 'tasks': 'docs/pwb160/tasks.txt', 'pwb': pwb.SOURCE,
                                 'prompt': 'official one_step', 'at': datetime.now(timezone.utc).isoformat()})
    if args.run and jobs:
        failures = run(scoring, jobs, args.workers)
        if failures:
            print(f'{len(failures)} calls failed; see {out / "errors.json"}. Rerun to retry them.', flush=True)
    print(report(scoring, rows))


if __name__ == '__main__':
    main()
