#!/usr/bin/env python3
"""PhyWorldBench, the one interface the evaluation uses: tasks, standards, the official judge
prompt, which frames the judge sees, and how its answers are scored.

Everything comes from the upstream files kept in `prompt/phyworldbench/upstream/`, checked
against the hashes below on import, so a changed or re-downloaded file stops the evaluation
instead of silently changing it. Upstream: SOURCE['repo'] at SOURCE['commit'] (MIT licence,
Gu et al. 2025, arXiv 2507.13428).

- `standards(i)`: Basic_Standards (Objects, Event) and Key_Standards of scenario i (1-350).
- `prompt(i)`: the official one-step judge prompt for scenario i, character for character
  what upstream `evaluate_videos.py` sends (`get_gpt_description(..., 'one_step')`).
- `frame_indices(n)`: frames floor(i*n/8), i = 0..7, of a video of n frames, as upstream
  `sample_video_frames.py` samples them (`int(i * total_frames / k)`).
- `valid(verdict, i)` and `metrics(verdict)`: a complete Yes/No answer, and SA = Objects AND
  Event, PC = every Key_Standard, SA_and_PC = both (the paper's "Everything").
"""
import hashlib
import json
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[2] / 'prompt' / 'phyworldbench' / 'upstream'
SOURCE = {
    'repo': 'https://github.com/g-jing/phy-world-bench',
    'commit': '499da633a28158dc6ad8e4825a217b1578e7fde9',
    'files': {   # sha256 of the files as they are in that commit
        'prompts-with-standard-and-index.json': '05e8b66fe055a168bec352e5e3de2abe3ef6f338cd8d5c697f11c3af42b97b81',
        'prompt_index_to_prompt.json': '7d9eba06d65366faad20df557a6d89137b859f75fa02dd247eb97256bb6047b9',
    },
    'prompt_from': 'evaluate_videos.py, get_gpt_description, llm_prompt_type "one_step" (lines 196-206)',
    'frames_from': 'sample_video_frames.py, sample_frames: int(i * total_frames / k)',
}
FRAMES = 8


def _checked(name):
    data = (UPSTREAM / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE['files'][name]:
        raise RuntimeError(f'{UPSTREAM / name} is not the upstream file of commit {SOURCE["commit"][:7]}')
    return json.loads(data)


def _flatten(tree):
    """Scenario number -> its record, from the category / subcategory tree."""
    found = {}

    def visit(node, category='', subcategory=''):
        if isinstance(node, dict) and 'Prompt_index' in node:
            found[int(node['Prompt_index'].split('-')[0])] = dict(node, category=category, subcategory=subcategory)
        elif isinstance(node, dict):
            for key, value in node.items():
                visit(value, category or key, key if category else subcategory)
        elif isinstance(node, list):
            for value in node:
                visit(value, category, subcategory)
    visit(tree)
    for record in found.values():   # a few scenarios wrap their list in a one-key dict
        if isinstance(record['Key_Standards'], dict):
            record['Key_Standards'] = next(iter(record['Key_Standards'].values()))
    return found


STANDARDS = _flatten(_checked('prompts-with-standard-and-index.json'))
PROMPTS = _checked('prompt_index_to_prompt.json')     # 'NNN-1' simple, 'NNN-2' physics, 'NNN-3' rich


def standards(i):
    return STANDARDS[i]


def _one_step(object, event, physics_phenomenon_list):
    # Copied verbatim from upstream; the indentation inside the string is part of the prompt.
    prompt = f"""Suppose you are an expert in judging and evaluating the quality of AI-generated videos. These are frames evenly sampled from a generated video from the begining to the end. This is a generated video from a video model rather than captured from real world, so the video could be low quality, such as fuzzy, inconsistency, especially not following real world physics. Compare the objects and quantities visually present in the video with the specified object(s): "{object}". Answer "Yes" if the object(s) could be found in the video, otherwise answer "No". Also, pleaes check if "{event}" is visually depicted in the video, and answer "Yes" or "No". Lastly, please check if video satisfies the standards in list: "{physics_phenomenon_list}", and answer "Yes" or "No" for each standard in the list.
        Return your evaluation in the following JSON format:
        "Objects": "Yes/No",
        "Event": "Yes/No",
        "Standard_1": "Yes/No",
        "Standard_2": "Yes/No",
        "...": "Yes/No"
        """
    return prompt


def prompt(i):
    s = STANDARDS[i]
    objects = s['Basic_Standards']['Objects']
    return _one_step(', '.join(objects) if isinstance(objects, list) else str(objects),
                     s['Basic_Standards']['Event'], s['Key_Standards'])


def fields(i):
    return ['Objects', 'Event'] + [f'Standard_{k + 1}' for k in range(len(STANDARDS[i]['Key_Standards']))]


def frame_indices(n, k=FRAMES):
    return [i * n // k for i in range(k)]


def valid(verdict, i):
    return (isinstance(verdict, dict) and set(verdict) == set(fields(i))
            and all(verdict[key] in ('Yes', 'No') for key in verdict))


def metrics(verdict):
    sa = verdict['Objects'] == verdict['Event'] == 'Yes'
    pc = all(verdict[key] == 'Yes' for key in verdict if key.startswith('Standard_'))
    return {'SA': sa, 'PC': pc, 'SA_and_PC': sa and pc}
