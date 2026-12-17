"""Everything about the two model roles: how a call is made and what it is shown.

Each call is a fresh headless `claude -p` process in restricted mode. The system
prompt is fixed per role (so it is read from the prompt cache across runs) and the
message carries everything else inline: request, criteria, current files, evidence
summary and images. The judge has no tools at all; the builder has file tools in its
own workspace plus `./check`, `./advise`, `./rag` and `./asset`, and read-only
access to `skills/`.
A third, tool-less call lists the meshes a request needs so they can be fetched early.
"""
import base64
import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import numpy as np

from infra import checks, runtime, spec as spec_module

ROOT = runtime.ROOT
PACKAGE = Path(__file__).resolve().parent
SKILLS = ROOT / 'skills'
BUILDER_TOOLS = ['Read', 'Write', 'Edit', 'Glob', 'Grep', 'Bash']
BUILDER_ALLOWED = ['Read', 'Write', 'Edit', 'Glob', 'Grep',
                   'Bash(./check)', 'Bash(./advise *)', 'Bash(./rag *)',
                   'Bash(./asset *)', 'Bash(./py *)', 'Bash(ls)', 'Bash(ls *)']
BASELINE_SKILLS = {
    'render': ['baseline/system', 'baseline/bodies', 'feature/contact', 'baseline/sim_loop',
               'baseline/render'],
    'physics': ['baseline/system', 'baseline/bodies', 'feature/contact', 'baseline/sim_loop',
                'baseline/plots'],
}
# A solve takes as long as it takes: the builder's shell commands are not cut off at the CLI's
# default 2 minutes or its 10-minute ceiling (a week is far below the timer's 32-bit limit).
# So no command needs the background, and none may go there: a builder that waits for its own
# background solve with a `pgrep` loop matches the loop itself and, with no timeout, never returns.
WAITS_FOR_SOLVES = {'BASH_DEFAULT_TIMEOUT_MS': str(7 * 24 * 3600 * 1000),
                    'BASH_MAX_TIMEOUT_MS': str(7 * 24 * 3600 * 1000),
                    'CLAUDE_CODE_DISABLE_BACKGROUND_TASKS': '1',
                    # one response of a long first build can pass the CLI's 64000-token default,
                    # which ends the call and the run; the models in use allow 128000
                    'CLAUDE_CODE_MAX_OUTPUT_TOKENS': '128000'}
VERSION_NOTES = 'baseline/pipeline/reference/pychrono_10_notes.md'
# What the judge needs to derive expected motion from script parameters, and what the
# renderer offers (the builder reads the same render skill, so both know the same options).
JUDGE_KNOWLEDGE = ['feature/contact/SKILL.md', 'feature/contact/reference/rolling.md',
                   'baseline/render/SKILL.md']
PROFILE_RULES = {
    'render': 'Render profile: at least one `ChCameraSensor` records the event; frames go '
              'through `rec.frame_dir`. The controller encodes the video after the run.',
    'physics': 'Physics profile (no renderer on this machine): build no camera and no sensor '
               'manager. Write the numeric CSV and the plots that show the requested behaviour.',
}
IN_TELEMETRY = 'In the telemetry:'     # starts a criterion no still can show: the judge's, not the viewer's
COMMON_CRITERIA = {
    'render': ['The motion is physically plausible for the parameters in simulation.py (no explosion, '
               'tunnelling, sinking or unexplained energy gain).',
               'Every requested subject is visible and recognisable during its action, at a '
               'plausible real-world scale: it has the parts and proportions of the real object '
               '(a table has legs, a car has wheels), not a bare placeholder shape.',
               'The scene shows the requested setting: a ground or floor and the surroundings the '
               'request implies, lit well enough to follow the event. Whatever has a front or a fixed '
               'place stands where and faces the way it does in reality (the mouth of a goal lies on '
               'the goal line and opens onto the field; a chair faces its table), also when it is only '
               'dressing: name the way each such thing faces in the picture before accepting it. '
               'Nothing that should stand on the ground hangs above it (a gap under its base, a '
               'shadow apart from its foot), and the ground itself does not end in the air.',
               'Each stage of the process, and the change it is about (a dent, a break, a splash, a skid, '
               'a sink), is plain in the graded frames inside it, not only in a close-up, in another '
               'frame or in the motion; and the stages cover every phrase of the request.'],
    'physics': ['The motion is physically plausible for the parameters in simulation.py (no explosion, '
                'tunnelling, sinking or unexplained energy gain).',
                'Every requested quantity is shown in the CSV data and plots.'],
}


def _schema(required, properties):
    return {'type': 'object', 'additionalProperties': False, 'required': required, 'properties': properties}


BUILDER_RESULT = _schema(['status', 'notes'], {'status': {'enum': ['ready', 'revised', 'blocked']},
                                               'notes': {'type': 'string'}})
CRITERIA_RESULT = _schema(['criteria'], {'criteria': {'type': 'array', 'minItems': 1, 'maxItems': 5,
                                                      'items': {'type': 'string'}}})
ASSETS_RESULT = _schema(['objects'], {'objects': {'type': 'array', 'maxItems': 6, 'items': _schema(
    ['name', 'height', 'source', 'model'], {
        'name': {'type': 'string'}, 'height': {'type': 'number'},
        'source': {'enum': ['chrono', 'generate']}, 'model': {'type': 'string'}})}})
JUDGE_RESULT = _schema(['verdict', 'criteria', 'defects', 'suggestions'], {
    'verdict': {'enum': ['accept', 'reject']},
    'criteria': {'type': 'array', 'items': _schema(['criterion', 'status', 'evidence'], {
        'criterion': {'type': 'string'}, 'status': {'enum': ['satisfied', 'defect', 'unassessed']},
        'evidence': {'type': 'string'}})},
    'defects': {'type': 'array', 'items': _schema(['category', 'summary', 'evidence', 'blocking'], {
        'category': {'enum': ['physics', 'camera', 'appearance', 'request']},
        'summary': {'type': 'string'}, 'evidence': {'type': 'string'}, 'blocking': {'type': 'boolean'}})},
    'suggestions': {'type': 'array', 'maxItems': 3, 'items': _schema(['change', 'evidence'], {
        'change': {'type': 'string'}, 'evidence': {'type': 'string'}})},
    'gaps': {'type': 'array', 'items': _schema(['number', 'telemetry', 'picture', 'fix'], {
        'number': {'type': 'integer'}, 'telemetry': {'type': 'string'}, 'picture': {'type': 'string'},
        'fix': {'type': 'string'}})},
})


VIEWER_RESULT = _schema(['event', 'criteria'], {
    'event': {'type': 'boolean'},
    'criteria': {'type': 'array', 'items': _schema(['number', 'met', 'seen'], {
        'number': {'type': 'integer'}, 'met': {'type': 'boolean'}, 'seen': {'type': 'string'}})},
})


class ModelError(RuntimeError):
    pass


# -- one call ---------------------------------------------------------------------------

def call(*, role, system, text, schema, model, effort, calls_log, images=(), cwd=None, tools=(),
         allowed=(), add_dirs=()):
    """Run one model call and return its structured output; append its usage to `calls_log`."""
    content = [{'type': 'text', 'text': text}]
    for path in images:
        data = base64.b64encode(Path(path).read_bytes()).decode()
        content += [{'type': 'text', 'text': f'Image: {Path(path).name}'},
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}}]
    args = ['claude', '-p', '--input-format', 'stream-json', '--output-format', 'stream-json', '--verbose',
            '--model', model, '--effort', effort, '--system-prompt', system,
            '--json-schema', json.dumps(schema), '--restricted', '--tools', ','.join(tools),
            '--permission-mode', 'dontAsk', '--setting-sources', '', '--no-session-persistence',
            '--strict-mcp-config']
    if allowed:
        args += ['--allowedTools', ','.join(allowed)]
    for directory in add_dirs:
        args += ['--add-dir', str(directory)]
    message = json.dumps({'type': 'user', 'message': {'role': 'user', 'content': content}}) + '\n'
    for _ in range(2):   # an answer outside the schema is asked for once more, not the end of the run
        started = time.time()
        events, said = _stream(args, cwd or ROOT / '.runtime', message, _stream_file(calls_log, role))
        result = next((e for e in reversed(events) if e.get('type') == 'result'), {})
        _log_call(calls_log, role, model, effort, started, result, where_time_went(events))
        output = result.get('structured_output')
        if not result.get('is_error') and isinstance(output, dict):
            return output
        if result.get('subtype') != 'error_max_structured_output_retries':
            break
    detail = result.get('result') or result.get('errors') or said
    raise ModelError(f'{role} call failed ({result.get("subtype")}): {str(detail)[-1500:]}')


def _stream_file(calls_log, role):
    """Where the next call's stream is kept: `calls/NNN_role.jsonl` beside the call log."""
    log = Path(calls_log)
    number = len(log.read_text().splitlines()) + 1 if log.is_file() else 1
    kept = log.parent / 'calls' / f'{number:03d}_{role}.jsonl'
    kept.parent.mkdir(parents=True, exist_ok=True)
    return kept


def _stream(args, cwd, message, kept):
    """Run `claude -p`, keeping every message of its stream with the second `t` it arrived at.

    Returns the messages and everything the process said that was not one.
    """
    events, said, started = [], [], time.time()
    process = subprocess.Popen(args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, env={**os.environ, **WAITS_FOR_SOLVES})
    process.stdin.write(message)
    process.stdin.close()
    with open(kept, 'w', encoding='utf-8') as handle:
        for line in process.stdout:
            try:
                event = {'t': round(time.time() - started, 2), **json.loads(line)}
            except (ValueError, TypeError):
                said.append(line)
                continue
            events.append(event)
            handle.write(json.dumps(event) + '\n')
            handle.flush()
    process.wait()
    return events, ''.join(said)


def _command(tool):
    """What a tool call is counted as: the workspace command a shell line runs, else the tool."""
    if tool.get('name') != 'Bash':
        return tool.get('name', 'tool')
    first = (str((tool.get('input') or {}).get('command', '')).split() or ['shell'])[0]
    return first if first.startswith('./') else 'shell'


def where_time_went(events):
    """Seconds of a call's stream by what they were spent on.

    The wait before a message belongs to that message: `model: ...` is the model writing its
    thinking, its text or the call of a tool, `tool: ...` is that tool running.
    """
    spent, called, last = {}, {}, 0.0
    for event in events:
        if event.get('type') not in ('assistant', 'user'):   # a system message carries a string
            continue
        blocks = event['message'].get('content')
        if not isinstance(blocks, list) or not blocks:
            continue
        block = blocks[0]
        if block.get('type') == 'tool_use':
            called[block.get('id')] = _command(block)
            kind = f'model: {called[block.get("id")]}'
        elif block.get('type') == 'tool_result':
            kind = f'tool: {called.get(block.get("tool_use_id"), "tool")}'
        else:
            kind = f'model: {block.get("type")}'
        spent[kind] = spent.get(kind, 0.0) + event['t'] - last
        last = event['t']
    return {kind: round(seconds, 1) for kind, seconds in sorted(spent.items())}


def _log_call(calls_log, role, model, effort, started, result, time_by_kind):
    usage = result.get('usage') or {}
    entry = {'role': role, 'model': model, 'effort': effort, 'seconds': round(time.time() - started, 1),
             'cost_usd': result.get('total_cost_usd'), 'turns': result.get('num_turns'),
             'input_tokens': usage.get('input_tokens'), 'output_tokens': usage.get('output_tokens'),
             'cache_read_tokens': usage.get('cache_read_input_tokens'),
             'cache_write_tokens': usage.get('cache_creation_input_tokens'), 'time': time_by_kind}
    with open(calls_log, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(entry) + '\n')


def spent(calls_log):
    """Total dollars recorded in a call log."""
    path = Path(calls_log)
    if not path.is_file():
        return 0.0
    return sum(json.loads(line).get('cost_usd') or 0 for line in path.read_text().splitlines() if line)


# -- builder ----------------------------------------------------------------------------

def profile_rules(profile):
    rules = PROFILE_RULES[profile]
    if profile == 'render' and runtime.blender():
        rules += (" Final images are rendered in Blender Cycles, and you write nothing for Blender: the "
                  "pipeline takes everything from the solve and from look.py. It exports every body (its "
                  "visual shapes, where they sit on the body, the materials look.py gave them and its pose "
                  "in each frame) and rebuilds them in Blender, so a body needs a visual shape to be seen. "
                  "The lights, the ambient light and the background you give the sensor manager's scene in "
                  "look.py become Blender's lights and world, matched in brightness on surfaces a light "
                  "strikes squarely; a surface struck at a slant is somewhat brighter in Blender. A point or "
                  "spot light keeps its strength at any distance unless you pass const_color=False as its "
                  "last argument. A liquid given to rec.fluid(..., cache_particles=True) is drawn as a "
                  "smooth, clear surface tinted with its colour, rebuilt from the solved markers in every "
                  "frame. A deformable shown by display bodies needs nothing more. The pipeline manages "
                  "cameras, GPU, encoding, and a single deferred capture rate: use rec.gate_manager with "
                  "defer=True. For initial renders choose a compact domain, 640x360 and 16–24 fps where "
                  "the action remains legible. ./check draws its first frame in Blender too: preview/ shows "
                  "the light and colours of the final video, so judge and correct the lighting in look.py "
                  "from that image.")
    return rules


def builder_system(profile):
    """The builder's fixed prompt: rules, spec, skeleton and the always-relevant skills."""
    registry = json.loads((SKILLS / 'registry.json').read_text())['skills']
    always = BASELINE_SKILLS[profile]
    index = '\n'.join(f'- `{SKILLS}/{name}/SKILL.md`: {entry["description"]}'
                      for name, entry in sorted(registry.items())
                      if name not in always and not entry.get('always'))
    skills = [f'### {name}\n\n{(SKILLS / name / "SKILL.md").read_text()}' for name in always]
    skills.append(f'### {VERSION_NOTES}\n\n{(SKILLS / VERSION_NOTES).read_text()}')
    return (PACKAGE / 'prompts/builder.md').read_text().format(
        profile_rules=profile_rules(profile),
        spec_doc=spec_module.__doc__.split('\n\n', 1)[1].strip(),
        spec_example=json.dumps(spec_module.EXAMPLE, indent=1),
        skeleton=(PACKAGE / 'templates/skeleton.py').read_text().strip(),
        skeleton_look=(PACKAGE / 'templates/skeleton_look.py').read_text().strip(),
        skills_dir=SKILLS, feature_index=index, baseline_skills='\n\n'.join(skills))


def make_workspace(workspace, profile):
    """The builder's working directory, with its helper commands."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    commands = {
        'check': f'cd "{ROOT}" && PYTHONPATH="{ROOT}" exec "{runtime.python()}" -m infra check '
                 f'"{workspace}" --profile {profile}',
        'advise': f'cd "{ROOT}" && PYTHONPATH="{ROOT}" exec "{runtime.python()}" -m infra advise '
                  f'"{workspace}" "$@"',
        'rag': f'exec python3 "{ROOT}/scripts/runtime/rag.py" search "$@"',
        'asset': f'cd "{ROOT}" && PYTHONPATH="{ROOT}" exec "{runtime.python()}" -m infra.assets '
                 f'"{workspace}" "$@"',
        'py': f'cd "{workspace}" && CUDA_VISIBLE_DEVICES= PAGER=cat PYTHONPATH="{ROOT}" '
              f'exec timeout 60 "{runtime.python()}" -m infra.introspect "$@"',
    }
    for name, command in commands.items():
        (workspace / name).write_text(f'#!/bin/sh\n{command}\n')
        (workspace / name).chmod((workspace / name).stat().st_mode | stat.S_IXUSR)
    return workspace


def picture_workspace(workspace, profile):
    """A copy of the workspace for the call that makes the picture while the motion is tuned
    in the original: neither sees the other's half-edited files. It cannot solve."""
    workspace = Path(workspace)
    studio = workspace.with_name(workspace.name + '.picture')
    shutil.rmtree(studio, ignore_errors=True)
    shutil.copytree(workspace, studio, ignore=shutil.ignore_patterns('preview'))
    return make_workspace(studio, profile)


def bring_picture(studio, workspace):
    """Take over what the picture call made: the look files and the cameras of the spec."""
    studio, workspace = Path(studio), Path(workspace)
    shutil.copy2(studio / 'look.py', workspace / 'look.py')
    if (studio / 'look_assets').is_dir():
        shutil.rmtree(workspace / 'look_assets', ignore_errors=True)
        shutil.copytree(studio / 'look_assets', workspace / 'look_assets')
    scene, pictured = (json.loads((d / 'spec.json').read_text()) for d in (workspace, studio))
    if 'cameras' in pictured:
        merged = {**scene, 'cameras': pictured['cameras']}
        (workspace / 'spec.json').write_text(json.dumps(merged, indent=1) + '\n')


def _task(request, criteria):
    listed = '\n'.join(f'{k + 1}. {c}' for k, c in enumerate(criteria))
    return f'## Request\n\n{request}\n\n## Acceptance criteria (the judge checks exactly these)\n\n{listed}\n'


def _files(directory):
    parts = ['## Current files\n']
    for name, language in (('simulation.py', 'python'), ('look.py', 'python'), ('spec.json', 'json')):
        if (Path(directory) / name).is_file():
            source = (Path(directory) / name).read_text().rstrip()
            parts.append(f'`{name}`:\n\n```{language}\n{source}\n```\n')
    return '\n'.join(parts)


def assets_system():
    from infra import assets
    return (PACKAGE / 'prompts/assets.md').read_text().format(models='\n'.join(assets.chrono_models()))


def build_text(request, criteria, meshes=''):
    return _task(request, criteria) + _fetched(meshes) + (
        '\nWrite `simulation.py`, `look.py` and `spec.json`, run `./check`, and answer with status "ready".')


def _fetched(meshes):
    return (f'\n## Meshes\n\nThese are being fetched into `assets/` now. This command waits for them and '
            f'prints each path and its extents:\n\n'
            f'    {meshes}\n\nUse them unless one is wrong for the scene.\n') if meshes else ''


def draft_text(request, criteria, meshes=''):
    return _task(request, criteria) + _fetched(meshes) + (
        '\nWrite the first working version. `simulation.py` and `spec.json` are complete: every body '
        'with its real shapes, sizes, meshes and the bodies of the setting, the whole event, and every '
        'file a picture of the solved shapes needs (the rules name them). `look.py` stays plain: a flat '
        'colour for each body, one light and the camera the spec names, framed on the whole event. '
        'While the motion is tuned afterwards, another call makes the picture from your files, so spend '
        'nothing on surfaces, lighting or framing. Run `./check` and answer with status "ready".')


def tune_text(request, criteria, workspace):
    return '\n'.join([
        _task(request, criteria), _files(workspace),
        'This draft passes `./check`. Make its motion meet the criteria: work the numbers out from '
        'the physics, the skills and `./advise`. If the draft already does what is asked, change '
        'nothing. Another call is making the picture at the same time: leave `look.py`, '
        '`look_assets/` and the cameras in `spec.json` as '
        'they are, and keep the body names and the files the script writes under `data/`. Run '
        '`./check` and answer "ready"; or answer "blocked" with the reason if the request cannot be met.'])


def picture_text(request, criteria, studio):
    return '\n'.join([
        _task(request, criteria), _files(studio),
        'The physics of this scene is drafted in the files above and is being tuned by another call. '
        'Make the picture, as "What the scene must look like" asks: `look.py`, `look_assets/`, and the '
        'cameras in `spec.json`. Those '
        'replace the draft\'s; `simulation.py` and the entities in `spec.json` are not yours to '
        'change. Run `./check`, read the previews it renders, and answer "ready"; or answer '
        '"blocked" with the reason if these files cannot show the event.'])


def _suggested(suggestions):
    return [f'- {s["change"]} (evidence: {s["evidence"]})' for s in suggestions]


def repair_text(request, criteria, workspace, defects, ledger, summary=None, suggestions=()):
    lines = [_task(request, criteria), '## Defects (fix every one in this revision)\n']
    lines += [f'- [{d["source"]}] {d["target"]}: {d["detail"]}' for d in defects]
    if suggestions:
        lines += ['\n## Suggestions from the judge (optional; say in your notes which you declined '
                  'and why)\n', *_suggested(suggestions)]
    if ledger:
        lines += ['\n## Earlier attempts (do not repeat a fix that did not work)\n', ledger]
    if summary:
        lines += ['\n## Last run\n', summary]
    lines += [_files(workspace),
              'Edit the files, run `./check`, and answer "ready"; or answer '
              '"blocked" with the reason if the request cannot be met.']
    return '\n'.join(lines)


def self_check_text(request, criteria, workspace, ledger, summary):
    return '\n'.join([
        _task(request, criteria),
        'Your simulation ran and passed the deterministic checks. Its numbers are below; attached '
        'are the eight evenly spaced frames a viewer of the video sees (`viewer_*.png`), a sheet per '
        'stage of your process (`process_*.png`, the graded frames marked) and close-ups. Decide '
        'whether it meets every criterion; each stage has to be plain in its graded frames.\n',
        '## Last run\n', summary,
        '\n## Earlier attempts\n' + ledger if ledger else '', _files(workspace),
        'If it is right, change nothing and answer "ready": an independent judge reviews it next. '
        'If something is wrong, edit the files, run `./check`, and answer "revised".'])


def polish_text(request, criteria, workspace, suggestions, ledger, summary):
    return '\n'.join([
        _task(request, criteria),
        'The judge accepted this run and suggests how it could look better. The suggestions are '
        'optional: apply the ones that would improve this scene and decline the rest.\n',
        '## Suggestions\n', *_suggested(suggestions), '\n## Accepted run\n', summary,
        '\n## Earlier attempts\n' + ledger if ledger else '', '', _files(workspace),
        'If you change anything, keep the physics as it is, run `./check`, and answer "revised"; the '
        'result replaces the accepted run only if the judge accepts it too. If you decline every '
        'suggestion, change nothing and answer "ready". Either way say in your notes what you applied, '
        'what you declined, and why.'])


def preview_text(request, criteria, workspace):
    return '\n'.join([
        _task(request, criteria), _files(workspace),
        'Before this launch, look at the first frame of each camera, attached. Blender drew them from '
        'the files above exactly as the launch will draw every frame. A viewer who sees only this '
        'picture must recognise the request in it. Check each:\n'
        '- every requested subject is in view, large enough, and not hidden behind scenery or inside '
        'a container that does not let it be seen;\n'
        '- each looks like the real thing: the parts, surfaces and colours it really has, and many '
        'small bodies (grains, pebbles, debris) lie as they would really lie, not in a regular grid;\n'
        '- the light: nothing blown out or lost in the dark, and the setting the request implies.\n'
        'If something is wrong, edit the files, run `./check`, read the new previews in `preview/`, and '
        'answer "revised". If all of it is right, change nothing and answer "ready".'])


def last_stream(calls_log, role):
    """The kept stream of the latest call of `role` beside `calls_log`, if any."""
    kept = sorted((Path(calls_log).parent / 'calls').glob(f'*_{role}.jsonl'))
    return kept[-1] if kept else None


def read_previews(stream, workspace):
    """Whether a call ran `./check` and then read every preview it left, editing nothing after.

    Then the builder has seen the first frames of its files as they now are.
    """
    if stream is None or not Path(stream).is_file():
        return False
    folder = (Path(workspace) / 'preview').resolve()
    checked, read = False, set()
    for line in Path(stream).read_text().splitlines():
        event = json.loads(line)
        blocks = (event.get('message') or {}).get('content') if event.get('type') == 'assistant' else None
        for block in blocks if isinstance(blocks, list) else ():
            if block.get('type') != 'tool_use':
                continue
            tool, given = block.get('name'), block.get('input') or {}
            if tool == 'Bash' and str(given.get('command', '')).lstrip().startswith('./check'):
                checked, read = True, set()
            elif tool in ('Edit', 'Write', 'NotebookEdit'):
                checked, read = False, set()
            elif tool == 'Read':
                path = Path(workspace) / str(given.get('file_path', ''))   # an absolute path stays as it is
                if path.resolve().parent == folder:
                    read.add(path.name)
    shown = {p.name for p in folder.glob('*.png')}
    return checked and bool(shown) and shown <= read


# -- judge ------------------------------------------------------------------------------

def judge_system():
    notes = '\n\n'.join(f'### {name}\n\n{(SKILLS / name).read_text()}' for name in JUDGE_KNOWLEDGE)
    return (PACKAGE / 'prompts/judge.md').read_text().format(knowledge=notes)


def judge_text(request, criteria, it, summary, unseen=()):
    lines = [_task(request, criteria), '## Summary of the run\n', summary, '', _files(it)]
    if unseen:
        lines += ['## What the viewer did not see in the eight graded frames\n']
        lines += [f'- criterion {u["number"]}: {u["criterion"]} (the viewer saw: {u["seen"]})' if u['number']
                  else f'- the request itself: {u["seen"]}' for u in unseen]
        lines += ['', 'For each of these give a gap.']
    return '\n'.join(lines + ['Judge the run against every criterion.'])


def viewer_text(request, criteria):
    """For the viewer of the eight graded frames: the request and the task's own criteria, no numbers."""
    listed = '\n'.join(f'{k}. {c}' for k, c in enumerate(criteria, 1))
    return f'## Request\n\n{request}\n\n## Criteria\n\n{listed}\n\nEight frames of the video follow, in order.'


def unseen(criteria, seen):
    """What the viewer of the frames did not plainly see: the request itself (number 0), and each
    criterion it marked unmet or gave no answer for, with what it saw instead and a defect detail."""
    marks = {mark['number']: mark for mark in seen['criteria']}
    missing = [] if seen['event'] else [{'number': 0, 'criterion': '', 'seen': 'the frames do not show the request happening at all',
                                         'detail': 'the eight graded frames do not show the request happening at all'}]
    for number, criterion in enumerate(criteria, 1):
        mark = marks.get(number)
        if not (mark and mark['met']):
            saw = mark['seen'] if mark else 'the viewer gave no account of it'
            missing.append({'number': number, 'criterion': criterion, 'seen': saw,
                            'detail': f'not visible in the eight graded frames: "{criterion}" (a viewer shown only '
                                      f'those frames saw: {saw})'})
    return missing


def evidence_images(it, *, first_frames=False):
    """The frames a viewer sees, a sheet per stage of the process (or key frames), subject
    close-ups and plots; the judge also gets the first frames."""
    it = Path(it)
    patterns = ['evidence/viewer_*.png', 'evidence/process_*.png', 'evidence/keyframes_*.png', 'evidence/closeup_*.png',
                'evidence/telemetry.png', 'plots/*.png']
    if first_frames:
        patterns.append('cam/first_frame_*.png')
    return [path for pattern in patterns for path in sorted(it.glob(pattern))][:12]


# -- evidence summary -------------------------------------------------------------------

def _vec(values):
    return '(' + ', '.join(f'{v:.3g}' for v in values) + ')'


def _over_time(tm, scene, up, samples=9, limit=3):
    """A few evenly spaced samples of each entity that travels: where it is and how fast, and
    for one with a route how far off the route it is and how much it slides sideways."""
    lines = []
    for entity in [e for e in scene['entities'] if e.get('moves')][:limit]:
        series = tm.body(entity['body'])
        if series is None or np.isnan(series[:, 0]).all():
            continue
        picks = np.unique(np.linspace(0, len(tm.times) - 1, samples).astype(int))
        route = entity.get('route')
        if route:
            off = checks.off_route(np.nan_to_num(series[:, :3]), np.asarray(route['points'], float), up)
            slip = checks.side_slip(series, up)
        lines += ['', f'{entity["name"]} over time:', '| t (s) | position | speed (m/s) |'
                  + (' off route (m) | side slip (deg) |' if route else ''),
                  '|---|---|---|' + ('---|---|' if route else '')]
        for k in picks:
            row = f'| {tm.times[k]:.2f} | {_vec(series[k, :3])} | {np.linalg.norm(series[k, 7:10]):.3g} |'
            if route:
                row += f' {off[k]:.2f} | ' + ('-' if np.isnan(slip[k]) else f'{slip[k]:.0f}') + ' |'
            lines.append(row)
        if route:
            peak = float(np.nanmax(np.abs(slip))) if not np.isnan(slip).all() else 0.0
            held = float(np.sum(np.abs(np.nan_to_num(slip)) > 15) * np.median(np.diff(tm.times)))
            lines.append(f'Largest side slip {peak:.0f} deg; above 15 deg for {held:.2f} s in total.')
    return lines


def numeric_summary(it, scene, info):
    """Telemetry facts per spec entity plus every deterministic check result, as text."""
    it = Path(it)
    lines = [f'{it.name}: {info.get("phase")}' + (f' after {info["seconds"]} s of wall time'
                                                   if info.get('seconds') is not None else '')]
    if (it / 'telemetry.npz').is_file():
        tm = checks.Telemetry(it / 'telemetry.npz')
        up = spec_module.axis(scene)
        lines += [f'Telemetry: {len(tm.times)} samples, t = {tm.times[0]:.3f} .. {tm.times[-1]:.3f} s', '',
                  '| entity | start position | end position | max speed (at t) | end speed | height range |',
                  '|---|---|---|---|---|---|']
        for entity in scene['entities']:
            series = tm.body(entity['body'])
            if series is None:
                lines.append(f'| {entity["name"]} | body {entity["body"]!r} not found | | | | |')
                continue
            alive = ~np.isnan(series[:, 0])
            s, times = series[alive], tm.times[alive]
            speed = np.linalg.norm(s[:, 7:10], axis=1)
            k = int(np.argmax(speed))
            lines.append(f'| {entity["name"]} | {_vec(s[0, :3])} | {_vec(s[-1, :3])} | '
                         f'{speed[k]:.3g} m/s ({times[k]:.2f} s) | {speed[-1]:.3g} m/s | '
                         f'{s[:, up].min():.3g} .. {s[:, up].max():.3g} m |')
        lines += _over_time(tm, scene, up)
        if tm.camera_names:
            lines += ['', 'Cameras: ' + ', '.join(f'{name} at {_vec(tm.cameras[0, j, :3])}'
                                                   for j, name in enumerate(tm.camera_names))]
        driven = [f'{name} (force or torque applied {count} times)' for name, count in tm.forced.items()]
        if driven or tm.motors:
            lines += ['', 'Driven by the script during the solve: ' + '; '.join(driven + tm.motors)]
    lines += ['', 'Deterministic checks:']
    lines += [f'- {f["status"]}: {f["check"]} {f["target"]}: {f["detail"]}' for f in info.get('checks', [])]
    evidence = info.get('evidence') or {}
    image = evidence.get('image') or {}
    if image:
        lines += ['', 'Measured in full-resolution frames:']
        lines += [f'- camera {name}: {100 * m["blown_out"]:.0f}% of the frame blown out, '
                  f'{100 * m["black"]:.0f}% black' for name, m in image['exposure'].items()]
        lines += [f'- {m["camera"]}:{m["entity"]}: subject-to-surroundings contrast {m["contrast"]:.2f}'
                  for m in image['contrast']]
    viewer = evidence.get('viewer_frames')
    if viewer:
        lines.append(f'Frames a viewer sees {Path(viewer["sheet"]).name}: {viewer["video"]}, frames '
                     f'{viewer["frames"]} of {viewer["video_frames"]} at {viewer["fps"]:g} fps, evenly spaced '
                     '(floor(i*N/8)), the only frames a grader of the delivered video looks at')
    lines += [f'- {f["status"]}: {f["check"]} {f["target"]}: {f["detail"]}' for f in evidence.get('picture') or []]
    for sheet in evidence.get('process_frames') or []:
        lines.append(f'Stage {sheet["stage"]} {Path(sheet["sheet"]).name}: "{sheet["show"]}", frames {sheet["frames"]}; '
                     + (f'graded frames {sheet["graded"]}' if sheet['graded'] else 'no graded frame'))
    for sheet in evidence.get('key_frames') or []:
        lines.append(f'Key frames {Path(sheet["sheet"]).name}: {sheet["video"]}, frames {sheet["frames"]} '
                     f'of {sheet["video_frames"]} at {sheet["fps"]:g} fps')
    return '\n'.join(lines) + '\n'
