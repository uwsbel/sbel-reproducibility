"""The script that runs one request end to end. No model sequences anything.

    criteria and mesh list (once, together)  ->  build [builder], while the meshes are fetched
    loop, at most `max_iterations` launches:
        preflight: spec + static check + short physics run   -> defects back to builder
            the builder must have read the first frame of its current files: when its last
            call did not, the frames are shown to it [builder], at most `max_previews` times
        the builder may run `./check` `max_checks` times before the preflight, and again in each
        repair of what the preflight found: a repair it cannot check is a guess
        launch: the worker solves, checks its own telemetry, then renders
        evidence: telemetry plot, the eight evenly spaced frames a viewer sees, key frames at
                  event times, numeric summary; a frame that is one flat colour sends it back
        self-check [builder] and gate [viewer, then judge; no tools], together
            the viewer has only the eight graded frames and decides what the picture shows; the
            judge has the telemetry, decides whether the physics is right, and says for each thing
            the viewer did not see why the picture does not show it and how to make it
            both accept: accept (a revision the builder made meanwhile is not launched)
            either rejects: repair, with their defects sent back
    with `polish`, after acceptance, once: the judge's suggestions [builder may decline] -> gate [judge]
    at the cap (launches or `max_cost_usd`): report the best iteration and its open defects.
    `max_crashes` crashed launches end the run as blocked.
    a model call that fails or times out ends the run as `failed`.

Every model call is a fresh context. Memory across iterations is the ledger in
`run.json`, written here from the builder's notes and each outcome.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from infra import assets, checks, controller, models, runtime, spec as spec_module


@dataclass
class Config:
    """Run settings; each is also a command-line flag."""
    builder_model: str = 'claude-opus-5'
    judge_model: str = 'claude-opus-5'
    build_effort: str = 'low'                # the first build is mostly writing; the verdict matters most
    repair_effort: str = 'low'
    escalated_effort: str = 'high'           # after the same defect survives two repairs
    judge_effort: str = 'medium'
    max_iterations: int = 6                  # launched iterations
    max_preflight_rounds: int = 3            # repairs of spec/static/smoke defects per launch
    self_check: bool = True                  # builder looks at its own evidence before the judge
    judge: bool = True                       # False accepts on the deterministic checks alone
    polish: bool = False                     # offer the judge's suggestions to the builder once
    viewer: bool = True                      # with the judge: a viewer of the eight graded frames alone
                                             # decides what the picture shows
    viewer_effort: str = 'medium'
    split_build: bool = False                # first build: draft, then motion and picture side by side
    max_checks: int = 8                      # ./check runs per launch, and per preflight repair
    max_previews: int = 2                    # times the first frames are shown to the builder per launch
    max_crashes: int = 3                     # launches that may crash in one run before it ends
    max_cost_usd: float = 25.0               # no further launch once a run has spent this


@dataclass
class Outcome:
    """One launched iteration. `defects` is None when there is no judge and the builder
    revised after its self-check."""
    it: Path
    defects: list | None
    summary: str = ''
    images: tuple = ()
    suggestions: tuple = ()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Run:
    def __init__(self, request, run_dir, config=None, log=print):
        self.request = request.strip()
        self.dir = Path(run_dir).resolve()
        self.config = config or Config()
        self.log = log
        self.profile = runtime.output_profile()
        self.workspace = runtime.ROOT / '.runtime' / 'workspace' / self.dir.name
        self.calls = self.dir / 'calls.jsonl'
        self.state = {'request': self.request, 'profile': self.profile, 'gpu': runtime.gpu(),
                      'config': asdict(self.config), 'status': 'running', 'started_at': now(), 'ledger': []}
        self.seen = {}            # defect key -> consecutive repairs it survived
        self.previewed = None     # controller.pictured() of the files whose first frames the builder read
        self.shown = 0            # times the first frames were shown to the builder since the last launch
        self.criteria = []

    # -- bookkeeping ---------------------------------------------------------------
    def save(self, **fields):
        self.state.update(fields)
        (self.dir / 'run.json').write_text(json.dumps(self.state, indent=1, sort_keys=True) + '\n')

    def note(self, line):
        self.log(line)
        self.save(ledger=self.state['ledger'] + [line])

    def ledger_text(self):
        return '\n'.join(f'- {line}' for line in self.state['ledger'][-12:])

    def allow_checks(self):
        """Renew the `./check` runs the builder may make until the next launch or preflight repair."""
        (self.workspace / controller.CHECKS_LEFT).write_text(str(self.config.max_checks))

    # -- model calls ---------------------------------------------------------------
    def builder(self, text, effort, images=(), cwd=None):
        result = models.call(
            role='builder', system=models.builder_system(self.profile), text=text, images=images,
            schema=models.BUILDER_RESULT, cwd=cwd or self.workspace, model=self.config.builder_model,
            effort=effort, tools=models.BUILDER_TOOLS, allowed=models.BUILDER_ALLOWED,
            add_dirs=[models.SKILLS], calls_log=self.calls)
        self.log(f'builder ({effort}): {result["status"]}: {result["notes"]}')
        if cwd in (None, self.workspace) and models.read_previews(models.last_stream(self.calls, 'builder'),
                                                                  self.workspace):
            self.previewed = controller.pictured(self.workspace)
        return result

    def build(self, meshes):
        """The first version of the scene; the builder's status and notes.

        With `split_build` and a camera to dress for, the physics is drafted first; then one
        call tunes its motion while another makes the picture in a copy of the workspace.
        """
        effort = self.config.build_effort
        if not (self.config.split_build and self.profile == 'render'):
            return self.builder(models.build_text(self.request, self.criteria, meshes), effort)
        draft = self.builder(models.draft_text(self.request, self.criteria, meshes), effort)
        if draft['status'] == 'blocked':
            return draft
        studio = models.picture_workspace(self.workspace, self.profile)
        with ThreadPoolExecutor() as pool:
            picture = pool.submit(self.builder, models.picture_text(self.request, self.criteria, studio),
                                  effort, cwd=studio)
            tuned = self.builder(models.tune_text(self.request, self.criteria, self.workspace), effort)
        picture = picture.result()
        if picture['status'] != 'blocked':
            models.bring_picture(studio, self.workspace)
        return {'status': tuned['status'], 'notes': f'{tuned["notes"]} Picture: {picture["notes"]}'}

    def plan(self):
        """The criteria and, derived beside them, the meshes to start fetching for the builder."""
        def ask(role, system, schema):
            return models.call(role=role, system=system, text=f'The request:\n\n{self.request}',
                               schema=schema, model=self.config.judge_model, effort=self.config.judge_effort,
                               calls_log=self.calls)

        def fetch():   # the meshes start downloading or generating without waiting for the criteria
            listed = ask('assets', models.assets_system(), models.ASSETS_RESULT)
            return assets.prepare(self.workspace, listed['objects'])

        with ThreadPoolExecutor() as pool:
            criteria = pool.submit(ask, 'criteria', (models.PACKAGE / 'prompts/criteria.md').read_text(),
                                   models.CRITERIA_RESULT)
            meshes = pool.submit(fetch) if self.profile == 'render' else None
        own = sorted(criteria.result()['criteria'], key=lambda c: c.startswith(models.IN_TELEMETRY))
        self.criteria = own + models.COMMON_CRITERIA[self.profile]
        return meshes.result() if meshes else ''

    def judge(self, it, summary, unseen=()):
        """One independent verdict: the open defects (none means accept), its suggestions, and
        for each thing the viewer did not see, why the picture does not show what the telemetry
        says happened and how to make it."""
        verdict = models.call(
            role='judge', system=models.judge_system(),
            text=models.judge_text(self.request, self.criteria, it, summary, unseen),
            images=models.evidence_images(it, first_frames=True), schema=models.JUDGE_RESULT,
            model=self.config.judge_model, effort=self.config.judge_effort, calls_log=self.calls)
        controller.update_record(it, judge=verdict)
        defects = [{'source': 'judge', 'target': d['category'],
                    'detail': f'{d["summary"]} (evidence: {d["evidence"]})'}
                   for d in verdict['defects'] if d['blocking']]
        defects += [{'source': 'judge', 'target': 'criterion',
                     'detail': f'not satisfied: {c["criterion"]} ({c["evidence"]})'}
                    for c in verdict['criteria'] if c['status'] != 'satisfied']
        self.log(f'judge: {verdict["verdict"]}, {len(defects)} open item(s)')
        if verdict['verdict'] == 'reject' and not defects:
            defects = [{'source': 'judge', 'target': 'verdict', 'detail': 'rejected without a stated defect'}]
        gaps = {gap['number']: gap for gap in verdict.get('gaps', [])}
        defects += [{'source': 'viewer', 'target': 'picture',
                     'detail': f'{u["detail"]}. The simulation may do it; the video must show it'
                               + (f'. The judge, from the telemetry: {gaps[u["number"]]["telemetry"]} '
                                  f'In the picture: {gaps[u["number"]]["picture"]} '
                                  f'To fix: {gaps[u["number"]]["fix"]}'
                                  if u['number'] in gaps else
                                  ': make it large and plain in those frames, or time it to fall on them')}
                    for u in unseen]
        return defects, verdict['suggestions']

    def gate(self, it, summary):
        """The viewer, then the judge with what the viewer did not see."""
        unseen = self.view(it) if self.config.viewer else []
        return self.judge(it, summary, unseen)

    def view(self, it):
        """What the picture shows, decided without the telemetry: a viewer gets the eight graded
        frames, the request and the task's own criteria, and each criterion it does not plainly
        see is a blocking defect. The judge's numbers show that the physics is right; they do
        not show that the video shows it. A criterion about the telemetry is left to the judge."""
        viewer = controller.record(it).get('evidence', {}).get('viewer_frames') or {}
        stills = [Path(it) / p for p in viewer.get('stills', [])]
        if not stills:
            return []
        own = [c for c in self.criteria[:len(self.criteria) - len(models.COMMON_CRITERIA[self.profile])]
               if not c.startswith(models.IN_TELEMETRY)]      # those come last: the numbers still match
        seen = models.call(role='viewer', system=(models.PACKAGE / 'prompts/viewer.md').read_text(),
                           text=models.viewer_text(self.request, own), images=stills,
                           schema=models.VIEWER_RESULT, model=self.config.judge_model,
                           effort=self.config.viewer_effort, calls_log=self.calls)
        controller.update_record(it, viewer=seen)
        missing = models.unseen(own, seen)
        self.log(f'viewer: {len(missing)} thing(s) not seen in the graded frames')
        return missing

    def repair(self, defects, summary=None, images=(), suggestions=()):
        """One builder repair call; effort rises when a defect survives two repairs."""
        keys = {(d['source'], d['target']) for d in defects}
        self.seen = {key: self.seen.get(key, 0) + 1 for key in keys}
        effort = (self.config.escalated_effort if max(self.seen.values()) >= 3
                  else self.config.repair_effort)
        text = models.repair_text(self.request, self.criteria, self.workspace, defects,
                                  self.ledger_text(), summary, suggestions)
        status = self.builder(text, effort, images)
        self.note(f'repair: {status["notes"]}')
        return status['status'] != 'blocked'

    # -- the loop ------------------------------------------------------------------
    def preflight(self):
        """Spec, static and smoke checks, then the first frames seen by the builder; the builder
        retries until both are clean or it is out of rounds."""
        for _ in range(self.config.max_preflight_rounds):
            found = controller.preflight(self.workspace, self.profile, self.dir)
            if found:
                self.note('preflight: ' + '; '.join(f'{f["check"]} {f["detail"][:160]}' for f in found[:4]))
                self.allow_checks()
                if not self.repair([dict(f, source='preflight') for f in found]):
                    return False
                continue
            frames = sorted((self.workspace / controller.PREVIEW).glob('*.png'))
            if not frames or self.previewed == controller.pictured(self.workspace):
                return True
            if self.shown >= self.config.max_previews:
                self.note(f'preview: shown {self.shown} times since the last launch; launching as it is')
                return True
            self.shown += 1
            if not self.look_at_previews(frames):
                return False
        return not controller.preflight(self.workspace, self.profile, self.dir)

    def look_at_previews(self, frames):
        """Show the builder the first frames of its files; False when it says it is blocked."""
        before = controller.pictured(self.workspace)
        status = self.builder(models.preview_text(self.request, self.criteria, self.workspace),
                              self.config.repair_effort, frames)
        self.note(f'preview: {status["notes"]}')
        if controller.pictured(self.workspace) == before:
            self.previewed = before                 # it saw them and changed nothing
        return status['status'] != 'blocked'

    def iterate(self, self_check=True):
        """Launch once and have the result checked; no defects means accept.

        The builder's self-check and the judge look at the same evidence at the same
        time. The judge decides: when it accepts, a revision the builder made meanwhile is
        not launched; when it rejects, the builder repairs its defects next, on files it may
        have changed once already. Without a judge, a revision is launched.
        """
        scene = spec_module.load(self.workspace / 'spec.json')
        it = controller.new_iteration(self.dir, self.workspace)
        self.allow_checks()
        self.shown = 0
        self.log(f'{it.name}: launching on GPU {runtime.gpu()}')
        result = controller.execute(it, scene)
        if result['phase'] != 'executed':
            selected = checks.defects(result['checks'])
            failed = [dict(f, source='check') for f in selected]
            if result['phase'] != 'rejected_by_checks' or not failed:
                failed.insert(0, {'source': 'run', 'target': 'simulation.py',
                                  'detail': f'{result["phase"]}: {result["error"][-2000:]}'})
            self.note(f'{it.name}: {result["phase"]}; ' + '; '.join(d['detail'][:160] for d in failed[:4]))
            # An invalid initial state can leave no usable rows for the trajectory summary.
            if any(f.get('check') == 'finite_state' for f in failed):
                return Outcome(it, failed)
            return Outcome(it, failed, models.numeric_summary(it, scene, dict(result, checks=selected)))
        evidence = controller.build_evidence(it, scene)
        summary = models.numeric_summary(it, scene, controller.record(it))
        (it / 'evidence/summary.md').write_text(summary)
        images = models.evidence_images(it)
        broken = [dict(f, source='check') for f in checks.defects(evidence['picture'])]
        if broken:            # a picture no viewer can read: no model call can accept it
            self.note(f'{it.name}: picture broken; ' + '; '.join(d['detail'][:160] for d in broken[:4]))
            return Outcome(it, broken, summary, images)
        with ThreadPoolExecutor() as pool:
            verdict = pool.submit(self.gate, it, summary) if self.config.judge else None
            revised = self.config.self_check and self_check and self.revised(it, summary, images)
        defects, suggestions = verdict.result() if verdict else ([], [])
        if revised and not defects:
            if not verdict:
                return Outcome(it, None)
            self.note(f'{it.name}: the judge accepted it; the builder\'s revision after it is not launched')
        if defects:
            who = ' and '.join(sorted({d['source'] for d in defects}))
            self.note(f'{it.name}: {who} rejected: ' + '; '.join(d['detail'][:160] for d in defects[:4]))
        if revised:   # the usual repair follows, on files the builder has already changed once
            defects = [dict(d, detail=f'{d["detail"]} (seen in the run before your last revision)')
                       for d in defects]
        return Outcome(it, defects, summary, images, suggestions)

    def revised(self, it, summary, images):
        """The builder looks at its own evidence; True when it changed its files."""
        text = models.self_check_text(self.request, self.criteria, self.workspace,
                                      self.ledger_text(), summary)
        status = self.builder(text, self.config.repair_effort, images)
        if status['status'] == 'revised':
            self.note(f'{it.name}: builder revised after self-check: {status["notes"]}')
        return status['status'] == 'revised'

    def polish(self, accepted):
        """Offer the judge's suggestions to the builder once; return the iteration to accept.

        The builder may decline them. A revision replaces the accepted run only if it
        launches cleanly and the judge accepts it too.
        """
        if not (self.config.polish and accepted.suggestions):
            return accepted.it
        text = models.polish_text(self.request, self.criteria, self.workspace, accepted.suggestions,
                                  self.ledger_text(), accepted.summary)
        status = self.builder(text, self.config.repair_effort, accepted.images)
        self.note(f'{accepted.it.name}: accepted; suggestions: {status["notes"]}')
        if status['status'] != 'revised' or controller.preflight(self.workspace, self.profile, self.dir):
            return accepted.it
        polished = self.iterate(self_check=False)
        return polished.it if polished.defects == [] else accepted.it

    def execute(self):
        try:
            return self.run()
        except models.ModelError as exc:
            return self.finish('failed', reason=str(exc))

    def run(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        models.make_workspace(self.workspace, self.profile)
        self.save()
        meshes = self.plan()
        self.save(criteria=self.criteria)
        self.allow_checks()
        status = self.build(meshes)
        self.note(f'build: {status["notes"]}')
        if status['status'] == 'blocked':
            return self.finish('blocked', reason=status['notes'])
        best, crashes = None, 0
        for attempt in range(1, self.config.max_iterations + 1):
            if not self.preflight():
                return self.finish('blocked', best or self.fallback(),
                                   reason='preflight defects remain after repairs')
            outcome = self.iterate()
            if outcome.defects == []:
                final = self.polish(outcome)
                controller.accept(final)
                return self.finish('accepted', accepted_iteration=final.name)
            if outcome.defects is None:
                continue
            phase = controller.record(outcome.it).get('phase')
            crashes += phase == 'crashed'
            if crashes >= self.config.max_crashes:
                return self.finish('blocked', best, reason=f'{crashes} launches crashed')
            executed = phase == 'executed'
            if executed and (best is None or len(outcome.defects) < len(best[1])):
                best = (outcome.it.name, outcome.defects)
            if attempt == self.config.max_iterations or models.spent(self.calls) >= self.config.max_cost_usd:
                break
            if not self.repair(outcome.defects, outcome.summary, outcome.images, outcome.suggestions):
                return self.finish('blocked', best, reason=self.state['ledger'][-1])
        return self.finish('cap_reached', best or self.fallback())

    def fallback(self):
        """Try to deliver a preview despite final review defects. Live physics guards still apply."""
        try:
            scene = spec_module.load(self.workspace / 'spec.json')
            it = controller.new_iteration(self.dir, self.workspace)
            self.log(f'{it.name}: no video yet; trying a preview with live physics checks')
            result = controller.execute(it, scene, unchecked=True)
        except Exception as exc:          # nothing to deliver; the run's status says why
            self.note(f'fallback launch failed: {exc}')
            return None
        if result['phase'] != 'executed':
            self.note(f'{it.name}: fallback launch {result["phase"]}')
            return None
        found = [dict(f, source='check') for f in checks.defects(result['checks'])]
        self.note(f'{it.name}: delivered unchecked; ' + '; '.join(d['detail'][:160] for d in found[:4]))
        return it.name, found

    def finish(self, status, best=None, **fields):
        if best:
            fields.update(best_iteration=best[0], open_defects=best[1])
            controller.deliver(self.dir / best[0])
        calls = self.calls.read_text().splitlines() if self.calls.is_file() else []
        self.save(status=status, finished_at=now(), cost_usd=round(models.spent(self.calls), 4),
                  model_calls=len(calls), **fields)
        self.log(f'run finished: {status} (${models.spent(self.calls):.2f})')
        return status
