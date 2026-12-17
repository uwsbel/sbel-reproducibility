"""The builder's short scene spec, and its static check.

A field exists only because a check reads it:

- `duration`, `time_step`: the run must reach `duration`; the step count is bounded.
- `entities[].body`: the `SetName()` of the body in `simulation.py`, so telemetry
  maps to the entity. For an SPH fluid, the name given to `rec.fluid`.
- `entities[].size`: real-world bounding-box extents in metres, compared with the
  solved collision box (catches mesh scale errors and unit mistakes).
- `entities[].moves`: whether a viewer must see the entity move, or must see it stay still. A free
  body that only rests on its support stays still: false.
- `entities[].rests_on` / `rests_until`: the entity starts on that support and must
  not sink into it or leave it before `rests_until` (seconds; omit for "never").
- `entities[].stands`: for a body that must stay upright on legs, the trunk of a walking
  robot: `on`, the entity it stands on, and `windows`, each `from` and `to` (seconds), the
  times it must be up. Leave out only the time of a fall the request asks for. In a window
  the body may neither tip over nor come down to a fraction of its starting height.
  `rests_on` is for the body that touches the support, so a trunk does not have it. A
  scene with several robots lists the trunk of every one. A script that loads a URDF
  is not launched without it; `windows` is empty for a robot that has no legs.
- `entities[].initial_velocity`: checked against the solver's first sample.
- `entities[].route`: the line the entity must travel along, as `points` (two or more
  world positions, metres) and a `width` (how far to either side of the line it may
  be, metres: the half-width of its road or lane, never more than half the radius of
  the tightest bend). The distance is measured across the ground, so heights do not
  matter.
- `entities[].mesh`: the mesh file an entity is drawn with, inside the iteration. Its
  extents must match `size`, and an entity whose `size` is round needs a round mesh.
- `cameras[].name`: the `SetName()` of the camera sensor.
- `cameras[].must_see`: entities that must be in frame, and large enough to see, over a
  time window. List the subjects a viewer must recognise one by one; many small pieces
  (grains, drops, fragments) are seen together, so list what they come from or land on,
  and keep the pieces their real size. With several cameras the first is the main picture of the delivered
  video and the others are inset.
- `process`: the stages of the request in the order a viewer must see them, worked out
  before any code: each a `show` (what the frames must show, in the request's words),
  `from` and `to` (seconds) and the `subjects` it is seen on (entity names; none for a
  stage that is light or shadow). Each stage must hold one of the eight graded frames,
  its subjects must be plain on them, and the run is evaluated from frames taken in
  each stage.

The spec holds no predicted dynamics: the judge derives expected motion from the
parameters in `simulation.py`.
"""
import json
import math
from pathlib import Path

MAX_STEPS = 5_000_000
MIN_FILMED = 3.0          # seconds: a video graded from eight evenly spaced frames shows an end
                          # state held for under a second in one frame at most

EXAMPLE = {
    'duration': 3.0,
    'time_step': 1e-4,
    'up': 'z',
    'entities': [
        {'name': 'marble', 'body': 'marble', 'size': [0.04, 0.04, 0.04], 'moves': True,
         'rests_on': 'table', 'initial_velocity': [0.6, 0, 0]},
        {'name': 'table', 'body': 'tabletop', 'size': [1.2, 0.6, 0.04], 'moves': False},
    ],
    'cameras': [
        {'name': 'main', 'must_see': [{'entity': 'marble', 'from': 0.0, 'to': 2.0}]},
    ],
    'process': [
        {'show': 'the marble at rest at one end of the table', 'from': 0.0, 'to': 0.3, 'subjects': ['marble']},
        {'show': 'the marble rolls along the table in a straight line', 'from': 0.3, 'to': 2.2,
         'subjects': ['marble']},
        {'show': 'the marble near the far end, still rolling', 'from': 2.2, 'to': 3.0, 'subjects': ['marble']},
    ],
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, positive=False):
    return (isinstance(value, list) and len(value) == 3 and all(_number(v) for v in value)
            and (not positive or all(v > 0 for v in value)))


def _check_mesh(mesh, iteration):
    path = (Path(iteration) / mesh).resolve() if iteration and isinstance(mesh, str) else None
    if not isinstance(mesh, str) or (path and not path.is_relative_to(Path(iteration).resolve())):
        return ['mesh must be a path inside the iteration']
    return [f'mesh does not exist: {mesh}'] if path and not path.is_file() else []


def tightest_bend(points):
    """Radius of the tightest bend of a polyline (the circle through three consecutive
    points, the smallest one), or None when the line is straight."""
    radii = []
    for a, b, c in zip(points, points[1:], points[2:]):
        sides = [math.dist(a, b), math.dist(b, c), math.dist(a, c)]
        half = sum(sides) / 2
        area = math.sqrt(max(half * (half - sides[0]) * (half - sides[1]) * (half - sides[2]), 0))
        if area > 1e-6 * sides[0] * sides[1]:
            radii.append(sides[0] * sides[1] * sides[2] / (4 * area))
    return min(radii, default=None)


def _check_route(route, size):
    route = route if isinstance(route, dict) else {}
    points, width = route.get('points'), route.get('width')
    if not (isinstance(points, list) and len(points) >= 2 and all(_vector(p) for p in points)):
        return ['route.points must list two or more [x, y, z] positions']
    if not (_number(width) and width > 0):
        return ['route.width must be a positive distance in metres']
    # A corridor wider than half its tightest bend lets the entity miss the bend and still pass.
    bend = tightest_bend(points)
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    limit = max(max(size) if _vector(size, positive=True) else 0, bend / 2 if bend else length / 4)
    if width > limit:
        shape = f'its tightest bend has a radius of {bend:.1f} m' if bend else f'it is {length:.1f} m long'
        return [f'route.width {width:g} m is too wide to mean anything ({shape}): at most {limit:.1f} m, '
                'the half-width of the road or lane the entity must keep to']
    return []


def _check_stands(stands, names):
    stands = stands if isinstance(stands, dict) else {}
    problems = [] if stands.get('on') in names else [f'stands.on names no entity: {stands.get("on")!r}']
    windows = stands.get('windows')
    if not (isinstance(windows, list)
            and all(isinstance(w, dict) and _number(w.get('from')) and _number(w.get('to'))
                    and 0 <= w['from'] < w['to'] for w in windows)):
        problems.append('stands.windows must list windows with 0 <= from < to')
    return problems


def _check_entity(entity, index, names, iteration, problems):
    where = f'entities[{index}]'
    if not isinstance(entity, dict):
        problems.append(f'{where} must be an object')
        return
    for key in ('name', 'body'):
        if not isinstance(entity.get(key), str) or not entity[key]:
            problems.append(f'{where}.{key} must be a nonempty string')
    if not _vector(entity.get('size'), positive=True):
        problems.append(f'{where}.size must be three positive extents in metres')
    if type(entity.get('moves')) is not bool:
        problems.append(f'{where}.moves must be true or false')
    support = entity.get('rests_on')
    if support is not None and support not in names:
        problems.append(f'{where}.rests_on names no entity: {support!r}')
    if 'rests_until' in entity and not (_number(entity['rests_until']) and entity['rests_until'] >= 0):
        problems.append(f'{where}.rests_until must be a time in seconds')
    if 'stands' in entity:
        problems += [f'{where}.{problem}' for problem in _check_stands(entity['stands'], names)]
    if 'initial_velocity' in entity and not _vector(entity['initial_velocity']):
        problems.append(f'{where}.initial_velocity must be three numbers')
    if 'route' in entity:
        problems += [f'{where}.{problem}' for problem in _check_route(entity['route'], entity.get('size'))]
    if 'mesh' in entity:
        problems += [f'{where}.{problem}' for problem in _check_mesh(entity['mesh'], iteration)]


def _check_camera(camera, index, names, duration, problems):
    where = f'cameras[{index}]'
    if not isinstance(camera, dict) or not isinstance(camera.get('name'), str):
        problems.append(f'{where} needs a name matching the sensor SetName()')
        return
    windows = camera.get('must_see')
    if not isinstance(windows, list) or not windows:
        problems.append(f'{where}.must_see must list at least one entity window')
        return
    for k, window in enumerate(windows):
        label = f'{where}.must_see[{k}]'
        if not isinstance(window, dict) or window.get('entity') not in names:
            problems.append(f'{label}.entity must name a spec entity')
            continue
        start, end = window.get('from', 0.0), window.get('to', duration)
        if not (_number(start) and _number(end) and 0 <= start < end):
            problems.append(f'{label} needs 0 <= from < to')


def _check_process(spec, names, problems):
    stages, duration = spec.get('process'), spec.get('duration')
    if not isinstance(stages, list) or not stages:
        problems.append('process must list the stages of the request a viewer must see, in order')
        return
    for k, stage in enumerate(stages):
        label = f'process[{k}]'
        if not isinstance(stage, dict) or not isinstance(stage.get('show'), str) or not stage['show'].strip():
            problems.append(f'{label} needs `show`: what the frames must show')
            continue
        start, end = stage.get('from'), stage.get('to')
        if not (_number(start) and _number(end) and 0 <= start < end
                and not (_number(duration) and duration > 0 and end > duration + 1e-9)):
            problems.append(f'{label} needs 0 <= from < to <= duration')
        unknown = [n for n in stage.get('subjects', []) if n not in names]
        if unknown:
            problems.append(f'{label}.subjects must name spec entities (unknown: {", ".join(map(str, unknown))})')


def _check_timing(spec, problems):
    duration, step = spec.get('duration'), spec.get('time_step')
    if not (_number(duration) and duration > 0):
        problems.append('duration must be a positive number of seconds')
    if not (_number(step) and step > 0):
        problems.append('time_step must be a positive number of seconds')
    elif _number(duration) and duration / step > MAX_STEPS:
        problems.append(f'duration / time_step exceeds {MAX_STEPS} solver steps')
    if spec.get('up', 'z') not in ('x', 'y', 'z'):
        problems.append('up must be "x", "y" or "z"')


def check_spec(spec, iteration=None, profile='render'):
    """Return a list of problems; an empty list means the spec is usable."""
    if not isinstance(spec, dict):
        return ['spec must be a JSON object']
    problems = []
    _check_timing(spec, problems)
    entities = spec.get('entities')
    if not isinstance(entities, list) or not entities:
        return problems + ['entities must list the scene objects']
    names = [e.get('name') for e in entities if isinstance(e, dict)]
    bodies = [e.get('body') for e in entities if isinstance(e, dict)]
    if len(set(names)) != len(names) or len(set(bodies)) != len(bodies):
        problems.append('entity names and body names must be unique')
    for index, entity in enumerate(entities):
        _check_entity(entity, index, set(names), iteration, problems)
    cameras = spec.get('cameras', [])
    if profile == 'physics' and cameras:
        problems.append('the physics output profile builds no cameras: remove cameras')
    if profile == 'render' and not cameras:
        problems.append('the render output profile needs at least one camera')
    if profile == 'render' and _number(spec.get('duration')) and 0 < spec['duration'] < MIN_FILMED:
        problems.append(f'duration {spec["duration"]} s is too short for a filmed scene: the video is graded from '
                        f'eight evenly spaced frames, so make it at least {MIN_FILMED:g} s, with the event starting '
                        'early and its end state held for the last quarter or more')
    for index, camera in enumerate(cameras if isinstance(cameras, list) else []):
        _check_camera(camera, index, set(names), spec.get('duration'), problems)
    if profile == 'render':
        _check_process(spec, set(names), problems)
    return problems


def load(path):
    return json.loads(Path(path).read_text())


def axis(spec):
    return 'xyz'.index(spec.get('up', 'z'))
