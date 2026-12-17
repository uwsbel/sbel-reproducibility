"""Deterministic checks, run before any model sees a result.

`lint_source` checks a script statically. The rest checks the solver's telemetry.

Every check reads `telemetry.npz` (written by the worker, see
`sim/telemetry.py`) and the builder's spec. A check returns findings with a
status of `defect`, `unassessed` or `pass`. Invalid physics takes priority over framing.

Chrono camera convention used for projection: the sensor looks along its local +X
axis, local +Z is up and +Y is left; `hfov` is the horizontal field of view.
"""
import ast
import difflib
import importlib
import math
from pathlib import Path

import numpy as np

from infra import spec as spec_module
from infra.sim.telemetry import BODY_COLUMNS

IDX = {name: k for k, name in enumerate(BODY_COLUMNS)}
DIVERGED = 1e6            # metres or m/s: treated as a blown-up solve
COVERAGE_REQUIRED = 0.9   # fraction of a must_see window the entity must be in frame
MIN_HEIGHT = 0.10         # smallest acceptable projected height, as a fraction of the image: a grader
                          # that sees a few frames cannot judge a subject smaller than this
GRADED = 8                # the grader sees the frames floor(i*N/8) of the delivered video, and nothing else
INSET = 1 / 3             # width of an inset camera's picture in the delivered video
GRADED_SHARE = 0.10       # a stage's subject spans at least this share of the picture's scale on its graded
                          # frames: a marble on a long path cannot fill more and still show the path
WIDEST = 16 / 9           # the picture's scale is its height, or its width over this when wider: a picture
                          # made wider than 16:9 does not make its subjects count larger
EVENT_DV = 1.2            # m/s gained or lost within EVENT_SPAN: an impact, a splash-down, a snap.
EDGE_ON = 0.17            # |cos| between a spin axis and the line of sight for an edge-on spin
FLAT = 0.3                # a body this much thinner along its spin axis than across it is a disc or a rotor
TIPPED = 45               # degrees a standing body may lean
STANDING = 0.65           # share of its starting height a standing body keeps; kneeling is below it
EVENT_SPAN = 0.1          # Free fall gains 0.98 m/s in that time, so a release is not an event.
# A run nothing was recorded from cannot be checked, so it is a defect, never a pass.
UNRECORDED = ('nothing was recorded from the solve, so none of it could be checked: advance the '
              'simulation from the script with `system.DoStepDynamics`, an FSI problem\'s '
              '`DoStepDynamics` or a vehicle\'s `Advance`')
ROUND = 0.93              # two extents this close make an object round about the third axis


class Telemetry:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.times = data['times']
            self.names = [str(n) for n in data['body_names']]
            self.fixed = dict(zip(self.names, data['body_fixed'].tolist()))
            self.bodies = data['bodies']
            self.camera_names = [str(n) for n in data['camera_names']]
            self.cameras = data['cameras']
            # How the script drove bodies during the solve (absent in older recordings).
            counts = {kind: dict(zip(data[f'{kind}_names'].tolist(), data[f'{kind}_counts'].tolist()))
                      if f'{kind}_names' in data else {} for kind in ('placed', 'forced')}
            self.placed, self.forced = counts['placed'], counts['forced']
            self.motors = data['motors'].tolist() if 'motors' in data else []
            # Subjects that are a mass of particles (a fluid): their row is a centroid, not a pose.
            self.masses = set(data['masses'].tolist()) if 'masses' in data else set()

    def body(self, name):
        return self.bodies[:, self.names.index(name)] if name in self.names else None

    def camera(self, name):
        return self.cameras[:, self.camera_names.index(name)] if name in self.camera_names else None


def finding(check, target, status, detail):
    return {'check': check, 'target': target, 'status': status, 'detail': detail}


def _rows(series):
    """Rows where the body existed (telemetry pads with NaN before creation)."""
    return ~np.isnan(series[:, 0])


def _rotation_angle(q0, q):
    dot = np.abs(np.sum(q0 * q, axis=-1)) / (np.linalg.norm(q0) * np.linalg.norm(q, axis=-1))
    return 2 * np.arccos(np.clip(dot, -1, 1))


def _extent(series, k):
    return series[k, IDX['max_x']:IDX['max_z'] + 1] - series[k, IDX['min_x']:IDX['min_z'] + 1]


def _spans(times, mask):
    """Human-readable time ranges where mask is true."""
    spans, start = [], None
    for t, flag in zip(times, mask):
        if flag and start is None:
            start = t
        if not flag and start is not None:
            spans.append(f'{start:.2f}-{t:.2f}s')
            start = None
    if start is not None:
        spans.append(f'{start:.2f}-{times[-1]:.2f}s')
    return ', '.join(spans[:5]) + (' ...' if len(spans) > 5 else '')


# -- per-entity checks ---------------------------------------------------------

def invalid_state(name, t, component, value):
    issue = 'NaN' if math.isnan(value) else 'Inf' if math.isinf(value) else 'diverged'
    return finding('finite_state', name, 'defect', f'{BODY_COLUMNS[component]} becomes {issue} at t={t:.3f}s')


class PhysicsMonitor:
    """Check the existing recorder samples, without walking the system a second time."""

    def __init__(self, scene):
        self.up = spec_module.axis(scene)
        self.entities = {e['body']: e for e in scene['entities']}
        names = {e['name']: e['body'] for e in scene['entities']}
        # A vehicle follows a height-varying route on its tires, not its chassis box.
        self.supports = {body: names[e['rests_on']] for body, e in self.entities.items()
                         if e.get('rests_on') in names and 'route' not in e}
        self.ground = None
        self.bases = set()
        self.below_since = {}

    def construction(self, system):
        bodies = {b.GetName(): b for b in system.GetBodies()}
        problems = []
        for name, base in self.supports.items():
            if name not in bodies or base not in bodies or bodies[name].IsFixed():
                continue
            for part in (name, base):
                body = bodies[part]
                model = body.GetCollisionModel()
                if not body.IsCollisionEnabled() or not model or not model.GetNumShapes():
                    problems.append(finding('support', name, 'defect',
                                            f'{part!r} has no enabled collision for support {base!r}'))
        self.bases = {n for n, b in bodies.items() if b.IsFixed() and b.IsCollisionEnabled()}
        return problems

    def ground_bound(self, row):
        # Bullet's AABBs may not exist until the first collision pass. Use a broad
        # fixed slab only at the bottom of the scene, never an elevated shelf.
        boxes = [(row[n][13 + self.up], n) for n in self.bases if n in row
                 and math.isfinite(row[n][13 + self.up])]
        if boxes:
            bottom, name = min(boxes)
            box = row[name][13:]
            spans = [box[i + 3] - box[i] for i in range(3)]
            if min(spans) > 0 and min(spans[i] for i in range(3) if i != self.up) > 5 * spans[self.up]:
                self.ground = bottom, name, box
            self.bases.clear()

    def penetration(self, depths):
        problems = []
        for (a, b), depth in sorted(depths.items(), key=lambda pair: -pair[1]):
            sizes = [min(self.entities[n]['size']) for n in (a, b) if n in self.entities]
            if sizes and depth > max(0.005, 0.1 * min(sizes)):
                problems.append(finding('initial_penetration', a, 'defect',
                                        f'first solver contact with {b!r} penetrates {depth:.4g} m; '
                                        'check initial placement and collision shapes'))
        return problems

    def sample(self, t, row, initial):
        if self.bases:
            self.ground_bound(row)
        for body, state in row.items():
            if not all(map(math.isfinite, state[:13])):
                j = next(k for k, x in enumerate(state[:13]) if not math.isfinite(x))
                return invalid_state(body, t, j, state[j])
        return self.check_motion(t, row, initial)

    def check_motion(self, t, row, initial):
        for body, entity in self.entities.items():
            if body not in row or body not in initial:
                continue
            state = row[body]
            for j in (0, 1, 2, 7, 8, 9):
                if abs(state[j]) > DIVERGED:
                    return invalid_state(body, t, j, state[j])
            base = self.supports.get(body)
            if base in row and base in initial and t <= entity.get('rests_until', math.inf):
                delta = ((state[self.up] - row[base][self.up])
                         - (initial[body][self.up] - initial[base][self.up]))
                if abs(delta) > max(entity['size']):
                    return finding('support', body, 'defect',
                                   f'height changed by {delta:.3g} m relative to {base!r} at t={t:.3f}s')
            if self.ground and self.escaped(body, state, initial[body], t):
                return finding('ground_escape', body, 'defect',
                               f'falling below {self.ground[1]!r} at t={t:.3f}s, '
                               f'height {row[body][self.up]:.3g} m; check collision and ground extent')
        return None

    def escaped(self, body, state, start, t):
        bottom, _, box = self.ground
        up = self.up
        if any(not box[i] <= start[i] <= box[3 + i] for i in range(3) if i != up):
            return False
        if start[up] < bottom or state[up] >= bottom or state[7 + up] >= 0:
            self.below_since.pop(body, None)
            return False
        return t - self.below_since.setdefault(body, t) >= 0.05 and state[up] < bottom - 0.1


def check_state(tm, entity):
    state = tm.body(entity['body'])[:, :13]
    # Only leading rows padded entirely with NaN represent bodies yet to be created.
    first = int(np.argmax(~np.isnan(state).all(axis=1)))
    alive = state[first:]
    bad = ~np.isfinite(alive)
    for start in (0, 7):
        bad[:, start:start + 3] |= np.abs(alive[:, start:start + 3]) > DIVERGED
    if bad.any():
        i, j = np.unravel_index(bad.argmax(), bad.shape)
        return invalid_state(entity['name'], tm.times[first + i], j, alive[i, j])
    return finding('finite_state', entity['name'], 'pass', 'finite throughout')


def check_scale(tm, entity):
    s = tm.body(entity['body'])
    valid = _rows(s) & ~np.isnan(s[:, IDX['min_x']])
    if not valid.any():
        return finding('scale', entity['name'], 'unassessed', 'no collision geometry to measure')
    measured = np.sort(_extent(s, int(np.argmax(valid))))
    declared = np.sort(np.asarray(entity['size'], float))
    # The collision box includes an envelope of a few centimetres on each side.
    off = [m for m, d in zip(measured, declared) if not (0.5 * d - 0.07 <= m <= 2 * d + 0.07)]
    if off:
        return finding('scale', entity['name'], 'defect',
                       f'collision box {np.round(measured, 3).tolist()} m vs declared size '
                       f'{np.round(declared, 3).tolist()} m (sorted extents)')
    return finding('scale', entity['name'], 'pass', f'collision box {np.round(measured, 3).tolist()} m')


def check_initial_velocity(tm, entity):
    if 'initial_velocity' not in entity:
        return None
    s = tm.body(entity['body'])
    first = int(np.argmax(_rows(s)))
    actual = s[first, IDX['vx']:IDX['vz'] + 1]
    wanted = np.asarray(entity['initial_velocity'], float)
    error = float(np.linalg.norm(actual - wanted))
    if error > 0.1 * np.linalg.norm(wanted) + 0.02:
        return finding('initial_velocity', entity['name'], 'defect',
                       f'first solver sample has velocity {np.round(actual, 3).tolist()} m/s, '
                       f'declared {wanted.tolist()} m/s (set it after construction; is it overwritten?)')
    return finding('initial_velocity', entity['name'], 'pass', f'{np.round(actual, 3).tolist()} m/s')


def check_motion(tm, entity):
    s = tm.body(entity['body'])
    rows = _rows(s)
    alive = s[rows]
    size = max(entity['size'])
    displacement = float(np.max(np.linalg.norm(alive[:, :3] - alive[0, :3], axis=1)))
    angle = float(np.max(_rotation_angle(alive[0, 3:7], alive[:, 3:7])))
    moved = displacement > 0.05 * size or angle > 0.2
    detail = f'max displacement {displacement:.3g} m, max rotation {math.degrees(angle):.1f} deg'
    if entity['moves'] and not moved and entity['body'] in tm.masses:
        # A splash or a wave moves the particles and leaves their centroid where it was.
        return finding('motion', entity['name'], 'pass', 'a mass of particles, centroid ' + detail)
    if entity['moves'] and not moved:
        return finding('motion', entity['name'], 'defect', 'expected to move but stays still: ' + detail
                       + ' (if it is meant to rest where it is, free to move or not, set `moves` to false)')
    if not entity['moves'] and (displacement > 0.02 * size + 0.002 or angle > 0.05):
        return finding('motion', entity['name'], 'defect', 'expected to stay still but moves: ' + detail)
    return finding('motion', entity['name'], 'pass', detail)


def envelope(series, k, size):
    """Collision envelope (per side) of a body: its box minus its declared size, halved."""
    excess = (np.sort(_extent(series, k)) - np.sort(np.asarray(size, float))) / 2
    return float(np.clip(np.median(excess), 0, 0.1))


def support_gap(tm, entity, support, up):
    """Entity bottom minus support top along `up`, from the collision boxes."""
    s, base = tm.body(entity['body']), tm.body(support['body'])
    return s[:, IDX['min_x'] + up] - base[:, IDX['max_x'] + up]


def check_support(tm, entity, by_name, up, duration):
    support = by_name.get(entity.get('rests_on'))
    if support is None:
        return None
    s, base = tm.body(entity['body']), tm.body(support['body'])
    if base is None:
        return finding('support', entity['name'], 'unassessed', f'support body {support["body"]!r} not found')
    gap = support_gap(tm, entity, support, up)
    window = _rows(s) & ~np.isnan(gap) & (tm.times <= entity.get('rests_until', duration) + 1e-9)
    if not window.any():
        return finding('support', entity['name'], 'unassessed', 'no collision geometry on entity or support')
    times, gap = tm.times[window], gap[window]
    first = int(np.argmax(window))
    margin = envelope(s, first, entity['size']) + envelope(base, first, support['size'])
    height = float(_extent(s, first)[up]) - 2 * envelope(s, first, entity['size'])
    gap0 = gap[0]
    contact = gap0 + margin     # geometric gap: the boxes overlap by both envelopes at rest
    if contact > 0.5 * height + 0.01:
        return finding('support', entity['name'], 'defect',
                       f'starts {contact:.3f} m above its support {support["name"]!r} (floating)')
    # A hollow support's AABB includes the cavity. The first contact manifold,
    # not a negative box gap, decides whether the shapes initially interpenetrate.
    horizontal = [k for k in range(3) if k != up]
    centre = s[window][:, horizontal]
    low = base[window][:, [IDX['min_x'] + k for k in horizontal]]
    high = base[window][:, [IDX['max_x'] + k for k in horizontal]]
    outside = ((centre < low) | (centre > high)).any(axis=1)
    if outside[0]:      # it bridges a gap, its centre beyond the support's edge: it leaves when its box does
        lo = s[window][:, [IDX['min_x'] + k for k in horizontal]]
        hi = s[window][:, [IDX['max_x'] + k for k in horizontal]]
        outside = ((hi < low) | (lo > high)).any(axis=1)
    fell = gap < gap0 - height
    if (outside | fell).any():
        t = times[int(np.argmax(outside | fell))]
        return finding('support', entity['name'], 'defect',
                       f'leaves its support {support["name"]!r} at t={t:.2f}s (if it is meant to, set '
                       '`rests_until` to that time)')
    # The collision box of a rotating round body dips below its true bottom (Bullet boxes
    # a cylinder), so sinking also requires the body's centre to have come down.
    depth = max(0.003, 0.1 * height)
    rise = s[window][:, up] - base[window][:, IDX['max_x'] + up]
    sinking = (gap < gap0 - depth) & (rise < rise[0] - depth)
    if sinking.mean() > 0.05:
        return finding('support', entity['name'], 'defect',
                       f'sinks into {support["name"]!r} by up to {gap0 - gap.min():.4f} m '
                       f'({_spans(times, sinking)})')
    lifted = gap > gap0 + max(0.5 * height, 0.05)
    if lifted.mean() > 0.1:
        return finding('support', entity['name'], 'defect',
                       f'lifts off {support["name"]!r} for {100 * lifted.mean():.0f}% of the window '
                       f'({_spans(times, lifted)}; if it is meant to, set `rests_until` to that time)')
    return finding('support', entity['name'], 'pass',
                   f'stays on {support["name"]!r}; gap {gap.min():.4f}..{gap.max():.4f} m')


def check_stands(tm, entity, by_name, up):
    if 'stands' not in entity:
        return None
    name, stands = entity['name'], entity['stands']
    s, base = tm.body(entity['body']), tm.body(by_name[stands['on']]['body'])
    top = np.nan if base is None else base[:, IDX['max_x'] + up]
    rows = _rows(s) & ~np.isnan(top)
    if not rows.any():
        return finding('stands', name, 'unassessed', f'no collision geometry on {stands["on"]!r}')
    inside = np.zeros(len(tm.times), bool)
    for window in stands['windows']:
        inside |= (tm.times >= window['from']) & (tm.times <= window['to'])
    first = int(np.argmax(rows))
    height = (s[:, up] - top) / (s[first, up] - top[first])
    upward = np.zeros(3)
    upward[up] = 1
    axes = _rotate_inverse(s[:, IDX['q0']:IDX['q3'] + 1], upward)    # world up, seen from the body
    lean = np.degrees(np.arccos(np.clip(axes @ axes[first], -1, 1)))
    down = rows & inside & ((lean > TIPPED) | (height < STANDING))
    if down.any():
        k = int(np.argmax(down))
        return finding('stands', name, 'defect',
                       f'does not stay standing: at t={tm.times[k]:.2f}s it leans {lean[k]:.0f} deg at '
                       f'{100 * height[k]:.0f}% of its starting height (down {_spans(tm.times, down)})')
    return finding('stands', name, 'pass', 'upright in every window')


def off_route(positions, points, up):
    """Distance of each position (N, 3) from the polyline `points`, measured across the ground."""
    flat = [k for k in range(3) if k != up]
    p, a, b = positions[:, None, flat], points[None, :-1, flat], points[None, 1:, flat]
    span = b - a
    along = np.sum((p - a) * span, axis=-1) / np.maximum(np.sum(span ** 2, axis=-1), 1e-12)
    # The line runs on past both ends: being before the first point or beyond the last is not "off".
    low, high = np.zeros(len(points) - 1), np.ones(len(points) - 1)
    low[0], high[-1] = -np.inf, np.inf
    along = np.clip(along, low, high)
    return np.linalg.norm(p - (a + along[..., None] * span), axis=-1).min(axis=1)


def side_slip(series, up):
    """Degrees between where a body points (its local +X) and where it is going, across the
    ground; NaN while it is slower than 0.5 m/s. A car that drifts has a large value."""
    flat = [k for k in range(3) if k != up]
    w, v = series[:, 3:4], series[:, 4:7]
    forward = np.zeros_like(v)
    forward[:, 0] = 1
    spin = 2 * np.cross(v, forward)
    forward = (forward + w * spin + np.cross(v, spin))[:, flat]
    velocity = series[:, 7:10][:, flat]
    angle = np.arctan2(forward[:, 1], forward[:, 0]) - np.arctan2(velocity[:, 1], velocity[:, 0])
    angle = np.degrees((angle + np.pi) % (2 * np.pi) - np.pi)
    return np.where(np.linalg.norm(velocity, axis=1) < 0.5, np.nan, angle)


def check_route(tm, entity, up):
    if 'route' not in entity:
        return None
    s = tm.body(entity['body'])
    alive = _rows(s)
    route = entity['route']
    off = off_route(s[alive, :3], np.asarray(route['points'], float), up)
    worst = int(np.argmax(off))
    detail = f'{off[worst]:.2f} m from its route at t={tm.times[alive][worst]:.2f}s'
    if off[worst] > route['width']:
        left = tm.times[alive][int(np.argmax(off > route['width']))]
        return finding('route', entity['name'], 'defect', f'leaves its route: {detail} (allowed '
                       f'{route["width"]:g} m), outside from t={left:.2f}s')
    return finding('route', entity['name'], 'pass', f'stays on its route, at most {detail}')


def measured(tm, scene):
    """A few numbers that sum up the first entity that travels, for comparing runs."""
    up = spec_module.axis(scene)
    moving = [e for e in scene['entities'] if e.get('moves') and tm.body(e['body']) is not None]
    entity = next((e for e in moving if 'route' in e), moving[0] if moving else None)
    if entity is None:
        return {}
    s = tm.body(entity['body'])[_rows(tm.body(entity['body']))]
    speed = np.linalg.norm(s[:, 7:10], axis=1)
    row = {'travel_m': round(float(np.linalg.norm(s[-1, :3] - s[0, :3])), 2),
           'top_speed': round(float(speed.max()), 2), 'end_speed': round(float(speed[-1]), 2),
           'turned_deg': round(math.degrees(float(_rotation_angle(s[0, 3:7], s[-1:, 3:7])[0])))}
    if 'route' in entity:
        slip = np.abs(np.nan_to_num(side_slip(s, up)))
        step = float(np.median(np.diff(tm.times)))
        off = off_route(s[:, :3], np.asarray(entity['route']['points'], float), up)
        row.update(off_route_m=round(float(off.max()), 2), slip_peak_deg=round(float(slip.max())),
                   slip_over_15_s=round(float((slip > 15).sum() * step), 2))
    return row


def check_solved(tm):
    """No body is put in place by the script once the solve has begun."""
    return [finding('scripted_motion', name, 'defect',
                    f'its position or velocity was set directly {count} time(s) during the solve, so its '
                    'motion is placed, not solved. Give it an initial state before the loop and let '
                    'forces, contacts, joints or a motor move it. A display helper that is moved each '
                    'step (a camera rig) needs a name starting with "_"')
            for name, count in sorted(tm.placed.items())]


# -- cameras -------------------------------------------------------------------

def _rotate_inverse(q, v):
    """Rotate world vectors `v` into the frame of unit quaternions `q` (e0 first)."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def scale(camera):
    """Pixels that sizes in the picture are measured against, per camera sample."""
    return np.maximum(camera[..., 9], camera[..., 8] / WIDEST)


def project(camera, points):
    """Pixel-space (u, v) in [-1, 1] and forward depth for points (N, 3) at each sample."""
    local = _rotate_inverse(camera[:, None, 3:7], points - camera[:, None, :3])
    forward, left, upward = local[..., 0], local[..., 1], local[..., 2]
    tan_h = np.tan(camera[:, None, 7] / 2)
    tan_v = tan_h * camera[:, None, 9] / camera[:, None, 8]
    with np.errstate(divide='ignore', invalid='ignore'):
        return -left / forward / tan_h, upward / forward / tan_v, forward


def box_corners(series, entity):
    """World corners (N, 8, 3) of the entity's solved bounding box; its declared size if unrecorded."""
    corners = np.stack([series[:, [IDX['min_x'] + (k >> 0 & 1) * 3, IDX['min_y'] + (k >> 1 & 1) * 3,
                                   IDX['min_z'] + (k >> 2 & 1) * 3]] for k in range(8)], axis=1)
    if np.isnan(corners).any():
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        corners = series[:, None, :3] + signs * np.asarray(entity['size']) / 2
    return corners


def coverage(tm, camera_name, entity, start, end):
    """Per sample: whether the entity is in frame, and its size in pixels: the larger of its
    height and its width, so a long thin twig lying across the picture counts by its length.

    An entity whose box reaches behind the camera (a road, a floor) surrounds the view:
    it counts as in frame and as tall as the image.
    """
    cam, s = tm.camera(camera_name), tm.body(entity['body'])
    window = (tm.times >= start - 1e-9) & (tm.times <= end + 1e-9) & _rows(s) & ~np.isnan(cam[:, 0])
    if not window.any():
        return None
    cam, s = cam[window], s[window]
    u, v, depth = project(cam, s[:, None, :3])
    centred = ((np.abs(u) <= 1) & (np.abs(v) <= 1) & (depth > 0))[:, 0]
    cu, cv, cdepth = project(cam, box_corners(s, entity))
    around = (cdepth > 0).any(axis=1) & (cdepth <= 0).any(axis=1)
    cu, cv = np.clip(cu, -1, 1), np.clip(cv, -1, 1)
    pixels = np.maximum((cu.max(axis=1) - cu.min(axis=1)) * cam[:, 8],
                        (cv.max(axis=1) - cv.min(axis=1)) * cam[:, 9]) / 2
    pixels = np.where(around, scale(cam), pixels)
    return tm.times[window], centred | around, pixels


def _window(tm, camera, entity, window, duration):
    """One `must_see` window: the entity stays in frame and is large enough to see."""
    target = f'{camera["name"]}:{entity["name"]}'
    result = coverage(tm, camera['name'], entity, window.get('from', 0.0), window.get('to', duration))
    if result is None:
        return finding('camera_coverage', target, 'unassessed', 'no samples in the window')
    times, inside, pixels = result
    share = float(inside.mean())
    if share < COVERAGE_REQUIRED:
        return finding('camera_coverage', target, 'defect', f'in frame {100 * share:.0f}% of the window; '
                       f'out of frame {_spans(times, ~inside)}')
    height, needed = float(np.median(pixels[inside])), MIN_HEIGHT * float(scale(tm.camera(camera['name'])[0]))
    if height < needed:
        return finding('camera_coverage', target, 'defect',
                       f'in frame but only about {height:.0f} px tall or long (needs '
                       f'{needed:.0f}: a tenth of the '
                       'picture\'s height, or of its width over 16/9 when wider): move the camera closer or '
                       'narrow its field of view')
    return finding('camera_coverage', target, 'pass',
                   f'in frame {100 * share:.0f}% of the window, about {height:.0f} px tall')


def _turns_with(tm, camera_name, series):
    """Whether a camera keeps its orientation relative to a body that turns by 30 degrees or
    more, as one mounted on that body does. Seen from it, the body never appears to turn."""
    camera = tm.camera(camera_name)
    both = ~np.isnan(series[:, 0]) & ~np.isnan(camera[:, 0])
    body, view = series[both, 3:7], camera[both, 3:7]
    if not len(body) or _rotation_angle(body[0], body).max() < math.radians(30):
        return False
    # The camera's orientation in the body's frame, conj(body) * view: constant when it rides along.
    w, v = body[:, :1], -body[:, 1:]
    relative = np.concatenate([w * view[:, :1] - np.sum(v * view[:, 1:], axis=1, keepdims=True),
                               w * view[:, 1:] + view[:, :1] * v + np.cross(v, view[:, 1:])], axis=1)
    return bool(_rotation_angle(relative[0], relative).max() < math.radians(10))


def graded_samples(tm, camera_name):
    """Telemetry rows nearest the grader's eight frames: floor(i*N/8) of the video the camera
    films, which spans the camera's recorded samples."""
    cam = tm.camera(camera_name)
    alive = np.flatnonzero(~np.isnan(cam[:, 0]))
    if len(alive) < GRADED:
        return None
    start, end = tm.times[alive[0]], tm.times[alive[-1]]
    times = start + (end - start) * np.arange(GRADED) / GRADED
    return np.searchsorted(tm.times, times - 1e-9).clip(0, len(tm.times) - 1)


def _picture_share(tm, camera_name, entity, rows):
    """Per graded row: in frame, and the share of the picture's scale that the entity's box
    spans, along whichever of its height and width is larger."""
    cam, s = tm.camera(camera_name)[rows], tm.body(entity['body'])[rows]
    u, v, depth = project(cam, s[:, None, :3])
    centred = ((np.abs(u) <= 1) & (np.abs(v) <= 1) & (depth > 0))[:, 0]
    cu, cv, cdepth = project(cam, box_corners(s, entity))
    around = (cdepth > 0).any(axis=1) & (cdepth <= 0).any(axis=1)
    cu, cv = np.clip(cu, -1, 1), np.clip(cv, -1, 1)
    pixels = np.maximum((cu.max(axis=1) - cu.min(axis=1)) * cam[:, 8],
                        (cv.max(axis=1) - cv.min(axis=1)) * cam[:, 9]) / 2
    return centred | around, np.where(around, 1.0, pixels / scale(cam))


def _video_share(tm, cameras, entity, rows):
    """`_picture_share` in the delivered video: the first camera fills it, and up to two more
    are inset over it at INSET of its width."""
    seen, share = _picture_share(tm, cameras[0]['name'], entity, rows)
    for camera in cameras[1:3]:
        if tm.camera(camera['name']) is not None:
            within, part = _picture_share(tm, camera['name'], entity, rows)
            seen, share = seen | within, np.maximum(share * seen, part * INSET * within)
    return seen, share


def _event_time(tm, series):
    """The time of the sharpest change of velocity, if one reaches EVENT_DV within EVENT_SPAN."""
    alive = _rows(series)
    if alive.sum() < 3:
        return None
    times, velocity = tm.times[alive], series[alive][:, [IDX['vx'], IDX['vy'], IDX['vz']]]
    grid = np.arange(times[0], times[-1] - EVENT_SPAN, EVENT_SPAN / 5)
    if not len(grid):
        return None

    def at(t):
        return np.stack([np.interp(t, times, velocity[:, k]) for k in range(3)], axis=1)

    change = np.linalg.norm(at(grid + EVENT_SPAN) - at(grid), axis=1)
    k = int(np.argmax(change))
    if change[k] < EVENT_DV:
        return None
    near = np.flatnonzero(change >= 0.9 * change[k])       # every window holding the same jump
    near = near[np.abs(near - k) <= 5]
    return float(grid[near].mean() + EVENT_SPAN / 2)


def _spin_edge_on(tm, camera_name, series, entity):
    """For a flat body that turns a full turn or more while staying in place (a fan, a wheel on
    a stand), the angle between its mean spin axis and the camera's line of sight, if it is seen
    edge-on; else None."""
    alive = _rows(series) & ~np.isnan(tm.camera(camera_name)[:, 0])
    if alive.sum() < 3:
        return None
    s, cam, t = series[alive], tm.camera(camera_name)[alive], tm.times[alive]
    w = s[:, [IDX['wx'], IDX['wy'], IDX['wz']]]
    turned = float(np.sum(np.linalg.norm(w[1:], axis=1) * np.diff(t)))
    moved = float(np.max(np.linalg.norm(s[:, :3] - s[0, :3], axis=1)))
    axis = w.mean(axis=0)
    if turned < 2 * math.pi or moved > max(entity['size']) or not np.linalg.norm(axis):
        return None
    local = np.abs(_rotate_inverse(s[:1, 3:7], axis[None, :] / np.linalg.norm(axis)))[0]
    if float(np.asarray(entity['size']) @ local) > FLAT * max(entity['size']):
        return None                         # a top or a ball turns visibly from any side
    sight = s[:, :3] - cam[:, :3]
    cos = np.abs(sight @ axis) / np.linalg.norm(sight, axis=1) / np.linalg.norm(axis)
    if np.median(cos) >= EDGE_ON:
        return None
    return math.degrees(math.acos(float(np.median(cos))))


def check_process(tm, scene, by_name):
    """What the grader's eight frames show of each stage of the declared process: each stage
    holds a graded frame, its subjects are plain on the graded frames inside it, and each
    subject's sharpest change (an impact, a splash-down, a snap) falls inside one of its stages,
    so the process says when things really happen."""
    cameras, stages = scene.get('cameras') or [], scene.get('process') or []
    if not cameras or not stages or tm.camera(cameras[0]['name']) is None:
        return []
    camera = cameras[0]['name']
    rows = graded_samples(tm, camera)
    if rows is None:
        return [finding('graded_frames', camera, 'unassessed', 'too few camera samples')]
    times = tm.times[rows]
    stamps = ', '.join(f'{t:.2f}' for t in times)
    findings, windows = [], {}
    for k, stage in enumerate(stages):
        target = f'process[{k}]'
        inside = (times >= stage['from'] - 1e-9) & (times <= stage['to'] + 1e-9)
        subjects = [by_name[name] for name in stage.get('subjects', []) if name in by_name]
        for entity in subjects:
            windows.setdefault(entity['name'], []).append((stage['from'], stage['to']))
        if not inside.any():
            findings.append(finding('graded_frames', target, 'defect',
                                    f'"{stage["show"]}" ({stage["from"]:g}-{stage["to"]:g} s) '
                                    'holds none of the graded '
                                    f'frames, at t = {stamps} s: lengthen it or move it by '
                                    'shifting the start, so a '
                                    'grader sees it'))
            continue
        for entity in subjects:
            name = entity['name']
            if tm.body(entity['body']) is None:
                continue
            seen, share = _video_share(tm, cameras, entity, rows[inside])
            small = [f'{t:.2f} s: {100 * v:.0f}%' if ok else f'{t:.2f} s: out of frame'
                     for t, ok, v in zip(times[inside], seen, share) if not ok or v < GRADED_SHARE]
            if len(small) > inside.sum() // 2:
                findings.append(finding('graded_frames', f'{target}:{name}', 'defect',
                                        f'during "{stage["show"]}" it spans under '
                                        f'{100 * GRADED_SHARE:.0f}% of the '
                                        f'picture on the graded frames ({"; ".join(small)}): move the '
                                        'camera in on it, or follow it, even if the setting is cropped. The '
                                        f'picture is `{camera}`, the first of `cameras`; the others are '
                                        'inset at a third of its size'))
            edge_on = _spin_edge_on(tm, camera, tm.body(entity['body']), entity)
            if edge_on is not None:
                findings.append(finding('graded_frames', f'{target}:{name}', 'defect',
                                        f'it spins in place about an axis {edge_on:.0f} '
                                        'degrees off the line of sight, '
                                        'so the camera sees the spin edge-on: look along the axis'))
    return findings + _event_findings(tm, by_name, windows)


def _event_findings(tm, by_name, windows):
    findings = []
    for name, spans in windows.items():
        entity = by_name[name]
        if not entity.get('moves') or tm.body(entity['body']) is None:
            continue
        event = _event_time(tm, tm.body(entity['body']))
        if event is not None and not any(start - 1e-9 <= event <= end + 1e-9 for start, end in spans):
            findings.append(finding('graded_event', name, 'defect',
                                    f'its sharpest change (an impact or splash-down) is at t = '
                                    f'{event:.2f} s, in none '
                                    'of its stages: correct the process\'s times, or the '
                                    'start, so the stage it '
                                    'belongs to holds it'))
    return findings


def check_cameras(tm, scene, by_name, duration):
    """Every camera exists, every `must_see` window keeps its entity in frame and visible, and an
    entity that turns is shown by at least one camera that does not turn with it."""
    findings, rides = [], {}
    for camera in scene.get('cameras', []):
        if tm.camera(camera['name']) is None:
            found = ', '.join(tm.camera_names) or 'none'
            findings.append(finding('camera', camera['name'], 'defect',
                                    f'no camera sensor named {camera["name"]!r} was added (found: {found})'))
            continue
        subjects = [(window, by_name[window['entity']]) for window in camera['must_see']]
        for window, entity in subjects:
            if tm.body(entity['body']) is None:
                continue
            findings.append(_window(tm, camera, entity, window, duration))
            along = _turns_with(tm, camera['name'], tm.body(entity['body']))
            rides[entity['name']] = along and rides.get(entity['name'], True)
    findings += [finding('camera_motion', name, 'defect',
                         'every camera that shows it turns with it, so its turning and sliding cannot be '
                         'seen: fix a camera in the scene, or carry it on `rec.rig(system)` and copy only '
                         'the position (`SetPos`), not the rotation')
                 for name, every in rides.items() if every]
    return findings


# -- meshes ------------------------------------------------------------------------

def mesh_extents(path):
    """Bounding-box extents of an OBJ file."""
    with open(path, encoding='utf-8', errors='replace') as lines:
        vertices = np.array([line.split()[1:4] for line in lines if line.startswith('v ')], float)
    return vertices.max(axis=0) - vertices.min(axis=0)


def _round(extents):
    """Whether two of the sorted extents match, as on a wheel, a ball or a can."""
    return max(extents[0] / extents[1], extents[1] / extents[2]) >= ROUND


def check_mesh(entity, directory):
    """An entity's mesh has its declared size, and is round if the entity is declared round."""
    if 'mesh' not in entity:
        return None
    extents, declared = np.sort(mesh_extents(Path(directory) / entity['mesh'])), np.sort(entity['size'])
    measured = (f'mesh extents {np.round(extents, 3).tolist()} m vs declared size '
                f'{np.round(declared, 3).tolist()} m')
    if not np.allclose(extents, declared, rtol=0.3, atol=0.02):
        return finding('mesh', entity['name'], 'defect',
                       f'{measured}: the mesh and the collision shapes must describe one object')
    if _round(declared) and not _round(extents):
        return finding('mesh', entity['name'], 'defect',
                       f'{measured}: the object is round but its mesh is not, so it wobbles when it turns. '
                       'Use a Chrono model (`./asset find`), or generate again from a different description')
    return finding('mesh', entity['name'], 'pass', measured)


# -- entry point -----------------------------------------------------------------

def run_checks(telemetry_path, scene, *, full_run=True):
    """All checks for one run.

    Short preflights check initial support and framing. Only a complete solve can
    establish motion, duration and coverage of the requested stages.
    """
    try:
        tm = Telemetry(telemetry_path)
    except (OSError, KeyError, ValueError) as exc:
        return [finding('telemetry', 'run', 'defect', f'{UNRECORDED} ({exc})')]
    if not len(tm.times):
        return [finding('telemetry', 'run', 'defect', UNRECORDED)]
    duration, up = scene['duration'], spec_module.axis(scene)
    by_name = {e['name']: e for e in scene['entities']}
    findings = []
    if full_run and tm.times[-1] < 0.98 * duration:
        findings.append(finding('duration', 'run', 'defect',
                                f'solve stopped at t={tm.times[-1]:.3f}s of {duration}s'))
    states = {e['name']: check_state(tm, e) for e in scene['entities'] if tm.body(e['body']) is not None}
    invalid = defects(states.values())
    if invalid:
        return invalid
    for entity in scene['entities']:
        if tm.body(entity['body']) is None:
            findings.append(finding('body_found', entity['name'], 'defect',
                                    f'no body named {entity["body"]!r} (call SetName); found: '
                                    + ', '.join(tm.names[:12])))
            continue
        findings += [states[entity['name']], check_scale(tm, entity), check_initial_velocity(tm, entity),
                     check_mesh(entity, Path(telemetry_path).parent)]
        support = check_support(tm, entity, by_name, up, duration)
        if full_run:
            findings += [check_motion(tm, entity), support, check_route(tm, entity, up)]
        elif support and support['status'] == 'defect':
            findings.append(support)
        findings.append(check_stands(tm, entity, by_name, up))
    findings += check_solved(tm)
    found = check_cameras(tm, scene, by_name, duration)
    if full_run:
        found += check_process(tm, scene, by_name)
    # A smoke run only covers the first instants: keep what it can already decide.
    findings += found if full_run else defects(found)
    return [f for f in findings if f is not None]


def defects(findings):
    failed = [f for f in findings if f['status'] == 'defect']
    physics = [f for f in failed if f['check'] in {
        'finite_state', 'initial_penetration', 'support', 'stands', 'ground_escape', 'initial_velocity',
        'route', 'motion', 'scripted_motion',
    }]
    if physics:
        return [f for f in failed if not f['check'].startswith(('camera', 'graded_'))]
    return failed


# -- static check of simulation.py ---------------------------------------------------

def module_aliases(tree):
    """Map local names to imported pychrono modules (`import pychrono.sensor as sens`)."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split('.')[0] == 'pychrono':
                    aliases[item.asname or item.name.split('.')[0]] = item.name if item.asname else 'pychrono'
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == 'pychrono':
            for item in node.names:
                if item.name != '*':
                    aliases[item.asname or item.name] = f'{node.module}.{item.name}'
    return aliases


def resolve(dotted):
    """Import a module, or the module attribute it names (`pychrono.core.ChVector3d`)."""
    try:
        return importlib.import_module(dotted)
    except ImportError:
        parent, _, name = dotted.rpartition('.')
        return getattr(importlib.import_module(parent), name)


def lint_source(source):
    """Problems in a script before launch: syntax, and pychrono names that do not exist."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f'syntax error at line {exc.lineno}: {exc.msg}']
    problems = []
    modules = {}
    for alias, dotted in module_aliases(tree).items():
        try:
            modules[alias] = resolve(dotted)
        except (ImportError, AttributeError) as exc:
            problems.append(f'cannot import {dotted}: {exc}')
    seen = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            continue
        module = modules.get(node.value.id)
        key = (node.value.id, node.attr)
        if module is None or key in seen or not hasattr(module, '__name__'):
            continue
        seen.add(key)
        if not hasattr(module, node.attr):
            close = difflib.get_close_matches(node.attr, dir(module), n=3)
            hint = f' (did you mean {", ".join(close)}?)' if close else ''
            problems.append(f'line {node.lineno}: {node.value.id}.{node.attr} does not exist{hint}')
    return problems
