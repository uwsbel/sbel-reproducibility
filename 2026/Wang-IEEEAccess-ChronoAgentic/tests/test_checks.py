import copy

import numpy as np
import pytest

from conftest import body_track, camera_track
from infra import checks

TIMES = np.linspace(0, 2, 201)
SCENE = {
    'duration': 2.0, 'time_step': 1e-4, 'up': 'z',
    'entities': [
        {'name': 'marble', 'body': 'marble', 'size': [0.04] * 3, 'moves': True, 'rests_on': 'table',
         'initial_velocity': [0.6, 0, 0]},
        {'name': 'table', 'body': 'tabletop', 'size': [1.2, 0.6, 0.04], 'moves': False},
    ],
    'cameras': [{'name': 'main', 'must_see': [{'entity': 'marble', 'from': 0, 'to': 2}]}],
    'process': [{'show': 'the marble rolls along the table', 'from': 0, 'to': 2, 'subjects': ['marble']}],
}


def marble(pos=None, vel=(0.6, 0, 0), size=(0.04, 0.04, 0.04)):
    return body_track(TIMES, pos or (lambda t: (-0.4 + 0.3 * t, 0, 0.72)), vel, size)


def table():
    return body_track(TIMES, (0, 0, 0.68), size=(1.2, 0.6, 0.04))


def run(write_telemetry, bodies=None, camera=None, times=TIMES, scene=SCENE):
    bodies = bodies or {'marble': marble(), 'tabletop': table()}
    camera = camera if camera is not None else camera_track(times, (0, -1.5, 0.72), (0, 0, 0.72))
    path = write_telemetry(times, bodies, {'main': camera}, fixed={'tabletop'})
    return checks.run_checks(path, scene)


def defect(findings, check):
    found = [f for f in findings if f['check'] == check and f['status'] == 'defect']
    assert found, f'expected a {check} defect in {findings}'
    return found[0]['detail']


def test_good_run_has_no_defects(write_telemetry):
    findings = run(write_telemetry)
    assert checks.defects(findings) == []
    assert {f['check'] for f in findings} >= {'finite_state', 'scale', 'initial_velocity', 'motion',
                                               'support', 'camera_coverage'}


def test_object_that_never_moves(write_telemetry):
    findings = run(write_telemetry, {'marble': marble(pos=lambda t: (-0.4, 0, 0.72)), 'tabletop': table()})
    assert 'stays still' in defect(findings, 'motion')


def test_initial_velocity_not_applied(write_telemetry):
    findings = run(write_telemetry, {'marble': marble(vel=(0, 0, 0)), 'tabletop': table()})
    assert 'declared [0.6, 0.0, 0.0]' in defect(findings, 'initial_velocity')


def test_sinking_into_support(write_telemetry):
    sinking = marble(pos=lambda t: (-0.4 + 0.3 * t, 0, 0.72 - 0.01 * t))
    assert 'sinks into' in defect(run(write_telemetry, {'marble': sinking, 'tabletop': table()}), 'support')


def test_rolling_wheel_whose_collision_box_dips_is_not_sinking(write_telemetry):
    wheel = marble()
    wheel[:, checks.IDX['min_z']] -= 0.008 * np.abs(np.sin(40 * TIMES))
    assert not [f for f in checks.defects(run(write_telemetry, {'marble': wheel, 'tabletop': table()}))
                if f['check'] == 'support']


def test_leaving_support(write_telemetry):
    def falls(t):
        x = -0.4 + 0.6 * t
        return (x, 0, 0.72 if x < 0.6 else 0.72 - 5 * (x - 0.6))
    detail = defect(run(write_telemetry, {'marble': marble(pos=falls), 'tabletop': table()}), 'support')
    assert 'leaves its support' in detail and 't=1.6' in detail


def test_leaving_is_allowed_after_rests_until(write_telemetry):
    def falls(t):
        x = -0.4 + 0.6 * t
        return (x, 0, 0.72 if x < 0.6 else 0.72 - 5 * (x - 0.6))
    scene = copy.deepcopy(SCENE)
    scene['entities'][0]['rests_until'] = 1.5
    scene['cameras'][0]['must_see'][0]['to'] = 1.5
    findings = run(write_telemetry, {'marble': marble(pos=falls), 'tabletop': table()}, scene=scene)
    assert not [f for f in checks.defects(findings) if f['check'] == 'support']


def test_a_half_that_bridges_from_its_stone_stays_on_it(write_telemetry):
    """A twig half reaching from a stone to the break: its centre is past the stone's edge from
    the start, so it leaves the stone only when its box no longer overlaps it."""
    scene = copy.deepcopy(SCENE)
    scene['entities'] = [
        {'name': 'half', 'body': 'half', 'size': [0.25, 0.016, 0.016], 'moves': True, 'rests_on': 'stone'},
        {'name': 'stone', 'body': 'tabletop', 'size': [0.09, 0.07, 0.04], 'moves': False}]
    scene['cameras'][0]['must_see'] = [{'entity': 'half', 'from': 0, 'to': 2}]
    stone = body_track(TIMES, (0, 0, 0.68), size=(0.09, 0.07, 0.04))

    def half(slide):
        return body_track(TIMES, lambda t: (0.1 + slide * t, 0, 0.708 + 0.0001 * t), (slide, 0, 0),
                          (0.25, 0.016, 0.016))
    assert not [f for f in checks.defects(run(write_telemetry, {'half': half(0.0), 'tabletop': stone},
                                              scene=scene)) if f['check'] == 'support']
    detail = defect(run(write_telemetry, {'half': half(0.2), 'tabletop': stone}, scene=scene), 'support')
    assert 'leaves its support' in detail


def test_mesh_at_wrong_scale(write_telemetry):
    findings = run(write_telemetry, {'marble': marble(size=(0.4, 0.4, 0.4)), 'tabletop': table()})
    assert 'declared size' in defect(findings, 'scale')


def test_camera_looking_away(write_telemetry):
    away = camera_track(TIMES, (0, -1.5, 0.72), (0, -3, 0.72))
    assert 'in frame 0%' in defect(run(write_telemetry, camera=away), 'camera_coverage')


def test_subject_too_small_in_frame(write_telemetry):
    far = camera_track(TIMES, (0, -300, 0.72), (0, 0, 0.72))
    assert 'px tall' in defect(run(write_telemetry, camera=far), 'camera_coverage')


def with_mesh(write_telemetry, tmp_path, extents, size=(0.04, 0.04, 0.04)):
    """The marble, declared `size`, drawn with a box-shaped OBJ of `extents`."""
    corners = [(x, y, z) for x in (0, extents[0]) for y in (0, extents[1]) for z in (0, extents[2])]
    (tmp_path / 'marble.obj').write_text(''.join(f'v {x} {y} {z}\n' for x, y, z in corners))
    scene = copy.deepcopy(SCENE)
    scene['entities'][0].update(mesh='marble.obj', size=list(size))
    return run(write_telemetry, scene=scene)


def test_mesh_must_match_the_declared_size(write_telemetry, tmp_path):
    assert 'must describe one object' in defect(with_mesh(write_telemetry, tmp_path, (0.4, 0.4, 0.4)), 'mesh')


def test_object_declared_round_needs_a_round_mesh(write_telemetry, tmp_path):
    squashed = (0.034, 0.03, 0.04)
    assert 'wobbles' in defect(with_mesh(write_telemetry, tmp_path, squashed), 'mesh')
    assert checks.defects(with_mesh(write_telemetry, tmp_path, (0.04, 0.03, 0.04))) == []
    # An object that is not declared round (a crate, a book) may have any mesh of its size.
    assert checks.defects(with_mesh(write_telemetry, tmp_path, squashed, size=squashed)) == []


def test_subject_leaves_frame_partway(write_telemetry):
    narrow = camera_track(TIMES, (-0.4, -0.3, 0.72), (-0.4, 0, 0.72), hfov=0.5)
    assert 'out of frame' in defect(run(write_telemetry, camera=narrow), 'camera_coverage')


def test_nan_state(write_telemetry):
    track = marble()
    track[150:, 0] = np.nan
    assert 'NaN at t=1.50' in defect(run(write_telemetry, {'marble': track, 'tabletop': table()}),
                                     'finite_state')


def test_missing_body_and_camera(write_telemetry):
    path = write_telemetry(TIMES, {'ball': marble(), 'tabletop': table()}, {'side': camera_track(
        TIMES, (0, -1.5, 0.72), (0, 0, 0.72))})
    findings = checks.run_checks(path, SCENE)
    assert 'SetName' in defect(findings, 'body_found')
    assert "no camera sensor named 'main'" in defect(findings, 'camera')


def test_short_solve(write_telemetry):
    short = TIMES[:100]
    bodies = {'marble': marble()[:100], 'tabletop': table()[:100]}
    path = write_telemetry(short, bodies, {'main': camera_track(short, (0, -1.5, 0.72), (0, 0, 0.72))})
    assert 'stopped at' in defect(checks.run_checks(path, SCENE), 'duration')


def test_smoke_run_skips_whole_run_checks(write_telemetry):
    short = TIMES[:3]
    bodies = {'marble': marble()[:3], 'tabletop': table()[:3]}
    path = write_telemetry(short, bodies, {'main': camera_track(short, (0, -1.5, 0.72), (0, 0, 0.72))})
    findings = checks.run_checks(path, SCENE, full_run=False)
    assert checks.defects(findings) == []
    assert not {'motion', 'support', 'duration'} & {f['check'] for f in findings}


@pytest.mark.parametrize('missing', [True, False])
def test_run_that_recorded_nothing_is_a_defect(tmp_path, missing):
    path = tmp_path / 'telemetry.npz'
    if not missing:
        path.write_bytes(b'not a zip')
    findings = checks.run_checks(path, SCENE)
    assert findings[0]['status'] == 'defect' and 'nothing was recorded' in findings[0]['detail']


def test_smoke_run_reports_a_subject_that_starts_out_of_frame(write_telemetry):
    short = TIMES[:3]
    bodies = {'marble': marble()[:3], 'tabletop': table()[:3]}
    away = camera_track(short, (0, -1.5, 0.72), (0, -3, 0.72))
    path = write_telemetry(short, bodies, {'main': away})
    found = checks.defects(checks.run_checks(path, SCENE, full_run=False))
    assert [f['check'] for f in found] == ['camera_coverage'] and 'in frame 0%' in found[0]['detail']


def test_entity_that_surrounds_the_camera_counts_as_in_frame(write_telemetry):
    """A road under a camera has corners behind the lens and its centre out of view."""
    scene = copy.deepcopy(SCENE)
    scene['entities'].append({'name': 'road', 'body': 'road', 'size': [200, 8, 0.1], 'moves': False})
    scene['cameras'][0]['must_see'] = [{'entity': 'road', 'from': 0, 'to': 2}]
    road = body_track(TIMES, (80, 0, 0.6), size=(200, 8, 0.1))
    ahead = camera_track(TIMES, (-10, 0, 3), (0, 0, 0.6))
    findings = run(write_telemetry, {'marble': marble(), 'tabletop': table(), 'road': road}, camera=ahead,
                   scene=scene)
    assert not [f for f in checks.defects(findings) if f['check'] == 'camera_coverage']


def routed(write_telemetry, path, width=0.2):
    """The marble told to travel along the table's centre line, y = 0."""
    scene = copy.deepcopy(SCENE)
    scene['entities'][0]['route'] = {'points': [[-0.3, 0, 0.7], [0, 0, 0.7], [0.1, 0, 0.7]], 'width': width}
    return run(write_telemetry, {'marble': marble(pos=path), 'tabletop': table()}, scene=scene)


def test_entity_that_stays_on_its_route_passes(write_telemetry):
    # It starts before the first point and ends past the last one: neither is "off the route".
    findings = routed(write_telemetry, lambda t: (-0.4 + 0.3 * t, 0.05, 0.72))
    assert checks.defects(findings) == []
    assert 'at most 0.05 m' in next(f['detail'] for f in findings if f['check'] == 'route')


def test_entity_that_leaves_its_route_is_a_defect(write_telemetry):
    detail = defect(routed(write_telemetry, lambda t: (-0.4 + 0.3 * t, 0.25 * t, 0.72)), 'route')
    assert '0.50 m from its route at t=2.00s' in detail and 'outside from t=0.81s' in detail


def test_side_slip_is_the_angle_between_heading_and_travel():
    series = np.zeros((2, len(checks.BODY_COLUMNS)))
    series[:, 3] = 1                                   # unrotated: the body points along +X
    series[0, 7:10] = (3, 0, 0)                        # travelling where it points
    series[1, 7:10] = (3, 3, 0)                        # travelling 45 degrees to its left
    assert checks.side_slip(series, up=2).tolist() == pytest.approx([0, -45])


def test_camera_that_turns_with_its_subject_hides_the_turning(write_telemetry):
    angle = np.pi / 2 * TIMES / TIMES[-1]                       # the subject yaws a quarter turn
    yaw = np.stack([np.cos(angle / 2), 0 * angle, 0 * angle, np.sin(angle / 2)], axis=1)
    turning = marble()
    turning[:, 3:7] = yaw
    onboard = camera_track(TIMES, (0, -1.5, 0.72), (0, 0, 0.72))
    w, v = yaw[:, :1], yaw[:, 1:]              # turn the camera's orientation by the same yaw
    c = onboard[:, 3:7]
    onboard[:, 3:7] = np.concatenate([w * c[:, :1] - np.sum(v * c[:, 1:], axis=1, keepdims=True),
                                      w * c[:, 1:] + c[:, :1] * v + np.cross(v, c[:, 1:])], axis=1)
    bodies = {'marble': turning, 'tabletop': table()}
    path = write_telemetry(TIMES, bodies, {'main': onboard}, fixed={'tabletop'})
    found = [f for f in checks.run_checks(path, SCENE) if f['check'] == 'camera_motion']
    assert len(found) == 1 and 'turns with it' in found[0]['detail']
    fixed = [f for f in run(write_telemetry, bodies) if f['check'] == 'camera_motion']
    assert fixed == []                         # the same subject from a camera that stays put


def test_a_fluid_that_splashes_is_not_called_still_because_its_centroid_stays(write_telemetry):
    scene = {**SCENE, 'entities': [*SCENE['entities'],
                                   {'name': 'river', 'body': 'water', 'size': [1, 1, 0.2], 'moves': True}]}
    still = marble(pos=(0, 0, -0.5), vel=(0, 0, 0), size=(1, 1, 0.2))
    still[:, :3] = still[0, :3]
    bodies = {'marble': marble(), 'tabletop': table(), 'water': still}
    def motion(**how):
        path = write_telemetry(TIMES, bodies, {'main': camera_track(TIMES, (0, -1.5, 0.72), (0, 0, 0.72))},
                               fixed={'tabletop'}, **how)
        found = checks.run_checks(path, scene)
        return next(f for f in found if f['check'] == 'motion' and f['target'] == 'river')
    assert motion(masses=['water'])['status'] == 'pass'
    assert motion()['status'] == 'defect'                    # a rigid body that never moves still is one


def test_a_subject_small_on_the_graded_frames_is_a_defect(write_telemetry):
    """The grader sees eight frames: a marble a few pixels wide on them cannot be judged."""
    far = camera_track(TIMES, (0, -4.0, 0.72), (0, 0, 0.72))
    assert 'graded frames' in defect(run(write_telemetry, camera=far), 'graded_frames')


def test_a_subject_large_in_an_inset_is_seen(write_telemetry):
    """The video a grader sees has the other cameras inset at a third of its width."""
    far = camera_track(TIMES, (0, -4.0, 0.72), (0, 0, 0.72))
    def found(distance):
        inset = camera_track(TIMES, (0, -distance, 0.72), (0, 0, 0.72))
        path = write_telemetry(TIMES, {'marble': marble(), 'tabletop': table()},
                               {'main': far, 'close': inset}, fixed={'tabletop'})
        scene = {**SCENE, 'cameras': [*SCENE['cameras'], {'name': 'close', 'must_see': []}]}
        return [f for f in checks.defects(checks.run_checks(path, scene)) if f['check'] == 'graded_frames']
    assert not found(0.3)
    assert found(0.8)                                  # large enough for the main picture, not for an inset


def test_a_picture_wider_than_16_9_is_measured_on_its_width(write_telemetry):
    """A picture made very wide does not make a small subject large: it counts against the width."""
    near = camera_track(TIMES, (0, -0.8, 0.72), (0, 0, 0.72))
    assert not [f for f in checks.defects(run(write_telemetry, camera=near)) if f['check'] == 'graded_frames']
    wide = camera_track(TIMES, (0, -2.5, 0.72), (0, 0, 0.72), hfov=1.0, size=(1280, 160))
    assert 'graded frames' in defect(run(write_telemetry, camera=wide), 'graded_frames')


def staged(*stages):
    scene = copy.deepcopy(SCENE)
    scene['process'] = [dict(zip(('show', 'from', 'to', 'subjects'), stage)) for stage in stages]
    return scene


def test_a_stage_between_two_graded_frames_is_a_defect(write_telemetry):
    """The graded frames are at t = 0, 0.25, ... 1.75 s: a stage from 0.3 to 0.45 s holds none."""
    scene = staged(('rolls', 0, 0.3, ['marble']), ('hits the rail', 0.3, 0.45, ['marble']),
                   ('rests', 0.45, 2, ['marble']))
    found = [f for f in checks.defects(run(write_telemetry, scene=scene)) if f['check'] == 'graded_frames']
    assert len(found) == 1
    assert '"hits the rail" (0.3-0.45 s) holds none of the graded frames' in found[0]['detail']


def test_a_stage_of_light_has_no_subject_to_frame(write_telemetry):
    far = camera_track(TIMES, (0, -4.0, 0.72), (0, 0, 0.72))
    scene = staged(('the fence casts sharp shadows on the grass', 0, 2, []))
    assert not checks.defects(checks.check_process(checks.Telemetry(write_telemetry(
        TIMES, {'marble': marble(), 'tabletop': table()}, {'main': far}, fixed={'tabletop'})),
        scene, {e['name']: e for e in scene['entities']}))


def stopped_at(at):
    """A marble rolling at 2 m/s that stops dead against something at t = `at`."""
    return marble(pos=lambda t: (-0.4 + 0.2 * min(t, at), 0, 0.72),
                  vel=lambda t: (2.0 if t < at else 0.0, 0, 0))


def test_an_impact_in_none_of_its_stages_is_a_defect(write_telemetry):
    """The process says when things happen: an impact at 1.5 s is not in stages that end at 1.2 s."""
    near = camera_track(TIMES, (0, -0.8, 0.72), (0, 0, 0.72))
    scene = staged(('rolls', 0, 0.6, ['marble']), ('stops against the rail', 0.6, 1.2, ['marble']),
                   ('the empty table', 1.2, 2, []))
    detail = defect(run(write_telemetry, {'marble': stopped_at(1.5), 'tabletop': table()}, camera=near,
                        scene=scene), 'graded_event')
    assert abs(float(detail.split('is at t = ')[1].split(' s')[0]) - 1.5) <= 0.02
    findings = run(write_telemetry, {'marble': stopped_at(0.8), 'tabletop': table()},
                   camera=near, scene=scene)
    assert not [f for f in checks.defects(findings) if f['check'].startswith('graded')]


def spinning(rate, size=(0.3, 0.3, 0.02)):
    """A disc that spins in place about the vertical."""
    rows = marble(pos=lambda t: (0, 0, 0.72), vel=(0, 0, 0), size=size)
    rows[:, checks.IDX['wz']] = rate
    return rows


def test_a_disc_spinning_seen_edge_on_is_a_defect(write_telemetry):
    scene = copy.deepcopy(SCENE)
    scene['entities'][0]['size'] = [0.3, 0.3, 0.02]
    side = camera_track(TIMES, (0, -0.8, 0.72), (0, 0, 0.72))
    detail = defect(run(write_telemetry, {'marble': spinning(10.0), 'tabletop': table()},
                        camera=side, scene=scene),
                    'graded_frames')
    assert 'edge-on' in detail
    above = camera_track(TIMES, (0, -0.2, 1.5), (0, 0, 0.72))
    found = run(write_telemetry, {'marble': spinning(10.0), 'tabletop': table()}, camera=above, scene=scene)
    assert not [f for f in checks.defects(found) if 'edge-on' in f['detail']]
    scene['entities'][0]['size'] = [0.1, 0.1, 0.1]            # a top turns visibly from the side
    found = run(write_telemetry, {'marble': spinning(10.0, (0.1, 0.1, 0.1)), 'tabletop': table()},
                camera=side, scene=scene)
    assert not [f for f in checks.defects(found) if 'edge-on' in f['detail']]


def test_free_fall_from_rest_is_not_an_event(write_telemetry):
    falling = marble(pos=lambda t: (-0.4, 0, 0.72), vel=lambda t: (0, 0, -9.81 * t))
    found = checks.check_process(checks.Telemetry(write_telemetry(
        TIMES, {'marble': falling, 'tabletop': table()},
        {'main': camera_track(TIMES, (0, -1.5, 0.72), (0, 0, 0.72))}, fixed={'tabletop'})),
        staged(('falls', 0, 0.5, ['marble'])), {e['name']: e for e in SCENE['entities']})
    assert not [f for f in found if f['check'] == 'graded_event']


def test_a_long_thin_subject_counts_by_its_length(write_telemetry):
    """A twig 1 cm thick and 60 cm long, lying across the picture, is long enough to see."""
    scene = copy.deepcopy(SCENE)
    scene['entities'][0]['size'] = [0.6, 0.01, 0.01]
    twig = body_track(TIMES, lambda t: (0, 0, 0.72), (0, 0, 0), (0.6, 0.01, 0.01))
    found = run(write_telemetry, {'marble': twig, 'tabletop': table()}, scene=scene)
    assert [f['status'] for f in found if f['check'] == 'camera_coverage'] == ['pass']


@pytest.mark.parametrize('column, value', [('q1', np.nan), ('wz', np.inf), ('vy', -np.inf)])
def test_nonfinite_component_has_correct_time_and_precedes_camera(write_telemetry, column, value):
    track = marble()
    track[2:, checks.IDX[column]] = value
    away = camera_track(TIMES, (0, -1.5, 0.72), (0, -3, 0.72))
    found = checks.defects(run(write_telemetry, {'marble': track, 'tabletop': table()}, camera=away))
    assert [f['check'] for f in found] == ['finite_state']
    assert 't=0.020' in found[0]['detail'] and column in found[0]['detail']


def test_support_loss_precedes_framing_without_discarding_camera_evidence(write_telemetry):
    track = marble()
    track[7:, 2] -= 0.4
    track[7:, [checks.IDX['min_z'], checks.IDX['max_z']]] -= 0.4
    away = camera_track(TIMES, (0, -1.5, 0.72), (0, -3, 0.72))
    findings = run(write_telemetry, {'marble': track, 'tabletop': table()}, camera=away)
    assert any(f['check'] == 'camera_coverage' and f['status'] == 'defect' for f in findings)
    assert [f['check'] for f in checks.defects(findings)] == ['support']


def standing(write_telemetry, height, quat=lambda t: (1, 0, 0, 0), windows=({'from': 0, 'to': 2},),
             full_run=True):
    scene = copy.deepcopy(SCENE)
    scene['entities'].append({'name': 'robot', 'body': 'trunk', 'size': [0.15, 0.2, 0.3], 'moves': False,
                              'stands': {'on': 'table', 'windows': list(windows)}})
    trunk = body_track(TIMES, lambda t: (0, 0.2, 0.73 + height(t)), size=(0.15, 0.2, 0.3))
    trunk[:, 3:7] = [quat(t) for t in TIMES]
    path = write_telemetry(TIMES, {'marble': marble(), 'tabletop': table(), 'trunk': trunk},
                           {'main': camera_track(TIMES, (0, -1.5, 0.72), (0, 0, 0.72))}, fixed={'tabletop'})
    return checks.run_checks(path, scene, full_run=full_run)


def test_a_walking_crouch_still_stands(write_telemetry):
    found = standing(write_telemetry, lambda t: 0.7 + 0.05 * np.sin(9 * t))
    assert [f['status'] for f in found if f['check'] == 'stands'] == ['pass']


@pytest.mark.parametrize('full_run', [True, False])
def test_a_robot_whose_legs_fold_does_not_stand(write_telemetry, full_run):
    found = standing(write_telemetry, lambda t: 0.7 if t < 0.5 else 0.3, full_run=full_run)
    assert 'at t=0.50s' in defect(checks.defects(found), 'stands')


def test_a_robot_that_tips_over_does_not_stand(write_telemetry):
    over = lambda t: (np.cos(t / 2), np.sin(t / 2), 0, 0)       # noqa: E731
    assert 'leans 45 deg' in defect(standing(write_telemetry, lambda t: 0.7, over), 'stands')


def test_a_requested_fall_outside_the_windows_is_allowed(write_telemetry):
    up = ({'from': 0, 'to': 0.5}, {'from': 1.5, 'to': 2})
    found = standing(write_telemetry, lambda t: 0.2 if 0.6 < t < 1.4 else 0.7, windows=up)
    assert not [f for f in checks.defects(found) if f['check'] == 'stands']
