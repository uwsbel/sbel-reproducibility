import copy

from infra import spec


def test_example_is_valid():
    assert spec.check_spec(spec.EXAMPLE) == []


def test_problems_are_all_reported_at_once():
    bad = copy.deepcopy(spec.EXAMPLE)
    bad['duration'] = -1
    bad['entities'][0]['size'] = [0.04, 0]
    bad['entities'][0]['rests_on'] = 'nowhere'
    bad['cameras'][0]['must_see'][0]['entity'] = 'ghost'
    problems = spec.check_spec(bad)
    assert len(problems) == 4
    assert any('duration' in p for p in problems)
    assert any('rests_on' in p for p in problems)
    assert any('must_see' in p for p in problems)


def test_step_count_is_bounded():
    bad = dict(spec.EXAMPLE, duration=1000.0, time_step=1e-5)
    assert any('solver steps' in p for p in spec.check_spec(bad))


def test_profile_decides_cameras():
    no_cameras = dict(spec.EXAMPLE, cameras=[])
    assert any('camera' in p for p in spec.check_spec(no_cameras, profile='render'))
    assert spec.check_spec(no_cameras, profile='physics') == []
    assert any('physics output profile' in p for p in spec.check_spec(spec.EXAMPLE, profile='physics'))


def test_mesh_must_exist_inside_iteration(tmp_path):
    scene = copy.deepcopy(spec.EXAMPLE)
    scene['entities'][0]['mesh'] = 'assets/marble.obj'
    assert any('does not exist' in p for p in spec.check_spec(scene, tmp_path))
    (tmp_path / 'assets').mkdir()
    (tmp_path / 'assets/marble.obj').write_text('v 0 0 0\n')
    assert spec.check_spec(scene, tmp_path) == []
    scene['entities'][0]['mesh'] = '../outside.obj'
    assert any('inside the iteration' in p for p in spec.check_spec(scene, tmp_path))


def test_route_needs_points_and_a_width():
    scene = copy.deepcopy(spec.EXAMPLE)
    scene['entities'][0]['route'] = {'points': [[0, 0, 0], [1, 0, 0]], 'width': 0.2}
    assert spec.check_spec(scene) == []
    scene['entities'][0]['route'] = {'points': [[0, 0, 0]], 'width': 0.2}
    assert spec.check_spec(scene) == ['entities[0].route.points must list two or more [x, y, z] positions']
    scene['entities'][0]['route'] = {'points': [[0, 0, 0], [1, 0, 0]], 'width': 0}
    assert spec.check_spec(scene) == ['entities[0].route.width must be a positive distance in metres']


def test_route_cannot_be_wider_than_its_bend_allows():
    import math
    arc = [[7 * math.sin(a), 7 * (1 - math.cos(a)), 0] for a in (0, 0.4, 0.8, 1.2, 1.57)]
    scene = copy.deepcopy(spec.EXAMPLE)
    scene['entities'][0].update(size=[4.6, 1.8, 1.4], route={'points': arc, 'width': 20})
    problem, = spec.check_spec(scene)
    assert 'too wide' in problem and 'radius of 7.0 m' in problem and 'at most 4.6 m' in problem
    scene['entities'][0]['route']['width'] = 3.5
    assert spec.check_spec(scene) == []
    assert spec.tightest_bend([[0, 0, 0], [1, 0, 0], [2, 0, 0]]) is None        # a straight line


def test_a_filmed_scene_needs_its_process():
    bare = copy.deepcopy(spec.EXAMPLE)
    del bare['process']
    assert any('process must list' in p for p in spec.check_spec(bare))
    del bare['cameras']
    assert spec.check_spec(bare, profile='physics') == []          # nothing is filmed, so nothing is staged


def test_a_stage_needs_what_it_shows_its_times_and_known_subjects():
    bad = copy.deepcopy(spec.EXAMPLE)
    bad['process'] = [{'show': '', 'from': 0, 'to': 1},
                      {'show': 'rolls', 'from': 1, 'to': 9},
                      {'show': 'rests', 'from': 2, 'to': 3, 'subjects': ['ghost']}]
    problems = spec.check_spec(bad)
    assert any('process[0] needs `show`' in p for p in problems)
    assert any('process[1] needs 0 <= from < to <= duration' in p for p in problems)
    assert any('process[2].subjects must name spec entities (unknown: ghost)' in p for p in problems)


def test_stands_needs_a_known_support_and_windows():
    scene = copy.deepcopy(spec.EXAMPLE)
    scene['entities'][0]['stands'] = {'on': 'table', 'windows': [{'from': 0, 'to': 1}, {'from': 2, 'to': 3}]}
    assert spec.check_spec(scene) == []
    scene['entities'][0]['stands'] = {'on': 'nowhere', 'windows': [{'from': 2, 'to': 1}]}
    assert len(spec.check_spec(scene)) == 2
    scene['entities'][0]['stands'] = True
    assert len(spec.check_spec(scene)) == 2
