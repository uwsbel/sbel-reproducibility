"""First-step collision checks and early rejection through the public controller."""
import json

import numpy as np
import pytest

from infra import controller

pytest.importorskip('pychrono')

SCRIPT = """
import pychrono as ch
import pipeline_runtime as rec
system = ch.ChSystemNSC()
system.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(ch.ChVector3d(0, 0, -9.81))
mat = ch.ChContactMaterialNSC()
floor = ch.ChBodyEasyBox(8, 6, 0.1, 1000, True, True, mat)
floor.SetName("floor")
floor.SetFixed(True)
floor.SetPos(ch.ChVector3d(0, 0, -0.05))
system.Add(floor)
ball = ch.ChBodyEasySphere(0.1, 1000, True, True, mat)
ball.SetName("ball")
ball.SetPos(ch.ChVector3d(0, 0, 0.1))
system.Add(ball)
{setup}
for i in range(3000):
    {step}
    system.DoStepDynamics(0.001)
print("loop completed")
rec.physics_ready()
"""


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(controller.runtime, 'output_profile', lambda: 'physics')

    def build(setup='pass', step='pass', supported=True):
        ball = dict(name='ball', body='ball', size=[0.2] * 3, moves=True)
        if supported:
            ball['rests_on'] = 'floor'
        floor = dict(name='floor', body='floor', size=[8, 6, 0.1], moves=False)
        spec = dict(duration=3, time_step=0.001, up='z', entities=[ball, floor], cameras=[])
        (tmp_path / 'spec.json').write_text(json.dumps(spec))
        (tmp_path / 'simulation.py').write_text(SCRIPT.format(setup=setup, step=step))
        return spec

    return build


@pytest.mark.parametrize('method', ['NSC', 'SMC'])
def test_initial_contact_depth_without_declared_support(scene, tmp_path, method):
    scene('ball.SetPos(ch.ChVector3d(0, 0, 0.06))', supported=False)
    source = tmp_path / 'simulation.py'
    source.write_text(source.read_text().replace('NSC', method))
    problems = controller.preflight(tmp_path, 'physics')
    assert problems and problems[0]['check'] == 'initial_penetration', problems
    assert all(name in str(problems) for name in ('ball', 'floor'))


def test_resting_contact_is_allowed(scene, tmp_path):
    scene()
    assert controller.preflight(tmp_path, 'physics') == []


def test_disabled_collision_on_support(scene, tmp_path):
    scene('floor.EnableCollision(False)')
    problems = controller.preflight(tmp_path, 'physics')
    assert problems and problems[0]['check'] == 'support', problems
    assert 'floor' in problems[0]['detail']


def test_smoke_reaches_delayed_failure_but_stops_before_full_solve(scene, tmp_path):
    scene(step='if i == 300: raise ValueError("later than ten steps")')
    assert 'later than ten steps' in str(controller.preflight(tmp_path, 'physics'))
    scene(step='if i == 800: raise ValueError("too long")')
    assert controller.preflight(tmp_path, 'physics') == []


def test_fall_is_rejected_during_solve_not_reported_as_short_run(scene, tmp_path):
    spec = scene(step='if i == 600: ball.EnableCollision(False)')
    assert controller.preflight(tmp_path, 'physics') == []
    it = controller.new_iteration(tmp_path / 'run', tmp_path)
    result = controller.execute(it, spec)
    assert result['phase'] == 'rejected_by_checks'
    assert [f['check'] for f in result['checks']] == ['support']
    assert 'loop completed' not in (it / 'run.log').read_text()
    with np.load(it / 'telemetry.npz') as data:
        assert 0.6 < data['times'][-1] < 1


def test_fall_through_ground_without_declared_support(scene, tmp_path):
    spec = scene('ball.EnableCollision(False)', supported=False)
    it = controller.new_iteration(tmp_path / 'run', tmp_path)
    result = controller.execute(it, spec)
    assert result['phase'] == 'rejected_by_checks'
    assert result['checks'][0]['check'] == 'ground_escape'
    assert 'loop completed' not in (it / 'run.log').read_text()


def test_hollow_support_is_not_a_solid_bounding_box(scene, tmp_path):
    spec = scene("""
for side in (-1, 1):
    wall = ch.ChCollisionShapeBox(mat, 0.1, 6, 1)
    floor.AddCollisionShape(wall, ch.ChFramed(ch.ChVector3d(side * 3, 0, 0.55)))
""")
    spec["entities"][1]["size"][2] = 1.1
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert controller.preflight(tmp_path, 'physics') == []


def test_unchecked_fallback_does_not_render_a_fatal_collision(scene, tmp_path):
    spec = scene('ball.SetPos(ch.ChVector3d(0, 0, 0.06))')
    it = controller.new_iteration(tmp_path / 'run', tmp_path)
    result = controller.execute(it, spec, unchecked=True)
    assert result['phase'] == 'rejected_by_checks'
    assert result['checks'][0]['check'] == 'initial_penetration'
    assert 'loop completed' not in (it / 'run.log').read_text()


def test_declared_release_is_not_a_failed_support(scene, tmp_path):
    release = 'if i == 200: system.SetGravitationalAcceleration(ch.ChVector3d(0, 0, 9.81))'
    spec = scene(step=release)
    assert controller.preflight(tmp_path, 'physics')[0]['check'] == 'support'
    spec['entities'][0]['rests_until'] = 0.15
    (tmp_path / 'spec.json').write_text(json.dumps(spec))
    assert controller.preflight(tmp_path, 'physics') == []


def test_smoke_stops_when_shorter_scene_finishes(scene, tmp_path):
    spec = scene(step='if i == 130: raise ValueError("beyond declared duration")')
    spec['duration'] = 0.1
    (tmp_path / 'spec.json').write_text(json.dumps(spec))
    assert controller.preflight(tmp_path, 'physics') == []
