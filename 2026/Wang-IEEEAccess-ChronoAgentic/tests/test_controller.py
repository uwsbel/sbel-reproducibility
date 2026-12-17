"""Controller guarantees, exercised with tiny scripts (no physics beyond PyChrono import)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from infra import controller

pytest.importorskip('pychrono')
ROOT = Path(__file__).resolve().parents[1]
SCENE = {'duration': 0.1, 'time_step': 0.01, 'up': 'z', 'cameras': [],
         'entities': [{'name': 'box', 'body': 'box', 'size': [1, 1, 1], 'moves': False}]}

# One fixed box, stepped ten times, with the physics_ready hook in the middle.
BARRIER_SCRIPT = '''
import os
import pychrono as chrono
import pipeline_runtime as rec
system = chrono.ChSystemNSC()
box = chrono.ChBodyEasyBox(1, 1, 1, 1000, True, True, chrono.ChContactMaterialNSC())
box.SetName("box")
box.SetFixed(True)
system.Add(box)
for _ in range(10):
    system.DoStepDynamics(0.01)
os.makedirs("data", exist_ok=True)
open("data/out.csv", "w").write("t,x\\n0,0\\n")
rec.physics_ready("data/out.csv")
print("after physics_ready")
'''


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(controller.runtime, 'output_profile', lambda: 'physics')
    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / 'simulation.py').write_text(BARRIER_SCRIPT)
    (ws / 'spec.json').write_text(json.dumps(SCENE))
    return ws


def test_iteration_copies_inputs_and_runs_once(tmp_path, workspace):
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, SCENE)
    assert result['phase'] == 'executed', result['error']
    assert 'after physics_ready' in (it / 'run.log').read_text()
    assert (it / 'data/out.csv').is_file()
    with pytest.raises(controller.ControllerError, match='never relaunched'):
        controller.execute(it, SCENE)
    assert controller.new_iteration(tmp_path / 'run', workspace).name == 'iteration_001'


def test_defects_stop_the_run_at_physics_ready(tmp_path, workspace):
    moving = dict(SCENE, entities=[dict(SCENE['entities'][0], moves=True)])
    (workspace / 'spec.json').write_text(json.dumps(moving))
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, json.loads((it / 'spec.json').read_text()))
    assert result['phase'] == 'rejected_by_checks'
    assert 'expected to move but stays still' in result['error']
    assert 'after physics_ready' not in (it / 'run.log').read_text()
    assert not (it / 'exit.json').exists()


def test_changed_input_is_refused(tmp_path, workspace):
    it = controller.new_iteration(tmp_path / 'run', workspace)
    (it / 'simulation.py').write_text('print("edited")\n')
    with pytest.raises(controller.ControllerError, match='changed'):
        controller.execute(it, SCENE)


def test_a_script_that_rewrites_its_own_input_crashes_with_the_reason(tmp_path, workspace):
    (workspace / 'assets').mkdir()
    (workspace / 'assets/bowl.obj').write_text('v 0 0 0\n')
    (workspace / 'simulation.py').write_text(
        'open("assets/bowl.obj", "w").write("v 1 1 1\\n")\n' + BARRIER_SCRIPT)
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, SCENE)
    assert result['phase'] == 'crashed'
    assert 'rewrote its own input(s)' in result['error'] and 'assets/bowl.obj' in result['error']


def test_worker_refuses_scene_gpu_override(tmp_path, workspace):
    (workspace / 'simulation.py').write_text("import os\nos.environ['CUDA_VISIBLE_DEVICES'] = '0'\n")
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, SCENE)
    assert result['phase'] == 'crashed'
    assert 'GPU selection belongs to the controller' in result['error']


def test_crash_is_recorded_with_traceback(tmp_path, workspace):
    (workspace / 'simulation.py').write_text('raise ValueError("boom")\n')
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, SCENE)
    assert result['phase'] == 'crashed' and 'ValueError: boom' in result['error']


def test_accept_then_verify_detects_tampering(tmp_path, workspace):
    run = tmp_path / 'run'
    it = controller.new_iteration(run, workspace)
    controller.execute(it, SCENE)
    controller.accept(it)
    assert controller.verify(it) == []
    (it / 'data/out.csv').write_text('t,x\n0,1\n')
    assert controller.verify(it) == ['data/out.csv']


def test_accept_refuses_failed_iterations(tmp_path, workspace):
    (workspace / 'simulation.py').write_text('raise SystemExit(3)\n')
    it = controller.new_iteration(tmp_path / 'run', workspace)
    controller.execute(it, SCENE)
    with pytest.raises(controller.ControllerError, match='cannot be accepted'):
        controller.accept(it)


def test_preflight_reports_spec_and_static_problems_together(tmp_path, workspace):
    (workspace / 'spec.json').write_text(json.dumps(dict(SCENE, duration=-1)))
    (workspace / 'simulation.py').write_text('import pychrono as chrono\nchrono.NoSuchThing()\n')
    found = controller.preflight(workspace, 'physics')
    assert {f['check'] for f in found} == {'spec', 'static'}


def test_smoke_run_catches_construction_crash(tmp_path, workspace):
    (workspace / 'simulation.py').write_text('import pychrono as chrono\nchrono.ChBodyEasyBox(1)\n')
    found = controller.preflight(workspace, 'physics')
    assert found and found[0]['check'] == 'smoke_run' and 'TypeError' in found[0]['detail']


def test_missing_builder_files(tmp_path):
    (tmp_path / 'ws').mkdir()
    with pytest.raises(controller.ControllerError, match='did not write'):
        controller.new_iteration(tmp_path / 'run', tmp_path / 'ws')
    shutil.rmtree(tmp_path / 'run', ignore_errors=True)


def test_a_smoke_run_that_hangs_is_stopped_and_reported(workspace, monkeypatch):
    monkeypatch.setattr(controller, 'SMOKE_TIMEOUT', 3)
    (workspace / 'simulation.py').write_text('import time\ntime.sleep(60)\n' + BARRIER_SCRIPT)
    started = controller.time.time()
    found = controller.preflight(workspace, 'physics')
    assert controller.time.time() - started < 30
    assert found and found[0]['check'] == 'smoke_run' and 'did not finish in 3 s' in found[0]['detail']


def test_check_command_runs_the_smoke_run(workspace):
    """The builder's ./check must report what only running the script can show."""
    import subprocess
    import sys
    (workspace / 'simulation.py').write_text('import pychrono as chrono\nchrono.ChBodyEasyBox(1)\n')
    command = [sys.executable, '-m', 'infra', 'check', str(workspace), '--profile', 'physics']
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                          env=controller.runtime.worker_env())
    assert done.returncode == 1 and 'smoke_run' in done.stdout and 'TypeError' in done.stdout


def test_check_leaves_the_first_frame_of_each_camera_for_the_builder(tmp_path):
    templates = Path(controller.__file__).parent / 'templates'
    shutil.copy(templates / 'skeleton.py', tmp_path / 'simulation.py')
    shutil.copy(templates / 'skeleton_look.py', tmp_path / 'look.py')
    shutil.copy(templates / 'skeleton_spec.json', tmp_path / 'spec.json')
    assert controller.preflight(tmp_path, 'render') == []
    assert sorted(p.name for p in (tmp_path / 'preview').iterdir()) == ['main.png']
    assert (tmp_path / 'preview/main.png').stat().st_size > 10_000


def test_render_assets_are_copied_and_replayed_without_resolving(tmp_path):
    templates = Path(controller.__file__).parent / 'templates'
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    for name in ('simulation.py', 'look.py', 'spec.json'):
        source = {'simulation.py': 'skeleton.py', 'look.py': 'skeleton_look.py',
                  'spec.json': 'skeleton_spec.json'}[name]
        shutil.copy(templates / source, workspace / name)
    assets = workspace / 'look_assets'
    assets.mkdir()
    colour = assets / 'colour.json'
    colour.write_text('[0.9, 0.1, 0.1]')
    look = workspace / 'look.py'
    look.write_text('import json\nfrom pathlib import Path\n'
                    'WALL_COLOUR = json.loads(Path("look_assets/colour.json").read_text())\n'
                    + look.read_text().replace('(0.85, 0.83, 0.78)', 'WALL_COLOUR'))
    scene = json.loads((workspace / 'spec.json').read_text())
    first = controller.new_iteration(tmp_path / 'run', workspace)
    assert (first / 'look_assets/colour.json').is_file()
    assert controller.execute(first, scene)['phase'] == 'executed'
    colour.write_text('[0.1, 0.1, 0.9]')
    second = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(second, scene, replay_from=first)
    assert result['phase'] == 'executed' and result['replayed'] == first.name
    assert json.loads((first / 'look_assets/colour.json').read_text()) == [0.9, 0.1, 0.1]
    assert json.loads((second / 'look_assets/colour.json').read_text()) == [0.1, 0.1, 0.9]
    script = workspace / 'simulation.py'
    script.write_text(script.read_text() + '\n# changed motion input\n')
    third = controller.new_iteration(tmp_path / 'run', workspace)
    with pytest.raises(controller.ControllerError, match='different motion inputs'):
        controller.execute(third, scene, replay_from=first)


def test_check_covers_the_whole_motion_once_a_launch_has_solved_it(tmp_path):
    templates = Path(controller.__file__).parent / 'templates'
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    for source, name in (('skeleton.py', 'simulation.py'), ('skeleton_look.py', 'look.py'),
                         ('skeleton_spec.json', 'spec.json')):
        shutil.copy(templates / source, workspace / name)
    scene = json.loads((workspace / 'spec.json').read_text())
    solved = controller.new_iteration(tmp_path / 'run', workspace)
    assert controller.execute(solved, scene)['phase'] == 'executed'
    # A camera that loses the ball halfway: the first steps look fine, the whole motion does not.
    look = workspace / 'look.py'
    framed = 'path_box = (-0.9, -0.1, 0.7), (0.2, 0.1, 0.9)'
    assert framed in look.read_text()
    look.write_text(look.read_text().replace(framed, 'path_box = (-0.9, -0.05, 0.7), (-0.8, 0.05, 0.9)'))
    assert controller.preflight(workspace, 'render') == []
    found = controller.preflight(workspace, 'render', tmp_path / 'run')
    # The coverage check and the graded frames' check both see the ball leave the picture.
    assert [f['check'] for f in found] == ['camera_coverage', 'graded_frames'] and 'out of frame' in found[0]['detail']
    assert 'out of frame' in found[1]['detail']
    assert (workspace / 'preview/main.png').is_file()
    replayed = controller.new_iteration(tmp_path / 'run', workspace)
    assert controller.execute(replayed, scene)['replayed'] == 'iteration_000'


# One free box and one helper; `{loop}` is what the script does before each step.
DRIVEN_SCRIPT = '''
import pychrono as chrono
import pipeline_runtime as rec
system = chrono.ChSystemNSC()
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, 0))
box = chrono.ChBodyEasyBox(1, 1, 1, 1000, True, False)
box.SetName("box")
box.SetPos(chrono.ChVector3d(0, 0, 1))            # placing a body before the solve is fine
box.SetPosDt(chrono.ChVector3d(1, 0, 0))
system.Add(box)
rig = chrono.ChBody()
rig.SetName("_rig")
rig.SetFixed(True)
system.Add(rig)
push = box.AddAccumulator()
for _ in range(10):
    rig.SetPos(box.GetPos())                      # a display helper may be placed each step
    {loop}
    system.DoStepDynamics(0.01)
rec.physics_ready()
'''
MOVING = dict(SCENE, entities=[{'name': 'box', 'body': 'box', 'size': [1, 1, 1], 'moves': True}])


def launched(tmp_path, workspace, loop):
    (workspace / 'simulation.py').write_text(DRIVEN_SCRIPT.replace('{loop}', loop))
    (workspace / 'spec.json').write_text(json.dumps(MOVING))
    it = controller.new_iteration(tmp_path / 'run', workspace)
    return it, controller.execute(it, MOVING)


def test_body_placed_by_the_script_during_the_solve_is_rejected(tmp_path, workspace):
    _, result = launched(tmp_path, workspace, 'box.SetPos(chrono.ChVector3d(system.GetChTime(), 0, 1))')
    assert result['phase'] == 'rejected_by_checks'
    placed = [f for f in result['checks'] if f['check'] == 'scripted_motion']
    assert [f['target'] for f in placed] == ['box'] and 'set directly 9 time(s)' in placed[0]['detail']


def test_solved_motion_passes_and_what_the_script_drives_is_reported(tmp_path, workspace):
    from infra import checks, models
    it, result = launched(tmp_path, workspace,
                          'box.EmptyAccumulator(push); '
                          'box.AccumulateForce(push, chrono.ChVector3d(5, 0, 0), box.GetPos(), False)')
    assert result['phase'] == 'executed' and checks.defects(result['checks']) == []
    assert 'box (force or torque applied 9 times)' in models.numeric_summary(it, MOVING, result)


VEHICLE_SCRIPT = '''
import pychrono as chrono
import pychrono.vehicle as veh
import pipeline_runtime as rec
veh.SetVehicleDataPath(chrono.GetChronoDataPath() + "vehicle/")
car = veh.BMW_E90()
car.SetContactMethod(chrono.ChContactMethod_NSC)
car.SetChassisFixed(False)
car.SetInitPosition(chrono.ChCoordsysd(chrono.ChVector3d(0, 0, 0.5), chrono.QUNIT))
car.SetInitFwdVel(5.0)
car.SetTireStepSize(2e-3)
car.Initialize()
car.GetChassisBody().SetName("car")
terrain = veh.RigidTerrain(car.GetSystem())
terrain.AddPatch(chrono.ChContactMaterialNSC(), chrono.CSYSNORM, 200, 200)
terrain.Initialize()
inputs = veh.DriverInputs()
time = 0.0
while time < 0.5:
    terrain.Synchronize(time)
    car.Synchronize(time, inputs, terrain)
    terrain.Advance(2e-3)
    car.Advance(2e-3)             # the vehicle steps the system it owns
    time += 2e-3
rec.physics_ready()
'''
DRIVING = {'duration': 0.5, 'time_step': 2e-3, 'up': 'z', 'cameras': [],
           'entities': [{'name': 'car', 'body': 'car', 'size': [4.6, 1.8, 1.4], 'moves': True}]}


def test_vehicle_that_steps_its_own_system_is_recorded(tmp_path, workspace):
    from infra import checks
    (workspace / 'simulation.py').write_text(VEHICLE_SCRIPT)
    (workspace / 'spec.json').write_text(json.dumps(DRIVING))
    it = controller.new_iteration(tmp_path / 'run', workspace)
    result = controller.execute(it, DRIVING)
    tm = checks.Telemetry(it / 'telemetry.npz')
    travelled = tm.body('car')[-1, 0] - tm.body('car')[0, 0]
    assert result['phase'] == 'executed' and len(tm.times) > 40 and 1.5 < travelled < 3.5
    assert tm.placed == {}                         # the car is driven, not placed


def test_check_leaves_the_first_frame_and_says_which_files_it_shows(tmp_path):
    templates = Path(controller.__file__).parent / 'templates'
    for source, name in (('skeleton.py', 'simulation.py'), ('skeleton_look.py', 'look.py'),
                         ('skeleton_spec.json', 'spec.json')):
        shutil.copy(templates / source, tmp_path / name)
    assert controller.preflight(tmp_path, 'render') == []
    assert (tmp_path / 'preview/main.png').is_file() and not list(tmp_path.glob('iteration_*'))
    shown = controller.pictured(tmp_path)
    (tmp_path / 'notes.txt').write_text('not drawn')                   # a file the frame does not use
    assert controller.pictured(tmp_path) == shown
    (tmp_path / 'look.py').write_text((tmp_path / 'look.py').read_text() + '\n# lighter\n')
    assert controller.pictured(tmp_path) != shown


def test_reference_car_follows_its_road_under_feedback(tmp_path, monkeypatch):
    """The vehicle skill's starting script stays valid: it runs, and the car keeps to its route."""
    from infra import checks, models
    monkeypatch.setattr(controller.runtime, 'output_profile', lambda: 'physics')
    reference = ROOT / 'skills/feature/vehicle/driver/reference'
    shutil.copy(reference / 'follow_road.py', tmp_path / 'simulation.py')
    shutil.copy(reference / 'follow_road_spec.json', tmp_path / 'spec.json')
    scene = json.loads((tmp_path / 'spec.json').read_text())
    it = controller.new_iteration(tmp_path / 'run', tmp_path)
    result = controller.execute(it, scene)
    assert result['phase'] == 'executed' and checks.defects(result['checks']) == []
    assert 'stays on its route' in next(f['detail'] for f in result['checks'] if f['check'] == 'route')
    summary = models.numeric_summary(it, scene, result)
    assert '| off route (m) | side slip (deg) |' in summary and 'Largest side slip' in summary


def test_check_command_works_in_the_workspace_the_builder_gets(tmp_path, monkeypatch):
    """Run `./check` exactly as the builder does; there is no command that solves in full."""
    import subprocess
    from infra import models
    monkeypatch.setattr(models.runtime, 'output_profile', lambda: 'render')
    templates = Path(controller.__file__).parent / 'templates'
    workspace = models.make_workspace(tmp_path / 'ws', 'render')
    for source, name in (('skeleton.py', 'simulation.py'), ('skeleton_look.py', 'look.py'),
                         ('skeleton_spec.json', 'spec.json')):
        shutil.copy(templates / source, workspace / name)
    done = subprocess.run(['./check'], cwd=workspace, capture_output=True, text=True,
                          env=controller.runtime.worker_env())
    assert done.returncode == 0, done.stderr[-800:]
    assert 'preview/main.png (read it now)' in done.stdout and 'check passed' in done.stdout
    (workspace / controller.CHECKS_LEFT).write_text('1')
    once = subprocess.run(['./check'], cwd=workspace, capture_output=True, text=True,
                          env=controller.runtime.worker_env())
    assert once.returncode == 0 and './check runs left before the next launch: 0' in once.stdout
    refused = subprocess.run(['./check'], cwd=workspace, capture_output=True, text=True,
                             env=controller.runtime.worker_env())
    assert refused.returncode == 1 and 'no ./check is left' in refused.stdout
    assert not (workspace / 'trial').exists() and not (workspace / 'sweep').exists()


def test_checks_are_limited_and_a_refused_check_uses_none(tmp_path):
    assert controller.take_check(tmp_path) is None                 # no limit set: run by hand
    (tmp_path / controller.CHECKS_LEFT).write_text('2')
    assert [controller.take_check(tmp_path), controller.take_check(tmp_path)] == [1, 0]
    with pytest.raises(controller.ControllerError, match='no ./check is left'):
        controller.take_check(tmp_path)
    assert (tmp_path / controller.CHECKS_LEFT).read_text() == '0'


def test_vehicle_script_needs_a_route_before_it_is_launched(tmp_path):
    reference = ROOT / 'skills/feature/vehicle/driver/reference'
    shutil.copy(reference / 'follow_road.py', tmp_path / 'simulation.py')
    scene = json.loads((reference / 'follow_road_spec.json').read_text())
    del scene['entities'][0]['route']
    (tmp_path / 'spec.json').write_text(json.dumps(scene))
    found = controller.preflight(tmp_path, 'physics')
    assert [f['check'] for f in found] == ['spec'] and 'no entity has a `route`' in found[0]['detail']


def test_a_solve_bound_for_blender_exports_its_bodies_and_its_light(tmp_path, monkeypatch):
    """With Blender configured the worker writes Chrono's own Blender export instead of native
    frames, and beside it what `look.py` told the Chrono camera about light and background."""
    import numpy as np
    templates = Path(controller.__file__).parent / 'templates'
    for source, name in (('skeleton.py', 'simulation.py'), ('skeleton_look.py', 'look.py'),
                         ('skeleton_spec.json', 'spec.json')):
        shutil.copy(templates / source, tmp_path / name)
    monkeypatch.setattr(controller.runtime, 'blender', lambda: '/opt/blender')    # the worker needs none
    monkeypatch.setattr(controller.runtime, 'output_profile', lambda: 'render')
    assert not controller.run_worker(tmp_path)['exit_code'], (tmp_path / 'run.log').read_text()[-2000:]
    kept = json.loads((tmp_path / 'blender_export/scene.json').read_text())
    lamp = kept['lights'][0]
    assert (lamp['kind'], lamp['at'], lamp['range'], lamp['fades']) == ('point', [-1.5, -2.5, 3.5], 30, False)
    assert kept['ambient'] == pytest.approx([0.35] * 3) and kept['liquids'] == []
    assert any(path.endswith('floor.png') and tiles == [6, 6] for path, tiles in kept['tiles'].items())
    with np.load(tmp_path / 'poses.npz') as poses:
        frames = len(poses['times'])
    assert (tmp_path / 'blender_export/exported.assets.py').is_file()
    assert len(list((tmp_path / 'blender_export/output').glob('state*.py'))) == frames > 1
    assert not list(tmp_path.glob('cam/*/*.png'))


def test_the_shell_plank_reference_runs_and_its_panels_follow_the_bending_shell(tmp_path):
    """`rec.shell` shows an FEA shell: its panels are bodies that the capture moves with the solve."""
    import numpy as np
    reference = Path(controller.ROOT) / 'skills/feature/fea/reference/shell_plank.py'
    script = reference.read_text().replace('duration = 1.0 ', 'duration = 0.4 ')
    assert 'duration = 0.4 ' in script
    (tmp_path / 'simulation.py').write_text(script)
    (tmp_path / 'look.py').write_text(
        'import pychrono as chrono\nimport pychrono.sensor as sens\nimport pipeline_runtime as rec\n\n\n'
        'def dress(system):\n'
        '    manager = sens.ChSensorManager(system)\n'
        "    rec.camera(manager, system.SearchBody('floor'), 'main',\n"
        '               rec.view((-1, -0.3, 0.1), (1, 0.3, 1.3), (0.3, -1, 0.4)), fps=24)\n'
        '    return rec.gate_manager(manager, system=system, fps=24, defer=True).Update\n')
    (tmp_path / 'spec.json').write_text(json.dumps({'duration': 0.4, 'cameras': [{'name': 'main'}]}))
    done = controller.run_worker(tmp_path, '--preview', '--no-frame')
    assert not done['exit_code'], done['error'][-2000:]
    with np.load(tmp_path / 'poses.npz') as poses:
        panels = [k for k, key in enumerate(poses['keys'].tolist()) if key.startswith('_plank#')]
        heights = poses['frames'][:, panels, 2]
    assert len(panels) == 32 * 4
    assert np.ptp(heights[0]) < 1e-6 and heights[0].min() - heights.min() > 0.05     # flat, then bent


CRASH_LOOK = (
    'import pychrono as chrono\nimport pychrono.sensor as sens\nimport pipeline_runtime as rec\n\n\n'
    'def dress(system):\n'
    '    manager = sens.ChSensorManager(system)\n'
    '    manager.scene.SetAmbientLight(chrono.ChVector3f(AMBIENT, AMBIENT, AMBIENT))\n'
    "    rec.camera(manager, system.SearchBody('barrier'), 'main',\n"
    '               rec.look_at((-2.6, -3.6, 1.5), (-1.0, 0, 0.6)), fps=10, size=(320, 180))\n'
    '    return rec.gate_manager(manager, system=system, fps=10, defer=True).Update\n')


def crash(directory, ambient=0.5):
    """The crush-zone reference as a workspace, cut to the second around the impact."""
    reference = Path(controller.ROOT) / 'skills/feature/fea/reference/crush_zone.py'
    script = reference.read_text().replace('duration = 2.0 ', 'duration = 1.2 ')
    assert 'duration = 1.2 ' in script
    directory.mkdir(exist_ok=True)
    (directory / 'simulation.py').write_text(script)
    (directory / 'look.py').write_text(CRASH_LOOK.replace('AMBIENT', str(ambient)))
    (directory / 'spec.json').write_text(json.dumps(
        {'duration': 1.2, 'time_step': 5e-4, 'up': 'z', 'entities': [],
         'cameras': [{'name': 'main', 'must_see': []}]}))
    return directory


def test_the_crush_zone_reference_stops_the_car_and_records_the_crush_for_the_picture(tmp_path):
    """`rec.crumple` keeps, frame by frame, the length the script's crush zone has lost."""
    import numpy as np
    done = controller.run_worker(crash(tmp_path), '--preview', '--no-frame')
    assert not done['exit_code'], done['error'][-2000:]
    with np.load(tmp_path / 'poses.npz') as poses:
        crushed = poses['crumple_car']
        assert len(crushed) == len(poses['times'])
    assert crushed[0] == 0 and 0.3 < crushed[-1] < 0.5 and crushed[-1] <= crushed.max() < crushed[-1] + 0.02
    rows = np.loadtxt(tmp_path / 'data/crash.csv', delimiter=',', skiprows=1)
    speed, folded = rows[:, 1], rows[-1, 3]
    assert speed[0] == pytest.approx(8.0, abs=0.1) and -1.0 < speed[-1] < 0       # stopped, a small rebound
    absorbed = 1.0e5 * folded + 0.5 * 1.2e5 * folded ** 2                          # yield force, hardening
    moving = 0.5 * (1550 + 4 * 20) + 4 * 0.5 * 1.2 / 0.338 ** 2                    # car, wheels, their spin
    assert absorbed == pytest.approx(moving * (8.0 ** 2 - speed[-1] ** 2), rel=0.03)


FOLLOWED = '''
import pychrono as chrono
import look
import pipeline_runtime as rec
system = chrono.ChSystemNSC()
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, 0))
dart = chrono.ChBodyEasyBox(0.2, 0.1, 0.05, 100, True, False)
dart.SetName('dart')
dart.SetPosDt(chrono.ChVector3d(5, 0, 0))
system.Add(dart)
each = look.dress(system)
while system.GetChTime() < 0.5 - 1e-9:
    each()
    system.DoStepDynamics(0.001)
rec.physics_ready()
rec.first_frame_done()
'''
FOLLOWING = '''
import pychrono as chrono
import pychrono.sensor as sens
import pipeline_runtime as rec


def dress(system):
    manager = sens.ChSensorManager(system)
    carrier, dart = rec.rig(system), system.SearchBody('dart')
    rec.camera(manager, carrier, 'main', rec.look_at((0, -DISTANCE, 0), (0, 0, 0)), fps=24)
    update = rec.gate_manager(manager, system=system, fps=24, defer=True).Update

    def each():
        carrier.SetPos(dart.GetPos())
        update()
    return each
'''


def test_a_camera_that_follows_a_body_is_where_the_body_is_in_every_frame(tmp_path):
    """The picture's camera is read when the bodies of a frame are, in a solve and in a replay:
    a camera 4 cm of flight late makes a small subject jump in the frame."""
    import numpy as np
    scene = {'duration': 0.5, 'time_step': 0.001, 'up': 'z', 'entities': [],
             'cameras': [{'name': 'main', 'must_see': []}]}
    runs = []
    for name, distance in (('solved', 2.0), ('replayed', 3.0)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'simulation.py').write_text(FOLLOWED)
        (folder / 'look.py').write_text(FOLLOWING.replace('DISTANCE', str(distance)))
        (folder / 'spec.json').write_text(json.dumps(scene))
        how = ('--replay', str(runs[0])) if runs else ()
        done = controller.run_worker(folder, *how, '--preview', '--no-frame')
        assert not done['exit_code'], done['error'][-2000:]
        with np.load(folder / 'poses.npz') as poses:
            dart = poses['frames'][:, poses['keys'].tolist().index('dart#0'), :3]
            assert poses['camera_names'].tolist() == ['main']
            camera = poses['cameras'][:, 0, :3]
        assert len(dart) == 12 and dart[-1, 0] > 2.0
        np.testing.assert_allclose(camera - dart, [[0, -distance, 0]] * len(dart), atol=1e-4)
        runs.append(folder)


def test_a_long_output_keeps_its_first_and_last_part(tmp_path):
    proc = subprocess.Popen([sys.executable, '-c', 'import sys\nfor k in range(20000): print(f"line {k:05d}")'],
                            stdout=subprocess.PIPE)
    controller.keep_ends(proc.stdout, tmp_path / 'run.log', limit=20000)
    proc.wait()
    text = (tmp_path / 'run.log').read_text()
    assert text.startswith('line 00000') and text.rstrip().endswith('line 19999')
    assert 'bytes of output left out' in text and len(text) < 20200
    short = subprocess.Popen([sys.executable, '-c', 'print("ok")'], stdout=subprocess.PIPE)
    controller.keep_ends(short.stdout, tmp_path / 'short.log', limit=20000)
    short.wait()
    assert (tmp_path / 'short.log').read_text() == 'ok\n'


def test_the_py_command_looks_names_up_and_runs_no_statements(tmp_path):
    from infra import models
    workspace = models.make_workspace(tmp_path / 'ws', 'physics')
    looked = subprocess.run([str(workspace / 'py'), 'dir(chrono.ChBodyEasyBox)'], capture_output=True, text=True)
    assert looked.returncode == 0 and 'SetFixed' in looked.stdout
    refused = subprocess.run([str(workspace / 'py'), 'import os'], capture_output=True, text=True)
    assert refused.returncode == 2 and 'one expression' in refused.stdout


def test_a_urdf_robot_must_say_when_it_stands(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, 'smoke_run', lambda *a, **k: [])
    (tmp_path / 'simulation.py').write_text('import pychrono.parsers as parsers\nparsers.ChParserURDF("a.urdf")\n')
    ground = {'name': 'ground', 'body': 'ground', 'size': [9, 9, 1], 'moves': False}
    trunk = {'name': 'robot', 'body': 'trunk', 'size': [0.2, 0.2, 0.3], 'moves': True}
    scene = {'duration': 5.0, 'time_step': 1e-3, 'entities': [ground, trunk], 'cameras': []}
    (tmp_path / 'spec.json').write_text(json.dumps(scene))
    assert '`stands`' in str(controller.preflight(tmp_path, 'physics'))
    for windows in ([{'from': 0, 'to': 5}], []):
        trunk['stands'] = {'on': 'ground', 'windows': windows}
        (tmp_path / 'spec.json').write_text(json.dumps(scene))
        assert controller.preflight(tmp_path, 'physics') == []
