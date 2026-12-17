"""Regression checks for solver-to-renderer handoff."""
import json
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from infra import controller, media, runtime, spec
from infra.sim.fluid_cache import PARTICLES, ParticleTrack, save_particles


def test_full_particle_cache_excludes_boundary_markers(tmp_path, monkeypatch):
    class Fluid:
        def GetParticleVelocitiesNumpy(self):
            return values + 10

        def GetInitialSpacing(self):
            return 0.01

        def GetComputationalDomain(self):
            return SimpleNamespace(min=SimpleNamespace(x=-1, y=-2, z=-3), max=SimpleNamespace(x=1, y=2, z=3))

    monkeypatch.chdir(tmp_path)
    values = np.arange(12, dtype=float).reshape(4, 3)
    track = ParticleTrack(Fluid(), 3)
    track.capture(values)
    values += 1
    track.capture(values)
    save_particles({'water': track}, [0., 0.05])
    with np.load(PARTICLES) as archive:
        actual = archive['positions_water']
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, [values[:3] - 1, values[:3]])
        np.testing.assert_array_equal(archive['velocities_water'], actual + 10)
        np.testing.assert_array_equal(archive['times'], [0., 0.05])
        assert archive['spacing_water'] == 0.01
        np.testing.assert_array_equal(archive['domain_water'], [[-1, -2, -3], [1, 2, 3]])


def test_blender_failure_leaves_solver_cache_for_replay(tmp_path, monkeypatch):
    ws = tmp_path / 'workspace'
    ws.mkdir()
    scene = {'duration': .1, 'time_step': .01, 'up': 'z', 'entities': [], 'cameras': []}
    (ws / 'simulation.py').write_text('pass')
    (ws / 'look.py').write_text('lamp = 9000')
    (ws / 'spec.json').write_text(json.dumps(scene))
    it = controller.new_iteration(tmp_path / 'run', ws)

    def solve(directory, *args):
        np.savez(directory / 'poses.npz', times=[0.])
        (directory / 'blender_export').mkdir()
        return {'exit_code': 0}

    def fail(directory):
        assert directory == it
        raise media.MediaError('the picture could not be drawn')

    monkeypatch.setattr(controller, 'run_worker', solve)
    monkeypatch.setattr(controller.checks, 'run_checks', lambda *args: [])
    monkeypatch.setattr(controller, 'render_blender', fail)
    result = controller.execute(it, scene)
    assert result['phase'] == 'crashed' and 'could not be drawn' in result['error']
    (ws / 'look.py').write_text('lamp = 30')               # only the picture is repaired
    assert controller.solved_earlier(it.parent, ws) == it


def skeleton(directory):
    templates = Path(controller.__file__).parent / 'templates'
    directory.mkdir(exist_ok=True)
    for source, name in (('skeleton.py', 'simulation.py'), ('skeleton_look.py', 'look.py'),
                         ('skeleton_spec.json', 'spec.json')):
        shutil.copy(templates / source, directory / name)
    return directory


@pytest.fixture
def blender(monkeypatch):
    if not runtime.blender():
        pytest.skip('Blender is not configured (CHRONO_AGENTIC_BLENDER)')
    monkeypatch.setattr(runtime, 'output_profile', lambda: 'render')


def test_blender_draws_the_skeleton_from_the_solve_and_the_look_file_alone(tmp_path, blender):
    """Nothing is written for Blender: bodies, materials, motion, light and background all come
    from `simulation.py` and `look.py`."""
    it = controller.new_iteration(tmp_path / 'run', skeleton(tmp_path / 'workspace'))
    done = controller.execute(it, spec.load(it / 'spec.json'))
    assert done['phase'] == 'executed', done['error']
    states = list((it / 'blender_export/output').glob('state*.py'))
    with np.load(it / 'poses.npz') as poses:
        assert len(states) == len(poses['times']) > 1      # the bodies come from the solve, frame by frame
    assert done['media']['videos'] and not list(it.glob('*scene.py'))


def test_check_draws_the_first_frame_in_blender_and_reports_what_blender_cannot_draw(tmp_path, blender,
                                                                                    monkeypatch):
    skeleton(tmp_path)
    assert controller.preflight(tmp_path, 'render') == []
    assert (tmp_path / 'preview/main.png').stat().st_size > 10_000
    monkeypatch.setattr(runtime, 'blender_importer', lambda: tmp_path / 'no_such_addon.py')
    found = controller.preflight(tmp_path, 'render')
    assert [f['check'] for f in found] == ['blender'] and 'no_such_addon' in found[0]['detail']


CARDS = '''
import pychrono as chrono
import look
import pipeline_runtime as rec
system = chrono.ChSystemNSC()
for name, x in (('light', -0.5), ('dark', 0.5)):
    card = chrono.ChBodyEasyBox(1.0, 1.0, 0.1, 1000, True, False)
    card.SetName(name)
    card.SetPos(chrono.ChVector3d(x, 0, -0.05))
    card.SetFixed(True)
    system.Add(card)
each = look.dress(system)
while system.GetChTime() < 0.2:
    each()
    system.DoStepDynamics(0.01)
rec.physics_ready()
rec.first_frame_done()
'''
CARD_LOOK = '''
import pychrono as chrono
import pychrono.sensor as sens
import pipeline_runtime as rec


def dress(system):
    for name, grey in (('light', 0.5), ('dark', 0.2)):
        matt = chrono.ChVisualMaterial()
        matt.SetDiffuseColor(chrono.ChColor(grey, grey, grey))
        matt.SetSpecularColor(chrono.ChColor(0, 0, 0))
        matt.SetRoughness(1.0)
        rec.paint(system.SearchBody(name), matt)
    manager = sens.ChSensorManager(system)
    manager.scene.SetAmbientLight(chrono.ChVector3f(*[AMBIENT] * 3))
    LIGHT
    rec.camera(manager, system.SearchBody('light'), 'main', rec.look_at((0.5, 0, 3.0), (0.5, 0.001, 0)),
               fps=10, size=(320, 180))
    return rec.gate_manager(manager, system=system, fps=10, defer=True).Update
'''
WHITE = 'chrono.ChColor(0.8, 0.8, 0.8)'


@pytest.mark.parametrize('ambient, light', [
    (0.4, ''),
    (0.0, f'manager.scene.AddPointLight(chrono.ChVector3f(0, 0, 4), {WHITE}, 30)'),
    (0.0, f'manager.scene.AddPointLight(chrono.ChVector3f(0, 0, 2), {WHITE}, 10, False)'),
    (0.0, f'manager.scene.AddDirectionalLight({WHITE}, 1.5707, 0.0)'),
    (0.0, f'manager.scene.AddSpotLight(chrono.ChVector3f(0, 0, 4), {WHITE}, 30, chrono.ChVector3f(0, 0, -1), '
          '0.4, 0.8)'),
])
def test_a_light_of_the_look_file_is_as_bright_in_blender_as_in_the_chrono_camera(tmp_path, blender,
                                                                                 monkeypatch, ambient, light):
    """Two matt grey cards seen from straight above, lit squarely: the same greys in both pictures."""
    from PIL import Image
    (tmp_path / 'simulation.py').write_text(CARDS)
    (tmp_path / 'look.py').write_text(CARD_LOOK.replace('AMBIENT', str(ambient)).replace('LIGHT', light))
    scene = {'duration': 0.2, 'time_step': 0.01, 'up': 'z', 'entities': [],
             'cameras': [{'name': 'main', 'must_see': []}]}
    (tmp_path / 'spec.json').write_text(json.dumps(scene))
    seen = {}
    for who in ('blender', 'chrono'):
        if who == 'chrono':
            monkeypatch.setattr(runtime, 'blender', lambda: None)
        assert controller.checks.defects(controller.smoke_run(tmp_path, scene)) == []
        picture = Image.open(tmp_path / 'preview/main.png').convert('L')
        seen[who] = [picture.getpixel((x, 90)) for x in (80, 240)]            # the light card, the dark card
    assert seen['chrono'][0] > seen['chrono'][1] > 20
    assert seen['blender'] == pytest.approx(seen['chrono'], abs=12)


def still_water(spacing=0.015, side=40, depth=10):
    """A resting lattice of markers, each a tenth of a micrometre off its place, as a solve leaves it."""
    axes = [spacing * (np.arange(n) - (n - 1) / 2) for n in (side, side)] + [spacing * np.arange(depth)]
    lattice = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    return lattice + np.random.default_rng(0).normal(0, 1e-7, lattice.shape), spacing


def test_still_water_is_flat_whatever_cell_a_marker_falls_in():
    """Markers on a cell edge change cell with any jitter; the surface must not show it."""
    from infra.sim import water_surface
    markers, spacing = still_water()
    grid = water_surface.Grid(markers[None], spacing)
    surface = grid.heights(0)
    assert surface.shape == (40, 40)                       # from the outermost markers to the outermost
    assert np.ptp(surface[2:-2, 2:-2]) < 0.002 * spacing     # the cross was a step of 0.2 to 1.7 spacings
    assert np.ptp(surface) < 0.1 * spacing                 # and no column at a wall or corner drops away
    assert abs(surface.mean() - markers[:, 2].max()) < 0.1 * spacing    # through the top markers


def test_the_surface_follows_a_swell_and_ignores_one_airborne_marker():
    from infra.sim import water_surface
    markers, spacing = still_water()
    raised = markers.copy()
    near = np.hypot(raised[:, 0], raised[:, 1]) < 6 * spacing
    raised[near, 2] *= 1.3                                 # the columns in the middle stand 30% taller
    spray = np.vstack([raised, [[0.2, 0.2, raised[:, 2].max() + 10 * spacing]]])
    grid = water_surface.Grid(np.stack([np.vstack([markers, markers[:1]]), spray]), spacing)
    still, swell = grid.heights(0), grid.heights(1)
    middle = still.shape[0] // 2
    assert 2.0 * spacing < swell[middle, middle] - still[middle, middle] < 3.5 * spacing
    over = np.unravel_index(np.argmin(np.hypot(grid.xs[:, None] - 0.2, grid.ys[None, :] - 0.2)), still.shape)
    assert abs(swell[over] - still[over]) < 0.05 * spacing


def test_liquid_in_the_air_does_not_stand_as_blades_on_the_surface():
    """A crown thrown up over the pond and drops flying over the bank are not the surface under them."""
    from infra.sim import water_surface
    markers, spacing = still_water()
    top = markers[:, 2].max()
    patch = spacing * np.stack(np.meshgrid(np.arange(6), np.arange(6), np.arange(2), indexing='ij'), -1)
    crown = patch.reshape(-1, 3) + [0.1, 0.1, top + 10 * spacing]              # two layers thick, in the air
    drops = np.array([[0.5, 0.0, top + 20 * spacing], [0.5 + 0.4 * spacing, 0.0, top + 20 * spacing]])
    thrown = np.vstack([markers, crown, drops])
    grid = water_surface.Grid(thrown[None], spacing)
    splash = grid.heights(0)
    wet = (np.abs(grid.xs)[:, None] < 0.3) & (np.abs(grid.ys)[None, :] < 0.3)
    assert np.abs(splash[wet] - top).max() < 0.1 * spacing                    # the pond under the crown
    assert splash[~wet].max() < top - 5 * spacing                             # the bank under the drops


def test_a_marker_that_left_the_solved_domain_is_not_drawn():
    """Outside the computational domain a marker stops where it left, for the rest of the run."""
    from infra.sim import water_surface
    markers, spacing = still_water()
    top = markers[:, 2].max()
    stuck = spacing * np.stack(np.meshgrid(np.arange(5), np.arange(5), np.arange(3), indexing='ij'), -1)
    stuck = stuck.reshape(-1, 3) + [0.4, 0.0, top + 12 * spacing]              # hangs there in every frame
    frames = np.stack([np.vstack([markers, stuck])] * 3)
    domain = np.array([[-0.4, -0.4, -0.1], [0.4, 0.4, 1.0]])     # the nearest of them stopped on its face
    assert water_surface.Grid(frames, spacing).heights(2).max() > top + 10 * spacing
    drawn = water_surface.Grid(frames, spacing, domain)
    assert drawn.heights(2).shape == (40, 40) and abs(drawn.heights(2).max() - top) < 0.1 * spacing


def test_water_over_a_sunken_body_is_still_the_surface():
    """A body that came to rest under water leaves no markers below the water above it."""
    from infra.sim import water_surface
    markers, spacing = still_water()
    top = markers[:, 2].max()
    body = (np.abs(markers[:, :2]) < 6 * spacing).all(1) & (markers[:, 2] < top - 2.5 * spacing)
    sunk = markers.copy()
    sunk[body] = markers[0]                                # displaced to one corner: three layers stay above
    grid = water_surface.Grid(np.stack([markers, markers, markers, sunk]), spacing)
    assert np.abs(grid.heights(3)[3:, 3:] - top).max() < 0.1 * spacing        # all but that corner


def test_a_clump_flying_over_the_bank_is_not_drawn_where_it_passes():
    from infra.sim import water_surface
    markers, spacing = still_water()
    top = markers[:, 2].max()
    clump = spacing * np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3)
    flight = [clump + [0.4 + 0.1 * k, 0.0, top + (8 - 3 * k) * spacing] for k in range(3)]
    grid = water_surface.Grid(np.stack([np.vstack([markers, at]) for at in flight]), spacing)
    for index in range(3):
        assert grid.heights(index).max() < top + 0.1 * spacing


def test_a_crushed_zone_loses_its_length_and_its_skin_keeps_its_own():
    """`rec.crumple` in Blender: the struck end moves back by the crush, the body behind the zone
    keeps its shape, and the skin of the zone folds without stretching or shrinking."""
    from infra.sim.crumple import folded
    x = np.linspace(0, 2, 801)
    skin = np.stack([x, np.full_like(x, 0.5), np.zeros_like(x)], 1)        # a strip along the body's side
    other = skin * [1, -1, 1]
    bent = folded(np.concatenate([skin, other]), (1, 0, 0), 1.0, 2.0, 0.4)[:len(x)]
    np.testing.assert_allclose(bent[x <= 1], skin[x <= 1])
    assert bent[-1] == pytest.approx([1.6, 0.5, 0])
    assert np.linalg.norm(np.diff(bent[x >= 1], axis=0), axis=1).sum() == pytest.approx(1.0, abs=0.02)
    assert np.ptp(bent[x >= 1, 1]) > 0.1                                   # folds a camera can see
    np.testing.assert_allclose(folded(skin, (1, 0, 0), 1.0, 2.0, 0.0), skin)
    roof = skin * [1, 0, 0] + [0, 0, 0.5]                                  # with a top: it buckles up
    three = np.concatenate([skin, other, roof])
    flat, peaked = folded(three, (1, 0, 0), 1.0, 2.0, 0.4), folded(three, (1, 0, 0), 1.0, 2.0, 0.4, up=(0, 0, 1))
    assert peaked[2 * len(x):, 2].max() - flat[2 * len(x):, 2].max() > 0.1
    np.testing.assert_allclose(peaked[:len(x)][x <= 1], skin[x <= 1])      # behind the zone: untouched


def test_blender_folds_the_crushed_car_and_a_new_look_keeps_the_solved_crush(tmp_path, blender):
    from tests.test_controller import crash
    first = controller.new_iteration(tmp_path / 'run', crash(tmp_path / 'workspace'))
    done = controller.execute(first, spec.load(first / 'spec.json'))
    assert done['phase'] == 'executed', done['error']
    solved = json.loads((first / 'blender_export/scene.json').read_text())['crumples']
    assert [c['body'] for c in solved] == ['car'] and 0.3 < solved[0]['amounts'][-1] < 0.5
    # The sedan is a model file of twelve parts: it is one object in Blender, not one part and
    # eleven left lying at the origin.
    assert 'use_split_objects=False' in (first / 'blender_export/exported.assets.py').read_text()
    again = controller.new_iteration(tmp_path / 'run', crash(tmp_path / 'workspace', ambient=0.7))
    done = controller.execute(again, spec.load(again / 'spec.json'))
    assert done['phase'] == 'executed' and done['replayed'] == first.name, done['error']
    assert json.loads((again / 'blender_export/scene.json').read_text())['crumples'] == solved


def test_a_line_shape_such_as_a_drivers_path_stays_out_of_every_blender_frame(tmp_path, blender):
    """A path follower draws its path as a yellow line 10 wide; the add-on made that a stroke
    covering the whole frame from the second frame on, while the Chrono camera draws no lines."""
    from infra import media
    line = '''
path = chrono.ChVisualShapeLine()       # on a body of its own that look.py never paints, as a driver adds it
path.SetLineGeometry(chrono.ChLineSegment(chrono.ChVector3d(-2, 0, 0.5), chrono.ChVector3d(2, 0, 0.5)))
path.SetColor(chrono.ChColor(0.8, 0.8, 0))
path.SetThickness(10)
holder = chrono.ChBody()
holder.SetFixed(True)
holder.AddVisualShape(path)
system.Add(holder)
each = look.dress(system)'''
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'simulation.py').write_text(CARDS.replace('\neach = look.dress(system)', line, 1))
    (workspace / 'look.py').write_text(CARD_LOOK.replace('AMBIENT', '0.4').replace('LIGHT', ''))
    scene = {'duration': 0.2, 'time_step': 0.01, 'up': 'z', 'entities': [],
             'cameras': [{'name': 'main', 'must_see': []}]}
    (workspace / 'spec.json').write_text(json.dumps(scene))
    it = controller.new_iteration(tmp_path / 'run', workspace)
    done = controller.execute(it, scene)
    assert done['phase'] == 'executed', done['error']
    images, _, _ = media.grab(it / 'cam/sensor_main.mp4', [0.0, 0.15])
    for image in images:
        red, green, blue = image.convert('RGB').getpixel((80, 90))            # the light grey card
        assert abs(red - blue) < 25 and abs(green - blue) < 25, (red, green, blue)


def test_a_poured_stream_is_drawn_as_one_closed_volume_and_a_stopped_marker_is_not(tmp_path, blender):
    """`rec.fluid(..., surface='volume')`: Blender wraps the markers of a stream and its pool in
    one mesh, and leaves out a marker stopped on the computational domain's face."""
    rng = np.random.default_rng(0)
    stream = np.stack([rng.normal(0, 0.004, 300), rng.normal(0, 0.004, 300), np.linspace(0.05, 0.3, 300)], 1)
    r, a = 0.1 * np.sqrt(rng.random(800)), 2 * np.pi * rng.random(800)
    pool = np.stack([r * np.cos(a), r * np.sin(a), 0.03 * rng.random(800)], 1)
    stopped = [[0.0, 0.0, 0.995]]                       # on the domain's top face
    frame = np.concatenate([stream, pool, stopped])[None].astype(np.float32)
    np.savez(tmp_path / 'fluid_particles.npz', positions_syrup=frame, spacing_syrup=np.float32(0.01),
             domain_syrup=np.array([[-0.5, -0.5, -0.1], [0.5, 0.5, 1.0]], np.float32))
    script = tmp_path / 'volume.py'
    script.write_text(f'''
import bpy, json, sys
sys.path.insert(0, {str(Path(controller.ROOT) / 'infra/sim')!r})
import water_surface
material = bpy.data.materials.new('syrup')
volume = water_surface.Volume('syrup', material)
mesh = volume.object.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
z = [v.co.z for v in mesh.vertices]
json.dump({{'vertices': len(z), 'top': max(z)}}, open('out.json', 'w'))
''')
    subprocess.run([runtime.blender(), '--background', '--factory-startup', '--python-exit-code', '1',
                    '--python', str(script)], cwd=tmp_path, check=True, capture_output=True)
    out = json.loads((tmp_path / 'out.json').read_text())
    assert out['vertices'] > 1000
    assert 0.3 < out['top'] < 0.35                       # the stream's top, not the stopped marker

