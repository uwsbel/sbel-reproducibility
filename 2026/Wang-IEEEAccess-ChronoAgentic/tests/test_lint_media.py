import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from infra import media

pychrono = pytest.importorskip('pychrono')
from infra import checks  # noqa: E402


def test_lint_reports_invented_names_with_suggestions():
    source = ('import pychrono as chrono\nimport pychrono.sensor as sens\n'
              'b = chrono.ChBodyEasySpher(1, 1)\nc = sens.ChCameraSensor\nv = chrono.ChVector3d(0, 0, 0)\n')
    problems = checks.lint_source(source)
    assert len(problems) == 1
    assert 'ChBodyEasySpher does not exist' in problems[0] and 'ChBodyEasySphere' in problems[0]


def test_lint_reports_syntax_errors():
    assert 'syntax error at line 1' in checks.lint_source('def broken(:\n')[0]


def test_lint_ignores_non_pychrono_attributes():
    assert checks.lint_source('import math\nimport pychrono as chrono\nx = math.not_a_name\n') == []


def make_frames(directory, count=12, size=(64, 48)):
    from PIL import Image
    directory.mkdir(parents=True)
    for k in range(count):
        image = Image.new('RGB', size, (20 * k % 255, 40, 90))
        image.save(directory / f'frame_{k}.png')
    (directory / media.CAPTURE_FPS_MARKER).write_text('12.0\n')


def test_frames_are_encoded_in_numeric_order(tmp_path):
    frames = tmp_path / 'it' / 'cam' / 'main'
    make_frames(frames)
    # frame_10 sorts before frame_2 as text; the numeric order must win.
    assert [p.split('_')[-1] for p in media.ordered_pngs(frames)][:3] == ['0.png', '1.png', '2.png']
    made = media.assemble_videos(tmp_path / 'it')
    assert made == {'videos': ['cam/sensor_main.mp4'], 'first_frames': ['cam/first_frame_main.png']}
    facts = media.probe(tmp_path / 'it/cam/sensor_main.mp4')
    assert facts['frames'] == 12 and abs(facts['fps'] - 12) < 1e-6
    assert not frames.exists()


def test_a_scene_filmed_over_hours_plays_as_a_time_lapse(tmp_path):
    frames = tmp_path / 'it' / 'cam' / 'main'
    make_frames(frames, count=24)
    (frames / media.CAPTURE_FPS_MARKER).write_text('0.016\n')      # one frame every 62.5 simulated seconds
    media.assemble_videos(tmp_path / 'it')
    facts = media.probe(tmp_path / 'it/cam/sensor_main.mp4')
    assert abs(facts['playback_fps'] - 12) < 1e-6 and abs(facts['fps'] - 0.016) < 1e-9
    assert media.grab(tmp_path / 'it/cam/sensor_main.mp4', [62.5 * 10])[1] == [10]   # simulated time finds its frame


def test_still_only_camera_keeps_first_frame_without_video(tmp_path):
    frames = tmp_path / 'it' / 'cam' / 'top'
    make_frames(frames, count=2)
    (frames / media.STILL_ONLY_MARKER).write_text('first_frame_still\n')
    made = media.assemble_videos(tmp_path / 'it')
    assert made == {'videos': [], 'first_frames': ['cam/first_frame_top.png']}


def test_key_frames_hit_event_times(tmp_path):
    frames = tmp_path / 'it' / 'cam' / 'main'
    make_frames(frames, count=24)
    media.assemble_videos(tmp_path / 'it')
    times = media.pick_times([0.0, 0.7, 2.0], 2.0, count=6)
    assert {0.0, 0.7, 2.0} <= set(times) and len(times) == 6
    sheet = media.contact_sheet(tmp_path / 'it/cam/sensor_main.mp4', times, tmp_path / 'sheet.png')
    assert sheet['frames'][0] == 0 and sheet['frames'][-1] == 23
    assert (tmp_path / 'sheet.png').stat().st_size > 0


def test_the_viewer_frames_are_those_a_grader_samples_and_a_flat_one_is_a_defect(tmp_path):
    """A grader takes frames floor(i*N/8) of the delivered video, whatever happens when; the
    first camera of the spec is the delivered picture. A frame of one bright colour is broken."""
    from PIL import Image
    frames = tmp_path / 'it' / 'cam' / 'main'
    make_frames(frames, count=20, size=(160, 90))
    noise = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    for k in range(20):                                     # a picture with detail, except frame 10
        picture = Image.new('RGB', (160, 90), (230, 230, 0)) if k == 10 else Image.fromarray(noise)
        picture.save(frames / f'frame_{k}.png')
    media.assemble_videos(tmp_path / 'it')
    scene = {'cameras': [{'name': 'main', 'must_see': []}, {'name': 'side', 'must_see': []}]}
    sheet, found = media.viewer_frames(tmp_path / 'it', scene, tmp_path / 'it' / 'evidence')
    assert sheet['frames'] == [i * 20 // 8 for i in range(8)] == [0, 2, 5, 7, 10, 12, 15, 17]
    assert sheet['video'] == 'cam/sensor_main.mp4' and (tmp_path / 'it/evidence/viewer_main.png').is_file()
    assert [(f['check'], f['status']) for f in found] == [('picture', 'defect')]
    assert 'frame 10 ' in found[0]['detail'] and 'one flat colour' in found[0]['detail']


def test_each_stage_is_sheeted_at_its_start_middle_end_and_graded_frames(tmp_path):
    """20 frames at 12 fps: the graded frames are 0, 2, 5, 7, 10, 12, 15, 17."""
    make_frames(tmp_path / 'it' / 'cam' / 'main', count=20, size=(160, 90))
    media.assemble_videos(tmp_path / 'it')
    scene = {'cameras': [{'name': 'main'}],
             'process': [{'show': 'drops', 'from': 0.0, 'to': 0.5}, {'show': 'bounces', 'from': 0.5, 'to': 1.0},
                         {'show': 'blink', 'from': 0.3, 'to': 0.32}]}
    sheets = media.process_frames(tmp_path / 'it', scene, tmp_path / 'it' / 'evidence')
    assert [s['show'] for s in sheets] == ['drops', 'bounces', 'blink']
    assert sheets[0]['frames'] == [0, 2, 3, 5, 6] and sheets[0]['graded'] == [0, 2, 5]
    assert sheets[1]['graded'] == [7, 10, 12] and sheets[1]['frames'][-1] == 12
    assert sheets[2]['graded'] == []                     # between two graded frames: the check says so
    assert (tmp_path / 'it/evidence/process_1.png').is_file()


def test_a_dark_scene_is_not_a_flat_frame(tmp_path):
    frames = tmp_path / 'it' / 'cam' / 'main'
    make_frames(frames, count=8)
    from PIL import Image
    for k in range(8):
        Image.new('RGB', (64, 48), (13, 13, 14)).save(frames / f'frame_{k}.png')   # a dark room, as delivered
    media.assemble_videos(tmp_path / 'it')
    _, found = media.viewer_frames(tmp_path / 'it', {'cameras': [{'name': 'main'}]}, tmp_path / 'ev')
    assert found == []


def test_cameras_are_combined_with_the_first_as_the_main_picture(tmp_path):
    for name in ('main', 'detail'):
        make_frames(tmp_path / 'it' / 'cam' / name)
    media.assemble_videos(tmp_path / 'it')
    assert media.combine(tmp_path / 'it', ['main']) is None            # one camera needs no combining
    assert media.combine(tmp_path / 'it', ['main', 'detail', 'absent']) == 'video.mp4'
    facts = media.probe(tmp_path / 'it/video.mp4')
    assert (facts['width'], facts['height'], facts['frames']) == (64, 48, 12)


def test_the_viewer_sees_the_insets_of_the_delivered_video(tmp_path):
    for name, size in (('main', (192, 108)), ('detail', (192, 108))):
        make_frames(tmp_path / 'it' / 'cam' / name, count=16, size=size)
    media.assemble_videos(tmp_path / 'it')
    scene = {'cameras': [{'name': 'main'}, {'name': 'detail'}],
             'process': [{'show': 'drops', 'from': 0.0, 'to': 1.0}]}
    sheet, _ = media.viewer_frames(tmp_path / 'it', scene, tmp_path / 'it' / 'evidence')
    assert sheet['video'] == 'video.mp4' and sheet['frames'] == list(range(0, 16, 2))
    assert media.process_frames(tmp_path / 'it', scene, tmp_path / 'it' / 'evidence')[0]['graded']


def test_closeup_comes_with_what_the_frame_measures(tmp_path, write_telemetry):
    from conftest import body_track, camera_track
    from PIL import Image
    times = np.linspace(0, 1, 13)
    frames = tmp_path / 'cam' / 'main'
    frames.mkdir(parents=True)
    for k in range(12):                                # a white frame with a dark subject in the middle
        image = Image.new('RGB', (320, 180), 'white')
        image.paste((30, 30, 30), (140, 70, 180, 110))
        image.save(frames / f'frame_{k}.png')
    (frames / media.CAPTURE_FPS_MARKER).write_text('12.0\n')
    media.assemble_videos(tmp_path)
    path = write_telemetry(times, {'ball': body_track(times, (0, 0, 0.5), size=(0.3, 0.3, 0.3))},
                           {'main': camera_track(times, (0, -3, 0.5), (0, 0, 0.5))})
    scene = {'duration': 1.0, 'entities': [{'name': 'ball', 'body': 'ball', 'size': [0.3] * 3}],
             'cameras': [{'name': 'main', 'must_see': [{'entity': 'ball'}]}]}
    crops, measured = media.closeups(tmp_path, checks.Telemetry(path), scene, tmp_path)
    assert Path(crops[0]).name == 'closeup_main_ball.png'
    assert measured['exposure']['main']['blown_out'] > 0.9 and measured['exposure']['main']['black'] == 0
    assert measured['contrast'][0]['entity'] == 'ball' and measured['contrast'][0]['contrast'] > 0.5


def test_pick_times_spreads_fill_frames():
    times = media.pick_times([0.0, 10.0], 10.0, count=8)
    assert len(times) == 8 and min(np.diff(times)) > 0.5


def test_ffprobe_available():
    assert subprocess.run([media._ffmpeg('ffprobe'), '-version'], capture_output=True).returncode == 0


def test_setup_check_commands(tmp_path):
    """The user-run setup check calls media.py as a script on a scratch directory."""
    script = str(Path(media.__file__))
    make_frames(tmp_path / 'cam' / 'main', count=3)
    (tmp_path / 'simulation_data.csv').write_text('time,z\n0,0\n0.1,-0.05\n0.2,-0.2\n')
    subprocess.run([sys.executable, script, str(tmp_path)], check=True, cwd='/')
    assert (tmp_path / 'cam/sensor_main.mp4').stat().st_size
    assert (tmp_path / 'cam/first_frame_main.png').is_file()
    assert not (tmp_path / 'cam/main').exists()
    subprocess.run([sys.executable, script, str(tmp_path), '--plots-only'], check=True, cwd='/')
    assert (tmp_path / 'plots/overview.png').stat().st_size


def test_telemetry_plot_draws_the_path_from_above_with_heading_only_for_upright_bodies(tmp_path, monkeypatch):
    from types import SimpleNamespace
    times = np.linspace(0, 4, 201)
    angle = np.pi / 2 * times / 4                                   # a quarter circle of radius 10
    rows = np.zeros((len(times), 13))
    rows[:, 0], rows[:, 1], rows[:, 2] = 10 * np.sin(angle), 10 * (1 - np.cos(angle)), 0.5
    rows[:, 3], rows[:, 6] = np.cos(angle / 2), np.sin(angle / 2)   # yaw only: it stays upright
    rows[:, 7], rows[:, 8] = np.gradient(rows[:, 0], times), np.gradient(rows[:, 1], times)
    tumbling = rows.copy()
    tumbling[:, 3:7] = np.stack([np.cos(3 * angle), np.sin(3 * angle), 0 * angle, 0 * angle], axis=1)
    scene = {'up': 'z', 'entities': [
        {'name': 'car', 'body': 'car', 'moves': True,
         'route': {'points': rows[::20, :3].tolist(), 'width': 2.0}},
        {'name': 'ball', 'body': 'ball', 'moves': True}]}
    telemetry = SimpleNamespace(times=times, body={'car': rows, 'ball': tumbling}.get)
    arrows = []
    import matplotlib.axes
    drawn = matplotlib.axes.Axes.quiver
    monkeypatch.setattr(matplotlib.axes.Axes, 'quiver',
                        lambda self, *a, **k: arrows.append(a) or drawn(self, *a, **k))
    output = media.telemetry_plot(telemetry, scene, tmp_path / 'telemetry.png')
    assert Path(output).stat().st_size > 10000
    assert len(arrows) == 1                                          # the car, not the tumbling ball
    x, y, u, v = arrows[0]
    assert np.allclose(np.hypot(u, v), 1) and np.allclose(u[0], 1) and np.allclose(v[-1], 1, atol=1e-6)
