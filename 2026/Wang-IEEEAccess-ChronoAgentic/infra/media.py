"""Videos, key frames and the telemetry plot for one finished iteration.

Also a small command for the user-run setup check:
    python infra/media.py DIR               encode DIR/cam/<camera>/ frames
    python infra/media.py DIR --plots-only  plot DIR/simulation_data.csv

- `assemble_videos`: frames in `cam/<camera>/` -> `cam/sensor_<camera>.mp4` at the declared
  capture rate, plus `cam/first_frame_<camera>.png`; raw frames are then removed.
- `key_frames`: a low-resolution contact sheet per video, with frames taken at the
  event times the telemetry identifies (start, impacts, stops, end). The judge sees
  what the numbers cannot show: visibility and appearance.
- `process_frames`: one sheet per stage of the spec's `process`, from the main camera: the
  stage's start, middle and end, and the graded frames inside it, marked as such.
- `viewer_frames`: the main camera as a grader sees the delivered video: eight frames at
  floor(i*N/8), evenly spaced, with no regard to when anything happens; and any of them
  that is one flat colour, which only a broken picture gives.
- `closeups`: each subject cut from a full-resolution frame, so the judge can tell
  whether it is recognisable, with exposure and contrast measured in that frame.
- `combine`: one video with the first camera full-frame and the others inset.
- `telemetry_plot`: position and speed of every moving spec entity over time.
"""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if not __package__:   # run as a script by the setup check
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.checks import box_corners, project  # noqa: E402
from infra.sim.pipeline_runtime import CAPTURE_FPS_MARKER, STILL_ONLY_MARKER  # noqa: E402

DEFAULT_FPS = 30
KEY_FRAMES = 8
TILE_WIDTH = 384
VIEWER_FRAMES = 8         # what PhyWorldBench graders see: frames floor(i*N/8) of the delivered video
STILL_WIDTH = 768         # each of those frames alone, near the size a grader is sent
FLAT_SPREAD = 2.0         # luma standard deviation (0-255) below which a frame is one flat colour
FLAT_BRIGHTER = 40        # a flat frame brighter than this is a covered camera, not a dark room
CLOSEUPS = 4              # close-ups per iteration
CLOSEUP_WIDTH = 512       # small subjects are enlarged to at least this width
CLOSEUP_MARGIN = 0.35     # context around the subject, as a fraction of its larger side


class MediaError(RuntimeError):
    pass


def _ffmpeg(name='ffmpeg'):
    """ffmpeg lives beside the interpreter in the PyChrono environment."""
    found = shutil.which(name, path=f'{Path(sys.executable).parent}{os.pathsep}{os.environ.get("PATH", "")}')
    if not found:
        raise MediaError(f'{name} is not on PATH')
    return found


def ordered_pngs(directory):
    """Frames in numeric order when the numbering is sound, otherwise by capture time."""
    paths = glob.glob(os.path.join(str(directory), '*.png'))

    def index(path):
        match = re.search(r'(\d+)(?=\.png$)', os.path.basename(path))
        return int(match.group(1)) if match else None

    numbers = [index(p) for p in paths]
    if None not in numbers and len(set(numbers)) == len(paths):
        return [p for _, p in sorted(zip(numbers, paths))]
    return sorted(paths, key=lambda p: (os.path.getmtime(p), p))


PLAYBACK_FPS = (12, 60)    # a video plays at the capture rate, held inside this range
CAPTURE_SUFFIX = '.capture_fps'   # beside a video that does not play in real time: its frames per simulated second


def declared_fps(directory):
    """A camera's frames per simulated second."""
    try:
        rate = float((Path(directory) / CAPTURE_FPS_MARKER).read_text().strip())
    except (OSError, ValueError):
        return DEFAULT_FPS
    return rate if rate > 0 else DEFAULT_FPS


def playback_fps(capture):
    """The rate a video plays at: its capture rate, so it runs in real time, but never slower
    than 12 or faster than 60 frames a second. A scene filmed over hours (an orbit at one frame a
    minute) plays as a time-lapse, not as hours of video."""
    return min(max(capture, PLAYBACK_FPS[0]), PLAYBACK_FPS[1])


def encode(frames, output, fps):
    links = tempfile.mkdtemp(prefix='frames_', dir=str(Path(output).parent))
    try:
        for k, frame in enumerate(frames):
            os.symlink(os.path.abspath(frame), os.path.join(links, f'img_{k:06d}.png'))
        command = [_ffmpeg(), '-y', '-v', 'error', '-framerate', str(fps), '-i',
                   os.path.join(links, 'img_%06d.png'), '-pix_fmt', 'yuv420p',
                   '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', str(output)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode or not Path(output).is_file() or not Path(output).stat().st_size:
            raise MediaError(f'video assembly failed: {(done.stderr or "no output")[-800:]}')
    finally:
        shutil.rmtree(links, ignore_errors=True)


def assemble_videos(iteration):
    """Encode every `cam/<camera>/` frame directory; return the videos and first frames."""
    iteration = Path(iteration)
    cam = iteration / 'cam'
    cam.mkdir(parents=True, exist_ok=True)
    for directory in sorted(p for p in cam.iterdir() if p.is_dir()):
        label = re.sub(r'[^A-Za-z0-9_-]+', '_', directory.name).strip('_') or 'camera'
        frames = [p for p in ordered_pngs(directory) if os.path.getsize(p)]
        if frames and not (cam / f'first_frame_{label}.png').is_file():
            shutil.copyfile(frames[0], cam / f'first_frame_{label}.png')
        if frames and not (directory / STILL_ONLY_MARKER).is_file():
            capture = declared_fps(directory)
            encode(frames, cam / f'sensor_{label}.mp4', playback_fps(capture))
            if playback_fps(capture) != capture:
                (cam / f'sensor_{label}{CAPTURE_SUFFIX}').write_text(f'{capture}\n')
        shutil.rmtree(directory)
    return {'videos': sorted(str(p.relative_to(iteration)) for p in cam.glob('*.mp4')),
            'first_frames': sorted(str(p.relative_to(iteration)) for p in cam.glob('first_frame_*.png'))}


# -- key frames -----------------------------------------------------------------

def probe(video):
    done = subprocess.run([_ffmpeg('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                           '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
                           '-of', 'json', str(video)], capture_output=True, text=True, check=True)
    stream = json.loads(done.stdout)['streams'][0]
    num, den = stream['avg_frame_rate'].split('/')
    played = float(num) / float(den)
    try:     # a time-lapse: the frames per simulated second, so that simulated times find their frames
        fps = float(Path(video).with_suffix(CAPTURE_SUFFIX).read_text())
    except (OSError, ValueError):
        fps = played
    return {'width': int(stream['width']), 'height': int(stream['height']),
            'fps': fps, 'playback_fps': played, 'frames': int(stream['nb_read_frames'])}


def event_times(telemetry, scene, duration):
    """Start, end, and per moving entity the moments of peak acceleration and of stopping."""
    times = {0.0, duration}
    if telemetry is None or len(telemetry.times) < 3:
        return sorted(times)
    t = telemetry.times
    for entity in scene.get('entities', []):
        series = telemetry.body(entity['body'])
        if series is None or not entity.get('moves'):
            continue
        speed = np.linalg.norm(series[:, 7:10], axis=1)
        if np.isnan(speed).all():
            continue
        accel = np.abs(np.gradient(np.nan_to_num(speed), t))
        times.add(float(t[int(np.argmax(accel))]))
        moving = speed > 0.05 * max(np.nanmax(speed), 1e-9)
        if moving.any() and not moving[-1]:
            times.add(float(t[len(moving) - 1 - int(np.argmax(moving[::-1]))]))
    return sorted(times)


def pick_times(events, duration, count=KEY_FRAMES):
    """The event times plus evenly spaced fill, `count` in total, no near-duplicates."""
    chosen = sorted(events)[:count]
    for candidate in (duration * (k + 0.5) / count for k in range(count)):
        if len(chosen) < count and all(abs(candidate - c) > duration / (2 * count) for c in chosen):
            chosen.append(candidate)
    return sorted(chosen)


def grab(video, times, width=None):
    """Frames nearest to `times` (seconds) as images, scaled to `width`; also their indices and fps."""
    from PIL import Image
    facts = probe(video)
    width = min(width or facts['width'], facts['width'])
    height = max(1, round(width * facts['height'] / facts['width']))
    indices = sorted({min(facts['frames'] - 1, max(0, round(t * facts['fps']))) for t in times})
    selection = '+'.join(f'eq(n\\,{i})' for i in indices)
    raw = subprocess.run([_ffmpeg(), '-v', 'error', '-i', str(video), '-vf',
                          f'select={selection},scale={width}:{height}', '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                         capture_output=True, check=True).stdout
    stride = width * height * 3
    images = [Image.frombytes('RGB', (width, height), raw[k:k + stride]) for k in range(0, len(raw), stride)]
    return images, indices[:len(images)], facts


def contact_sheet(video, times, output):
    """Tile frames at `times` (seconds) into one labelled, low-resolution sheet."""
    from PIL import Image, ImageDraw
    images, indices, facts = grab(video, times, TILE_WIDTH)
    width, height = images[0].size
    columns = min(4, len(images))
    sheet = Image.new('RGB', (columns * width, math.ceil(len(images) / columns) * (height + 22)), '#202020')
    draw = ImageDraw.Draw(sheet)
    for k, image in enumerate(images):
        x, y = (k % columns) * width, (k // columns) * (height + 22)
        sheet.paste(image, (x, y))
        draw.text((x + 4, y + height + 4), f't={indices[k] / facts["fps"]:.2f}s  frame {indices[k]}',
                  fill='white')
    sheet.save(output)
    return {'sheet': str(output), 'frames': indices, 'fps': facts['fps'], 'video_frames': facts['frames']}


def key_frames(iteration, telemetry, scene, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = pick_times(event_times(telemetry, scene, scene['duration']), scene['duration'])
    return [dict(contact_sheet(video, times, out_dir / f'keyframes_{video.stem}.png'),
                 video=str(video.relative_to(iteration)))
            for video in sorted(Path(iteration, 'cam').glob('*.mp4'))]


def graded_times(facts):
    """The times of frames floor(i*N/8) of a video, the frames a grader sees."""
    return [(i * facts['frames'] // VIEWER_FRAMES) / facts['fps'] for i in range(VIEWER_FRAMES)]


def delivered(iteration, cameras):
    """The video a viewer gets: the cameras combined, or the only one there is."""
    combined = combine(iteration, cameras)
    return Path(iteration, combined or f'cam/sensor_{cameras[0]}.mp4')


def process_frames(iteration, scene, out_dir):
    """Per stage of the process, a sheet of the delivered video at the stage's start, middle and end
    and at each graded frame inside it, those marked GRADED: the frames a stage is judged from."""
    from PIL import Image, ImageDraw
    cameras = [camera['name'] for camera in scene.get('cameras', [])]
    video = Path(iteration, 'cam', f'sensor_{cameras[0]}.mp4') if cameras else None
    if video is None or not video.is_file() or not scene.get('process'):
        return []
    video = delivered(iteration, cameras)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    facts = probe(video)
    last = (facts['frames'] - 1) / facts['fps']
    graded = {round(t * facts['fps']) for t in graded_times(facts)}
    sheets = []
    for k, stage in enumerate(scene['process']):
        start, end = stage['from'], min(stage['to'], last)
        inside = [i / facts['fps'] for i in sorted(graded) if start - 1e-9 <= i / facts['fps'] <= end + 1e-9]
        images, indices, _ = grab(video, [start, (start + end) / 2, end, *inside], TILE_WIDTH)
        width, height = images[0].size
        sheet = Image.new('RGB', (len(images) * width, height + 44), '#202020')
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), f'stage {k}: {stage["show"]}  ({stage["from"]:g}-{stage["to"]:g} s)', fill='white')
        for j, (image, index) in enumerate(zip(images, indices)):
            sheet.paste(image, (j * width, 22))
            mark = '  GRADED' if index in graded else ''
            draw.text((j * width + 4, height + 26), f't={index / facts["fps"]:.2f}s  frame {index}{mark}',
                      fill='#ffd24a' if mark else 'white')
        output = Path(out_dir) / f'process_{k}.png'
        sheet.save(output)
        sheets.append({'sheet': str(output), 'stage': k, 'show': stage['show'], 'frames': indices,
                       'graded': [i for i in indices if i in graded]})
    return sheets


def viewer_frames(iteration, scene, out_dir):
    """The delivered video's frames floor(i*N/8) as one sheet, and a finding for each that is flat.

    The first camera of the spec is its main picture, with the others inset. A grader sees
    these frames and nothing else, so whatever must be seen has to be in them. Returns
    (sheet record or None, findings).
    """
    from infra.checks import finding
    cameras = [camera['name'] for camera in scene.get('cameras', [])]
    video = Path(iteration, 'cam', f'sensor_{cameras[0]}.mp4') if cameras else None
    if video is None or not video.is_file():
        return None, []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    main, video = video, delivered(iteration, cameras)
    facts = probe(video)
    times = graded_times(facts)
    sheet = dict(contact_sheet(video, times, Path(out_dir) / f'viewer_{cameras[0]}.png'),
                 video=str(video.relative_to(iteration)))
    images, indices, _ = grab(video, times, STILL_WIDTH)
    stills = Path(out_dir) / f'viewer_{cameras[0]}'
    stills.mkdir(exist_ok=True)
    sheet['stills'] = []
    for k, image in enumerate(images):
        image.save(stills / f'frame_{k}.png')
        sheet['stills'].append(str(stills / f'frame_{k}.png'))
    findings = []
    if video != main:                    # an inset hides that the picture under it is flat
        images, indices, _ = grab(main, times, STILL_WIDTH)
    for image, index in zip(images, indices):
        luma = np.asarray(image.convert('L').resize((160, max(1, 160 * image.height // image.width))), float)
        if luma.std() < FLAT_SPREAD and luma.mean() > FLAT_BRIGHTER:
            colour = tuple(int(c) for c in np.asarray(image, float).reshape(-1, 3).mean(axis=0))
            findings.append(finding('picture', cameras[0], 'defect',
                                    f'frame {index} (t={index / facts["fps"]:.2f}s), one of the {VIEWER_FRAMES} '
                                    f'evenly spaced frames a viewer sees, is one flat colour (RGB {colour}): '
                                    'something covers the whole picture, such as a shape around the camera or a '
                                    'line drawn far too thick'))
    return sheet, findings


def _subjects(iteration, telemetry, scene):
    """Yield (camera, entity, frame, box) for `must_see` subjects, each at the middle of its window.

    `frame` is the full-resolution image and `box` the subject's projected bounding box
    in pixels (left, top, right, bottom), clipped to the image.
    """
    by_name = {e['name']: e for e in scene['entities']}
    found = 0
    for camera in scene.get('cameras', []):
        video = Path(iteration, 'cam', f'sensor_{camera["name"]}.mp4')
        pose = telemetry.camera(camera['name'])
        for window in camera['must_see'] if video.is_file() and pose is not None else []:
            entity = by_name[window['entity']]
            series = telemetry.body(entity['body'])
            if series is None or found >= CLOSEUPS:
                continue
            middle = (window.get('from', 0.0) + window.get('to', scene['duration'])) / 2
            k = int(np.argmin(np.abs(telemetry.times - middle)))
            u, v, depth = project(pose[k:k + 1], box_corners(series[k:k + 1], entity))
            if not (depth > 0).all() or np.isnan(u).any():
                continue
            (frame,), _, _ = grab(video, [telemetry.times[k]])
            w, h = frame.size
            x, y = (u[0] + 1) / 2 * w, (1 - v[0]) / 2 * h
            box = [max(0, x.min()), max(0, y.min()), min(w, x.max()), min(h, y.max())]
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                found += 1
                yield camera['name'], entity['name'], frame, box


def _grown(box, frame, share):
    margin = share * max(box[2] - box[0], box[3] - box[1], 0.05 * frame.height)
    return [round(max(0, box[0] - margin)), round(max(0, box[1] - margin)),
            round(min(frame.width, box[2] + margin)), round(min(frame.height, box[3] + margin))]


def closeups(iteration, telemetry, scene, out_dir):
    """Each subject cut from a full-resolution frame, and what can be measured in those frames.

    The key-frame sheets are too small to tell what an object is; the crop is the evidence
    for "recognisable". Measured per camera: the share of the frame that is blown out and
    the share that is black. Measured per subject: how far its brightness is from its
    surroundings (0 to 1).
    """
    from PIL import Image
    made, measured = [], {'exposure': {}, 'contrast': []}
    for camera, entity, frame, box in _subjects(iteration, telemetry, scene):
        crop = frame.crop(_grown(box, frame, CLOSEUP_MARGIN))
        scale = max(1, math.ceil(CLOSEUP_WIDTH / crop.width))
        output = Path(out_dir) / f'closeup_{camera}_{entity}.png'
        crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS).save(output)
        made.append(str(output))
        gray = frame.convert('L')
        luma, inside, around = (np.asarray(image, float) for image in (
            gray, gray.crop(_grown(box, frame, 0)), gray.crop(_grown(box, frame, 1.0))))
        ring = (around.sum() - inside.sum()) / max(around.size - inside.size, 1)
        measured['exposure'].setdefault(camera, {'blown_out': float((luma >= 250).mean()),
                                                 'black': float((luma <= 5).mean())})
        measured['contrast'].append({'camera': camera, 'entity': entity,
                                     'contrast': float(abs(inside.mean() - ring)) / 255})
    return made, measured


def combine(iteration, cameras):
    """`video.mp4`: the first camera full-frame with up to two others inset along its top edge."""
    videos = [Path(iteration, 'cam', f'sensor_{name}.mp4') for name in cameras]
    videos = [video for video in videos if video.is_file()][:3]
    if len(videos) < 2:
        return None
    from PIL import Image
    with Image.open(videos[0].with_name(videos[0].stem.replace('sensor_', 'first_frame_') + '.png')) as first:
        inset = first.width // 6 * 2
    steps, last = [], '0:v'
    for k in range(1, len(videos)):
        steps.append(f'[{k}:v]scale={inset}:-2[small{k}];[{last}][small{k}]overlay=W-(w+16)*{k}:16[out{k}]')
        last = f'out{k}'
    output = Path(iteration) / 'video.mp4'
    if output.is_file():
        return output.name
    command = [_ffmpeg(), '-y', '-v', 'error', *(arg for v in videos for arg in ('-i', str(v))),
               '-filter_complex', ';'.join(steps), '-map', f'[{last}]', '-pix_fmt', 'yuv420p', str(output)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise MediaError(f'combining the cameras failed: {done.stderr[-800:]}')
    return output.name


# -- plots ------------------------------------------------------------------------

def _turned(quaternions, axis):
    """World direction of each body's local `axis` (0, 1 or 2), from its (w, x, y, z) rows."""
    w, v = quaternions[:, :1], quaternions[:, 1:]
    local = np.zeros_like(v)
    local[:, axis] = 1
    twice = 2 * np.cross(v, local)
    return local + w * twice + np.cross(v, twice)


def _path_from_above(axis, telemetry, entity, up, flat):
    """One entity's path over the ground, with the time at marks along it. A body that stays
    upright (a vehicle, a sliding box; not a rolling ball) also gets arrows for where it points,
    so a slide or a spin shows as arrows leaving the line of the path."""
    s = telemetry.body(entity['body'])
    seen = np.flatnonzero(~np.isnan(s[:, 0]))
    line, = axis.plot(s[seen, flat[0]], s[seen, flat[1]], label=entity['name'])
    marks = seen[np.linspace(0, len(seen) - 1, 16).astype(int)]
    axis.plot(s[marks, flat[0]], s[marks, flat[1]], 'o', ms=3, color=line.get_color())
    for k in marks[::3]:
        axis.annotate(f'{telemetry.times[k]:.1f}s', s[k, flat], fontsize=7, xytext=(3, 3),
                      textcoords='offset points')
    if _turned(s[seen, 3:7], up)[:, up].min() > 0.85:
        forward = _turned(s[marks, 3:7], 0)[:, flat]
        axis.quiver(s[marks, flat[0]], s[marks, flat[1]], forward[:, 0], forward[:, 1], angles='xy',
                    color=line.get_color(), width=0.005, scale=14)
    if 'route' in entity:
        route = np.asarray(entity['route']['points'], float)[:, flat]
        axis.plot(route[:, 0], route[:, 1], '--', color='0.4', lw=1)
        axis.plot(route[:, 0], route[:, 1], color='0.4', alpha=0.15, solid_capstyle='butt',
                  lw=2 * entity['route']['width'] * _points_per_metre(axis))


def _points_per_metre(axis):
    """Line width units (points) per data metre of an equal-aspect axis, as currently laid out."""
    box = axis.get_window_extent()
    low, high = axis.get_xlim()
    return box.width / abs(high - low) * 72 / axis.figure.dpi


def telemetry_plot(telemetry, scene, output):
    """Height and speed over time, and the path seen from above, of each spec entity that should move."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from infra.spec import axis
    up = axis(scene)
    flat = [k for k in range(3) if k != up]
    moving = [e for e in scene['entities'] if e.get('moves') and telemetry.body(e['body']) is not None]
    if not moving:
        return None
    figure = plt.figure(figsize=(13, 6.5))
    height, speed = figure.add_subplot(2, 2, 1), figure.add_subplot(2, 2, 3)
    above = figure.add_subplot(1, 2, 2)
    for entity in moving:
        s = telemetry.body(entity['body'])
        height.plot(telemetry.times, s[:, up], label=entity['name'])
        speed.plot(telemetry.times, np.linalg.norm(s[:, 7:10], axis=1))
        above.plot(s[:, flat[0]], s[:, flat[1]], alpha=0)          # sets the limits before the route band
    height.set_ylabel(f'height {"xyz"[up]} (m)')
    speed.set_ylabel('speed (m/s)')
    speed.set_xlabel('time (s)')
    above.set_xlabel(f'{"xyz"[flat[0]]} (m)')
    above.set_ylabel(f'{"xyz"[flat[1]]} (m)')
    above.set_title('path seen from above: dots at equal times, arrows where an upright body points',
                    fontsize=9)
    for a in (height, speed, above):
        a.grid(alpha=0.4)
    above.set_aspect('equal', adjustable='datalim')
    above.margins(0.2)
    figure.tight_layout()
    figure.canvas.draw()
    above.set(xlim=above.get_xlim(), ylim=above.get_ylim())      # the paths set the view, not the route
    above.set_prop_cycle(None)
    for entity in moving:
        _path_from_above(above, telemetry, entity, up, flat)
    above.legend(fontsize='small')
    figure.savefig(output, dpi=90)
    plt.close(figure)
    return str(output)


def csv_plot(directory):
    """Plot every numeric column of `simulation_data.csv` against its first column."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = np.genfromtxt(Path(directory) / 'simulation_data.csv', delimiter=',', names=True)
    names = data.dtype.names
    figure, axis = plt.subplots(figsize=(8, 4))
    for name in names[1:]:
        axis.plot(data[names[0]], data[name], label=name)
    axis.set_xlabel(names[0])
    axis.legend(fontsize='small')
    Path(directory, 'plots').mkdir(exist_ok=True)
    figure.savefig(Path(directory) / 'plots/overview.png', dpi=90)


if __name__ == '__main__':
    target = Path(sys.argv[1])
    if '--plots-only' in sys.argv:
        csv_plot(target)
    else:
        print(json.dumps(assemble_videos(target)))
