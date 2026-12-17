"""What `simulation.py` imports as `pipeline_runtime`: frame directories and the two hooks.

    pose = rec.view(low, high, direction)                 a camera pose that frames a box
    frames = rec.camera(manager, body, 'main', pose, fps=camera_fps)   a named camera that saves frames
    manager = rec.gate_manager(manager, system=system, fps=camera_fps, defer=True)
    rec.fluid(problem, 'water', colour)                   show an SPH fluid, record it as 'water'
    panels = rec.shell(system, nodes, thickness, 'plank')  show an FEA shell as panels that follow it
    rec.crumple(car, (1, 0, 0), 1.4, 2.4, crushed)        fold a body's mesh by a crush the script solves
    rec.paint(body, material)                             one material on all of a body's shapes
    carrier = rec.rig(system)                             a body that only carries a camera
    speed = rec.param('speed', 8.0)                       a number the script names
    rec.physics_ready('data/state.csv')                   after the solve
    rec.first_frame_done(frames)                          after physics_ready

Under the worker, `physics_ready` runs the deterministic checks in this process and
stops the run if they fail, so a failed solve is never rendered. With `defer=True`
the solve only records poses and `first_frame_done` renders them afterwards, or, for a
Blender render, exports them with Chrono::Blender. A smoke
run renders only the first frame of each camera, as a preview. The poses a deferred
solve recorded are kept in `poses.npz`, so a later iteration that changes only how the
scene looks can be rendered from them without solving again (see the worker).
Run by hand (no worker), every function is a pass-through.
"""
import glob
import json
import math
import os
import time

import numpy as np

from infra.sim.fluid_cache import ParticleTrack, save_particles

STILL_ONLY_MARKER = '.pipeline_still_only'
PARAMS = 'CHRONO_AGENTIC_PARAMS'   # environment variable: JSON of the values one sweep run tries
POSES = 'poses.npz'       # the poses of every body at the camera rate, kept for a later re-render
CAPTURE_FPS_MARKER = '.pipeline_capture_fps'
BLENDER_EXPORT = 'blender_export'   # the scene and its frames as Chrono::Blender files
SCENE = 'scene.json'     # in the export: what look.py set that Chrono's exporter leaves out

on_physics_ready = None   # set by the worker: flush telemetry, run checks, raise on defects
read_cameras = dict       # set by the worker: where every camera is now, by name
on_track = None           # set by the worker: add a telemetry track for a subject that is not a body
replaying = False         # set by the worker: bodies are moved from stored poses, nothing is solved
record_particles = True   # a sweep worker only needs telemetry
first_particles_only = False   # a check bound for Blender shows one frame, so keeps one
blender_capture = False   # set by the worker on full solves destined for Blender
placing = False           # true while this module itself moves bodies to recorded poses for rendering
_physics_done = False
_deferred = None
_particle_tracks = {}     # optional full-resolution samples, independent of display stride
_particles_saved = False
_scene = {'lights': [], 'ambient': None, 'background': None, 'liquids': [], 'tiles': {}, 'crumples': []}
crushed_before = {}       # set by the worker on a replay: per body, the crush the solve recorded
_crumples = []            # (what Blender needs to fold a body, the function that reads its crush)
_fluids = []              # functions that move display bodies onto the solve (fluid spheres, shell panels)


def param(name, default):
    """A number worth tuning: `default`, unless the environment gives another value for `name`."""
    tried = json.loads(os.environ.get(PARAMS, '{}'))
    return type(default)(tried[name]) if name in tried else default


def frame_dir(name, *, still=False, fps=None):
    """Return `cam/<name>`, the frame directory of one camera (relative to the iteration).

    `fps` declares the capture rate so the video is encoded at the rate it was sampled.
    `still=True` marks a camera that only contributes its first frame.
    """
    directory = os.path.join('cam', str(name).strip(os.sep).replace(os.sep, '_') or 'frames')
    os.makedirs(directory, exist_ok=True)
    if still:
        open(os.path.join(directory, STILL_ONLY_MARKER), 'w').close()
    if fps is not None:
        if not float(fps) > 0:
            raise ValueError(f'frame_dir(fps=) must be positive, got {fps!r}')
        with open(os.path.join(directory, CAPTURE_FPS_MARKER), 'w', encoding='utf-8') as handle:
            handle.write(f'{float(fps)!r}\n')
    return directory


def _xyz(point):
    return np.asarray((point.x, point.y, point.z) if hasattr(point, 'x') else point, float)


def look_at(eye, target):
    """The frame of a camera at `eye` looking at `target`, for a Z-up scene.

    A Chrono camera looks along its local +X with +Z up.
    """
    import pychrono as chrono
    eye = _xyz(eye)
    d = _xyz(target) - eye
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    rotation = (chrono.QuatFromAngleAxis(yaw, chrono.ChVector3d(0, 0, 1))
                * chrono.QuatFromAngleAxis(pitch, chrono.ChVector3d(0, 1, 0)))
    return chrono.ChFramed(chrono.ChVector3d(*map(float, eye)), rotation)


def view(low, high, direction, *, fov=1.0, size=(1280, 720), fill=0.8):
    """A camera frame that shows the whole box `low`..`high` (world corners, metres, Z up).

    `direction` points from the box toward the camera. The box spans `fill` of the frame
    along the side it fits more tightly, so a larger `fill` moves the camera closer.
    Pass the same `fov` and `size` as to `camera`.
    """
    low, high, back = _xyz(low), _xyz(high), _xyz(direction)
    back = back / np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right = right / np.linalg.norm(right)
    half = (high - low) / 2
    width, height, depth = (np.abs(axis) @ half for axis in (right, np.cross(back, right), back))
    tan_h = math.tan(fov / 2)
    distance = max(width / tan_h, height / tan_h * size[0] / size[1]) / fill + depth
    centre = (low + high) / 2
    return look_at(centre + back * distance, centre)


def camera(manager, parent, name, pose, *, fps, size=(1280, 720), fov=1.0, samples=2, denoise=True):
    """Add a camera named `name` on `parent` at the offset `pose`; return its frame directory.

    `samples` is the supersampling factor per axis. For any other constructor option
    (lens, global illumination, integrator) build the `ChCameraSensor` yourself.
    """
    import pychrono.sensor as sens
    sensor = sens.ChCameraSensor(parent, fps, pose, size[0], size[1], fov, samples,
                                 sens.CameraLensModelType_PINHOLE, False, denoise)
    sensor.SetName(name)
    sensor.SetLag(0)
    sensor.SetCollectionWindow(0)
    frames = frame_dir(name, fps=fps)
    sensor.PushFilter(sens.ChFilterRGBA8Access())
    sensor.PushFilter(sens.ChFilterSave(frames + '/'))
    manager.AddSensor(sensor)
    return frames


def paint(body, material):
    """Give every visual shape of `body` the same material."""
    for k in range(body.GetVisualModel().GetNumShapes()):
        shape = body.GetVisualShape(k)
        if shape.GetNumMaterials():
            shape.SetMaterial(0, material)
        else:
            shape.AddMaterial(material)


def body_keys(system):
    """One key per body that survives a re-run of the same script: its name and how many
    earlier bodies share that name."""
    seen, keys = {}, []
    for body in system.GetBodies():
        name = body.GetName()
        keys.append(f'{name}#{seen.get(name, 0)}')
        seen[name] = seen.get(name, 0) + 1
    return keys


def rig(system, name='rig'):
    """A body that carries a travelling camera and takes no part in the physics.

    Mount the camera on it with a fixed offset pose and move it in the loop with
    `SetPos` (and `SetRot`). The deferred render replays body poses, so a sensor's
    offset pose changed in the loop is not seen; move the rig instead.
    """
    import pychrono as chrono
    body = chrono.ChBody()
    body.SetName('_' + name.lstrip('_'))      # the underscore marks a display helper
    body.SetFixed(True)
    system.Add(body)
    return body


def frame_available(directory):
    """Whether one nonempty frame was saved, for stopping a one-shot still camera."""
    return any(os.path.getsize(p) > 0 for p in glob.glob(os.path.join(directory, '*.png')))


def fluid(problem, name, color, *, stride=4, cache_particles=False, surface='height', opaque=False):
    """Show an SPH fluid in the cameras and record it in telemetry as the entity `name`.

    Call after `problem.Initialize()` and before the sensor manager is created. The
    sensor cannot draw SPH markers, so every `stride`-th marker gets a sphere that is
    moved to it at the camera rate. The telemetry row is the fluid's centroid, mean
    velocity and the box holding all but its outermost 2% of markers on each side.
    With cache_particles and a deferred camera, full position/velocity samples are
    saved for offline rendering. Blender production then skips the visual spheres.
    In Blender, surface='height' draws liquid standing in a basin as one height per
    position (`water_surface.Surface`); surface='volume' draws a closed mesh around the
    markers (`water_surface.Volume`), for a stream, a pour or a funnel into a drain.
    opaque=True draws the liquid in its own colour (syrup, paint, mud) instead of clear.
    """
    import pychrono as chrono
    sph, system = problem.GetFluidSystemSPH(), problem.GetMultibodySystem()
    count = sph.GetNumFluidMarkers()

    track_particles = cache_particles and record_particles and not replaying
    if cache_particles:
        if surface not in ('height', 'volume'):
            raise ValueError("surface is 'height' or 'volume'")
        _scene['liquids'].append({'name': name, 'color': [color.R, color.G, color.B],
                                  'surface': surface, 'opaque': bool(opaque)})
    if track_particles:
        if name in _particle_tracks:
            raise ValueError(f"Duplicate particle track: {name}")
        _particle_tracks[name] = ParticleTrack(sph, count)

    def markers():
        return np.asarray(sph.GetParticlePositionsNumpy())[:count]

    look = chrono.ChVisualMaterial()
    look.SetDiffuseColor(color)
    spheres = []
    visible = range(0, count, stride) if not (blender_capture and cache_particles) else ()
    for _ in visible:
        sphere = chrono.ChBodyEasySphere(0.6 * sph.GetInitialSpacing() * stride ** (1 / 3), 1, True, False)
        sphere.SetName('_fluid')          # the leading underscore keeps it out of telemetry
        sphere.SetFixed(True)
        sphere.GetVisualShape(0).AddMaterial(look)
        system.Add(sphere)
        spheres.append(sphere)

    kept = [0]

    def refresh(*, capture=True):
        positions = markers()
        if track_particles and capture and not (first_particles_only and kept[0]):
            _particle_tracks[name].capture(positions)
            kept[0] += 1
        for sphere, p in zip(spheres, positions[::stride]):
            sphere.SetPos(chrono.ChVector3d(*map(float, p)))

    def track():
        p, v = markers(), np.asarray(sph.GetParticleVelocitiesNumpy())[:count]
        low, high = np.percentile(p, [2, 98], axis=0)
        return (*p.mean(0), 1, 0, 0, 0, *v.mean(0), 0, 0, 0, *low, *high)

    refresh(capture=False)
    _fluids.append(refresh)
    if on_track is not None:
        on_track(name, track)


def shell(system, nodes, thickness, name):
    """Show an FEA shell in the cameras: one thin box per quad of `nodes`, following the solve.

    `nodes[i][j]` is the grid of the shell's nodes. The cameras cannot draw an FEA mesh, so
    each quad gets a fixed, collision-free body named `_<name>` carrying a box of the quad's
    size and the shell's thickness, moved onto the solved quad at the camera rate. Returns
    the bodies, for `look.py` to paint. Call it after the mesh is built and before the
    sensor manager is created; nothing in the loop has to move them.
    """
    import pychrono as chrono

    def quad(i, j):
        corners = nodes[i][j], nodes[i + 1][j], nodes[i + 1][j + 1], nodes[i][j + 1]
        return [_xyz(n.GetPos()) for n in corners]

    def place(body, corners):
        a, b, c, d = corners
        along, across = b + c - a - d, c + d - a - b
        normal = np.cross(along, across)
        along, normal = along / np.linalg.norm(along), normal / np.linalg.norm(normal)
        axes = [chrono.ChVector3d(*map(float, axis)) for axis in (along, np.cross(normal, along), normal)]
        body.SetPos(chrono.ChVector3d(*map(float, (a + b + c + d) / 4)))
        body.SetRot(chrono.ChMatrix33d(*axes).GetQuaternion())

    panels = []
    for i in range(len(nodes) - 1):
        for j in range(len(nodes[0]) - 1):
            a, b, _, d = quad(i, j)
            body = chrono.ChBody()
            body.SetName('_' + name.lstrip('_'))
            body.SetFixed(True)
            body.EnableCollision(False)
            size = float(np.linalg.norm(b - a)), float(np.linalg.norm(d - a)), thickness
            body.AddVisualShape(chrono.ChVisualShapeBox(*size))
            system.Add(body)
            panels.append((body, i, j))

    def refresh():
        for body, i, j in panels:
            place(body, quad(i, j))

    refresh()
    _fluids.append(refresh)
    return [body for body, _, _ in panels]


def crumple(body, toward, start, end, crushed, up=(0, 0, 1)):
    """Show the mesh of the rigid `body` shortened and folded by a crush the script solves.

    `crushed()` returns the length (m) the body's struck end has lost so far; it is read at
    the camera rate. In the frame the body's shapes are drawn in, the crushed zone lies
    between the planes `start` and `end` (m from the origin along `toward`, `end` being the
    struck end). Blender then draws the body's meshes with that length taken out of the zone
    and its skin folded in sharp creases, its top (along `up`, in the same frame) buckled up
    into a ridge (`infra/sim/crumple.py`); the Chrono camera draws the body whole.
    The body needs a name no other body has.
    """
    if not end > start:
        raise ValueError('the crushed zone runs from `start` to a larger `end`, its struck end')
    record = {'body': body.GetName(), 'toward': [float(v) for v in toward], 'start': float(start),
              'end': float(end), 'up': [float(v) for v in up], 'amounts': []}
    _scene['crumples'].append(record)
    _crumples.append((record, crushed))


def _read_crumples():
    for record, crushed in _crumples:
        before = crushed_before.get(record['body'])
        frame = len(record['amounts'])
        record['amounts'].append(float(crushed() if before is None else before[min(frame, len(before) - 1)]))


def watch_scene():
    """Keep what `look.py` tells the Chrono camera about light and background, for Blender.

    The camera's scene cannot be read back, so the calls are noted as they are made. A
    Chrono light keeps its colour at every distance unless its last argument,
    `const_color`, is False.
    """
    import pychrono.sensor as sens

    def xyz(v):
        return [v.x, v.y, v.z]

    def rgb(c):
        return [c.R, c.G, c.B]

    def fades(rest):
        """Whether the light weakens with the square of the distance: `const_color` given as False."""
        return bool(rest) and not rest[0]

    readers = {
        'AddPointLight': lambda pos, color, reach, *rest: {
            'kind': 'point', 'at': xyz(pos), 'color': rgb(color), 'range': reach, 'fades': fades(rest)},
        'AddDirectionalLight': lambda color, elevation, azimuth: {
            'kind': 'sun', 'color': rgb(color), 'elevation': elevation, 'azimuth': azimuth},
        'AddSpotLight': lambda pos, color, reach, direction, start, spread, *rest: {
            'kind': 'spot', 'at': xyz(pos), 'color': rgb(color), 'range': reach, 'toward': xyz(direction),
            'spread': spread, 'start': start, 'fades': fades(rest)},
        'AddRectangleLight': lambda pos, color, reach, length, width, *rest: {
            'kind': 'rectangle', 'at': xyz(pos), 'color': rgb(color), 'range': reach, 'length': xyz(length),
            'width': xyz(width), 'fades': fades(rest)},
        'AddDiskLight': lambda pos, color, reach, direction, radius, *rest: {
            'kind': 'disk', 'at': xyz(pos), 'color': rgb(color), 'range': reach, 'toward': xyz(direction),
            'radius': radius, 'fades': fades(rest)},
    }

    def noted(method, read):
        def call(scene, *args):
            _scene['lights'].append(read(*args))
            return method(scene, *args)
        return call

    for name, read in readers.items():
        setattr(sens.ChScene, name, noted(getattr(sens.ChScene, name), read))
    ambient, background = sens.ChScene.SetAmbientLight, sens.ChScene.SetBackground
    modes = {sens.BackgroundMode_SOLID_COLOR: 'solid', sens.BackgroundMode_GRADIENT: 'gradient',
             sens.BackgroundMode_ENVIRONMENT_MAP: 'picture'}

    def set_ambient(scene, color):
        _scene['ambient'] = xyz(color)
        return ambient(scene, color)

    def set_background(scene, shown):
        _scene['background'] = {'mode': modes[shown.mode], 'zenith': xyz(shown.color_zenith),
                                'horizon': xyz(shown.color_horizon), 'picture': shown.env_tex}
        return background(scene, shown)

    sens.ChScene.SetAmbientLight, sens.ChScene.SetBackground = set_ambient, set_background


class _RigidCapture:
    """Record rigid poses at the camera rate during the solve; render them later."""

    def __init__(self, system, fps):
        if not fps > 0:
            raise ValueError('deferred capture fps must be positive')
        self.system, self.fps = system, float(fps)
        self.bodies = list(system.GetBodies())
        self.times, self.frames, self.views, self.managers = [], [], [], []

    def poses(self):
        if len(list(self.system.GetBodies())) != len(self.bodies):
            raise RuntimeError('Deferred rigid capture requires fixed body topology')
        result = []
        for body in self.bodies:
            p, q = body.GetPos(), body.GetRot()
            result.append([p.x, p.y, p.z, q.e0, q.e1, q.e2, q.e3])
        return np.asarray(result, np.float32)   # a fluid adds thousands of spheres per frame

    def capture(self):
        t = float(self.system.GetChTime())
        if self.times and t < len(self.times) / self.fps - 1e-8:
            return
        if not replaying:             # a replay moves the fluid's spheres from the stored poses
            for refresh in _fluids:
                refresh()
        _read_crumples()
        self.times.append(t)
        self.frames.append(self.poses())
        self.views.append(read_cameras())     # with the bodies: a camera that follows one stays on it

    def apply(self, t, poses):
        global placing
        import pychrono as chrono
        placing = True
        try:
            for body, values in zip(self.bodies, poses):
                body.SetPos(chrono.ChVector3d(*map(float, values[:3])))
                body.SetRot(chrono.ChQuaterniond(*map(float, values[3:])))
        finally:
            placing = False
        self.system.SetChTime(float(t))

    def save(self, path, count=None):
        names = sorted({name for view in self.views for name in view})
        views = [[view.get(name, [np.nan] * 10) for name in names] for view in self.views[:count]]
        crushes = {f'crumple_{record["body"]}': record['amounts'][:count] for record, _ in _crumples}
        np.savez(path, times=np.asarray(self.times[:count]), frames=np.stack(self.frames[:count]),
                 keys=np.asarray(body_keys(self.system), dtype=str),
                 camera_names=np.asarray(names, dtype=str),
                 cameras=np.asarray(views, float).reshape(len(views), len(names), 10), **crushes)

    def placed(self, count=None):
        """Put the bodies on each captured frame in turn (the first `count`), then back where
        the solve left them."""
        final_time, final_poses = self.system.GetChTime(), self.poses()
        try:
            for index, (t, poses) in enumerate(zip(self.times[:count], self.frames[:count])):
                self.apply(t, poses)
                yield index
        finally:
            self.apply(final_time, final_poses)

    def render_all(self):
        for index in self.placed():
            for manager, still in self.managers:
                if index == 0 or not still:
                    manager.Update()

    def export_blender(self, count=None):
        """Write the scene and every captured frame (the first `count`) with Chrono's own
        Blender exporter.

        Chrono::Blender's add-on rebuilds from these files each body's shapes, where they
        sit on the body, their materials and their motion, so Blender shows what was solved.
        """
        import pychrono.postprocess as postprocess
        names = [body.GetName() for body in self.bodies]
        for record, _ in _crumples:
            if names.count(record['body']) != 1:
                raise ValueError(f'rec.crumple needs a body name no other body has: {record["body"]!r}')
        exporter = postprocess.ChBlender(self.system)
        exporter.SetBasePath(BLENDER_EXPORT)
        exporter.SetBlenderUp_is_ChronoZ()        # no change of axes: the cameras are Chrono's
        exporter.AddAll()
        exporter.ExportScript()
        for _ in self.placed(count):
            exporter.ExportData()
        for body in self.bodies:                  # the exporter drops how often a texture repeats
            model = body.GetVisualModel()
            for shape in (model.GetShape(k) for k in range(model.GetNumShapes())) if model else ():
                for material in (shape.GetMaterial(k) for k in range(shape.GetNumMaterials())):
                    scale = material.GetTextureScale()
                    if material.GetKdTexture():
                        _scene['tiles'][material.GetKdTexture()] = [scale.x, scale.y]
        with open(os.path.join(BLENDER_EXPORT, SCENE), 'w', encoding='utf-8') as handle:
            json.dump(_scene, handle)


class _DeferredManager:
    def __init__(self, manager, capture):
        self._manager, self._capture = manager, capture

    def Update(self):
        self._capture.capture()

    def __getattr__(self, name):
        return getattr(self._manager, name)


def gate_manager(manager, *, system=None, fps=None, defer=False, still=False):
    """Return the manager, or with `defer=True` an adapter that renders after the checks."""
    global _deferred
    # A smoke run draws as it steps, unless spheres must follow a fluid or Blender draws the frame.
    if not defer or (on_physics_ready is None and not _fluids and not blender_capture):
        return manager
    if system is None or fps is None:
        raise ValueError('Deferred rigid capture requires system and fps')
    if _deferred is None:
        _deferred = _RigidCapture(system, float(fps))
    if _deferred.system is not system or _deferred.fps != float(fps):
        raise ValueError('Deferred rigid cameras must share one system and capture rate')
    _deferred.managers.append((manager, still))
    return _DeferredManager(manager, _deferred)


def preview():
    """Render the first captured frame of each deferred camera, for the smoke run; bound for
    Blender, export that frame instead.

    Rendering is asynchronous, so wait until every camera's directory holds a frame.
    """
    if _deferred is None or not _deferred.times:
        return
    if blender_capture:               # the first frame goes to Blender, as every frame of a launch does
        _save_particles()
        _deferred.save(POSES, 1)
        return _deferred.export_blender(1)
    _deferred.apply(_deferred.times[0], _deferred.frames[0])
    for manager, _ in _deferred.managers:
        manager.Update()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not all(map(frame_available, glob.glob('cam/*/'))):
        time.sleep(0.1)


def _save_particles():
    global _particles_saved
    if _particle_tracks and not _particles_saved:
        save_particles(_particle_tracks, _deferred.times[:1] if first_particles_only else _deferred.times)
        _particles_saved = True


def physics_ready(*evidence_paths, cache_paths=()):
    """The solve is finished and its files are closed: run the deterministic checks."""
    global _physics_done
    if on_physics_ready is not None and not _physics_done:
        if _deferred is not None and _deferred.times:
            _save_particles()
            _deferred.save(POSES)
        on_physics_ready()
    _physics_done = True
    return False


def first_frame_done(*sensor_dirs):
    """Render the deferred frames, if any. Kept as the end-of-script marker."""
    if _deferred is not None:
        if not _physics_done:
            raise RuntimeError('Deferred rendering requires physics_ready first')
        if blender_capture:
            _deferred.export_blender()
        else:
            _deferred.render_all()
    return False
