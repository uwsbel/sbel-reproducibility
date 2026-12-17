"""Record every rigid body and camera of a running simulation without its cooperation.

The worker installs this before running `simulation.py`. It wraps every call that
advances a simulation (`ChSystem.DoStepDynamics`, an SPH problem's, a vehicle's
`Advance`) and `ChSensorManager.AddSensor`, so the deterministic checks see the
solver's real state and the real camera poses, whatever the script chose to write to
its own CSV files.

It also records how the script drives bodies once the solve has begun: which bodies
had their position or velocity set directly (motion that is placed, not solved), which
had a force or torque applied each step, and which motors were added. Bodies whose
name starts with `_` are display helpers and are left out.
"""
import math
import os
import time

import numpy as np

DEFAULT_RATE_HZ = 100.0
# Calls that put a body where the script wants it instead of where the solver takes it.
STATE_SETTERS = ('SetPos', 'SetRot', 'SetCoordsys', 'SetPosDt', 'SetRotDt', 'SetLinVel',
                 'SetAngVelParent', 'SetAngVelLocal')
FORCE_CALLS = ('AccumulateForce', 'AccumulateTorque')
# Layout of `bodies[sample, body, k]` and `cameras[sample, camera, k]` in telemetry.npz.
BODY_COLUMNS = ('x', 'y', 'z', 'q0', 'q1', 'q2', 'q3', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz',
                'min_x', 'min_y', 'min_z', 'max_x', 'max_y', 'max_z')
CAMERA_COLUMNS = ('x', 'y', 'z', 'q0', 'q1', 'q2', 'q3', 'hfov', 'width', 'height')


def steppers():
    """Everything a script can call to advance a simulation: (class, method name, function
    from the stepped object to its ChSystem). A system steps itself, an SPH problem and a
    vehicle step the system they own."""
    import pychrono as chrono
    found = [(chrono.ChSystem, 'DoStepDynamics', lambda system: system)]
    try:
        import pychrono.fsi as fsi
        found.append((fsi.ChFsiProblemSPH, 'DoStepDynamics', lambda problem: problem.GetMultibodySystem()))
    except ImportError:
        pass
    try:
        import pychrono.vehicle as veh
        found += [(cls, 'Advance', lambda vehicle: vehicle.GetSystem())
                  for name, cls in vars(veh).items()
                  if isinstance(cls, type) and 'Advance' in vars(cls) and hasattr(cls, 'GetSystem')
                  and 'VisualSystem' not in name]
    except ImportError:
        pass
    return found


class Recorder:
    def __init__(self, path, rate_hz=DEFAULT_RATE_HZ):
        self.path = path
        self.period = 1.0 / rate_hz
        self.system = None
        self.on_sample = None
        self.on_contacts = None
        self.stop_at = None
        self.owner = None     # the object the script steps
        self.tracks = {}      # name -> function returning a body row, for a subject that is not a body
        self.next_time = 0.0
        self.bodies = {}      # Chrono object identifier -> name
        self.fixed = {}       # name -> bool (last seen)
        self.cameras = []     # (name, sensor)
        self.times = []
        self.samples = []     # per sample: {name: (pos3, quat4, linvel3, angvel3, aabb6)}
        self.camera_samples = []
        self.last_flush = time.monotonic()
        self.solving = lambda: True   # the worker narrows this to the solve itself
        self.placed = {}      # body name -> direct state changes after the first step
        self.forced = {}      # body name -> forces and torques applied by the script
        self.motors = []      # 'ClassName name' of every motor added

    # -- hooks ---------------------------------------------------------------
    def _count(self, cls, method, counts):
        """Count calls of `cls.method` on named bodies while the solve is under way."""
        original, recorder = getattr(cls, method), self

        def counted(body, *args):
            name = body.GetName()
            if recorder.times and recorder.solving() and not name.startswith('_'):
                counts[name] = counts.get(name, 0) + 1
            return original(body, *args)

        setattr(cls, method, counted)

    def watch_driving(self):
        import pychrono as chrono
        for method in STATE_SETTERS:
            self._count(chrono.ChBody, method, self.placed)
        for method in FORCE_CALLS:
            self._count(chrono.ChBody, method, self.forced)
        recorder = self
        for adder in ('Add', 'AddLink'):
            original = getattr(chrono.ChSystem, adder)

            def add(system, item, original=original):
                if 'Motor' in type(item).__name__:
                    recorder.motors.append(f'{type(item).__name__} {item.GetName()!r}')
                return original(system, item)

            setattr(chrono.ChSystem, adder, add)

    def install(self):
        recorder = self

        def hook(cls, method, system_of):
            original_step = getattr(cls, method)

            def step(owner, h):
                if recorder.owner is None:
                    recorder.owner, recorder.system = owner, system_of(owner)
                if owner is recorder.owner and not recorder.times:
                    recorder.sample()
                result = original_step(owner, h)
                if owner is recorder.owner:
                    recorder.after_step()
                return result

            setattr(cls, method, step)

        for cls, method, system_of in steppers():
            hook(cls, method, system_of)
        self.watch_driving()
        try:
            import pychrono.sensor as sens
        except ImportError:
            return
        original_add = sens.ChSensorManager.AddSensor

        def add_sensor(manager, sensor):
            if hasattr(sensor, 'GetHFOV'):
                recorder.cameras.append(sensor)
            return original_add(manager, sensor)

        sens.ChSensorManager.AddSensor = add_sensor

    def after_step(self):
        t = self.system.GetChTime()
        if self.on_contacts:
            # Chrono has now populated the first contact manifold, before objects separate.
            self.on_contacts(self.initial_contacts())
            self.on_contacts = None
        if t + 1e-12 >= self.next_time or (self.stop_at and t >= self.stop_at):
            self.sample()
        if time.monotonic() - self.last_flush > 30:
            self.flush()

    def initial_contacts(self):
        import pychrono as chrono
        depths = {}

        class Report(chrono.ReportContactCallback):
            def OnReportContact(self, p, q, plane, distance, radius, force, torque, a, b, offset):
                if distance < 0:
                    items = a.GetPhysicsItem(), b.GetPhysicsItem()
                    if all(items):
                        pair = tuple(sorted(item.GetName() for item in items))
                        depths[pair] = max(depths.get(pair, 0), -distance)
                return True

        self.system.GetContactContainer().ReportAllContacts(Report())
        return depths

    # -- sampling ------------------------------------------------------------
    def _name(self, body):
        key = body.GetIdentifier()   # Python proxies are new objects on every GetBodies()
        if key not in self.bodies:
            name = body.GetName() or f'body_{len(self.bodies)}'
            if name in self.bodies.values():
                name = f'{name}_{len(self.bodies)}'
            self.bodies[key] = name
        return self.bodies[key]

    def camera_poses(self):
        """Where every camera is now: per name, its world pose, field of view and picture size."""
        import pychrono as chrono
        cams = {}
        for index, camera in enumerate(self.cameras):
            try:
                parent = camera.GetParent()
                world = chrono.ChFramed(parent.GetPos(), parent.GetRot()) * camera.GetOffsetPose()
                p, q = world.GetPos(), world.GetRot()
                name = camera.GetName() or f'camera_{index}'
                cams[name] = (p.x, p.y, p.z, q.e0, q.e1, q.e2, q.e3, float(camera.GetHFOV()),
                              float(camera.GetWidth()), float(camera.GetHeight()))
            except Exception:  # a camera we cannot read is reported missing, not fatal
                continue
        return cams

    def sample(self):
        t = float(self.system.GetChTime())
        row = {}
        for body in self.system.GetBodies():
            if body.GetName().startswith('_'):   # display helpers, e.g. the spheres of a fluid
                continue
            p, q, v, w = body.GetPos(), body.GetRot(), body.GetPosDt(), body.GetAngVelParent()
            box = body.GetTotalAABB()
            aabb = (box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z)
            if not all(math.isfinite(value) and abs(value) < 1e300 for value in aabb):
                aabb = (math.nan,) * 6
            name = self._name(body)
            self.fixed[name] = bool(body.IsFixed())
            row[name] = (p.x, p.y, p.z, q.e0, q.e1, q.e2, q.e3, v.x, v.y, v.z, w.x, w.y, w.z, *aabb)
        for name, read in self.tracks.items():
            row[name], self.fixed[name] = read(), False
        cams = self.camera_poses()
        self.times.append(t)
        self.samples.append(row)
        self.camera_samples.append(cams)
        self.next_time = t + self.period
        if self.on_sample:
            self.on_sample(t, row)

    # -- output --------------------------------------------------------------
    def flush(self):
        """Write `telemetry.npz`: dense arrays, NaN where a body did not yet exist."""
        self.last_flush = time.monotonic()
        if not self.times:
            return
        names = sorted({name for row in self.samples for name in row})
        cameras = sorted({name for row in self.camera_samples for name in row})
        bodies = np.full((len(self.times), len(names), len(BODY_COLUMNS)), np.nan)
        for i, row in enumerate(self.samples):
            for j, name in enumerate(names):
                if name in row:
                    bodies[i, j] = row[name]
        views = np.full((len(self.times), len(cameras), len(CAMERA_COLUMNS)), np.nan)
        for i, row in enumerate(self.camera_samples):
            for j, name in enumerate(cameras):
                if name in row:
                    views[i, j] = row[name]
        temporary = self.path + '.tmp.npz'
        np.savez(temporary, times=np.asarray(self.times), body_names=np.asarray(names, dtype=str),
                 body_fixed=np.asarray([self.fixed.get(name, False) for name in names]),
                 bodies=bodies, camera_names=np.asarray(cameras, dtype=str), cameras=views,
                 placed_names=np.asarray(list(self.placed), dtype=str),
                 placed_counts=np.asarray(list(self.placed.values()), dtype=int),
                 forced_names=np.asarray(list(self.forced), dtype=str),
                 forced_counts=np.asarray(list(self.forced.values()), dtype=int),
                 motors=np.asarray(self.motors, dtype=str),
                 masses=np.asarray(list(self.tracks), dtype=str))
        os.replace(temporary, self.path)


def start(path, rate_hz=DEFAULT_RATE_HZ):
    recorder = Recorder(path, rate_hz)
    recorder.install()
    return recorder
