"""A water column collapses and runs up a beach (the fluid counterpart of the skeleton)."""
import math
import os

import pychrono as chrono
import pychrono.fsi as fsi
import pychrono.sensor as sens

import pipeline_runtime as rec

# --- parameters (SI units) -------------------------------------------------------
spacing = 0.025           # m, SPH marker spacing: every size below is a multiple of it
time_step = 1e-4          # s
duration = 3.0            # s, must equal spec.json "duration"
camera_fps = 30
image_width, image_height, fov = 1280, 720, 1.0
tank_length, tank_width, tank_height = 3.0, 0.5, 1.0
water_length, water_depth = 0.8, 0.6
beach_start, beach_rise = 1.6, 0.35     # the beach climbs from x = beach_start to the tank end
gravity = chrono.ChVector3d(0, 0, -9.81)

# --- system and fluid --------------------------------------------------------------
system = chrono.ChSystemNSC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(gravity)

problem = fsi.ChFsiProblemCartesian(spacing, system)
problem.SetVerbose(False)
problem.SetGravitationalAcceleration(gravity)
problem.SetStepSizeCFD(time_step)
problem.SetStepsizeMBD(time_step)
water = fsi.FluidProperties()
water.density = 1000
problem.SetCfdSPH(water)
sph = fsi.SPHParameters()
sph.integration_scheme = fsi.IntegrationScheme_RK2
sph.initial_spacing = spacing                       # must equal the problem's spacing
sph.d0_multiplier = 1.2
sph.num_bce_layers = 3
sph.boundary_method = fsi.BoundaryMethod_ADAMI
sph.viscosity_method = fsi.ViscosityMethod_ARTIFICIAL_UNILATERAL
sph.artificial_viscosity = 0.2
sph.shifting_method = fsi.ShiftingMethod_XSPH
sph.shifting_xsph_eps = 0.5
sph.eos_type = fsi.EosType_TAIT
sph.use_delta_sph = True
sph.delta_sph_coefficient = 0.1
sph.use_variable_time_step = True                    # time_step below is the ceiling of each substep
sph.max_velocity = 2.6 * math.sqrt(9.81 * water_depth)   # artificial sound speed: 1.3 x the front speed
problem.SetSPHParameters(sph)
# Hydrostatic start: the argument is the world z of the free surface.
problem.RegisterParticlePropertiesCallback(fsi.DepthPressurePropertiesCallback(water_depth))

# Construct and AddBoxContainer take (centre x, centre y, BOTTOM z).
problem.Construct(chrono.ChVector3d(water_length, tank_width, water_depth),
                  chrono.ChVector3d(water_length / 2, 0, 0), fsi.BoxSide_NONE)
problem.AddBoxContainer(chrono.ChVector3d(tank_length, tank_width, tank_height),
                        chrono.ChVector3d(tank_length / 2, 0, 0), fsi.BoxSide_ALL & ~fsi.BoxSide_Z_POS)
domain = chrono.ChAABB(chrono.ChVector3d(-0.1, -tank_width / 2 - 0.1, -0.1),
                       chrono.ChVector3d(tank_length + 0.1, tank_width / 2 + 0.1, tank_height))
problem.SetComputationalDomain(domain)

# The container above is fluid boundary only. Bodies give it something to show; a body
# the fluid must feel is also registered with the problem (AddRigidBodyBox).
material = chrono.ChContactMaterialNSC()
floor = chrono.ChBodyEasyBox(tank_length, tank_width, 0.05, 1000, True, True, material)
floor.SetName('floor')
floor.SetPos(chrono.ChVector3d(tank_length / 2, 0, -0.025))
floor.SetFixed(True)
floor.GetVisualShape(0).SetColor(chrono.ChColor(0.45, 0.45, 0.5))
system.Add(floor)

run = tank_length - beach_start
slope_length, slope_angle = math.hypot(run, beach_rise), math.atan2(beach_rise, run)
beach_size = chrono.ChVector3d(slope_length, tank_width, 0.05)
beach = chrono.ChBodyEasyBox(beach_size.x, beach_size.y, beach_size.z, 1500, True, True, material)
beach.SetName('beach')
beach.SetPos(chrono.ChVector3d(beach_start + run / 2, 0, beach_rise / 2))
beach.SetRot(chrono.QuatFromAngleAxis(-slope_angle, chrono.ChVector3d(0, 1, 0)))   # rises toward +x
beach.SetFixed(True)
beach.GetVisualShape(0).SetColor(chrono.ChColor(0.8, 0.7, 0.45))
system.Add(beach)
problem.AddRigidBodyBox(beach, chrono.ChFramed(), beach_size)

problem.Initialize()
# Draws the fluid as spheres and records it in telemetry as the spec entity 'water'.
rec.fluid(problem, 'water', chrono.ChColor(0.1, 0.35, 0.8))

# --- camera ------------------------------------------------------------------------
def look_at(eye, target):
    dx, dy, dz = target.x - eye.x, target.y - eye.y, target.z - eye.z
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    rotation = chrono.QuatFromAngleAxis(yaw, chrono.ChVector3d(0, 0, 1)) * \
        chrono.QuatFromAngleAxis(pitch, chrono.ChVector3d(0, 1, 0))
    return chrono.ChFramed(eye, rotation)


manager = sens.ChSensorManager(system)
manager.scene.AddPointLight(chrono.ChVector3f(1.5, -4, 5), chrono.ChColor(1, 1, 1), 60)
manager.scene.SetAmbientLight(chrono.ChVector3f(0.3, 0.3, 0.3))
camera = sens.ChCameraSensor(floor, camera_fps, look_at(chrono.ChVector3d(0, -3.4, 1.2),
                                                         chrono.ChVector3d(0, 0, 0.3)),
                             image_width, image_height, fov)    # offsets are relative to the floor body
camera.SetName('main')
camera.SetLag(0)
camera.SetCollectionWindow(0)
frames = rec.frame_dir('main', fps=camera_fps)
camera.PushFilter(sens.ChFilterRGBA8Access())
camera.PushFilter(sens.ChFilterSave(frames + '/'))
manager.AddSensor(camera)
manager = rec.gate_manager(manager, system=system, fps=camera_fps, defer=True)

# --- run: the problem steps the fluid and the bodies together ------------------------
fluid = problem.GetFluidSystemSPH()
count = fluid.GetNumFluidMarkers()
os.makedirs('data', exist_ok=True)
with open('data/water.csv', 'w') as log:
    log.write('t,front_x,max_runup_z\n')
    step = 0
    while system.GetChTime() < duration - 1e-9:
        manager.Update()
        problem.DoStepDynamics(time_step)
        step += 1
        if step % 100 == 0:
            p = fluid.GetParticlePositionsNumpy()[:count]      # fluid markers come first, then boundary
            on_beach = p[p[:, 0] > beach_start]
            log.write(f'{system.GetChTime():.4f},{p[:, 0].max():.4f},'
                      f'{on_beach[:, 2].max() if len(on_beach) else 0:.4f}\n')

rec.physics_ready('data/water.csv')
rec.first_frame_done(frames)
