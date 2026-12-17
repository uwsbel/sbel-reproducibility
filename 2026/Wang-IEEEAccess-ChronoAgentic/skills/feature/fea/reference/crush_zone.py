"""A sedan runs into a fixed concrete barrier and its front end is crushed.

The front of the car is not meshed. It is one crush zone with a stiffness, a force at which
it yields and a hardening, pressed between the barrier and the rest of the car: the length
it loses, the force and the deceleration are solved. `rec.crumple` then draws the car's
mesh with that length taken out of its nose and the skin folded; the folds are drawn from
the crush, they are not solved.
"""
import math
import os

import pychrono as chrono

import look
import pipeline_runtime as rec

time_step = 5e-4          # s
duration = 2.0            # s, must equal spec.json "duration"
speed = rec.param('speed', 8.0)                  # m/s when the run starts
stiffness = rec.param('stiffness', 3.0e7)        # N/m, the front structure before it yields
yield_force = rec.param('yield_force', 1.0e5)    # N, where it starts to fold
hardening = rec.param('hardening', 1.2e5)        # N/m, how the folding force grows with the crush

# The sedan that ships with Chrono, in the frame of its mesh: nose at +x, underbody at z = 0.
body_mesh, rim_mesh, tyre_mesh = (chrono.GetChronoDataFile(f'vehicle/sedan/sedan_{part}.obj')
                                  for part in ('chassis_vis', 'rim', 'tire'))
car_mass, wheel_mass = 1550.0, 20.0
nose, axle, half_track, axle_height = 2.412, 1.388, 0.80, 0.16      # m, in the mesh frame
wheel_radius, wheel_width = 0.338, 0.204
zone_start = 1.75         # m: the crush zone runs from just ahead of the front tyres to the nose
barrier_face = 0.0        # m, world x of the face the car hits
start_x = -6.0            # m, where the nose starts

system = chrono.ChSystemNSC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
grip = chrono.ChContactMaterialNSC()
grip.SetFriction(0.9)

ground = chrono.ChBodyEasyBox(40, 12, 0.2, 2400, True, True, grip)
ground.SetName('ground')
ground.SetPos(chrono.ChVector3d(-8, 0, -0.1))
ground.SetFixed(True)
system.Add(ground)

barrier = chrono.ChBodyEasyBox(0.8, 3.2, 1.2, 2400, True, True, grip)
barrier.SetName('barrier')
barrier.SetPos(chrono.ChVector3d(barrier_face + 0.4, 0, 0.6))
barrier.SetFixed(True)
system.Add(barrier)

# --- the car: a rigid body on four wheels; nothing of it collides with the barrier ----
ride = wheel_radius - axle_height                # the mesh frame's height over the ground
car = chrono.ChBodyAuxRef()
car.SetName('car')
car.SetMass(car_mass)
car.SetInertiaXX(chrono.ChVector3d(500.0, 2400.0, 2600.0))
car.SetFrameCOMToRef(chrono.ChFramed(chrono.ChVector3d(0.1, 0, 0.45)))
car.SetFrameRefToAbs(chrono.ChFramed(chrono.ChVector3d(start_x - nose, 0, ride)))
car.SetPosDt(chrono.ChVector3d(speed, 0, 0))
shape = chrono.ChVisualShapeModelFile()
shape.SetFilename(body_mesh)
car.AddVisualShape(shape)
system.Add(car)
push = car.AddAccumulator()

sideways = chrono.QuatFromAngleX(math.pi / 2)    # a cylinder's and a revolute joint's z, laid along y
wheels, hinges = [], []
for name, x, y in (('wheel_fl', axle, half_track), ('wheel_fr', axle, -half_track),
                   ('wheel_rl', -axle, half_track), ('wheel_rr', -axle, -half_track)):
    wheel = chrono.ChBody()
    wheel.SetName(name)
    wheel.SetMass(wheel_mass)
    wheel.SetInertiaXX(chrono.ChVector3d(0.7, 1.2, 0.7))
    centre = chrono.ChVector3d(start_x - nose + x, y, wheel_radius)
    wheel.SetPos(centre)
    wheel.SetPosDt(chrono.ChVector3d(speed, 0, 0))
    wheel.SetAngVelParent(chrono.ChVector3d(0, speed / wheel_radius, 0))      # rolling, not sliding
    for mesh in (rim_mesh, tyre_mesh):
        part = chrono.ChVisualShapeModelFile()
        part.SetFilename(mesh)
        wheel.AddVisualShape(part)
    wheel.AddCollisionShape(chrono.ChCollisionShapeCylinder(grip, wheel_radius, wheel_width),
                            chrono.ChFramed(chrono.ChVector3d(0, 0, 0), sideways))
    wheel.EnableCollision(True)
    system.Add(wheel)
    hinge = chrono.ChLinkLockRevolute()
    hinge.Initialize(wheel, car, chrono.ChFramed(centre, sideways))
    system.AddLink(hinge)
    wheels.append(wheel)
    hinges.append(hinge)

# --- the crush zone ------------------------------------------------------------------
# `depth` is how far the nose of the uncrushed car would stand inside the barrier; `folded`
# is the part of it that stays when the load is gone. Loading follows the stiffness up to the
# yield force and the hardening beyond it; unloading follows the stiffness back.
depth = folded = force = 0.0
rec.crumple(car, (1, 0, 0), zone_start, nose, lambda: max(depth, folded))

each_step = look.dress(system)

os.makedirs('data', exist_ok=True)
with open('data/crash.csv', 'w') as log:
    log.write('t,car_speed,depth,folded,force\n')
    while system.GetChTime() < duration - 1e-9:
        each_step()
        depth = max(0.0, car.GetFrameRefToAbs().GetPos().x + nose - barrier_face)
        folded = max(folded, (stiffness * depth - yield_force) / (stiffness + hardening))
        force = max(0.0, stiffness * (depth - folded))
        car.EmptyAccumulator(push)
        car.AccumulateForce(push, chrono.ChVector3d(-force, 0, 0), car.GetPos(), False)
        system.DoStepDynamics(time_step)
        log.write(f'{system.GetChTime():.4f},{car.GetPosDt().x:.4f},{depth:.4f},{folded:.4f},{force:.1f}\n')

rec.physics_ready('data/crash.csv')
rec.first_frame_done()
