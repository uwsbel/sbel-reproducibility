"""A car follows an L-shaped road with Chrono's path-following driver."""
import math
import os

import pychrono as chrono
import pychrono.vehicle as veh

import pipeline_runtime as rec

time_step, duration = 2e-3, 12.0
speed = rec.param('speed', 8.0)          # m/s
grip = rec.param('grip', 0.9)            # tyre-road friction
veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')
car = veh.BMW_E90()
car.SetContactMethod(chrono.ChContactMethod_NSC)
car.SetChassisFixed(False)
car.SetInitPosition(chrono.ChCoordsysd(chrono.ChVector3d(-30, 0, 0.5), chrono.QUNIT))
car.SetInitFwdVel(speed)
car.SetTireType(veh.TireModelType_TMEASY)
car.SetTireStepSize(time_step)
car.Initialize()
car.GetChassisBody().SetName('car')
terrain = veh.RigidTerrain(car.GetSystem())
ground = chrono.ChContactMaterialNSC()
ground.SetFriction(grip)
terrain.AddPatch(ground, chrono.CSYSNORM, 300, 300)
terrain.Initialize()

# The road: straight along +X, a left quarter turn of radius 15 m, straight along +Y.
radius = 15.0
points = [chrono.ChVector3d(x, 0, 0.5) for x in (-30, -20, -10, 0)]
points += [chrono.ChVector3d(radius * math.sin(a), radius * (1 - math.cos(a)), 0.5)
           for a in [math.radians(d) for d in range(15, 91, 15)]]
points += [chrono.ChVector3d(radius, radius + d, 0.5) for d in (10, 20, 40, 60)]
path = chrono.ChBezierCurve(chrono.vector_ChVector3d(points))
driver = veh.ChPathFollowerDriver(car.GetVehicle(), path, 'road', speed)
driver.GetSteeringController().SetLookAheadDistance(5.0)
driver.GetSteeringController().SetGains(0.8, 0, 0)
driver.GetSpeedController().SetGains(0.4, 0, 0)
driver.Initialize()

os.makedirs('data', exist_ok=True)
time = 0.0
with open('data/car.csv', 'w') as log:
    log.write('t,x,y,steering,throttle\n')
    while time < duration:
        inputs = driver.GetInputs()
        driver.Synchronize(time)
        terrain.Synchronize(time)
        car.Synchronize(time, inputs, terrain)
        driver.Advance(time_step)
        terrain.Advance(time_step)
        car.Advance(time_step)
        time += time_step
        p = car.GetChassisBody().GetPos()
        log.write(f'{time:.3f},{p.x:.3f},{p.y:.3f},{inputs.m_steering:.3f},{inputs.m_throttle:.3f}\n')
rec.physics_ready('data/car.csv')
