"""A ball rolls across a table (skeleton: replace the scene, keep the shape)."""
import os

import pychrono as chrono

import look
import pipeline_runtime as rec

# --- parameters (SI units) -------------------------------------------------------
time_step = 1e-3          # s
duration = 3.0            # s, must equal spec.json "duration"

# --- system ------------------------------------------------------------------------
system = chrono.ChSystemNSC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))   # Z is up
system.SetMinBounceSpeed(0.05)   # required with restitution: without it resting bodies can sink
# Collision envelope and margin, set after the system (its constructor resets them to
# 0.03 / 0.01): envelope well under the smallest gap, margin under the thinnest shape.
chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.01)
chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.005)

material = chrono.ChContactMaterialNSC()
material.SetFriction(0.4)
material.SetRollingFriction(0.001)

# Every body named in spec.json needs SetName with the same name. Shapes and sizes are
# decided here; surfaces, light and cameras are in look.py.
ground = chrono.ChBodyEasyBox(8, 6, 0.1, 1000, True, True, material)
ground.SetName('ground')
ground.SetPos(chrono.ChVector3d(0, 0, -0.05))        # top face at z = 0
ground.SetFixed(True)
system.Add(ground)

wall = chrono.ChBodyEasyBox(8, 0.1, 3, 1000, True, False)      # the setting: a room
wall.SetName('wall')
wall.SetPos(chrono.ChVector3d(0, 3, 1.5))
wall.SetFixed(True)
system.Add(wall)

# One body per object, built from the parts that make it recognisable: a table is a
# top and four legs, each part a visual shape plus a collision shape on the same body.
top_length, top_width, top_thickness, table_height, leg = 2.0, 0.9, 0.04, 0.75, 0.06
table = chrono.ChBodyEasyBox(top_length, top_width, top_thickness, 700, True, True, material)
table.SetName('table')
table.SetPos(chrono.ChVector3d(0, 0, table_height - top_thickness / 2))   # top face at table_height
table.SetFixed(True)
leg_height = table_height - top_thickness
for sx in (-1, 1):
    for sy in (-1, 1):
        at = chrono.ChFramed(chrono.ChVector3d(sx * (top_length / 2 - leg), sy * (top_width / 2 - leg),
                                               -(top_thickness + leg_height) / 2))
        table.AddVisualShape(chrono.ChVisualShapeBox(leg, leg, leg_height), at)
        table.AddCollisionShape(chrono.ChCollisionShapeBox(material, leg, leg, leg_height), at)
system.Add(table)

ball_radius = 0.05
ball = chrono.ChBodyEasySphere(ball_radius, 400, True, True, material)
ball.SetName('ball')
ball.SetPos(chrono.ChVector3d(-0.8, 0, table_height + ball_radius))   # resting on the table
ball.SetPosDt(chrono.ChVector3d(0.3, 0, 0))          # initial velocity, set after construction
ball.SetAngVelParent(chrono.ChVector3d(0, 0.3 / ball_radius, 0))   # rolling, not sliding
system.Add(ball)

# --- look --------------------------------------------------------------------------
# After every body exists. Returns what to call once per step (it updates the sensors).
each_step = look.dress(system)

# --- run ---------------------------------------------------------------------------
os.makedirs('data', exist_ok=True)
with open('data/ball.csv', 'w') as log:
    log.write('t,x,z,speed\n')
    while system.GetChTime() < duration - 1e-9:
        each_step()
        system.DoStepDynamics(time_step)
        p, v = ball.GetPos(), ball.GetPosDt()
        log.write(f'{system.GetChTime():.4f},{p.x:.5f},{p.z:.5f},{v.Length():.5f}\n')

rec.physics_ready('data/ball.csv')
rec.first_frame_done()
