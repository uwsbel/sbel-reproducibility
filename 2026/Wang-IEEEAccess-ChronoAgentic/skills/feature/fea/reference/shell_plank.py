"""A steel ball lands off the centre line of a plywood plank and bends it.

The plank is an ANCF shell with contact on its whole face, so the ball is carried where
it lands across the width, 90 mm from the centre line.
"""
import math
import os

import pychrono as chrono
import pychrono.fea as fea
import pychrono.pardisomkl as mkl

import look
import pipeline_runtime as rec

time_step = 1e-4          # s
duration = 1.0            # s, must equal spec.json "duration"
length, width, thick, span = 2.0, 0.25, 0.009, 1.6      # m
young, density = 1.0e10, 600.0                          # plywood
nx, ny = 32, 4
plank_z = 0.60
ball_radius, drop, ball_y = 0.06, 0.6, 0.09

system = chrono.ChSystemSMC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
system.UseMaterialProperties(False)                     # the explicit stiffnesses below
system.SetContactForceModel(chrono.ChSystemSMC.Hooke)
chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.002)
chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.001)
system.SetSolver(mkl.ChSolverPardisoMKL())
system.SetTimestepper(chrono.ChTimestepperEulerImplicitLinearized(system))


def contact(stiffness, mass):
    made = chrono.ChContactMaterialSMC()
    made.SetFriction(0.5)
    damping = 2 * 0.3 * math.sqrt(stiffness * mass)
    made.SetKn(stiffness)
    made.SetKt(stiffness)
    made.SetGn(damping)
    made.SetGt(damping)
    return made


hard = contact(2.0e6, 7.0)
floor = chrono.ChBodyEasyBox(8, 5, 0.1, 2000, True, True, hard)
floor.SetName('floor')
floor.SetPos(chrono.ChVector3d(0, 0, -0.05))
floor.SetFixed(True)
system.Add(floor)

supports = []
for sign, name in ((-1, 'support_left'), (1, 'support_right')):
    pier = chrono.ChBodyEasyBox(0.12, 0.34, plank_z - thick / 2, 2000, True, False)
    pier.SetName(name)
    pier.SetPos(chrono.ChVector3d(sign * span / 2, 0, (plank_z - thick / 2) / 2))
    pier.SetFixed(True)
    system.Add(pier)
    supports.append(pier)

# --- the plank: a grid of ANCF shell elements --------------------------------------
mesh = fea.ChMesh()
mesh.SetAutomaticGravity(True)
dx, dy = length / nx, width / ny
nodes = [[fea.ChNodeFEAxyzD(chrono.ChVector3d(-length / 2 + i * dx, -width / 2 + j * dy, plank_z),
                            chrono.ChVector3d(0, 0, 1)) for j in range(ny + 1)] for i in range(nx + 1)]
for row in nodes:
    for node in row:
        mesh.AddNode(node)
ply = fea.ChMaterialShellANCF(density, young, 0.3)
elements = []
for i in range(nx):
    for j in range(ny):
        element = fea.ChElementShellANCF_3423()
        element.SetNodes(nodes[i][j], nodes[i + 1][j], nodes[i + 1][j + 1], nodes[i][j + 1])
        element.SetDimensions(dx, dy)
        element.AddLayer(thick, 0.0, ply)
        element.SetAlphaDamp(0.002)
        mesh.AddElement(element)
        elements.append(element)

# Contact on the whole face. Its stiffness comes from the mass of one node and the step:
# a contact cycle of about 25 steps.
node_mass = density * length * width * thick / ((nx + 1) * (ny + 1))
face = fea.ChContactSurfaceMesh(contact(node_mass * (2 * math.pi / (25 * time_step)) ** 2, node_mass))
face.AddFacesFromBoundary(mesh, thick / 2)
mesh.AddContactSurface(face)
system.Add(mesh)

# Simply supported: the row over one pier pinned, the row over the other free along the plank.
over = round((length - span) / 2 / dx)
ties = []
for node in nodes[over]:
    tie = fea.ChLinkNodeFrame()
    tie.Initialize(node, supports[0])
    system.Add(tie)
    ties.append(tie)
for node in nodes[nx - over]:
    tie = fea.ChLinkNodeFrameGeneric(False, True, True)
    tie.Initialize(node, supports[1])
    system.Add(tie)
    ties.append(tie)

panels = rec.shell(system, nodes, thick, 'plank')        # what the cameras see of the plank

ball = chrono.ChBodyEasySphere(ball_radius, 7800.0, True, True, hard)
ball.SetName('ball')
ball.SetPos(chrono.ChVector3d(0, ball_y, plank_z + thick / 2 + ball_radius + drop))
system.Add(ball)

each_step = look.dress(system)

os.makedirs('data', exist_ok=True)
middle = nodes[nx // 2][ny // 2]
with open('data/plank.csv', 'w') as log:
    log.write('t,ball_z,deflection\n')
    while system.GetChTime() < duration - 1e-9:
        each_step()
        system.DoStepDynamics(time_step)
        log.write(f'{system.GetChTime():.4f},{ball.GetPos().z:.5f},{plank_z - middle.GetPos().z:.5f}\n')

rec.physics_ready('data/plank.csv')
rec.first_frame_done()
