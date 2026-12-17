# fea — contact surfaces, node↔body constraints, breakable joints

Part of the fea skill — read when an FEA mesh must collide with rigid bodies,
tie its nodes to bodies/ground, apply node forces, or break a joint under load.

## FEA Contact Surfaces

FEA meshes need explicit contact surfaces to interact with rigid bodies. A pure
jointed FEA scene (beam, rotor, buckling, no rigid-body contact) does not call
`SetCollisionSystemType`; add it only when a contact surface must collide.

### For Beam Elements: Node Cloud

```python
contact_mat = chrono.ChContactMaterialSMC()
contact_mat.SetFriction(0.5)
contact_mat.SetYoungModulus(1e7)

ct = fea.ChContactSurfaceNodeCloud(contact_mat)
ct.AddAllNodes(mesh, contact_radius)   # radius around each node
mesh.AddContactSurface(ct)
```

#### A node cloud on light nodes: size Kn and Gn from the node mass

`ChContactNodeXYZ::GetContactableMass()` returns 1 kg whatever the node weighs
(`ChContactSurfaceNodeCloud.h:130`, a TODO in Chrono). The SMC damping term uses that
mass, and the normal force is clamped at zero, so on a cable node of 1e-5 kg the damper
pushes the node out faster than it came in: energy grows on every contact (see
[contact stability](contact_stability.md) for the source lines). A tetherball cord
winding on its pole took the ball to 60 m/s and 4.4 m high from a 6 J paddle hit.

What made it bounded and decaying, with `SetContactForceModel(Hooke)` and
`UseMaterialProperties(False)`:

- `Gn` of the cord's material tiny, about 0.4 1/s (it is multiplied by the 1 kg stub),
  while the rigid bodies keep their own value (25 1/s).
- `Kn` of the cord's material below `m_node / dt**2`, asserted at build:
  `omega_dt = sqrt(kn_cord / m_node) * dt; assert omega_dt < 1`.
- A small step (5e-5 s) and a node radius of about 2 cm, on the nodes that can touch.

Coarsening the cord or making it stiffer did not cure it; sizing the contact did.

The node cloud is spheres on the nodes and nothing between or beside them: a beam has
no width, and a body smaller than the node spacing passes between two nodes. For a
plate or plank touched across its width use a shell with a surface mesh
([Plate with face contact](shell_plate.md)).

### For Shell and Tetrahedral Elements: Surface Mesh

```python
contact_surf = fea.ChContactSurfaceMesh(contact_mat)
contact_surf.AddFacesFromBoundary(mesh, 0.002)  # sphere-swept thickness
mesh.AddContactSurface(contact_surf)
```

## Node ↔ Body / Ground Constraints

These are the constraints that tie FEA nodes to rigid bodies, ground (a fixed
truss), or each other. The class names below are unchanged 9.0.x → 10.0:
**`ChLinkPointFrame`** no longer exists; it is **`fea.ChLinkNodeFrame`**.

| Purpose | Class | Init |
|---|---|---|
| Hinge an xyz node to a body/ground (3 translational DOF) | `fea.ChLinkNodeFrame` | `.Initialize(node, body)` (optional `pos`) |
| Rigidly fix a node to a body (all 6 DOF) | `chrono.ChLinkMateFix` | `.Initialize(node, body)` |
| General node↔body/node coupling, selectable DOF | `chrono.ChLinkMateGeneric` | `.Initialize(node, other, False, frameA, frameB)` |

```python
# Pin an ANCF-cable end node to a fixed truss (cable demo):
truss = chrono.ChBody(); truss.SetFixed(True); sys.Add(truss)
hinge = fea.ChLinkNodeFrame()
hinge.Initialize(builder.GetLastBeamNodes().back(), truss)
sys.Add(hinge)

# Rigidly weld a flywheel body to a mid-beam node (rotor demo):
weld = chrono.ChLinkMateFix()
weld.Initialize(node_mid, flywheel_body)
sys.Add(weld)

# General constraint: clamp a node to ground in selected DOF (beam demo).
# 6-bool ctor OR SetConstrainedCoords both work:
constr = chrono.ChLinkMateGeneric()
constr.Initialize(node, truss, False, node.Frame(), node.Frame())
sys.Add(constr)
constr.SetConstrainedCoords(True, True, True,    # tx, ty, tz
                            True, True, True)    # rx, ry, rz
```

`ChLinkMateGeneric` also accepts the selected DOF directly in its constructor,
`chrono.ChLinkMateGeneric(False, True, True, False, True, True)`, as in the rotor
bearing. Either form is fine; pick one and keep it consistent.

### Node forces / torques

Apply loads directly to an `xyzrot` node:
```python
node.SetForce(chrono.ChVector3d(4, 2, 0))    # N
node.SetTorque(chrono.ChVector3d(0, -0.04, 0))  # Nm
```

### Mesh registration (always)

`sys.Add(mesh)` is mandatory; shells additionally need `sys.Setup(); sys.Update()`
before the loop, and a pre-solve `sys.DoStaticLinear()` is valid (rotor).

## Breakable Constraints

Use `ChLinkMateGeneric` to join two FEA meshes (or an FEA mesh and a rigid body) with a constraint that can be broken when reaction forces exceed a threshold.

```python
# Join top of lower trunk to bottom of upper trunk
lnk = chrono.ChLinkMateGeneric()
lnk.Initialize(node_top, node_bot, False,
               node_top.Frame(), node_bot.Frame())
lnk.SetConstrainedCoords(True, True, True, True, True, True)  # all 6 DOF
lnk.SetName("breakable_joint")
sys.Add(lnk)
```

### Break Check in Simulation Loop

```python
# Initialize broken = False before the loop.
if not broken:
    reaction = lnk.GetReaction2()  # keep the by-value wrench alive
    M = reaction.torque.Length()
    if M > break_threshold:
        sys.RemoveLink(lnk)
        broken = True
        # Release the constraint/load that was driving the fracture in this step.
        print(f"Joint snapped! M={M:.0f} > {break_threshold}")
```

### Breaking a constraint: `sys.RemoveLink()` — `SetBroken` / `SetDisabled` can blow the solver up

To fracture a beam, build it as two halves joined at the break plane and release that joint when
the reaction exceeds the rupture value (hold `reaction = link.GetReaction2()` first, then read
`reaction.torque.Length()` for a bending failure or `reaction.force` for tension). **How** you release it matters, and the failure mode is
catastrophic rather than subtle. Measured side by side on a `ChLinkMateGeneric` between two FEA
nodes under HHT + Pardiso:

| Release | Next step | Step after |
|---|---|---|
| `SetBroken(True)` | both nodes at ~1e50 | NaN |
| `SetDisabled(True)` | both nodes at ~1e50 | NaN |
| `sys.RemoveLink(link)` | clean separation | keeps integrating |

`SetBroken` **is** fine on `fea.ChLinkNodeNode` with the sparse-QR / `EulerImplicitLinearized`
ANCF pairing — a snapping rope works that way. So this is specific to the link type and solver,
not a blanket rule; when in doubt, `RemoveLink` is the one that survives both.

## Scenario recipes

These apply to one shape of FEA scene each, not to FEA generally.

- **A rigid body riding a beam — constrain all 6 DOF, or it becomes an inverted pendulum.**
  A block attached to a beam node with translation-only constraints can rotate about the
  attachment point. If the link frame sits on the beam surface and the block's centre is above
  it, that is an inverted pendulum: it tips, and its centre fell 0.136 m relative to a plank that
  had sagged only 0.058 m. Constrain all six. For a symmetric central load this costs no
  accuracy — the mid-span slope of a simply-supported beam is zero by symmetry, so the rotational
  constraint carries no moment in the settled state.
- **Brittle fracture** — the single ratio that sets both how little the member bends and how far
  the pieces fly, plus the two staging mistakes (release the supports; give the fragments
  somewhere to land): [reference/penalty_and_fracture.md](penalty_and_fracture.md) → "Designing a brittle break".
- **Cloth, and a gripper grasping it**: [reference/cloth_grasping.md](cloth_grasping.md).
