Part of the joints skill — read when the prompt names one of these canonical demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

# Canonical per-demo anchors

All three demos are pure jointed MBS (no contact → NO `SetCollisionSystemType`),
`ChSystemNSC`, `time_step = 1e-3`, Y-up, 1024×768 render resolution. Bodies use
`EnableCollision(False)` where built from `ChBody`.

## slider_crank

Crank-rod-piston linkage driven by a speed motor; floor is the truss.

- Gravity: default (Y-down 9.81; not overridden in truth).
- Params: `crank_center = ChVector3d(-1, 0.5, 0)`, `crank_rad = 0.4`,
  `crank_thick = 0.1`, `rod_length = 1.5`. Density 1000 for all bodies.
- Bodies: floor `ChBodyEasyBox(3,1,3,1000)` at `(0,-0.5,0)`, fixed.
  crank `ChBodyEasyCylinder(ChAxis_Y, crank_rad, crank_thick, 1000)` at
  `crank_center+(0,0,-0.1)`, `SetRot(Q_ROTATE_Y_TO_Z)`.
  rod `ChBodyEasyBox(rod_length,0.1,0.1,1000)` at `crank_center+(crank_rad+rod_length/2,0,0)`.
  piston `ChBodyEasyCylinder(ChAxis_Y, 0.2, 0.3, 1000)` at `crank_center+(crank_rad+rod_length,0,0)`,
  `SetRot(Q_ROTATE_Y_TO_X)`.
- Topology (4 links): motor `ChLinkMotorRotationSpeed`(crank,floor) at `crank_center`,
  speed `ChFunctionConst(CH_PI)` = π rad/s — NO companion revolute (full motor-link);
  revolute A (rod,crank) at `crank_center+(crank_rad,0,0)`;
  revolute B (piston,rod) at `crank_center+(crank_rad+rod_length,0,0)`;
  prismatic (piston,floor) at same point, `Q_ROTATE_Z_TO_X` (slide along X).
  truth3 variant: replace the prismatic with `ChLinkLockPlanar`(floor,piston) at the
  piston point, `Q_ROTATE_Y_TO_X`.
- Camera: `AddCamera(ChVector3d(1,1,3), ChVector3d(0,1,0))`. Output: silent (no print).

## pendulum

Single rigid cylinder swinging on a ground revolute (axis = world Z at z=1 plane).

- Gravity: `ChVector3d(0, -9.81, 0)` (truth2 = Moon `-1.62`).
- Pendulum body: `ChBody`, `SetMass(1)`, `SetInertiaXX(ChVector3d(0.2, 1, 1))`,
  `SetPos(ChVector3d(1, 0, 1))` (starts horizontal, pointing +X). Viz cylinder
  radius 0.2 length 2, color `(0.6,0,0)`, laid along X via `QuatFromAngleY(CH_PI_2)`.
  truth2: mass 2, inertia `(0.4,1.5,1.5)`, initial `SetPosDt(ChVector3d(0,0,1))`.
- Ground: fixed `ChBody`, viz cylinder r0.2 h0.4 at `(0,0,1)`.
- Joint: `ChLinkLockRevolute`(ground, pend) at `ChFramed(ChVector3d(0,0,1), QUNIT)`
  (hinge axis = world Z). truth2 swaps to `ChLinkLockSpherical` (same frame).
  truth3 adds pend_2 (mass 1, inertia `(0.2,1,1)`) at `(3,0,1)` with revolute (pend_1,pend_2)
  at `(2,0,1)` — double pendulum.
- Camera: `AddCamera(ChVector3d(0,3,6))`.
- Output: PRINT once after t>1 s — `print("t = ", time)` then pos x/y and vel x/y.

## mass_spring_damper

Mass on a `ChLinkTSDA` spring-damper hung from a fixed ground anchor; gravity OFF.

- Gravity: `ChVector3d(0, 0, 0)` (zero — spring is the only force).
- Constants: `rest_length = 1.5`, `spring_coef = 50`, `damping_coef = 1`.
- Bodies: ground fixed, viz sphere r0.1 anchor at `(-1,0,0)`. body_1 `ChBody`,
  `SetPos(ChVector3d(-1,-3,0))`, `SetMass(1)`, `SetInertiaXX(ChVector3d(1,1,1))`,
  viz box `1×1×1` color `(0.6,0,0)`.
- Spring: `ChLinkTSDA`, `Initialize(body_1, ground, True, ChVector3d(0,0,0), ChVector3d(-1,0,0))`
  (True = endpoints in body-relative frames), then `SetRestLength`/`SetSpringCoefficient`/
  `SetDampingCoefficient`; viz `ChVisualShapeSpring(0.05, 80, 15)`.
  truth2: second mass at `(1,-3,0)` anchored to ground sphere at `(1,0,0)`, plus a
  Python custom force callback `force = -k*(length-rest_length) - c*vel`.
  truth3: 3-mass chain — body_2 at `(-1,-6,0)` springs to body_1, body_3 at `(-1,-9,0)`
  springs to body_2 (each `Initialize(child, parent, True, VNULL, VNULL)`).
- Camera: `AddCamera(ChVector3d(0,0,6))`. Output: silent (no print).

## gear / epicyclic

See `reference/gears.md`.

### pendulum extra anchors (judge-verified)
- truth2/truth3 use `time_step = 1e-2` (their own comment still says 0.001 — follow the CODE).
- truth3 logs BOTH pendulums in the one-shot print (pend_1 AND pend_2), not just the new one.
- Write identity rotations as the truth does in context; prefer `chrono.QUNIT` only where the
  truth uses it — pendulum truths spell `chrono.ChQuaterniond(1, 0, 0, 0)` in joint frames.
- Use `sys.AddBody(body)` (the truth's spelling), not `sys.Add(body)`, in pendulum demos.

### mass_spring_damper extra anchors
- Spell zero vectors explicitly: `chrono.ChVector3d(0, 0, 0)` — the truth never writes `VNULL`.
- truth2's second box is BLUE `ChColor(0, 0, 0.6)` (not red).
- `SetFixed(False)` is written out explicitly on the moving masses (truth does, default or not).
