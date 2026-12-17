---
name: urdf
description: Import an external URDF robot (e.g. a Franka Emika Panda arm) via pychrono.parsers.ChParserURDF — mesh-path fixes, position-motor actuation, default contact material, setpoint ramping, and the OptiX mesh-decimation rule. OFF-CONTRACT (the scored truth set has no URDF; truth robots are the built-in Viper/Curiosity/TurtleBot) but VERIFIED runnable on pychrono 9.0.1; expected-good on 10.0 (not re-verified). Read ONLY when the user explicitly asks to import a URDF robot. Triggers — URDF, ChParserURDF, pychrono.parsers, Franka, Panda, robot arm, manipulator, gripper.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: urdf
  tier: feature
  set: skills
---

# Skill: External URDF Import (ChParserURDF)

> **Off-contract — read this first.** The scored truth set has no URDF import: truth robots
> are only the built-in Viper / Curiosity / TurtleBot via `feature/rover`. Route here ONLY
> when the user **explicitly** asks for an external URDF robot — a deliberate **off-skill**
> build (user decision), never a default substitute for a built-in wrapper. The truth-style
> codegen contract, `deliverable.py check`, and `deliverable.py strip` gates do **NOT** apply.
> Verified working demo: `history/franka_panda_tablecloth_removal/` (Panda arm grasping an
> FEA tablecloth — cloth side in `../fea/reference/cloth_grasping.md`).

## Vendored asset

A 7-DOF **Franka Emika Panda** is vendored at `assets/urdf/franka_panda/` (`panda.urdf` +
18 OBJ meshes; 7 revolute arm joints + 2 prismatic finger joints). Source: the flattened
Panda URDF + OBJ meshes from the Bullet dataset — clean relative layout, no xacro.

## Fast path

```python
import pychrono as chrono
import pychrono.parsers as parsers

parser = parsers.ChParserURDF("assets/urdf/franka_panda/panda.urdf")

# BEFORE PopulateSystem: pose, actuation, contact material
parser.SetRootInitPose(chrono.ChFramed(chrono.ChVector3d(0.9, 0.0, 0.0), chrono.QUNIT))
parser.SetAllJointsActuationType(parsers.ChParserURDF.ActuationType_POSITION)  # every joint -> ChLinkMotor
cm = chrono.ChContactMaterialData(); cm.mu = 1.0; cm.Y = 1e4; cm.cr = 0.0
parser.SetDefaultContactMaterial(cm)          # ChContactMaterialData, NOT ChContactMaterialNSC
parser.PopulateSystem(system)

# AFTER PopulateSystem: fetch bodies + motors
parser.GetRootChBody().SetFixed(True)         # bolt the base link down
hand = parser.GetChBody("panda_hand")
arm_fns = []
for jn in ["panda_joint%d" % i for i in range(1, 8)]:
    f = chrono.ChFunctionSetpoint()
    parser.GetChMotor(jn).SetMotorFunction(f)  # SetMotorFunction, NOT SetAngleFunction
    arm_fns.append(f)

# in the sim loop: RAMP the targets (lerp between joint waypoints), update every step
for i, f in enumerate(arm_fns):
    f.SetSetpoint(q_ramped[i], time)
```

## Core rules

### `package://` paths do not resolve
Chrono does not resolve `package://` URIs. Rewrite them relative to the URDF's own
directory: `sed 's#package://meshes/#meshes/#'` (mesh paths resolve against the URDF dir).

### Texture / path repairs (Panda specifics)
The `.mtl` files reference `colors.png` — fetch it alongside the OBJs, and fix the Windows
absolute path (`D:\...colors.png`) in `collision/link6.mtl` to relative. (Already repaired
in the vendored asset.)

### Configure before `PopulateSystem`, fetch after
Actuation type, root pose, and default contact material must be set **before**
`PopulateSystem(system)`; bodies and motors (`GetRootChBody`, `GetChBody`, `GetChMotor`)
are fetched **after**.

### `SetDefaultContactMaterial` takes `ChContactMaterialData`
It wants a `chrono.ChContactMaterialData()` (fields `mu`, `Y`, `cr`), **NOT** a
`ChContactMaterialNSC` instance.

### Position actuation drives via `SetMotorFunction`
`ActuationType_POSITION` turns every joint into a `ChLinkMotor`. Drive it with
`parser.GetChMotor(name).SetMotorFunction(f)` where `f` is a `chrono.ChFunctionSetpoint`
updated by `SetSetpoint(value, time)` — **`SetMotorFunction`, not `SetAngleFunction`**.

### Ramp setpoints — instantaneous jumps diverge
Position motors cannot take an instantaneous large setpoint jump (the arm diverges).
Interpolate between joint waypoints (lerp over a time window) and update the setpoint
every step.

### No IK — probe waypoints with FK
For a fully-actuated arm, skip IK: run a fast FK probe (arm only, no payload) where each
candidate joint pose resolves in one assembly step, and read off the end-effector frame to
pick joint waypoints.

### OptiX decimation (LOAD-BEARING)
Full-resolution URDF visual meshes (7k–21k tris each, ~100k total for the Panda) **crash
the OptiX sensor** with `cudaErrorIllegalAddress`. Decimate every visual OBJ to **~2500
tris** (open3d `simplify_quadric_decimation`) and give it a plain material (the vendored
Panda uses white); originals are kept in `assets/urdf/franka_panda/meshes/visual_orig/`.
The convex collision meshes are fine as-is. After decimation OptiX renders the arm cleanly.

## Allowed API (concise)
- `parsers.ChParserURDF(urdf_path)`; pre-populate: `SetRootInitPose(ChFramed)`,
  `SetAllJointsActuationType`, `SetDefaultContactMaterial(ChContactMaterialData)`;
  `PopulateSystem(system)`.
- post-populate: `GetRootChBody()`, `GetChBody(name)`, `GetChMotor(name)`.
- enums: `parsers.ChParserURDF.ActuationType_POSITION`.
- driving: `chrono.ChFunctionSetpoint` + `SetSetpoint(value, time)`, attached via
  `SetMotorFunction`.

## RL-policy URDF robots (Go2 / G1 / Booster T1) — verified recipes

Worked examples: `history/go2_soccer_match/` (8x Go2, MLP policy),
`history/g1_soccer_match/` (24x G1 12v12, LSTM policy + learned tactical layer), and
`history/t1_soccer_match/` (24x T1, HTWK RoboCup ParameterWalk + keyframe get-up FSM).
Load-bearing rules:

- **Collision geometry must be the TRAINING set, not visual-mesh AABBs** (T1): an
  AABB foot 5 cm short at the heel shifted the support polygon — the whole fleet
  walked backward and fell. Copy the training URDF's collision primitives verbatim.
  **Count the geoms before you trust a vendored URDF** (t1_fall_and_getup, 2026-08-13):
  `assets/urdf/t1` ships **10** coarse boxes/cylinders while the mjlab training MJCF has
  **25** (trunk convex hull, capsules, spheres, and **4 capsules per foot**) — with NO
  knee, thigh, shoulder or upper-arm contact at all, which is most of what a get-up
  actually pushes against. Transplanting the training set is mechanical: MJCF body
  frames equal URDF link frames when the models share an upstream (verify with one
  landmark — the foot geoms and the URDF foot box must bottom out at the same local z),
  MuJoCo `capsule size=(r, HALF-len)` about local Z maps to Chrono
  `ChCollisionShapeCapsule(mat, r, 2*half_len)` (also Z), and a mesh geom becomes
  `ChCollisionShapeConvexHull` over the OBJ vertices. **`GetCollisionModel().Clear()`
  first**, or the parser's shapes and yours both stay live. Independent check that it
  worked: the auto-planted base height should converge on the training keyframe height
  (T1: 0.674 m with the coarse boxes → **0.669 m** vs the keyframe's 0.665 m).
- **A MuJoCo MJCF alone is NOT the training plant — the harness configures it in code.**
  Loading `t1.xml` bare gives a robot that collapses on ice: the default class sets
  `condim="1"` (**frictionless**) and the `collision` subclass only re-enables
  contype/conaffinity, because mjlab applies `CollisionCfg` (condim 6 feet / 3 elsewhere,
  friction, `solref`, priority) at load. Same for actuators (the XML has none — mjlab adds
  `<position>` servos from `BuiltinPositionActuatorCfg`), `armature`, and `<option>`
  (mjlab defaults to `implicitfast` + Newton, the XML block is absent). Reproduce all four
  before concluding anything from a "MuJoCo twin", or you will debug your own harness.
- **Never feed a gait parameter outside its training range** (T1 ParameterWalk:
  freq in [1.2,2.2] — freq=0 "standstill" belongs to a different policy and collapses;
  idle robots march in place instead).
- **Oversized extremity collision boxes that interpenetrate the trunk are time bombs**:
  the constant SMC penalty can resonate a single robot to numerical explosion, and one
  body at 1e16 warps the whole OptiX render (BVH precision). Gate non-essential contact
  bodies (arms) to the modes that need them (get-up), add a divergence sentinel
  (out-of-bounds -> freeze in an underground graveyard) and a |qd| circuit breaker.
- **MuJoCo twin first, Chrono tuning second**: run the policy with YOUR obs builder on
  the training MJCF — if it walks there, the contract code is right and only the plant
  differs. Per-joint motor-sign forensics: extract the geometric joint angle from the
  parent->child relative rotation about the URDF axis and compare to GetMotorAngle
  (gravity droop under weak PD can fake an FK mismatch — don't misdiagnose).
- **Keyframe get-up on position-PD alone tends to stall** (the lighter side of each
  joint absorbs the error): pair keyframes with a capped righting wrench on the trunk
  during GETUP only (documented deviation, go2-stabilizer class) + short-burst torque
  cap x1.6. Verify lying-orientation conventions with a render, not labels.

- **Torque control**: `ActuationType_FORCE` + Python PD every physics step
  (`tau = kp*(q_des - q) - kd*qd`, clip to URDF effort limits), policy at 50 Hz.
- **Motor sign inversion (verified on BOTH robots)**: ChParserURDF's
  `GetMotorAngle()`/torque convention is INVERTED vs the URDF joint axis — multiply
  angle/rate/torque by -1. Verify with a **MuJoCo FK anchor** (same model at the
  default angles, foot/knee positions in the base frame), never a foot-under-hip check.
- **Multi-robot spawn**: one parser per robot; fetch motors by joint name FIRST, then
  rename every body/link with a `pN_` prefix (name lookups are system-wide; earlier
  robots must already be renamed). Strip zero-inertia stub links at vendor time.
- **Recurrent policies (unitree_rl_gym pretrained g1/h1/h1_2 motion.pt)**: the
  TorchScript is a STATEFUL LSTM — naive ONNX export bakes h/c as constants (no memory,
  silent garbage). Re-export STATELESS with explicit `h_in/c_in/h_out/c_out` and a
  dynamic batch axis; the sim owns one (h,c) per robot (zeros at spawn/fall) and batches
  all robots in one `session.run`. Validate with a multi-step recurrent-rollout parity
  check vs the stateful original (not single-step).
- **Spawn height auto-plant**: hold the base fixed, PD-settle the legs to defaults,
  then rigid-shift ALL of the robot's bodies by one dz so the lowest foot-collision
  corner sits ~2 mm above ground, enable collision, release. No hand-measured INIT_Z.
- **Team/appearance colors**: OptiX ignores `ChVisualMaterial` recolor AND `SetColor`
  on parser ModelFile shapes (it loads the OBJ file directly). Bake variants:
  per-team mesh dirs with `mtllib/usemtl` headers + duplicate URDFs pointing at them
  (`assets/urdf/g1/meshes_red|blue/`, `g1_12dof_{red,blue}.urdf`).
- **OptiX triangle budget**: decimate visual meshes so `robots x tris/robot <~ 300k`
  total (24x G1 at ~400 tris/mesh = ~289k renders cleanly at 1280x720, 2 cams).
- **VLM review caveat**: at broadcast distance (~30 px tall) walking humanoids read as
  "falling" to the VLM — judge upright from telemetry (fell events, pelvis z), and
  refute VLM fall claims with stills before iterating.

## Reference
- Worked example: `history/franka_panda_tablecloth_removal/` — Panda + FEA tablecloth
  grasp; the cloth-side recipe (soft-spring node tether, friction pitfalls) is
  `../fea/reference/cloth_grasping.md`.
