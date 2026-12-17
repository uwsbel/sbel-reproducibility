# Joint motors, strike clearance and driven bases

Read for prompt-authorized motors or driven bases; apply the relevant rotational, striking or linear-drive section.

### DOF → joint type, and the FULL-motor-link rule

PyChrono rotational motors split into two behaviours:

- `ChLinkMotorRotationSpeed` (prescribed speed) and `ChLinkMotorRotationAngle`
  (prescribed angle) are **FULL motor-links**: they impose the revolute constraint
  themselves. Used alone they fully connect the two bodies, so **do NOT add a separate
  `ChLinkLockRevolute`** at the same pivot (that double-constrains). The slider-crank
  and gear ground-truth demos drive the crank / first gear with a bare
  `ChLinkMotorRotationSpeed` and no companion revolute.
- `ChLinkMotorRotationTorque` applies a torque only; it does NOT constrain the relative
  pose. A torque motor on a free body **does** need a companion `ChLinkLockRevolute`.

```python
# Prescribed-speed motor — a FULL motor-link, no extra revolute needed:
motor = chrono.ChLinkMotorRotationSpeed()
motor.Initialize(rotating_body, ground, chrono.ChFramed(pivot_pos))
motor.SetSpeedFunction(chrono.ChFunctionConst(chrono.CH_PI))   # rad/s
# (alias SetMotorFunction(...) also works on ChLinkMotorRotationSpeed)
sys.AddLink(motor)

# Prescribed-angle motor — also a full motor-link:
motor = chrono.ChLinkMotorRotationAngle()
motor.Initialize(ground, crank, chrono.ChFramed(pivot_pos))
motor.SetAngleFunction(my_angle_function)
sys.Add(motor)
```

```python
# Torque motor — DOES need a companion revolute for the hinge:
joint_pivot = chrono.ChLinkLockRevolute()
frame_origin = chrono.ChFramed(chrono.ChVector3d(0, 0, 0), chrono.QUNIT)
joint_pivot.Initialize(rotating_body, ground, frame_origin)
sys.AddLink(joint_pivot)

motor = chrono.ChLinkMotorRotationTorque()
motor.Initialize(rotating_body, ground, frame_origin)
motor.SetTorqueFunction(chrono.ChFunctionSine(amplitude, frequency))
sys.AddLink(motor)
```

For an arbitrary speed/angle profile, subclass `chrono.ChFunction` and override
`GetVal` (the override name since 9.0.x, unchanged in 10.0's break list — NOT `Get_y`):

```python
class MyAngle(chrono.ChFunction):
    def __init__(self):
        chrono.ChFunction.__init__(self)   # MUST call base ctor
    def GetVal(self, x):                    # x = time; return angle (or speed)
        return -chrono.CH_PI * (1.0 - math.cos(chrono.CH_PI * x / 0.4)) / 2.0

angle_fn = MyAngle()   # keep this reference while the system steps
motor.SetAngleFunction(angle_fn)
```

A temporary subclass instance is garbage-collected while C++ still calls it: the first step
fails with `SWIG director method error. Error detected when calling 'ChFunction.Update'`, the
worker dies natively, or the step never returns. The same holds for every Python
ChFunction/functor/callback subclass.

### An open-loop actuator that keeps driving PAST the strike hits the projectile twice

A torque-driven limb that launches something — a kicking shank, a bat, a striker arm — is usually
given a drive window and a brake window by the plan. If the drive is still on when contact ends,
the limb keeps accelerating along a circle that the projectile's flight line may re-enter, and it
**overtakes and re-hits** the projectile. The second hit is not a bounce and does not look like a
bug: it lofts the object plausibly, so the trajectory stays smooth and only the range, apex and
contact-interval count come out wrong.

Measured: the drive stayed on 19.4 ms past first contact; the boot's
outer parts sweep a 0.455 m circle about the knee while the ball's flight line passes 0.3756 m
from it, so the plate reached **−0.110 m** of "clearance" (i.e. 110 mm INSIDE the ball) at
τ = 0.033 s. The ball was lobbed a second time, landing 3.5 m long with an apex above the frame.
Eleven witnesses failed and every one of them was downstream of that.

**Add a swept-clearance gate at build time, and make it falsifiable.** Sweep the braked
follow-through against the ballistic projectile over the whole sanctioned launch band, take the
minimum plate-to-object distance, and assert it positive:

```python
# G6: the braked limb must never re-enter the projectile's corridor
sweep_clr = min(plate_to_ball(tau) for tau in braked_follow_through_samples)
assert sweep_clr > 0.002, sweep_clr
```

Prove the gate can fail — monkeypatching the old drive window into the same function must score
negative (it scored −0.110 m). A turf/ground clearance witness does NOT cover this: it looks
DOWN at the floor, while this one looks FORWARD along the projectile's corridor.

## Driven bases — motor axis, shutoff, and load path

A shaking/driven base (earthquake table, conveyor, wave paddle) is the sanctioned way
to force motion without violating `motion_authority: physics_driven` — it is an
actuator, not a direct state update. Three traps, each of which cost a round in
a driven stack example:

- **The motor drives its LOCAL Z.** `ChLinkMotorLinear*` has `c_z = true`
  (`ChLinkMotorLinear.h:24`, `motors.md:86` "the Z direction is the motorized one").
  A world-X shaker therefore needs the link frame rotated, and the sign is easy to get
  backwards: `QuatFromAngleY(-pi/2)` maps local +Z to world **-X**. Use `+pi/2` for
  world +X. Never trust the intended axis — assert the **realized** one
  (`GetFrame2Abs()` rotation applied to Z) against the target to ~1e-9. That check
  caught a wrong sign before a run rather than after one.
- **A position motor cannot be switched off at a nonzero command.** Cutting a
  `ChLinkMotorLinearPosition` drive at an arbitrary `t_off` steps the commanded
  position (56 mm in the driven stack example) — the constraint yanks. Stopping at a zero *crossing* is
  the same defect one derivative up: position is continuous but velocity steps from its
  peak. The fix that held is a **symmetric ramp-out**: an envelope that reaches zero
  where `sin` is also zero, so position and velocity are both continuous, only
  acceleration steps, and the base parks **centred**. Size the drive span in whole
  half-cycles so this is possible.
- **Do not let a guided body also rest on the floor.** If a prismatic guide already
  carries all six DOFs, a collision proxy touching the ground puts a unilateral contact
  in parallel with a bilateral load path — the redundancy the "heavy body tied to
  ground" ruling above is about. Shorten the proxy so it hangs from its guide (the driven stack example:
  0.750 -> 0.740 m with the top unchanged, leaving a 10 mm gap). Fix it by GEOMETRY —
  never by `EnableCollision(False)`, which remains a hard-rule violation.
