# TurtleBot — different API (pose in ctor, no driver, no Update)

Part of the rover skill — read when building a TurtleBot / differential-drive
bot; its interface differs from Viper/Curiosity.

## TurtleBot: DIFFERENT API (pose in ctor, no driver, no Update)

TurtleBot has a distinct interface. The init pose is passed to the
constructor (not to `Initialize`), `Initialize()` takes **NO** argument,
there is **NO** driver and **NO** `Update()`; you command each wheel's motor
speed directly with `SetMotorSpeed(rad_speed, wheel_id)`:

```python
init_pos = chrono.ChVector3d(0, 0.2, 0)
init_rot = chrono.ChQuaterniond(1, 0, 0, 0)
robot_tb = robot.TurtleBot(system, init_pos, init_rot)   # pose in CONSTRUCTOR
robot_tb.Initialize()                                    # no-arg

time_step = 2e-3       # TurtleBot uses 2e-3 (Viper/Curiosity use 1e-3)
LEFT_DRIVE_WHEEL  = 0  # WheelID: 0 = LEFT
RIGHT_DRIVE_WHEEL = 1  #          1 = RIGHT

time = 0
while vis.Run():
    # SetMotorSpeed(rad_speed, wheel_id) — rad/s per wheel; drives differential
    if abs(time - 1.0) < 1e-4:
        robot_tb.SetMotorSpeed(0,        LEFT_DRIVE_WHEEL)    # pivot: left turn
        robot_tb.SetMotorSpeed(-math.pi, RIGHT_DRIVE_WHEEL)
    if abs(time - 2.0) < 1e-4:
        robot_tb.SetMotorSpeed(-math.pi, LEFT_DRIVE_WHEEL)    # pivot: right turn
        robot_tb.SetMotorSpeed(0,        RIGHT_DRIVE_WHEEL)

    time += time_step
    vis.BeginScene(); vis.Render(); vis.EndScene()
    system.DoStepDynamics(time_step)        # NO robot_tb.Update() — it has none
```

Key TurtleBot differences (do NOT cross-wire with Viper/Curiosity):

| Concern         | Viper / Curiosity                     | TurtleBot                              |
|-----------------|----------------------------------------|----------------------------------------|
| Init pose       | `Initialize(ChFramed(pos, rot))`       | pose in constructor; `Initialize()` no-arg |
| Driver          | `SetDriver(...DCMotorControl())`       | none                                   |
| Per-step call   | `SetSteering(a)` + `rover.Update()`    | `SetMotorSpeed(rad_s, wheel_id)`, NO Update |
| Wheel command   | implicit DC drive + steering           | explicit per-wheel rad/s (0=LEFT, 1=RIGHT) |
| Typical dt      | 1e-3                                   | 2e-3                                   |

## No chassis accessor — fetch `chassis_body` by name

`robot.TurtleBot` exposes NO chassis getter (only `Initialize`, `SetMotorSpeed`,
`GetActiveWheelSpeed/AngVel`). To attach anything to the chassis (a tray, a
sensor offset frame) or log its pose, fetch the body by name AFTER
`Initialize()`:

```python
chassis = next(b for b in system.GetBodies() if b.GetName() == "chassis_body")
```

TurtleBot adds 26 bodies to the system; the chassis is named `chassis_body`.

## The casters carry the machine — the drive wheels never touch

**This wrapper cannot drive on a flat rigid floor as shipped.** The two passive
caster bodies (`FPWheel_body` / `RPWheel_body`) have an effective collision
radius of **0.0320 m** against a drive-wheel radius of ~0.0374 m, so their
bottoms sit **9.4–11.9 mm BELOW** the drive wheels. The machine rests on its
casters, the drive wheels spin free, and it stalls.

Neither spawn height nor pitch can fix it: raising the body translates caster and
drive wheel together, and there is a caster at **both** `x = ±0.115`, so lifting
one presses the other down. The only fix is to shrink the caster collision:

```python
casters = [b for b in system.GetBodies()
           if b.GetName() in ("FPWheel_body", "RPWheel_body")]
assert len(casters) == 2
for c in casters:                     # 0.0374 (drive r) - 0.0201 (caster centre) - 0.0015 (gap)
    c.GetCollisionModel().Clear()     # visual mesh untouched — collision proxy only
    c.GetCollisionModel().AddSphere(mat, 0.0186, chrono.ChVector3d(0, 0, 0))
```
Shrink, never disable: with both casters non-colliding the machine is a
two-point stand with unconstrained pitch. At r = 0.0186 a caster re-engages
after 0.747° of pitch, so fore-aft support is always within reach.

**This defect masquerades as everything else.** In a mobile robot example it cost ~10
iterations disguised as a load-dependent rolling radius, a CG equilibrium, a
d'Alembert pitching moment and a "latched" −3.6° carrier attitude — all of which
were the machine sinking until the drive wheels touched. An under-converged
contact solve (PSOR at 150 iterations, ~1030 contacts) let it sink far enough to
drive, so raising the solver budget *removed* the traction and exposed the real
geometry. **Verify support before trusting any pace number:** the lowest platform
body must be `LDWheel_body`/`RDWheel_body`, and the phase-independent test is
`wheel_centre_z − realized v/ω ≈ floor` (±0.002 m). Do NOT test AABB min-z: it is
rotation-phase dependent and reads 0.0304 m low mid-roll on an unmoved machine.

Any `v/ω` ratio here is a **support state, not a radius** — the mobile robot example measured
0.0124, 0.0205, 0.0223 and 0.0392 on the same platform. Only 0.0392 (the
geometric value) is real, and only while the drive wheels bear.

## `wheel_mat` is the 4th constructor argument — omit it and you get µ 0.4

The 3-argument form leaves all 26 bodies on Chrono's **default µ 0.4**, and
`CombineFriction` is `min()`, so a declared floor friction of 0.75 is silently
composited down to 0.4 at every drive contact. Pass the material explicitly.

## `ChLinkMotorRotationSpeed` integrates its setpoint into a position constraint

The motor constructs with `avoid_angle_drift = true`: it time-integrates the
commanded speed and imposes that **angle** positionally as well. Every step the
wheel is held back — by contact, by a welded payload, by a redundant constraint —
the setpoint angle keeps integrating while the realized angle lags, and the
positional constraint chases a deficit that only grows. In a mobile robot example the wheel
command diverged **12 → 2632 rad/s** with an e-folding time of ~0.84 s, driving
the chassis to 142 g. Actual *exceeds* command (catching up, not overshooting),
the excess e-folds rather than saturating, and it is speed-independent — and it
survives a solver change, because a perfectly converged step still satisfies a
setpoint that has drifted from the physics. Disable it:

```python
for lk in system.GetLinks():
    m = chrono.CastToChLinkMotorRotationSpeed(lk)
    if m: m.AvoidAngleDrift(False)
```
Cost: once per wheel revolution the constraint frame is rebuilt from the
*wrapped* relative angle, so the residual is discontinuous for exactly one step —
a single-step velocity jump. Bounded and local; the windup is not.
