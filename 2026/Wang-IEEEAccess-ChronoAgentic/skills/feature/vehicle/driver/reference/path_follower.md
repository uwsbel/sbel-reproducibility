# Path-Follower Driver

Part of the driver skill — read when the plan needs autonomous path following with cruise control (`ChPathFollowerDriver`) or one of the built-in path generators.

## Path-Follower Driver (ChPathFollowerDriver)

For autonomous path following with cruise control:

```python
# Create path (ISO double lane change to left)
path = veh.DoubleLaneChangePath(
    start,      # initial position ChVector3d
    13.5,       # length
    4.0,        # width
    11.0,       # offset
    50.0,       # total length
    True        # to left
)

# Create path-following driver
target_speed = 12  # m/s
driver = veh.ChPathFollowerDriver(
    veh_obj.GetVehicle(),
    path,
    "my_path",
    target_speed
)

# Configure controllers
driver.GetSteeringController().SetLookAheadDistance(5.0)
driver.GetSteeringController().SetGains(0.8, 0, 0)   # KP, KI, KD
driver.GetSpeedController().SetGains(0.4, 0, 0)

driver.Initialize()

# In simulation loop
driver_inputs = driver.GetInputs()
driver.Synchronize(time)
driver.Advance(step_size)
```

## Available Paths

```python
veh.DoubleLaneChangePath(start, length, width, offset, total_length, to_left)
# Creates an ISO double lane change maneuver path

veh.CirclePath(start, radius, run, left_turn=True, num_turns=1)
# -> ChBezierCurve. A straight run-in of length `run` from `start`, then a
# circular arc of the given `radius`. `left_turn` selects turn direction;
# `num_turns` is how many full circles. Feed the returned curve to
# ChPathFollowerDriver exactly like DoubleLaneChangePath. (Introspected
# signature: CirclePath(start, radius, run, left_turn=True, num_turns=1).)
```

Example, circular skid-pad path for `ChPathFollowerDriver`:

```python
start = chrono.ChVector3d(0, 0, 0.5)
path = veh.CirclePath(start, 20.0, 10.0, True, 3)   # 20 m radius, 10 m run-in, 3 laps left
driver = veh.ChPathFollowerDriver(veh_obj.GetVehicle(), path, "circle_path", target_speed)
```

## Slalom / Obstacle-Clearance Courses

`ChPathFollowerDriver` cuts corners on a sinusoidal slalom path: at 10 m
waypoint spacing it undershoots each lateral peak by ~0.5 m. Place the
extreme waypoints at the obstacles' x coordinates and size the amplitude
with the corner-cut budgeted in:

```
amplitude = required clearance
          + half vehicle width       # 0.81 m for the Polaris
          + obstacle radius          # 0.21 m for a traffic cone
          + controller corner-cut    # ~0.5 m at 10 m waypoint spacing
```

Validated at 6 m/s on a 5-cone slalom: amplitude ±1.8 m with lookahead 3.0
clears every cone (0/5 hits); ±1.4 m with lookahead 4.0 hits every one
(5/5). In that comparison the longer lookahead cut corners harder — on a
slalom, widen the amplitude rather than raising lookahead to smooth steering.

- On friction μ ≈ 0.85 the feasible amplitude ceiling at 6 m/s is about
  ±2.2 m.
- Keep the speed controller P-only (KI = 0, as in the example above);
  integral windup during braking segments saturates the brakes and stalls
  the vehicle.

Polaris hard parameters (REF height convention, chassis collision box) live
in [`../../wheeled_vehicle/reference/custom_json.md`](../../wheeled_vehicle/reference/custom_json.md)
— do not duplicate them here. Worked example:
`history/outdoor_proving_ground/iteration_002`.

## Curvature-adaptive speed (racing a full circuit / narrow road)

A **fixed** `target_speed` set at construction is a constant cruise target — the driver does not slow for
corners. On a real circuit (a sampled CRG road, a tight closed loop) a fixed fast target oversteers the
tight corners: the follower washes **wide** off the racing line (lateral deviation several metres, steering
pinned to full lock). If the road is the only collision surface (see the terrain skill's "ONE collision
surface" rule) that excursion falls through the world. Fix: vary the desired speed each step, braking for
the tightest corner in a short lookahead window.

```python
# precompute per-centreline-point curvature from the route (heading vs arc length)
cum_s   = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))])
heading = np.unwrap(np.arctan2(np.gradient(route[:, 1]), np.gradient(route[:, 0])))
kappa   = np.convolve(np.abs(np.gradient(heading, cum_s)), np.ones(9) / 9, mode="same")  # smoothed |curvature|

V_MIN, A_LAT = 8.0, 5.0        # floor speed, comfortable lateral accel (m/s^2)
def speed_target(s):           # s = current arc length along the route
    look = 1.6 * TARGET_SPEED  # brake ~1.6 s before the corner
    i0, i1 = int(np.searchsorted(cum_s, s)), int(np.searchsorted(cum_s, s + look))
    kmax = float(np.max(kappa[i0:max(i1, i0 + 1)]))
    v = math.sqrt(A_LAT / kmax) if kmax > 1e-5 else TARGET_SPEED
    return max(V_MIN, min(TARGET_SPEED, v))

# in the loop (every ~10 steps): s = nearest-route arc to the chassis xy
driver.SetDesiredSpeed(speed_target(s))     # ChPathFollowerDriver.SetDesiredSpeed exists
```

Also raise `SetLookAheadDistance` (6 → 8) for steadier tracking on a fast road. Verified on the full
Barber circuit (BMW_E90, road-only collision): fixed 16 m/s falls off a corner at arc ~1170 m; adaptive
speed completes the 3.69 km lap with max lateral deviation **2.06 m** (inside the 3 m road half-width),
running 15.8 m/s on straights and braking to ~10–12 m/s through the tight corners. Break the loop on
lap-complete — a closed route's start/finish seam makes the follower oscillate into a second lap.
Worked example: `history/barber_full_lap/iteration_001`; root-cause notes in the
`crg-racetrack-terrain-single-surface` memory.
