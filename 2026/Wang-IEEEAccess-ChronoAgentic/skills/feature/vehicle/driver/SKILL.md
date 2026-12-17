---
name: driver
description: >-
  Drive a vehicle with feedback: the path-following driver that keeps it on a road, and your own
  control on its measured state. Has a script that runs as is.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: veh
  tier: feature
  set: skills
---

# Skill: Vehicle Driver Systems

A vehicle is steered by feedback, not by a timetable. A schedule of steering and
throttle written in advance does not know the car's mass, grip or speed, and the car
leaves the road within seconds. Read the car's state every step and compute the inputs.

## Follow a road

`reference/follow_road.py` runs as is: a BMW follows a straight, a left quarter turn of
15 m radius and another straight at 8 m/s. Measured in a full solve: at most 1.3 m from
the line (it cuts the corner), side slip 5 degrees, 4 s to solve 12 s of driving.

```python
path = chrono.ChBezierCurve(chrono.vector_ChVector3d(points))     # the road's centre line
driver = veh.ChPathFollowerDriver(car.GetVehicle(), path, 'road', target_speed)
driver.GetSteeringController().SetLookAheadDistance(5.0)          # metres ahead it aims at
driver.GetSteeringController().SetGains(0.8, 0, 0)                # P, I, D
driver.GetSpeedController().SetGains(0.4, 0, 0)
driver.Initialize()

while time < duration:
    inputs = driver.GetInputs()            # steering, throttle, braking from the feedback
    driver.Synchronize(time)
    terrain.Synchronize(time)
    car.Synchronize(time, inputs, terrain)
    driver.Advance(time_step)
    terrain.Advance(time_step)
    car.Advance(time_step)                 # steps the system the vehicle owns
    time += time_step
```

- Give the same points to the car's entity in `spec.json` as its `route`, with the
  half-width of the road as `width`. Every launch then reports how far
  the car is from the line and its side slip over time.
- A longer look-ahead is smoother and cuts corners more; a shorter one tracks tighter
  and can oscillate. Space the points a few metres apart through a bend.
- Built-in lines: `veh.CirclePath(start, radius, run, left_turn, turns)`,
  `veh.DoubleLaneChangePath(start, length, width, offset, total, to_left)`
  (`reference/path_follower.md`).

## Your own feedback

When the manoeuvre is more than following a line (a drift, a spin, an emergency stop),
keep the follower for the line and change one input from measured state, or write the
inputs yourself:

```python
inputs = driver.GetInputs()                # or veh.DriverInputs() for full control
inputs.m_throttle = ...                    # 0..1, from the state you read this step
inputs.m_steering = ...                    # -1..1, positive steers left
inputs.m_braking = ...                     # 0..1
```

Read the chassis with `car.GetChassisBody()` (`GetPos`, `GetRot`, `GetPosDt`). Side slip
is the angle between where the car points and where it travels; a drift is a side slip
of tens of degrees held through the bend, which needs the rear tyres to lose grip
(more throttle, less surface friction or a sharper turn-in) and then steering against
the slide. The window between gripping and spinning is narrow: a launch reports
off-route distance and side slip over time, so move speed and grip toward it from one
launch to the next.

A drift has to read in a few stills, not only in the slip column. Ordinary cornering is
5 to 10 degrees of side slip and looks like it; hold well over 20 degrees through most of
the turn, so the car points visibly inside its path. "Around a turn, taking a circular
path" is a whole circle (`veh.CirclePath`), not a hairpin; frame the circle from high and
to one side, close enough that the car is a tenth of the picture or more.

## Reference

- `reference/follow_road.py`, `reference/follow_road_spec.json`: the runnable starting point.
- `reference/path_follower.md`: built-in paths, gains, slalom clearances.
- `reference/data_custom_driver.md`: a recorded input schedule, a `ChDriver` subclass.
- `reference/api.md`: allowed classes and methods.
