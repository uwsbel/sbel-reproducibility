Part of the sim_loop skill — read when you need to set initial body state, or read body / motor / spring state inside the loop (e.g. to build a physics print log), or need the exact API contract / timestep config.

## API Contract

allowed_methods:
- sys.DoStepDynamics(dt)  # timestep passed as argument, NOT on system object

canonical_examples:
- ChSystemNSC -> sys.DoStepDynamics(dt) with dt=0.001 for high-precision MBS

## System Timestep Configuration

Timestep is set per-call, **NOT** on the system object. `dt` is passed as the
argument to `sys.DoStepDynamics(dt)`.

Common solver/timestepper settings (if needed):
```python
sys.SetTimestepperType(chrono.ChTimestepper.Type_EULER)  # default
# Other types: Type_BDF, Type_RK45, etc.
```

## Timed Stop

```python
duration = float  # simulation duration [s]
if sys.GetChTime() > duration:
    vis.GetDevice().closeDevice()
```

## Setting Initial Body State

```python
body.SetPos(chrono.ChVector3d(x, y, z))              # position
body.SetRot(chrono.QuatFromAngleZ(angle))             # orientation
body.SetPosDt(chrono.ChVector3d(vx, vy, vz))         # linear velocity
body.SetLinVel(chrono.ChVector3d(vx, vy, vz))         # linear velocity (alias for SetPosDt)
body.SetAngVelParent(chrono.ChVector3d(wx, wy, wz))   # angular velocity in world frame
```

## Reading Body State

```python
body.GetPos()              # ChVector3d position
body.GetPosDt()            # ChVector3d velocity
body.GetLinVel()           # ChVector3d velocity (alias for GetPosDt)
body.GetRot()              # ChQuaterniond orientation
body.GetAngVelParent()     # ChVector3d angular velocity in world frame
```

## Reading Motor State

```python
# Rotational motors (ChLinkMotorRotation*)
motor.GetMotorAngle()     # integrated angle [rad]
motor.GetMotorAngleDt()   # angular speed [rad/s]
motor.GetMotorAngleDt2()  # angular acceleration [rad/s²]

# Linear motors (ChLinkMotorLinear*)
motor.GetMotorPos()       # linear position [m]
motor.GetMotorPosDt()     # linear speed [m/s]
motor.GetMotorPosDt2()    # linear acceleration [m/s²]
```

## Reading Spring State

```python
spring.GetLength()    # current length [m]
spring.GetVelocity()  # extension rate [m/s]
spring.GetForce()     # current force [N]
```
