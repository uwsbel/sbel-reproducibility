Part of the rover skill — read when the prompt names one of these canonical demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

All three share: `ChSystemNSC` + `SetCollisionSystemType(Type_BULLET)`; gravity
`(0,0,-9.81)` (Z-up); collision envelope/margin `0.0025`; ground is a fixed
`ChBodyEasyBox(20,20,1,1000,True,True,mat)` textured `textures/concrete.jpg`.
Loop is time-bounded (`while sys.GetChTime() < time_end`) per `baseline/render`.

## viper
- Rover/driver: `rover = viper.Viper(system)`; `driver = viper.ViperDCMotorControl()`; `rover.SetDriver(driver)`.
- Init pose: `init_pos=(0,0.2,0)`, `init_rot=ChQuaterniond(1,0,0,0)`; `rover.Initialize(ChFramed(init_pos, init_rot))`.
- Ground: rigid box, `SetPos((0,0,-1))` (top at z=-0.5). Camera `AddCamera((0,2.5,1.5),(0,0,1))`.
- `time_step=1e-3`. Per step: `driver.SetSteering(steering)`; `rover.Update()`.
- Steering schedule (truth1): `max_steering=pi/6`; ramp up `2<t<7`: `max*(t-2)/5`; ramp down `7<t<12`: `max*(12-t)/5`; else 0.
- truth2: adds chassis camera (`sens`, `ChFilterVisualize(720,480,...)`). truth3: SCM terrain instead of box — `veh.SCMTerrain(system)`, `SetPlane(ChCoordsysd((0,0,-0.5)))`, `Initialize(length=14, width=4, mesh_resolution=0.02)`, Bekker `SetSoilParameters(0.2e6,0,1.1,0,30,0.01,4e7,3e4)`, `SetPlotType(PLOT_PRESSURE,0,20000)`, straight drive `SetSteering(0.0)`.
- Data output: none (visual only).

## curiosity
- Rover/driver: `rover = robot.Curiosity(system)`; `driver = robot.CuriosityDCMotorControl()`; `rover.SetDriver(driver)` (import `pychrono.robot as robot`).
- Init pose: `init_pos=(0,0.2,0)`, `init_rot=ChQuaterniond(1,0,0,0)`; `rover.Initialize(ChFramed(init_pos, init_rot))`.
- Ground: rigid box, `SetPos((0,0,-0.5))` (top at z=0). Camera `AddCamera((0,3,3),(0,0,0))`.
- `time_step=1e-3`. Per step: `driver.SetSteering(steering)`; `rover.Update()`.
- Steering schedule (truth1): 0 until t=1, then `(time-1)*0.2`.
- truth2/3: add a `ChBodyEasyBox(0.25,5,0.25,1000,...)` obstacle textured `textures/blue.png`; spawn moved to `init_pos=(-5,0.0,0)`; straight drive `SetSteering(0.0)`.
- Data output: none (visual only).

## turtlebot
- Robot: `robot = turtlebot.TurtleBot(system, init_pos, init_rot)` then `robot.Initialize()` — pose in ctor, NO driver object (import `pychrono.robot as turtlebot`).
- Init pose: `init_pos=(0,0.2,0)`, `init_rot=ChQuaterniond(1,0,0,0)`.
- Ground: rigid box, `SetPos((0,0,-1))` (top at z=-0.5). Camera `AddCamera((0,1.5,0.2),(0,0,0.2))`.
- `time_step=2e-3` (note: larger than the rovers). No `rover.Update()` call.
- Control: differential drive via `robot.SetMotorSpeed(speed, wheelID)` with `LEFT_DRIVE_WHEEL=0`, `RIGHT_DRIVE_WHEEL=1`; fire on edge `abs(time - T) < 1e-4`. truth1: t=1 left turn `(L=0, R=-pi)`; t=2 right turn `(L=-pi, R=0)`.
- Data output: truth2 `print()` state (`'robot moving straight'` / `'turning left'` / `'turning right'`); truth3 adds a `ChBodyEasyBox(1,1,1.5,...)` blue obstacle and spawns at `(5,0.0,0)`.

Cross-refs: Viper/Curiosity driver loop `reference/viper_curiosity.md`; TurtleBot
API `reference/turtlebot.md`; chassis sensors `reference/sensors.md`; full API
contract `reference/api.md`.
