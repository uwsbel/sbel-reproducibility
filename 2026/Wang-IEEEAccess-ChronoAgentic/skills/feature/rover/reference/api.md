# API Contract — rover

Part of the rover skill — read when you need the full allowed-API surface for
Viper / Curiosity / TurtleBot rovers.

## API Contract

allowed_classes:
- chrono.ChSystemNSC
- chrono.ChContactMaterialNSC
- chrono.ChBodyEasyBox
- chrono.ChFramed
- chrono.ChVector3d
- chrono.ChQuaterniond
- chrono.ChColor
- robot.Viper
- robot.ViperDCMotorControl
- robot.Curiosity
- robot.CuriosityDCMotorControl
- robot.TurtleBot
- sens.ChSensorManager
- sens.ChCameraSensor
- sens.ChLidarSensor
- veh.SCMTerrain

allowed_methods:
- system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
- system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
- system.Add(ground)
- system.DoStepDynamics(time_step)
- system.GetChTime()
- chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.0025)
- chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.0025)
- chrono.ChBodyEasyBox(20, 20, 1, 1000, True, True, ground_mat)
- ground.SetPos(chrono.ChVector3d(0, 0, -1))
- ground.SetFixed(True)
- ground.GetVisualShape(0).SetTexture(chrono.GetChronoDataFile("textures/concrete.jpg"))
- robot.Viper(system)
- robot.ViperDCMotorControl()
- rover.SetDriver(driver)
- rover.Initialize(chrono.ChFramed(init_pos, init_rot))
- rover.Update()
- rover.GetChassis().GetBody()
- driver.SetSteering(angle)
- robot.TurtleBot(system, init_pos, init_rot)
- robot_tb.Initialize()
- robot_tb.SetMotorSpeed(rad_speed, wheel_id)
- manager.AddSensor(cam)
- manager.Update()
- veh.SCMTerrain(system)
- terrain.SetPlane(chrono.ChCoordsysd(chrono.ChVector3d(0, 0, -0.5)))
- terrain.Initialize(length, width, delta)
- terrain.SetSoilParameters(...)

allowed_constants:
- chrono.ChCollisionSystem.Type_BULLET
- chrono.CameraVerticalDir_Z
- veh.SCMTerrain.PLOT_PRESSURE

canonical_examples:
- Viper on rigid terrain: rover = robot.Viper(system); driver = robot.ViperDCMotorControl(); rover.SetDriver(driver); rover.Initialize(chrono.ChFramed(chrono.ChVector3d(0,0.2,0), chrono.ChQuaterniond(1,0,0,0)))
- TurtleBot differential drive: robot_tb = robot.TurtleBot(system, init_pos, init_rot); robot_tb.Initialize(); robot_tb.SetMotorSpeed(-math.pi, 1)
