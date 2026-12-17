# API Contract

Part of the driver skill — read when you need the full enumerated list of allowed driver classes, methods, and constants.

allowed_classes:
- veh.ChDriver(veh_obj.GetVehicle())   # subclass for scripted time-based control
- veh.ChInteractiveDriver(veh_obj.GetVehicle())   # scored-core default for catalog vehicles; pair with vis.AttachDriver(driver)
- veh.ChInteractiveDriverIRR(vis)      # 9.0.x back-catalog ONLY — removed in 10.0 (the 9.0.0-era truths use it)
- veh.ChPathFollowerDriver(veh_obj.GetVehicle(), path, "my_path", target_speed)
- veh.ChDataDriver(veh_obj.GetVehicle(), driver_data)
- veh.DriverInputs()
- veh.vector_Entry([...])
- veh.DataDriverEntry(time, steering, throttle, braking)   # optional 5th arg is clutch, not gear
- chrono.ChBody   # fixed-body marker for path-point visualization (sensor-visible)
- chrono.ChVisualShapeSphere

allowed_methods:
- driver.SetSteeringDelta(render_step_size / steering_time)
- driver.SetThrottleDelta(render_step_size / throttle_time)
- driver.SetBrakingDelta(render_step_size / braking_time)
- driver.SetThrottle(value)            # ChDriver subclass, inside Synchronize
- driver.SetSteering(value)
- driver.SetBraking(value)
- driver.SetClutch(value)
- driver.Initialize()
- driver.GetInputs()
- driver.Synchronize(time)
- driver.Advance(step_size)
- driver.GetSteeringController().SetLookAheadDistance(5.0)
- driver.GetSteeringController().SetGains(KP, KI, KD)
- driver.GetSteeringController().GetSentinelLocation()
- driver.GetSteeringController().GetTargetLocation()
- driver.GetSpeedController().SetGains(KP, KI, KD)
- veh.DoubleLaneChangePath(start, length, width, offset, total_length, to_left)
- veh.CirclePath(start, radius, run, left_turn=True, num_turns=1)
- target_marker.SetPos(driver.GetSteeringController().GetTargetLocation())
- target_marker.AddVisualShape(chrono.ChVisualShapeSphere(radius), chrono.ChFramed())
- vis.SetChaseCamera(trackPoint, distance, offset)
- vis.AttachVehicle(veh_obj.GetVehicle())
- vis.AttachDriver(driver)
- vis.Initialize()
- vis.Synchronize(time, driver_inputs)
- terrain.Synchronize(time)
- veh_obj.Synchronize(time, driver_inputs, terrain)

allowed_constants:
- driver_inputs.m_steering
- driver_inputs.m_throttle
- driver_inputs.m_braking
# NOTE: there is NO driver_inputs.m_gear field (AttributeError).
