Part of the ros skill — read when you need the exact allowed-class list and the
required-in-generated-code contract for a ROS plan.

## API Contract

allowed_classes:
- chros.ChROSPythonManager
- chros.ChROSClockHandler
- chros.ChROSBodyHandler
- chros.ChROSTFHandler
- chros.ChROSDriverInputsHandler
- chros.ChROSCameraHandler
- chros.ChROSLidarHandler
- chros.ChROSGPSHandler
- chros.ChROSAccelerometerHandler
- chros.ChROSGyroscopeHandler
- chros.ChROSMagnetometerHandler
- chros.ChROSIMUHandler
- chros.ChROSViperDCMotorControlHandler
- chros.ChROSHandler
- chros.ChROSPythonInterface

required_in_generated_code:
- Construct `chros.ChROSPythonManager()`, register `ChROSClockHandler()` first, register the plan's handlers, then call `Initialize()` exactly once before the loop. Do NOT import any project package.
- Call `if not ros_manager.Update(time, time_step): break` once per physics step, AFTER the per-step state updates (sensor manager update / vehicle advance / DoStepDynamics) for the scene type.
- The `ChROSPythonManager` + `RegisterHandler(...)` + `Update(...)` chain is **scored core**, never tag it `# review-only`.
- A custom Python handler subclasses `chros.ChROSHandler`, creates its publisher in `Initialize(self, interface)` via `interface.GetNode().create_publisher(...)` returning `True`, publishes in `Tick(self, time)`, and is registered with `RegisterPythonHandler`.
