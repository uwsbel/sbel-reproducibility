# Reference: API Contract

Part of the joints skill — read when you need the exact allowed classes, methods, constants, and utils for joints, motors, springs, and gear links.

## API Contract

allowed_classes:
- chrono.ChLinkLockRevolute
- chrono.ChLinkLockPrismatic
- chrono.ChLinkLockLock
- chrono.ChLinkLockSpherical
- chrono.ChLinkLockGear
- chrono.ChLinkLockPlanar
- chrono.ChLinkMotorRotationTorque
- chrono.ChLinkMotorRotationSpeed
- chrono.ChLinkMotorRotationAngle
- chrono.ChLinkTSDA
- chrono.ChFramed
- chrono.ChVector3d
- chrono.ChBody
- chrono.ChVisualShapeSpring
- chrono.ChVisualShapeCylinder
- chrono.ChVisualShapeLine
- chrono.ChLineSegment
- chrono.ChColor
- chrono.ChFunction
- chrono.ChFunctionSine
- chrono.ChFunctionConst

allowed_methods:
- joint.Initialize(body1, body2, chrono.ChFramed(pos, quat))
- joint.Initialize(body1, body2, True, frame1_local_to_body1, frame2_local_to_body2)
- joint.Initialize(body1, body2, chrono.ChFramed(connection_point))
- sys.AddLink(joint)
- motor.Initialize(body_slave, body_master, chrono.ChFramed(pos))
- motor.SetTorqueFunction(chrono.ChFunctionSine(amplitude, frequency))   # ChLinkMotorRotationTorque
- motor.SetSpeedFunction(chrono.ChFunctionConst(speed))                  # ChLinkMotorRotationSpeed
- motor.SetMotorFunction(fn)                                             # alias on speed motor
- motor.SetAngleFunction(fn)                                             # ChLinkMotorRotationAngle
- gear.Initialize(gearA, gearB, chrono.ChFramed())
- gear.SetFrameShaft1(frame); gear.SetFrameShaft2(frame)
- gear.SetTransmissionRatio(r); gear.SetEnforcePhase(True); gear.SetEpicyclic(True)
- class MyFun(chrono.ChFunction): def GetVal(self, x): ...   # custom function override
- spring.Initialize(body1, body2, True, chrono.ChVector3d(x, y, z), chrono.ChVector3d(x, y, z))
- spring.SetRestLength(rest_length)
- spring.SetSpringCoefficient(spring_k)
- spring.SetDampingCoefficient(damping_c)
- spring.AddVisualShape(chrono.ChVisualShapeSpring(coil_radius, resolution, turns))
- frame.SetPos(pos)
- frame.SetRot(quat)
- rod.SetMass(mass)
- rod.SetInertiaXX(chrono.ChVector3d(x, y, z))
- rod.SetFixed(True)
- sys.AddBody(rod)
- rod.AddVisualShape(cyl, chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleY(chrono.CH_PI_2)))
- rod_vis.SetLineGeometry(chrono.ChLineSegment(pos1, pos2))
- rod_vis.SetColor(chrono.ChColor(r, g, b))
- body.AddVisualShape(rod_vis)
- axle.SetPos(axle_pos)
- sys.SetSolverType(chrono.ChSolver.Type_PSOR)
- sys.GetSolver().AsIterative()
- solver.SetMaxIterations(100)
- solver.SetTolerance(1e-10)
- solver.EnableWarmStart(True)
- chrono.QuatFromAngleAxis(angle, axis)
- chrono.QuatFromAngleY(angle)

allowed_constants:
- chrono.QUNIT
- chrono.Q_ROTATE_Z_TO_X
- chrono.VECT_X
- chrono.CH_PI_2
- chrono.CH_PI
- chrono.VNULL
- chrono.ChSolver.Type_PSOR

allowed_utils:
