Part of the bodies skill — read when you need the full allowed-class / allowed-method contract and canonical examples.

## API Contract

allowed_classes:
- chrono.ChBody
- chrono.ChBodyEasyBox
- chrono.ChBodyEasySphere
- chrono.ChBodyEasyCylinder
- chrono.ChVisualShapeBox
- chrono.ChVisualShapeSphere
- chrono.ChVisualShapeCylinder

allowed_methods:
- body.SetMass(mass)
- body.SetInertiaXX(vec)  # moment of inertia
- body.SetFixed(True)  # fix body in place (ground, wall, etc.)
- body.SetPos(vec)  # set position
- body.SetRot(quat)  # set rotation
- body.SetAngVelParent(vec)  # set angular velocity in parent/world frame

canonical_examples:
- Fixed ground body: body.SetFixed(True); sys.AddBody(body)
- Body with initial velocity: body.SetAngVelParent(chrono.ChVector3d(10, 0, 0))
