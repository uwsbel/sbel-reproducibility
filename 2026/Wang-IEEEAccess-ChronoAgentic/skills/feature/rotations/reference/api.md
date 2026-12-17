# rotations — API contract

Part of the rotations skill — read when you need the authoritative list of
allowed rotation/vector/frame classes, methods, and constants.

## API Contract

allowed_classes:
- chrono.ChQuaterniond
- chrono.ChVector3d
- chrono.ChFramed

allowed_methods:
- body.GetRot()
- q.e0
- q.e1
- q.e2
- q.e3
- rot.GetCardanAnglesXYZ()
- chrono.QuatFromAngleAxis(angle_rad, axis)
- chrono.QuatFromAngleX(ax)
- chrono.QuatFromAngleY(ay)
- chrono.QuatFromAngleZ(az)
- q.SetFromAngleAxis(angle_rad, chrono.ChVector3d(x, y, z))
- rot.RotateBack(local_vec)
- rot.Rotate(world_vec)
- body.GetPos()
- body.SetRot(q)
- v.Length()
- v.Cross(other_vec)
- v.Dot(other_vec)
- joint.Initialize(body1, body2, frame)

allowed_constants:
- chrono.QUNIT
- chrono.Q_ROTATE_Y_TO_Z
- chrono.Q_ROTATE_Y_TO_X
- chrono.Q_ROTATE_Z_TO_X
- chrono.VECT_Z
- chrono.CH_PI
- chrono.CH_PI_2

allowed_utils:
