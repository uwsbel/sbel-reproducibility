# rotations — patterns

Part of the rotations skill — read when you need component access, Euler/Cardan
conversion, vector ops, frame transforms, or worked placement patterns beyond
the core constructors.

## Component Attributes

PyChrono quaternions use scalar-first storage: `e0` is the scalar (w) part.

```python
q = body.GetRot()   # ChQuaterniond

# Correct attribute access:
w = q.e0   # scalar (w) component
i = q.e1   # x component
j = q.e2   # y component
k = q.e3   # z component
```

**Do NOT use** any of these, they do not exist in PyChrono:

```python
# WRONG — AttributeError:
q.w       # does not exist
q.x       # does not exist
q.y       # does not exist
q.z       # does not exist
q.GetW()  # does not exist
q.GetX()  # does not exist
q.GetY()  # does not exist
q.GetZ()  # does not exist
```

## Euler Angle Conversion

```python
rot = body.GetRot()               # ChQuaterniond
euler = rot.GetCardanAnglesXYZ()  # returns ChVector3d

angle_x = euler.x  # rotation about X-axis [rad]
angle_y = euler.y  # rotation about Y-axis [rad]
angle_z = euler.z  # rotation about Z-axis [rad]
```

## Useful Constants

```python
chrono.QUNIT              # identity quaternion (no rotation)
chrono.Q_ROTATE_Y_TO_Z   # rotate so Y-axis maps to Z-axis
chrono.Q_ROTATE_Y_TO_X   # rotate so Y-axis maps to X-axis
chrono.Q_ROTATE_Z_TO_X   # rotate so Z-axis maps to X-axis
```

On PyChrono 10.0 the module-level `chrono.Q_*` constants are raw SwigPyObject pointers: they
work when passed as an ARGUMENT but expose no Python methods, so
`chrono.Q_ROTATE_Z_TO_X.Rotate(v)` raises AttributeError at build time. Wrap once —
`q = chrono.ChQuaterniond(chrono.Q_ROTATE_Z_TO_X)` — then call `q.Rotate(v)`.

## Rotating Vectors (Coordinate Frame Transforms)

```python
rot = body.GetRot()   # ChQuaterniond

# Body-local → world frame (e.g., attachment point on body to world position)
world_vec = rot.RotateBack(local_vec)

# World → body-local frame
local_vec = rot.Rotate(world_vec)
```

Typical usage, compute world position of a body-local attachment point:

```python
rotor_pos = rotor.GetPos()
rotor_rot = rotor.GetRot()
attach_local = chrono.ChVector3d(0.25, 0, 0)  # point in body frame
attach_world = rotor_pos + rotor_rot.RotateBack(attach_local)
```

## Vector Operations

```python
v = chrono.ChVector3d(x, y, z)
v.Length()              # magnitude (scalar)
v.Cross(other_vec)      # cross product → ChVector3d
v.Dot(other_vec)        # dot product → scalar
# Vector arithmetic: +, -, * (scalar) work as expected
delta = pos2 - pos1     # difference vector
```

## Common Patterns

### Get rotation angle of a body about the Z-axis

```python
rot = body.GetRot()
euler = rot.GetCardanAnglesXYZ()  # ChVector3d
angle_about_z = euler.z           # [rad]
```

### Set body orientation

```python
q = chrono.QuatFromAngleAxis(chrono.CH_PI / 4, chrono.VECT_Z)
body.SetRot(q)
```

### Check if quaternion is normalized

```python
norm = (q.e0**2 + q.e1**2 + q.e2**2 + q.e3**2) ** 0.5
# Should be ~1.0 for a valid rotation quaternion
```

### Initialize joint with a rotated frame

```python
rot = chrono.QuatFromAngleAxis(-chrono.CH_PI / 2, chrono.ChVector3d(0, 1, 0))
frame = chrono.ChFramed(chrono.ChVector3d(x, y, z), rot)
joint.Initialize(body1, body2, frame)
```
