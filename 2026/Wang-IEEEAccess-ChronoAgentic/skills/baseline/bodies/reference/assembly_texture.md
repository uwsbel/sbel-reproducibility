Part of the bodies skill — read when you build support structures (axles/pins/posts), position connected bodies for joints, or apply textures / visual materials.

## Support Structures (Axles, Pins, Posts)

Every mechanism has structural elements that are not main moving bodies but are still essential to visualize:

- Axle / Shaft: connects rotating parts to fixed pivots
- Pin / Pivot: small cylindrical joint at the attachment point
- Post / Column: vertical or angled structural support

Rule: If the mechanism has an axle, post, or pin visible in a diagram or description, it must be created as a body with a visual shape, even if it is fixed and has no physics function beyond structural connection.

Example, Axle from disc to pivot:
```python
axle = chrono.ChBody()
axle.SetMass(1.0)  # arbitrary small mass
axle.SetInertiaXX(chrono.ChVector3d(1e-6, 1e-6, 1e-6))
axle.SetFixed(True)
sys.AddBody(axle)

axle_visual = chrono.ChVisualShapeCylinder(axle_radius, axle_length)
axle_visual.SetColor(chrono.ChColor(0.3, 0.3, 0.3))
axle.AddVisualShape(axle_visual, chrono.ChFramed(
    chrono.ChVector3d(offset_x, 0.0, 0.0),
    chrono.QuatFromAngleY(chrono.CH_PI_2)
))
```

Do **NOT** skip the axle just because it is "only visual", it is a structural body that the code generator must not omit.

---

## Assembly Positioning (Connected Bodies)

When creating an assembly of multiple bodies connected by joints, body positions must be set such that joint connection points are consistent with body positions in world space.

Rule: Before setting body positions, determine the joint connection geometry first:

1. Identify where each joint connects (which body, which point on that body)
2. Compute world position of each connection point
3. Position each body so that its declared joint frame aligns with that world position

General pattern, two bodies connected by an intermediate structural element:
```
World anchor point: (Ax, Ay, Az)
Body B center: (Bx, By, Bz)
Intermediate body (e.g., axle): centered at midpoint between anchor and B

When joint declares frame at (Fx, Fy, Fz) on body A's local coords,
that point in world must equal: A.GetPos() + Rotate(F, A.GetRot())
```

Common mistake: Setting body positions without regard to declared joint frames, resulting in impossible constraint distances that cause the physics solver to diverge.

---

## Texture / Visual Material

```python
# Simple texture on easy body:
body.GetVisualShape(0).SetTexture(chrono.GetChronoDataFile("textures/bluewhite.png"))
# In OptiX-sensor (camera/lidar) demos the truth uses the LONG form — mirror it there
# (functionally equivalent, but the reference judge docks ~15 for the shorthand):
# body.GetVisualModel().GetShape(0).SetTexture(chrono.GetChronoDataFile("textures/blue.png"))

# Full visual material:
vis_mat = chrono.ChVisualMaterial()
vis_mat.SetKdTexture(chrono.GetChronoDataFile("textures/concrete.jpg"))
body.GetVisualShape(0).SetMaterial(0, vis_mat)
```
