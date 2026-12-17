# Driver Visualization (path points, chase camera)

Part of the driver skill — read when the plan needs to visualize the steering-controller target/sentinel points or configure the chase camera.

## Visualizing Path Controller Points (renderer-agnostic, idiomatic)

The steering controller exposes its sentinel and target points (verified on
`ChSteeringController`: `GetSentinelLocation()`, `GetTargetLocation()`). Use a
renderer-agnostic marker — no low-level scene-node calls:
create a fixed `ChBody` carrying a `ChVisualShapeSphere` and move it each frame
to the controller's target location.

```python
# Build the marker once, before the loop: a fixed body with a sphere visual.
target_marker = chrono.ChBody()
target_marker.SetFixed(True)
sphere = chrono.ChVisualShapeSphere(0.1)
sphere.SetColor(chrono.ChColor(1.0, 0.0, 0.0))
target_marker.AddVisualShape(sphere, chrono.ChFramed())
system.AddBody(target_marker)

# Inside the loop (once per frame): update its position to the steering target.
target_marker.SetPos(driver.GetSteeringController().GetTargetLocation())
# (Use GetSentinelLocation() instead for the sentinel point; add a second
# fixed-body marker if you want to show both.)
```

## Chase Camera

```python
vis.SetChaseCamera(trackPoint, distance, offset)
# trackPoint: ChVector3d — point on chassis to follow
# distance: float — camera distance behind vehicle
# offset: float — camera height offset
```
