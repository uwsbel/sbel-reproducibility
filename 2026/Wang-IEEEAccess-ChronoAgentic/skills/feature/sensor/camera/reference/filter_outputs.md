# Camera output filter chains

Read for multiple camera outputs, grayscale conversion or resized R8 access.
[Camera construction](../SKILL.md) owns mount poses, relative paths and capture rate.
Push every filter before `manager.AddSensor(cam)`; retain every requested output.

```python
cam.PushFilter(sens.ChFilterRGBA8Access())
cam.PushFilter(sens.ChFilterSave("cam/rgb/"))
cam.PushFilter(sens.ChFilterGrayscale())
cam.PushFilter(sens.ChFilterSave("cam/gray/"))
cam.PushFilter(sens.ChFilterImageResize(resized_width, resized_height))
cam.PushFilter(sens.ChFilterR8Access())
manager.AddSensor(cam)
```

Each save snapshots the buffer at that position: the example saves full-resolution
RGB and grayscale, then exposes resized grayscale to the host. If resized gray is
also a requested saved output, add its own distinct save stream after resize.
Use the plan's dimensions, stream names and noise/filter order. Do not create gray
or resized outputs merely because this example shows them. Save/access filters are
deliverable sensor output; pipeline video assembly runs outside the simulation.
