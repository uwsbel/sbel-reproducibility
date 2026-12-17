# Reference: Lidar / GPS / IMU sensor chains

Part of the sensor_manager skill — read when the demo adds a lidar, GPS, or IMU
(accelerometer) sensor. (Camera filter ordering lives in the `camera` skill.)

## Lidar sensor (chain DIFFERS from the camera)

The lidar's "video" is the live point-cloud / depth visualize preview; the
ground truth saves no lidar PNG. Constructor is 16 positional args; a 2D lidar
sets `v_samples = 1` with both vertical angles `0`:

```python
offset_pose = chrono.ChFramed(
    chrono.ChVector3d(-12, 0, 1),
    chrono.QuatFromAngleAxis(0, chrono.ChVector3d(0, 1, 0)),
)
lidar = sens.ChLidarSensor(
    body,                              # body the lidar is attached to
    5.0,                              # update_rate (Hz) — physical rate, not 1/dt
    offset_pose,                       # offset pose
    horizontal_samples,                # h_samples (e.g. 800)
    vertical_samples,                  # v_samples (e.g. 300; use 1 for a 2D lidar)
    2 * chrono.CH_PI,                 # horizontal_fov (rad)
    chrono.CH_PI / 12,                # max_vert_angle  (0 for a 2D lidar)
    -chrono.CH_PI / 6,                # min_vert_angle  (0 for a 2D lidar)
    100.0,                            # max_range
    sens.LidarBeamShape_RECTANGULAR,   # beam shape
    2,                                # sample_radius
    0.003,                            # vert divergence_angle
    0.003,                            # hori divergence_angle
    sens.LidarReturnMode_STRONGEST_RETURN,
)
lidar.SetName("Lidar Sensor")
lidar.SetLag(0)
lidar.SetCollectionWindow(1.0 / 5.0)   # lidar: collection window = 1 / update_rate

# Lidar filter chain (ORDER MATTERS):
lidar.PushFilter(sens.ChFilterDIAccess())          # host access to depth+intensity
lidar.PushFilter(sens.ChFilterPCfromDepth())       # depth -> XYZI point cloud
lidar.PushFilter(sens.ChFilterXYZIAccess())        # host access to XYZI
manager.AddSensor(lidar)
```

## Saving lidar output — NEVER `ChFilterSave`

`ChFilterSave` is an IMAGE saver: it consumes an `UserRGBA8Buffer` / `UserR8Buffer`.
A lidar's buffer is `UserDIBuffer` / `UserXYZIBuffer` — not an image — and the
mismatch does not raise an error: `manager.AddSensor(lidar)` HANGS forever right
after the shader-compile message (a true deadlock, near-zero CPU/GPU). Never push
`ChFilterSave` onto a lidar chain. Correct save paths:

- **Point cloud** — after `ChFilterPCfromDepth()`, push
  `sens.ChFilterSavePtCloud("<dir>/")`; writes one `frame_<n>.csv`
  (x, y, z, intensity) per scan.
- **Depth image** — push `ChFilterDIAccess()` and save the buffer yourself each
  tick:

  ```python
  buf = lidar.GetMostRecentDIBuffer()
  di  = np.array(buf.GetDIData())    # (v_samples, h_samples, 2) float32
  rng = di[..., 0]                   # [...,0] = range (m); [...,1] = intensity
  plt.imsave(path, rng, cmap="viridis", vmin=0, vmax=max_range)
  ```

  `plt.imsave` of the raw range channel is the native depth image — do NOT wrap
  it in a figure with axes / colorbar / title (that is a chart, not a sensor
  image).

## GPS / IMU sensors (4-arg constructors)

GPS and IMU (accelerometer) do not render and need no lights. Both take 4
args; the noise model is a `sens.ChNoiseNone()` OBJECT (not a string), and each
gets its own access filter:

```python
offset_pose = chrono.ChFramed(
    chrono.ChVector3d(-8, 0, 1),
    chrono.QuatFromAngleAxis(0, chrono.ChVector3d(0, 1, 0)),
)

# IMU / accelerometer
imu = sens.ChAccelerometerSensor(body, 10, offset_pose, sens.ChNoiseNone())
imu.SetName("IMU Sensor")
imu.SetLag(0)
imu.SetCollectionWindow(0)
imu.PushFilter(sens.ChFilterAccelAccess())
manager.AddSensor(imu)

# GPS — note the 4th arg is the (lat, lon, alt) reference origin
gps = sens.ChGPSSensor(
    body, 10, offset_pose,
    chrono.ChVector3d(-89.400, 43.070, 260.0),   # reference lat/lon/alt
    sens.ChNoiseNone(),
)
gps.SetName("GPS Sensor")
gps.SetLag(0)
gps.SetCollectionWindow(0)
gps.PushFilter(sens.ChFilterGPSAccess())
manager.AddSensor(gps)
```
