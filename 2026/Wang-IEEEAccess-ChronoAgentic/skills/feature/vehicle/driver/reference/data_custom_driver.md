# Data Driver & Custom Driver Subclass

Part of the driver skill — read when the plan needs a pre-recorded input table (`ChDataDriver`) or a custom time/state-based control law (`ChDriver` subclass).

## Data Driver (ChDataDriver)

For pre-recorded input sequences:

`veh.DataDriverEntry(time, steering, throttle, braking)`, prefer the 4-arg form
truth uses. There is an optional 5th argument but it is clutch (`clutch=0`),
NOT a gear index; do not pass a gear there.

```python
# Create data entries: (time, steering, throttle, braking)
driver_data = veh.vector_Entry([
    veh.DataDriverEntry(0.0, 0.0, 0.0, 0.0),
    veh.DataDriverEntry(0.5, 0.0, 0.0, 0.0),
    veh.DataDriverEntry(0.7, 0.3, 0.7, 0.0),
    veh.DataDriverEntry(1.0, 0.3, 0.7, 0.0),
    veh.DataDriverEntry(3.0, 0.5, 0.1, 0.0)
])

driver = veh.ChDataDriver(veh_obj.GetVehicle(), driver_data)
driver.Initialize()

# In simulation loop
driver_inputs = driver.GetInputs()
driver.Synchronize(time)
driver.Advance(step_size)
```

## Custom Driver Subclass (ChDriver), scripted time-based control

When the control law is a custom function of time (or vehicle state) that does
not fit `ChDataDriver`'s piecewise-linear table, subclass `veh.ChDriver` and
override `Synchronize(self, time)`. Set the inputs with the setters
`SetThrottle(x)` / `SetSteering(y)` / `SetBraking(z)` (verified on `veh.ChDriver`:
it also exposes `SetClutch`, `GetThrottle/GetSteering/GetBraking`, `Initialize`,
`Advance`). The base `GetInputs()` then returns whatever you set.

```python
import math   # for the example control law below

class MyDriver(veh.ChDriver):
    def __init__(self, vehicle):
        super().__init__(vehicle)

    def Synchronize(self, time):
        # scripted, time-based control law
        if time < 1.0:
            self.SetThrottle(0.0)
            self.SetBraking(1.0)
        else:
            self.SetThrottle(0.6)
            self.SetBraking(0.0)
        self.SetSteering(0.3 * math.sin(0.5 * time))

driver = MyDriver(veh_obj.GetVehicle())
driver.Initialize()

# In the simulation loop — same Synchronize/Advance contract as any driver:
driver_inputs = driver.GetInputs()
driver.Synchronize(time)
driver.Advance(step_size)
```

The setters take values in the usual ranges (`steering` −1..+1, `throttle`/
`braking` 0..+1). Do NOT set `driver_inputs.m_throttle` on the struct returned by
`GetInputs()` in a subclass; drive the state through the `Set*` methods inside
`Synchronize`.
