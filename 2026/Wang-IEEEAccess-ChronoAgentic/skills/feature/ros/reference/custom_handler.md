Part of the ros skill — read when the plan needs a custom `ChROSHandler`
subclass (publishing something the built-in handlers don't cover).

## Custom Python Handler Recipe

Subclass `chros.ChROSHandler` to publish anything ROS can carry. Pass the publish
rate (Hz) to `super().__init__`. Create the publisher in `Initialize` from the
interface's rclpy node; publish in `Tick`.

```python
import pychrono.ros as chros
import rclpy.publisher
from std_msgs.msg import Int64          # or String, etc.

class MyCustomHandler(chros.ChROSHandler):

    def __init__(self, topic):
        super().__init__(1)             # publish rate in Hz
        self.topic = topic
        self.publisher: rclpy.publisher.Publisher = None
        self.ticker = 0

    def Initialize(self, interface: chros.ChROSPythonInterface) -> bool:
        # interface.GetNode() is the underlying rclpy Node.
        self.publisher = interface.GetNode().create_publisher(Int64, self.topic, 1)
        return True                     # MUST return True on success

    def Tick(self, time: float):
        msg = Int64()
        msg.data = self.ticker
        self.publisher.publish(msg)
        self.ticker += 1

# Register a Python subclass via RegisterPythonHandler (NOT RegisterHandler):
ros_manager.RegisterPythonHandler(MyCustomHandler("~/my_topic"))
```

- `Initialize(self, interface)` receives a `chros.ChROSPythonInterface`; use
  `interface.GetNode().create_publisher(MsgType, topic, qos)`. Return `True`, or
  the handler is dropped.
- `Tick(self, time)` is called at the handler's Hz; build and publish the message
  there. Keep a `self.publisher` reference (it is `None` until `Initialize`).
- Common message deps: `import rclpy.publisher` and
  `from std_msgs.msg import Int64`/`String` (or the appropriate `sensor_msgs` /
  `geometry_msgs` type).
