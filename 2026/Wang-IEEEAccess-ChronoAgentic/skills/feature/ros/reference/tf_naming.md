Part of the ros skill — read when the plan publishes `/tf` frames or relies on
body-name-derived topic names.

## TF + Body Naming

TF frames and many topic names come from Chrono body names, set them explicitly:

```python
floor.SetName("base_link")    # fixed root frame
box.SetName("box")

tf_handler = chros.ChROSTFHandler(30)
tf_handler.AddTransform(floor, floor.GetName(), box, box.GetName())
ros_manager.RegisterHandler(tf_handler)
```

Name the fixed root body "base_link" (the conventional TF root); child body
names become the TF child frames. `ChROSBodyHandler` likewise publishes under the
named body. Unnamed bodies produce empty/colliding frame ids.
