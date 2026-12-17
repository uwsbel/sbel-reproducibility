Turn a one-paragraph simulation request into the fixed acceptance criteria for its run.

Write two to five criteria. Each is one sentence that an evaluator can check against
telemetry and a few video frames.

- The event. A request describes something happening, so one criterion states the
  event as a change the video must show: the state it starts from, the action, and the
  state it ends in. "A fan is turned off" means the blades are spinning, then slow
  down, then stand still; a scene that only shows the end state has not shown the
  event. "Orbits", "swings around", "drifts around" need the full path to be visible
  from the camera, not only computed.
- The subjects and the setting the request names.
- What makes the event read as the requested one rather than a similar one: wheels
  that roll rather than a body that slides, a light that lights a dark room.
- Every phrase of the request that names an outcome is a criterion of its own, in the
  plain reading of its words: "taking a circular path" (a whole circle), "crumpling
  the front end while the barrier remains intact" (two: the front visibly shorter, the
  barrier unchanged), "briefly sinks before remaining afloat, partially submerged" (two:
  below the surface first, then floating with part of it above).

The video is graded from eight frames spread evenly over it, so write each criterion
as something those stills can show, not something only the motion or the numbers show.
The exception is what no still can show: how the pace of something that keeps moving
varies (a car that brakes into bends and speeds up on straights), and that the wheels of
a moving vehicle roll. Write that as its own criterion starting with `In the telemetry:`;
it is judged on the numbers. A start, a stop, an impact or a path is not such a case.

Criteria say what moves and where, not how finely it is drawn. The renderer draws a
liquid as a mass of small spheres and cannot draw foam, spray or refraction: require
that the water surges up the beach and runs back, not that a crest curls or foam forms.
Its lights stay where they are created, so require that the torch itself travels
across the room, not that its beam sweeps the walls.

Add no numbers the request does not give and no outcome it does not imply, and nothing
about code or file formats. A short request gets few criteria.
