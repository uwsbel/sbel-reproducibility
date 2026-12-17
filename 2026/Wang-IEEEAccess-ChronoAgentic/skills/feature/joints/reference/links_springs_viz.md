# Reference: Springs, Link/Spring Visualization, Solver Tuning

Part of the joints skill — read when adding a `ChLinkTSDA` spring, visualizing a spring/rod/axle on a link, or tuning the solver for a stiff spring chain.

## ChLinkTSDA

```python
spring = chrono.ChLinkTSDA()
spring.Initialize(body1, body2, True,
                  chrono.ChVector3d(0, 0, 0),
                  chrono.ChVector3d(-1, 0, 0))
spring.SetRestLength(rest_length)
spring.SetSpringCoefficient(spring_k)
spring.SetDampingCoefficient(damping_c)
sys.AddLink(spring)
```

## Link / Spring / Rod Visualization

Spring (ChLinkTSDA):

```python
spring = chrono.ChLinkTSDA()
spring.Initialize(body1, body2, True,
                  chrono.ChVector3d(0, 0, 0),
                  chrono.ChVector3d(-1, 0, 0))
spring.SetRestLength(rest_length)
spring.SetSpringCoefficient(spring_k)
spring.SetDampingCoefficient(damping_c)
sys.AddLink(spring)

# MUST add visual shape to the LINK (not a body)
spring.AddVisualShape(chrono.ChVisualShapeSpring(coil_radius, resolution, turns))
```

Rule: Visual shapes on links (springs, dampers) must be added to the link object itself, not to any body.

Rod / Axle between two bodies:

```python
# Method A: ChBody with cylinder visual (if rod has mass/inertia)
rod = chrono.ChBody()
rod.SetMass(mass)
rod.SetInertiaXX(chrono.ChVector3d(1e-6, 1e-6, 1e-6))
rod.SetFixed(True)
sys.AddBody(rod)

cyl = chrono.ChVisualShapeCylinder(radius, length)
rod.AddVisualShape(cyl, chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleY(chrono.CH_PI_2)))

# Method B: ChVisualShapeLine for thin rod/cable (no mass)
rod_vis = chrono.ChVisualShapeLine()
rod_vis.SetLineGeometry(chrono.ChLineSegment(pos1, pos2))
rod_vis.SetColor(chrono.ChColor(0.3, 0.3, 0.3))
body1.AddVisualShape(rod_vis)  # attach to either body
```

## A render proxy is a DRAWING of a scalar — regress it on the solve

A `ChLinkTSDA` carries no geometry the OptiX sensor can see, so a coil helix built from proxy
bodies (or any other proxy the sensor renders in place of a link) is strictly a drawing of the
solved length `L(t)`. Driving it from solved state is necessary and not sufficient: a scale
error, a stale update, or a proxy one render behind all still "come from the solve".

**Accept a proxy by regressing the RENDERED quantity on the SOLVED one and reporting the
residual**, not by asserting the two are connected. A spring rendering example measured rendered coil span
`= 1347.8 * L(t) - 0.22 px` with residual std **0.21 px** over the quasi-static frames, and the
rendered midpoint held to **0.23 px std over 499 frames** while the ends travelled +/-98 px.
The slope came out at 1348 px/m against the plan's 1280 — that gap is the near-side wire depth,
i.e. real geometry, not mis-scaling, and the residual is what proves it. A proxy whose residual
is flat is drawing the solve; one whose residual drifts is drawing something else.

Update proxies EVERY step, not every capture tick — the sensor renders on its own cadence
inside `manager.Update()`, and a proxy refreshed only at capture ticks can be one render behind.

## Solver Configuration for Spring-Damper Systems (OPTIONAL tuning)

A single `ChLinkTSDA` spring-mass works fine on the default `ChSystemNSC`
solver; the mass_spring_damper ground truth uses a plain `ChSystemNSC()` with no
solver overrides. Do NOT claim PSOR + warm start is required: it is only optional
tuning for unusually stiff multi-spring chains that show instability.

If (and only if) a stiff spring chain misbehaves, the PSOR + warm-start path can
help:

```python
# OPTIONAL — only for stiff multi-spring chains that diverge on the default solver
sys.SetSolverType(chrono.ChSolver.Type_PSOR)
solver = sys.GetSolver().AsIterative()
solver.SetMaxIterations(100)
solver.SetTolerance(1e-10)
solver.EnableWarmStart(True)  # reuses previous step's solution as initial guess
```
