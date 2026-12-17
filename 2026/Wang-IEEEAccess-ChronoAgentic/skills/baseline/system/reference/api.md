Part of the system skill — read when you need the full API contract, NSC solver tuning, or the required API patterns (solver / bounding box / sensor background / ambient light).

## API Contract

allowed_classes:
- chrono.ChSystemNSC
- chrono.ChSystemSMC
- chrono.ChSolver.Type_PSOR
- chrono.ChCollisionSystem.Type_BULLET

allowed_methods:
- sys.SetGravityY()  # shorthand: gravity = (0, -9.81, 0)
- sys.SetGravitationalAcceleration(vec)  # explicit vector form
- sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
- sys.SetSolverType(chrono.ChSolver.Type_PSOR)
- sys.GetSolver().AsIterative().SetMaxIterations(n)

canonical_examples:
- ChSystemNSC with gravity: sys = chrono.ChSystemNSC(); sys.SetGravityY()
- ChSystemNSC with explicit gravity: sys.SetGravitationalAcceleration(chrono.ChVector3d(0, -9.81, 0))
- ChSystemSMC (no gravity): sys.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, 0))

## NSC Solver (tune for collision-heavy NSC scenes)

```python
solver_max_iter = int  # max solver iterations
sys.SetSolverType(chrono.ChSolver.Type_PSOR)
sys.GetSolver().AsIterative().SetMaxIterations(solver_max_iter)
# Alternative:
solver = chrono.ChSolverPSOR()
solver.SetMaxIterations(solver_max_iter)
sys.SetSolver(solver)
```

## Minimal Example

```python
import pychrono.core as chrono

solver_max_iter = int  # max solver iterations

# NSC system with gravity and collision
sys = chrono.ChSystemNSC()
sys.SetGravityY()
sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
sys.SetSolverType(chrono.ChSolver.Type_PSOR)
sys.GetSolver().AsIterative().SetMaxIterations(solver_max_iter)
```

```python
# SMC system (no gravity, for spring demo)
sys = chrono.ChSystemSMC()
sys.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, 0))
```

## Required API Patterns

```python
# Solver iteration limit — requires .AsIterative()
sys.GetSolver().AsIterative().SetMaxIterations(100)
```

```python
# Bounding box access — .min / .max attributes, not methods
bb = mesh.GetBoundingBox()
low = bb.min
high = bb.max
```

```python
# Sensor background mode — module-level constant
bg = sens.Background()
bg.mode = sens.BackgroundMode_SOLID_COLOR
```

```python
# Sensor ambient light — ChVector3f, NOT ChColor
manager.scene.SetAmbientLight(chrono.ChVector3f(0.3, 0.3, 0.3))
```
