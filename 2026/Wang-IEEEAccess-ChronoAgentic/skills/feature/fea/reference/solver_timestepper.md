# FEA solvers and timesteppers

Read for the selected element family before configuring its solver; contact changes the pairing.
The timestep values below are canonical reproduction anchors, not permission to
override or invent a plan-owned timestep. Resolve a required change through the plan.

### Solver + timestepper — pick by element family

This is the load-bearing decision. Match each element family to its solver and
timestepper:

| Element family | Solver | Timestepper | Timestep |
|---|---|---|---|
| Stiff beams / shells (Euler, IGA, Cosserat, Kirchhoff) | Pardiso MKL | HHT | `0.001` (`0.002` IGA rotor) |
| ANCF cable | `ChSolverSparseQR` | EulerImplicitLinearized | `0.01` |
| Tetrahedral solid | (default) | EulerImplicitLinearized | `0.001` |

Use `5e-4` or smaller only if a scene diverges.

**Exception — stiff beams that also carry SMC CONTACT: do not use HHT.** The contact
Jacobian is never assembled on this build (`ChContactSMC::ContKRMmatricesLoad` has its
body commented out, `ChContactSMC.cpp:421`), so the penalty force is an *explicit* term
whatever the stepper, and HHT buys it nothing while hiding that fact. In a loaded arch example a
loaded FEA arch under stacked plates crashed natively (SIGBUS in `libChrono_core.so`, no
traceback). Use `ChTimestepperEulerImplicitLinearized` with the Hooke force model and
explicit `kn`/`gn` sized against the EXPLICIT limit —
[skills/feature/contact/SKILL.md](../../contact/SKILL.md) -> "SMC contact is EXPLICIT even under an implicit
stepper". Pardiso MKL still applies.

Stiff beams / shells (Euler, IGA, Cosserat, Kirchhoff shells): Pardiso MKL +
HHT, canonical-minimal form (truth uses exactly these two HHT calls):
```python
import pychrono.pardisomkl as mkl
sys.SetSolver(mkl.ChSolverPardisoMKL())

ts = chrono.ChTimestepperHHT(sys)
ts.SetStepControl(False)
ts.SetVerbose(False)
sys.SetTimestepper(ts)
```

`SetAlpha`, `SetMaxIters`, `SetAbsTolerances` are optional accuracy tuning;
they are **NOT** in the ground-truth scripts. Add them only if convergence demands it,
and introspect the signatures first (`help(chrono.ChTimestepperHHT)`).

**ANCF** cable beams: sparse QR with the linearized implicit timestepper:
```python
solver = chrono.ChSolverSparseQR()
sys.SetSolver(solver)
solver.UseSparsityPatternLearner(True)
solver.LockSparsityPattern(True)
solver.SetVerbose(False)

ts = chrono.ChTimestepperEulerImplicitLinearized(sys)
ts.SetVerbose(False)
sys.SetTimestepper(ts)
```

Tetrahedral solid elements: **EulerImplicitLinearized**:
```python
sys.SetTimestepperType(chrono.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
sys.GetTimestepper().SetVerbose(False)
```

Turn off the verbose output of both the solver and the timestepper: a verbose implicit
timestepper prints every Newton iteration of every step, and one long FEA run writes
gigabytes of it to `run.log`.

A static linear pre-solve before the dynamic loop is valid and used by the rotor
demo to settle the structure under gravity / motor load: `sys.DoStaticLinear()`.
