# Retention of a rigid body on a deformable support

Read when an objective requires a sphere or other rigid body to remain on a deformable support after impact.

## An elastic dimple cannot trap a ball: retention needs FIXED geometry

A rigid sphere landing on a soft deformable body will NOT stay where it lands, and no amount of
material or contact tuning changes that. A cushion impact example ("a baseball hits a pillow") burned two full
authoritative solves learning it, then fixed it in one by changing the GEOMETRY CLASS.

**The trap.** It is natural to argue that the dent the ball presses is also the seat that holds
it — derive a dimple depth, compare `sqrt(2*g*d)` against the exit speed, declare a margin. That
argument is wrong for an elastic body, and it is wrong in a way that survives review because the
arithmetic is sound. A non-hysteretic dimple is not a fixed well: it **advects with the ball**.
Wherever the ball rolls, the material there is fresh and undeformed, and the material behind it
springs back. The ball therefore rides its own depression downhill instead of sitting in it. In
the cushion impact example the realized seat measured 5.1 mm decaying to 0.3 mm against a derived 6.4 mm, and the
ball escaped from a 0.117 m/s minimum against a claimed 0.257 m/s escape speed.

**Sequential SMC has NO rolling resistance, so nothing stops the creep.**
`ChDefaultContactForceTorqueSMC::CalculateForceTorque` returns `{force, VNULL}` on EVERY branch
(`ChContactSMC.cpp:151,200`), and `muRoll_eff` from `SetRollingFriction` is consumed only by
Chrono::Multicore (`ChIterativeSolverMulticoreSMC.cpp:384`) — pinning it here is a silent no-op.
Two consequences worth stating in any plan that involves a sphere on a surface:
- On a CONVEX top the resting point is a potential MAXIMUM, so there is always a downhill
  direction and the ball accelerates at `g*slope` forever (measured 1.35 m/s² on a 0.13 slope).
  Retention is impossible in principle, not by a margin.
- **A sphere in this build can never come to exact rest on any surface.** Rayleigh and `gn`
  damping both vanish at the rest state. The cushion impact example measured a free-rolling ball holding constant
  speed to 1.4e-4 m/s over 0.25 s. An objective worded "comes to rest" is unreachable; word it as
  capture plus a bounded, decaying rock and score a low time-mean speed and a bounded excursion.

**The fix that worked.** Give the ball a well the ball did not make: a CONCAVE top with a ring
crest, so `dh/dr > 0` everywhere inside the crest and the only interior stationary point is a
MINIMUM. The barrier is the undeformed crest rise, far outside the contact patch, so unlike the
elastic seat it cannot advect and cannot decay. For a pillow this is physically honest — a
slept-in head hollow — and it is disclosed as a plan inference. Measured margin 2.73x in speed /
7.4x in energy, computed at ZERO dissipation precisely because no damping channel survives at rest.

**Rule.** Before pinning retention of a rigid body on a deformable one, ask which class the
resting geometry is in. If the resting point is a potential maximum, or the only trap is the
body's own elastic deformation, the retention argument is already dead — change the geometry
class, do not re-tune E, `rayleigh_beta`, `gn`/`gt`, the strike point or the entry speed. Those
levers are spent the first time they fail for this reason.
