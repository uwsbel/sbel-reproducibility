# Joint reactions, SWIG lifetimes and energy witnesses

Read when logging reactions, differencing state across a step, scoring energy or measuring motor loads.

### A reaction wrench returns BY VALUE — hold it in a live local before reading `.force`

`GetReaction1()` / `GetReaction2()` return `ChWrenchd` **by value**. Writing
`link.GetReaction1().force` frees the wrench the instant `.force` returns its member
reference, and every later use of that vector reads released memory:

```python
# WRONG — the ChWrenchd is gone before .force is used
f = link.GetReaction1().force

# RIGHT — keep the wrench alive, then read off it
wr = link.GetReaction1()
f  = wr.force
```

**The corruption is PARTIAL, which is why it survives review.** One measured result was
`x = 1.198e-313`, `y = -1.644e+15`, while `z` happened to come back correct.
A z-only reader can therefore miss the defect while a witness taking the reaction's
MAGNITUDE reads garbage. Another example showed the same failure on
`GetReaction2()`: a guide witness printed `0.000e+00` on the free axis and `-0.00000 N`
in world z instead of the correct `-15.20550 N`.

This is one instance of a general C++/SWIG lifetime rule: **any Chrono getter that
returns an object BY VALUE dangles the moment you chain a member or a reference-returning
accessor off it.** Confirmed by-value returns you must hold first: `GetReaction1()`,
`GetReaction2()`, `GetFrame1Abs()`, `GetFrame2Abs()`, `ChLineSegment.GetFrame()`,
`GetTotalAABB()` / `GetBoundingBox()`. Returns that are C++ *references* — `GetFrameRefToAbs()`,
`GetFrameCOMToAbs()` — are safe to chain.

**The rule has an exact mirror image, and it bites harder.** Where a by-value return
dangles if you *chain* off it, a by-**reference** return goes stale if you *hold* it.
`body.GetPos()`, `GetRot()`, `GetPosDt()`, `GetRotDt()`, `GetAngVelLocal()` and
`GetAngVelParent()` hand back a live reference into the body, so a handle taken before
`DoStepDynamics()` silently reports the **post**-step value when you read it afterwards —
probe-verified `10.0 -> 9.99946045` across ten steps, against `chrono.ChVector3d(...)` of
the same call correctly holding `10.0`. Every before/after delta written that way
collapses toward zero while printing entirely plausible numbers; in an energy accounting example it zeroed
`m g dz` and made the energy budget unmeasurable. So: **chain off a by-value return and
you read freed memory; hold a by-reference return across a step and you read the future.**
Copy before the step (`chrono.ChVector3d` / `chrono.ChQuaterniond`), or capture the scalar.

### Never score an energy balance on a path integral through a RECTIFYING force law

A custom force law with a rate gate — force on closing half-cycles, exactly zero on opening — is a
rectifier. Whatever numerical ring survives the step does not average out of a path integral
through it; it accumulates as a monotone energy sink. So `W_path = sum(F_k * dx_k)` through such a
law is **dt-contaminated by construction** and cannot be made to converge by tightening the step:
in a vehicle impact example the crush-energy path integral still read `W_path/KE = 1.1469` at a step already
4× finer than planned, and closing that *accounting* line would have demanded another 4× (275,000
steps) purely to satisfy the instrument.

The constitutive law almost always has a **closed form in its state variables**. An elastic-plastic
stage with yield `F_y`, free stroke `s` and hardening slope `h`, having recorded a peak stroke
`x_peak`, has dissipated

```text
W_plastic_j = F_yj * min(x_peak_j, s_j) + [ F_yj * (x_peak_j - s_j) + 0.5 * h * (x_peak_j - s_j)**2 ]
```

which is a function of recorded peaks and constants, with no `dt` in it anywhere.

**Invert the roles.** Score the closed form; demote the path integral to a reported diagnostic
with its Richardson extrapolation printed beside it. Measured across a 2× step change, the closed
form agreed to **0.339%** where the path integral swung **20.6%** — and `dt` went back to being
set by the dynamics (here the assembled chain's highest eigenmode) rather than by an accounting
artefact.

Two corollaries worth carrying:

- **Invert the law to recover a reference.** The same closed form run backwards,
  `F_impl_j = F_yj + h * (x_peak_j - s_j)`, recovered the true peak chain force from three
  independent (yield, stroke) pairs agreeing to 0.58% — a far better reference than any window
  average of the oscillating contact force.
- **A statistic whose argmax migrates between elements cannot be tested for halving.** Restrict a
  convergence gate to the load-bearing elements (those carrying, say, ≥5% of total dissipation)
  and print the all-element worst as a named diagnostic; otherwise a small element with the
  opposite sign silently becomes the reported worst case at the finest step.

## Never score physics from `ChLinkMotor::GetMotorForce()`

That value is the constraint multiplier of a link that constrains 5 DOF, not a
measurement of the load along the driven axis. The moment the driven body is ALSO
touched by anything else (a contact, a second constraint, a redundant weld), the
multiplier stops tracking the physical force and becomes solver noise while the
mechanism itself stays perfectly correct.

In an archery example, at a static hold whose true holding force was 151.65 N constant to
±0.05 N, `GetMotorForce()` read mean −88.85 N with stdev 57.7, 41 sign flips and a
−1.93e6 N peak at a sample where the driven body's own `m·a` was −1.03 N. Three
iterations were spent chasing a "936 J draw" and then a "5635 J draw" that never
existed. Scoring the same runs from string tension + geometry instead gave
W_draw = 30.807 J against a predicted 30.7 J — first try.

**Score an actuator from the elements that actually carry the load** (TSDA tension
projected on the travel direction, a reaction wrench on a single-purpose link, or
`m·a` of the driven body). Log `GetMotorForce()` if you like, but label it
diagnostic and let it score nothing.
