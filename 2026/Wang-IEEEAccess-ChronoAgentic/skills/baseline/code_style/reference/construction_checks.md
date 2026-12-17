# Construction checks

Read the relevant section when implementing pinned counts, derived constants, rounded
mesh dimensions or a named value inside a sweep. Examples retain their measured
evidence; their numbers do not replace the approved plan.

## A pinned element COUNT is a contract, not a comment — assert it at build

When the plan pins the cardinality or attachment of a constructed element set — a bond/link
count, "no bond applies a torque", a marker count, a body inventory — the script must build
exactly that set and `assert` the count at build time. A build assert costs nothing and turns
a silent contract violation into an immediate, cheap failure.

Measured: the plan pinned `lat.bonds: 396 ChLinkTSDA = 132 axial +
88 transverse + 176 diagonal` and stated "bonds attach at each node's own centre so no bond
applies a torque", and an earlier amendment explicitly REJECTED the ±t0/2 offset-pair variant.
The script nevertheless built 616 links as ±t0/2 offset pairs at 0.0008 m radial offset with
halved `k`. Under pure stretch the halved-`k` symmetric pairs reproduce the single centre bond
exactly, so every force-scale witness — including a build-equilibrium check matching the pinned
load to 0.011 % — passed while the model carried a bending/twist stiffness the contract says is
absent. The divergence survived eleven iterations and was caught only by a reviewer reading the
build log against the plan text.

Rules:

- Build the committed set; if you believe the committed number is wrong, raise it in
  `## suspected_plan_defects` with evidence and BUILD THE COMMITTED ONE anyway. On this run the
  ruling went against the code agent's suspicion: the plan was right and the code was reverted.
- `assert len(all_bonds) == 396 and len(axial_bonds) == 132` — name both the total and the
  family split, so a compensating miscount cannot pass.
- Print the realized set in the build log next to the contracted figure, in the plan's own
  vocabulary, so a reviewer can diff prose against artifact in one line.
- An attachment claim ("attaches at the node centre", "applies no torque") is part of the
  contract: initialise with the frame the claim implies (`chrono.VNULL` on both ends here) and
  say so in the same log line.

## A self-check assert cites `## derived_constants` — never re-derive the identity

When the codegen plan view carries `## derived_constants` (the executed-worksheet outputs of a
closed-form plan), a build/spawn self-check asserts against those NAMED values as a RELATIVE
band (`assert abs(z_eq - EQ_Z_HEAD) / EQ_Z_HEAD < 1e-3  # derived_constants: equilibrium_z_head`),
never by re-deriving the identity from other plan literals and comparing at an absolute epsilon:
plan literals are rounded at their typed precision, so a re-derived 1e-9 identity is false by
construction. If your own
arithmetic disagrees with a `derived_constants` value, that is a `## suspected_plan_defects`
entry with the numbers, and you still build/assert the committed one.

**Not mechanically greppable**, which is why it lives here rather than in
`lint_simulation.py`: the linter cannot know that `for off in (h, -h)` doubles a family, nor
that a plan noun like `lat.bonds` maps to a particular list in the script. What IS greppable —
and the reason the log line matters — is that a derived quantity the plan rejects (here
`bending stiffness per pair = 5.172e-04 N m/rad`, the exact figure the rejecting amendment
cites) appeared in the run log while the plan said it should not exist.

### A named physical constant NEVER comes off a sample grid

When the script builds a sweep (`np.linspace(400, 700, 301)`) and also needs a *named* value from
that same domain, take the named value from its own definition — never from the nearest sample.
For example, a d-line index taken from `LAM[argmin(abs(LAM - 587.6))]`
selects a 1 nm grid's nearest sample at **588.0 nm**, so the placed geometry carried
`theta_1 + theta_4(588.0) - A` instead of the solved `2*theta_1 - A`. The 7.75e-3 deg error tripped a
build-time invariant *after* launch, and it first looked like coordinate rounding because over a
0.65 m lever that angle subtends 88 um — grid quantisation and mm-rounding are easy to confuse, and
the wrong diagnosis would have widened the bound and shipped the bug.

The tell is that two channels disagree in a way pure round-off cannot explain: the entry and exit
Fresnel coefficients differed (`0.15079` vs `0.15074`) where reversibility makes them identical, and
both band ends were off by the *same* +0.088 mm — a rigid rotation of the reference direction, not
noise. So: compute named lines in closed form from their own wavelength, keep the tight invariant,
and when a residual looks like quantisation, prove which grid it came from before relaxing anything.

## A build assert against a contract literal is a BAND, never an equality

For example, this assertion failed before a single solver step:

```
assert abs(mesh_z - mesh_height) < 1e-9, (mesh_z, mesh_height)
AssertionError: (0.1487965735963011, 0.14881675182847412)
```

Both numbers are right. `mesh_z` is the realized world-z extent measured off the
loaded mesh; `mesh_height` is a product of the plan's 4-decimal catalog row. They
disagree in the 5th decimal because one is measured and the other is rounded, and
they can never be equal. The assert was checking arithmetic identity where the
contract meant dimensional agreement, and it cost a full authoritative launch.

**Rule.** When you verify a realized quantity (a mesh extent, an AABB, a solved
length, a scaled dimension) against a value that came from a plan literal, a catalog
row, or any other rounded source, assert a RELATIVE BAND — 1-2 % is the usual
contract — and put both numbers in the message:

```python
assert abs(realized - contract) <= 0.02 * contract, (realized, contract)   # BAND, never ==
```

Reserve exact/near-exact tolerances (`1e-9`) for things you computed yourself in the
same expression tree, where bitwise agreement is actually the invariant.

**Two corollaries paid for on the same run.** Widening the epsilon is not the fix —
the fix is the band, because the gap is a rounding property and does not shrink.
And when a contract literal disagrees with the shape list it is derived from, say so
on the assert line and assert against the source of truth. For example, one script
found `hand_aabb` y = 0.032 (the wrist) against a shape list summing to 0.030, a
6.7 % gap that a literal three-axis band would have crashed on.
