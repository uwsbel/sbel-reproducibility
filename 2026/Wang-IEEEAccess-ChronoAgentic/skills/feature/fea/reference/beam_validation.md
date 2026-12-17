# FEA beam supports, stiffness and static validation

Read for Euler/IGA beams, arches, rigid payloads or stepped stems; validate the built structure before the surrounding scene.

### Three SILENT stiffness errors on a beam — all verified against closed form

None of these raises anything. The beam simply comes out too stiff, which reads as "the
deformation isn't visible enough" and gets mistaken for a modelling-scale problem. Validate
every new beam rig against its closed form (`PL³/3EI` cantilever, `PL³/48EI` simply-supported
centre load, `5qL⁴/384EI` simply-supported self weight) BEFORE building the scene around it.

**1. `SetAsRectangularSection(a, b)` — the FIRST argument is the dimension along the builder's
`up` vector**, i.e. the one in the bending plane. It sets `Izz = b·a³/12`. Passing
`(width, thickness)` for a plank bends it about the STRONG axis: measured **0.111 of** the
analytic tip deflection on a 0.03 × 0.01 section — exactly `(w/t)²` = 9× too stiff, and for a
0.22 × 0.014 plank it would be 247×.

```python
sec.SetAsRectangularSection(t_plank, w_plank)   # (in-plane, across) — NOT (across, in-plane)
builder.BuildBeam(mesh, sec, n_el, p_start, p_end, chrono.ChVector3d(0, 0, 1))   # up = +Z
```

**2. A simple support is a PIN plus a ROLLER — release the axial DOF at ONE end.** Holding
both ends axially stops the sagging beam from lengthening, so it develops membrane tension and
self-stiffens: measured **0.730** of the analytic self-weight sag with pin+pin, **0.997** with
pin+roller.

**3. `node.SetFixed(True)` is a CLAMP, not a support.** It fixes all 6 DOF; a fixed-fixed span
sags 1/5 as far under UDL and 1/4 as far under a centre load. Measured **0.199** — the exact
fixed-fixed ratio. For a simple support use `ChLinkMateGeneric` against a fixed body:

```python
sup = chrono.ChLinkMateGeneric()
sup.Initialize(end_node, pier, chrono.ChFramed(pos))     # ChNodeFEAxyzrot IS a ChBodyFrame
sup.SetConstrainedCoords(is_left, True, True, False, False, False)   # left pin, right roller
sys.AddLink(sup)
```

`SetConstrainedCoords` may be called before or after `Initialize` — verified equivalent.

**The pin+roller rule above is about STRAIGHT beams and misleads for an ARCH.** On a
straight beam the released rotations are harmless; on an arch (or any span whose ends both
carry the structure's weight above the line joining them) two all-rotations-free supports
are two ball joints, and two ball joints define an axis the whole structure swings about at
zero strain energy — a mechanism, not a structure. A loaded arch example burned two iterations and a
misdiagnosis as lateral-torsional buckling on exactly this. Use CYLINDRICAL supports, free
about the bending axis only, and release the axial DOF at one end as before:

```python
sup.SetConstrainedCoords(is_left, True, True, True, False, True)   # free about +Y only
```

Full symptom table (bit-exact lateral zero, then exponential runaway at
`sqrt(g*Σmh/Σmh²)`): [constraint stability](../../joints/reference/constraint_stability.md) -> "Two ball joints are a MECHANISM".

## Static settle and analytic pre-estimates for stepped beam stems

- **`ChStaticNonLinearAnalysis` can diverge and leave a NaN state that poisons the first
  geometry read.** A tapered stem example crashed at `int(z_mid / band_length)` with *"cannot convert float
  NaN to integer"* — the NaN was in the NODE POSITIONS, not in the band arithmetic the
  traceback pointed at. Use `sys.DoStaticRelaxing(step, n)` for a gravity-droop settle: it
  forces the assembly to rest then integrates a short frame with the SAME HHT/Pardiso
  integrator as the main loop, so it cannot diverge where the run itself would succeed, and it
  resolves branch/link droop by ROTATION (a single `DoStaticLinear` translates the links
  instead, leaving a real t=0 transient). Assert every node position is finite immediately
  after the settle and raise naming the offending bodies — the crash then points at the cause
  instead of a downstream consumer.
- **A settle gate must test drift, not just speed.** `t_settle` fired at the FIRST sample when
  the test was speed-only, with ~0.03 m of droop still to come, so every "still air" datum was
  taken mid-transient and the zero-wind control read 2x its threshold. Require speed below the
  bound AND trailing-window position drift below a bound, after a wind-off pre-settle that is
  not part of the recorded timeline.
- **`3EI_mid/H³` and a tip-lumped modal mass are BOTH badly wrong on a stepped, top-loaded
  stem — and their errors compound.** For the example's 12 m tapered stem the mid-section formula was
  **2.04x too soft** (2662 vs the exact 5441 N/m from `1/k = ∫₀ᴴ (H−x)²/(E·I(x)) dx` over the
  built spans), and lumping the 250 kg canopy at the tip overstated the generalized mass by
  **2.79x** (the canopy hangs where `φ² < 1`, not at the tip). Together `√(2.04·2.79) = 2.39`
  against a MEASURED 2.27x frequency error — two plan revisions and a burned run went to
  rediscovering this. Size probe forces and predict frequencies from the exact stepped
  compliance and a Rayleigh quotient over the built section table, never from a single
  mid-section formula.
- **Free-decay frequency is amplitude-independent for a linear mode** — a probe that undershoots
  its target static offset is still measuring the right frequency (geometric softening at
  `δ/H ≈ 0.013` scales as `(δ/H)² ≈ 1.6e-4`, orders below an FFT bin). Express the probe's
  offset target as a DIMENSIONLESS band (`0.01H … 0.03H`), not a point value, so a stale sizing
  formula reads as what it is instead of masquerading as a defective probe.
