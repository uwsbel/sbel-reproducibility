# FEA damping and delivered response

Read when specifying damping or scoring settling, overshoot, ring-down or modal decay. Select the section for the element and timestepper in use.

### Rayleigh damping — `SetRayleighDamping(beta, alpha=0)`, and alpha is the one you want

`beta` is stiffness-proportional and damps the HIGH modes; `alpha` is mass-proportional and is
what settles the low-frequency ring of a heavy mass on a springy span. `beta` alone left a
±35% oscillation about the settled sag; `SetRayleighDamping(0.06, 2.0)` settled it.

**PyChrono 10.0 — the two-argument form is gone.** The setter was split into
`SetRayleighDampingAlpha(alpha)` and `SetRayleighDampingBeta(beta)` (one argument each) on the
section. Note the legacy positional order was `(beta, alpha)`, so a mechanical port that keeps
argument order swaps the two coefficients. `ChElementBeamEuler` consumes exactly these section
getters (`ChElementBeamEuler.cpp:718`, `:562`), so the section-level setter IS the right path —
introspect with `help()` rather than assuming either spelling.

#### alpha damps the MESH mass only — a rigid body riding a node dilutes it

`alpha` is mass-proportional against the **FEA mesh** mass matrix. A rigid `ChBody` mated to a
mesh node (a test weight, a payload, a rider) carries NO Rayleigh term, so the modal damping the
run actually delivers is diluted by the participating-mass fraction

```
mu = m_mesh_modal / (m_mesh_modal + m_rigid)      # for a midspan mass on a simply-supported
                                                  # span, m_mesh_modal ~ m_deck/2
alpha = 2 * zeta * omega1 / mu                    # NOT 2 * zeta * omega1
```

A loaded beam example burned an iteration on this: `alpha = 2*zeta*omega1` with a 2400 kg weight on a 1250 kg
half-deck (`mu = 0.342`) delivered `zeta_eff = 0.103` against a contracted 0.30 — identical at
both scales, so every RATIO witness still passed. The under-damping raised the step overshoot from
1.372× to 1.710×, which drove the full-scale midspan 0.136 m THROUGH the ground slab (the deck
carried no collision model), and the render read as a deck broken in two. It also stretched the
true 5·tau from 7.5 s to 20.6 s, so the "settled" measurement window was still swinging 12% of its
own mean while every witness printed PASS.

**Never trust a declared damping coefficient — gate the DELIVERED one.** Fit `zeta` from the
midspan decay envelope in the deliverable's own stdout (log decrement between successive peaks)
and assert it against the target band; also print the peak/settled overshoot and the minimum
protagonist z against any surface it must clear. Those three gates fail loudly on the bad rig and
pass on the good one, where W1–W5 passed on both.

**Fit that decay about the GRAVITY-SAGGED equilibrium, not the unloaded flat height.** A
cantilever's ring-down oscillates around where gravity already holds it (`z_rest - sag`), so
building the signal as `tip_z - z_rest` adds a DC offset to a decaying sinusoid; the log
decrement between successive peaks then reads high and the error grows with `zeta`. Measured in
a thin shell example (a 0.86 mm ANCF-shell card, sag 3.18e-4 m): true 0.040 read 0.049 and true 0.062 read
0.094 — outside the plan's `[0.02, 0.09]` band, i.e. a passing rig failing its own damping gate.
Subtracting the sag restored 0.0300/0.0397/0.0500/0.0620/0.0700 to within 0.0001. Print the sag
next to the fitted `zeta` so the offset is visible if it ever creeps back. Not mechanically
greppable — the bug is which constant the subtraction uses, and both spellings are ordinary code.

**HHT's numerical damping is `O(Ω³)`, not the Newmark `-alpha*omega*h/2`.** Reaching for the
Newmark formula to budget a solver's contribution overstates it by two orders of magnitude at a
sane step: for `alpha = -0.2` at `Ω = omega*h = 0.218`, the exact HHT amplification matrix gives
`zeta_alg = 1.6e-4` against the Newmark expression's 0.022. HHT's alpha-weighting of the internal
forces cancels that first-order term — that is how it keeps second-order accuracy — and its
damping only becomes real near `Ω ~ 1` (0.0104), approaching 0.128 as `Ω → ∞` (the known
`rho_inf = (1+alpha)/(1-alpha)`). So a stiff shell's delivered `zeta` at `dt = 1e-3` is
essentially the material value. Still pin `HHT.SetAlpha(...)` explicitly rather than inheriting
the library default, so the delivered damping is contractual and not a version fact.

Pair it with a **smoothstep** load ramp when a standard asks for gradual/continuous
deformation — a step load overshoots ~2× (measured 0.141 m against a 0.058 m static sag), and
even a *linear* ramp kinks at the release instant and re-excites the ring:

```python
s = min(1.0, t / ramp_t)
frac = 1.0 - (3.0 * s ** 2 - 2.0 * s ** 3)      # smoothstep: C1-continuous at both ends
```

### `SetAlphaDamp` is stiffness-proportional — compute its damping ratio before choosing it

`ChElementShellANCF_3423::SetAlphaDamp(alpha)` is structural damping proportional to stiffness, so
the ratio it delivers is `zeta_k = alpha * omega_k / 2` — it SCALES WITH FREQUENCY and is not a
small dimensionless knob you can pick by analogy with a demo. Compute `omega` for the mode the
standard is about, then choose alpha:

| alpha | `zeta_1 = alpha*omega_1/2` at `omega_1 = 197 rad/s` | what the strike produced |
|---|---|---|
| 0.05 (taken from a demo's 0.08) | **4.92** — heavily overdamped | 5.7 mm local dimple under the block footprint |
| 0.01 | **0.985** — ~critically damped | 14.9 mm global dish, strike duration doubled |
| 0.005 | 0.492 — underdamped, would ring | diverged (NaN) |

Get `omega_1` from the MEASURED static stiffness rather than the predicted one
(`k_meas -> EI_eff = k*L^3/48`, simply supported `omega_1 = pi^2*sqrt(EI_eff/(m*L^3))`). An
overdamped plate also poisons the diagnosis of everything around it: with `zeta_1 = 4.92` both
negative probes came back null — raising restitution to 0.99 changed nothing and removing rail
friction changed nothing — because the energy was going into structural damping, not into contact
or membrane restraint.

Two consequences worth planning for: **alpha and the timestep are a PAIR** (at the coarser step the
heavy damping was the only thing holding the solve together, so lowering alpha alone diverges — lower
both together), and **a critically damped mode crosses its equilibrium at most once**, so a witness
asking for a sustained ring is not a strict threshold but an impossibility at `zeta ~ 1`. Check that
before writing it.

### The DELIVERED damping ratio is not the one you declared — count the integrator

A drumhead example sized a mass-proportional muffling load `F_i = -alpha*m_i*v_i` for a
pre-tensioned drumhead at `zeta_target = 0.02` via `alpha = 2*zeta*omega_ring`, and
measured **0.0326** — 1.6x over-damped, failing a `t_5pct` witness on a run whose every
other gate passed. The missing 0.0128 was not a mystery term:

```
zeta_delivered = zeta_alpha + zeta_beta + zeta_numerical
zeta_numerical ~ omega*dt/2      # EULER_IMPLICIT_LINEARIZED, verified 0.0121 predicted
                                 # vs 0.0128 measured (small head, 385 Hz, dt 1.0e-5)
                                 # and 0.0017 vs 0.0021 (large head, 53 Hz)
```

So size the carrier against what is LEFT: `alpha = 2*omega_ring*(zeta_target - zeta_other)`.
Two consequences: the correction matters only where `omega*dt` is not small, so a
high-frequency member can be badly over-damped while a low-frequency one on the same
mesh is fine (here 385 Hz vs 53 Hz — one failed, one had 24% headroom and was
deliberately left alone); and **every such coefficient is `dt`-dependent through
`zeta_numerical`**, so a later `time_step` change silently re-tunes the damping of every
member unless the coefficients are re-derived. Say so in the source next to the literal.

**Corollary — `beta` (stiffness-proportional) UNDER-delivers on a pre-tensioned membrane,
and does so amplitude-dependently.** Transverse motion of a tensioned membrane changes
in-plane strain only to second order, so a stiffness-proportional term's damping FALLS as
the amplitude decays: the drumhead example sized `beta` for `zeta = 0.02` and measured `zeta_eff`
0.0042, with a visibly flattening decay envelope. `ChMaterialShellReissner` exposes no
alpha term (`ChMaterialShellReissner.h:433`), so the fix was to carry the target on an
explicit mass-proportional load — whose `zeta = alpha/(2*omega)` is exact and
amplitude-independent — and demote `beta` to high-frequency smoothing. Gate the MEASURED
`zeta_eff` or `t_5pct`, never the declared coefficient: a declared coefficient is an input
to the solver, not a property of the run.
