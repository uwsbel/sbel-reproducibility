# FEA plasticity bindings, constitutive dispatch and return maps

Read for any permanent-deformation objective. The [deformation contract](deformation_contract.md) governs model admissibility: these binding/return-map lessons do not authorize an articulated substitute for required shell deformation.

### Beam section PLASTICITY is UNREACHABLE from Python (PyChrono 10.0) — CRITICAL

`ChPlasticityCosseratLumped`'s yield/hardening laws **cannot be set from Python on this
build**, so an IGA/Cosserat beam can never yield: it stays perfectly elastic and springs
back to ~0. Any plan whose objective is a PERMANENT SET (a bent spoon, a crimped wire, a
dented panel) must not be built on section plasticity. Verified in a panel deformation example, which burned
two iterations here.

```python
p = fea.ChPlasticityCosseratLumped()
p.n_yeld_Mz = chrono.ChFunctionRamp(0.5, 0.0458)
# TypeError: in method 'ChPlasticityCosseratLumped_n_yeld_Mz_set',
#            argument 2 of type 'std::shared_ptr< ChFunction > *'
```

The member setter's SWIG type is the **unqualified** `std::shared_ptr<ChFunction>*`; every
Python-constructible function carries the **qualified** `std::shared_ptr<chrono::ChFunction>*`,
and no cast is registered between them. Seven routes were measured dead: the ramp directly,
`.this`, a Python director subclass of `ChFunction`, bridging via `ChLineCam.SetMotionLaw`,
`CastToChFunction` (does not exist — only 20 `CastToChFunction<Derived>` forms), subclassing
`fea.ChPlasticityCosserat` (directors OFF, the override is silently ignored), and leaving the
defaults (yield = 1000 N*m, i.e. the section never yields). The C++ usage in
`demo_FEA_beams_extrude.cpp:107` and `demo_FEA_beamsIGA.cpp:328` is correct and simply not
exposed.

**Use instead — a hinge chain with an elasto-plastic load.** N rigid segments joined by
`ChLinkLockRevolute` for the kinematics, with ONE elasto-plastic moment per hinge supplied as
a **stiff load** so its stiffness enters the implicit Jacobian. Lump the beam onto the hinges
with `dl = L/N`: `k_hinge = EI/dl`, `h_hinge = H/dl`, `c_hinge = beta*k_hinge`, and
`M_yield_hinge = M_y` **unscaled** (under an end couple the moment is uniform along the beam).
The residual is then **N-invariant** — `theta_res = N*(T - M_y)/(N*H/L) = (T - M_y)*L/H` — so
the closed-form calibration reach survives the substitution intact. A panel deformation example predicted 45.04
deg and measured 45.114.

```python
class ElastoPlasticHinge(chrono.ChLoadCustomMultiple):   # NOT a bushing subclass — see below
    def ComputeQ(self, state_x, state_w):
        M_trial = k_hinge * (phi - self.phi_p)
        f = abs(M_trial) - (M_yield + h_hinge * self.p)
        if f > 0:                       # 1D return map, isotropic hardening
            dp = f / (k_hinge + h_hinge)
            M = M_trial - math.copysign(k_hinge * dp, M_trial)
        # commit self.p / self.phi_p ONCE PER STEP, never here:
        # ComputeQ is re-entered ~25x per step by the FD Jacobian probes, and
        # advancing plastic state inside a probe corrupts K and ratchets the set.
```

Carrier choice is load-bearing, on two counts:

- **`ChLinkRSDA` cannot carry it.** It loads its torque into the residual only — no
  `IsStiff`, no Jacobian (`ChLinkTSDA` has both; `ChLinkRSDA` has neither, and
  `demo_MBS_link_bushing.cpp:154` warns link bushings "do NOT support stiffness matrices").
  An unjacobianed hinge is effectively explicit. On a teaspoon-scale chain
  (`J = m*dl^2/3 = 6.6e-9 kg m^2`) that forces `dt < 3.0e-5` on stiffness and `dt < 2.3e-7`
  on damping, and those limits scale as `1/N^2` and `1/N^4`.
- **Subclass `ChLoadCustomMultiple`,** the director-enabled base of `ChLoadBodyBody`. Chrono
  builds K/R numerically for it (`ChLoad.cpp:100`) and injects a KRM block, keeping HHT
  implicit at a sane `dt`. `ChLoadBodyBody` itself is abstract in SWIG ("No constructor
  defined"); `ChLoadBodyBodyBushingPlastic` is unusable directly (`loc_torque = VNULL`, no
  hardening, `ChLoadsBody.cpp:430`).

**Always add a dispatch check.** Both failures above are SILENT — the run completes and the
numbers look plausible. Count the override's calls and abort if the total is zero after the
first `DoStepDynamics`.

### `hasattr(C, '__disown__')` is NOT a director test — CRITICAL

`__disown__` is INHERITED, so it reports True for classes SWIG never generated a director
for, and a Python override on such a class is accepted at definition time and then **never
called**. This cost a panel deformation example a full iteration: `ChLoadBodyBodyBushingSpherical` passed
`hasattr` and dispatched **0** times, where `ChLoadCustomMultiple` dispatched 26 (1 residual
+ 25 FD probes).

Test dispatch, not capability — grep the generated bindings for the director pattern, or
measure a call count through one `ChSystem::Update()`:

```bash
grep -n "_self = self" $CHRONO_HOME/bin/pychrono/core.py | grep "<Class>"
grep -n "disown_<Class>"  $CHRONO_HOME/bin/pychrono/core.py
```

Both must be present for `<Class>`. If either is missing, an override is decoration.

## Tetra plasticity is DIY, and the projection is the whole problem

`ChContinuumPlasticVonMises` / Drucker-Prager are tagged **OBSOLETE** in
`ChContinuumMaterial.cpp`, and `ChElementTetraCorot_4::ComputeInternalForces` is a pure
`K*(R*p - p0)` with **no return mapping** (`ChElementTetraCorot_4.cpp:252`). So a
tetrahedral solid that has to keep a new shape needs an operator-split return map you
write yourself: move each element's reference configuration `X0` toward the current one,
then rebuild `K` and `sys.Update()`. `SetX0` + `ComputeStiffnessMatrix()` **is** the
return map. Four things about it each cost a plastic deformation example a full iteration or a burned run.

**1. `Update()` does not rebuild `K` — `ComputeStiffnessMatrix()` does.**
`ChElementTetraCorot_4::Update` (`:43-49`) only calls `UpdateRotation`, which computes
`F = P * mM` from the **cached** `mM` — and `mM` is built from `GetX0()` exclusively
inside `ComputeStiffnessMatrix` (`:80-95`). Write `X0` and call only `sys.Update()` and
your map is a no-op that still looks busy. Call `ComputeStiffnessMatrix()` on every
element touching a moved node, before `sys.Update()`. It does not touch `Volume`, so it
is safe for a mass invariant.

**2. Move `X0` toward the COROTATED position, not the world position.**
`GetStateBlock` forms `displ = A^T*pos - GetX0()` (`:58-64`), so the stress-free target
is `A^T p`, not `p`. Shifting toward the world position injects spurious strain that
scales with distance from the world origin — at `|p| ~ 0.22 m` and a 0.1 rad rotation
that is ~0.011 m of offset against a 0.037 m edge, i.e. strain of order 0.3 and stress
~8x yield, self-amplifying through every subsequent map.

**3. Relax the DEVIATORIC part only.** Von Mises flow is isochoric. A uniform fraction
moves the volumetric part too, which is not plastic flow, changes the element's reference
volume, and — because neighbouring elements' volumetric components do not cancel under
nodal assembly — can hand back *higher* deviatoric strain than it found. The plastic deformation example
measured `mean post/pre von Mises = 1.0701` from a uniform map: 1223 maps that each
believed they were relaxing, while `vm_max` sat flat at 2.5x yield and the retained set
was 0.5% of peak.

**4. The nodal PROJECTION is where the plasticity actually lives.** This is the one that
survives the first three fixes. A per-element deviatoric increment, measured about each
element's own centroid and then averaged at shared nodes, is an **incompatible** strain
field: no single continuous displacement field induces it, and the averaging annihilates
exactly the curvature-bearing component that would let a bent column stay bent. The
symptom is brutal and misleading — every map relaxes (`1223/1223`, mean post/pre 0.9856),
`X0` demonstrably changes (reference-volume deviation 0.845%), and yet the elastic solve
restores the same equilibrium within 1 ms and the body ends at `-8.5e-08 m` of set. A
second tell: realized relaxation was only **~17% of the commanded gamma**, a ~6x dilution
present before any step is taken. The fix is an energy-norm Galerkin projection — solve
`K d = f_p` over the free DOFs for the nodal reference update whose induced element
strains best match the commanded plastic strains — which took realized/commanded flow to
0.556 and the retained ratio to **0.883**.

**Verify at MESH level before you launch.** A single-tet numpy probe passed in the plastic deformation example
and the assembled mesh still failed, twice. The probe that would have caught it: impose a
known bend on the *actual* lattice, run one map, and check both that the induced element
deviatoric strains reproduce the commanded ones and that **removing the load leaves a
nonzero, correctly-signed residual tip offset**. Then keep two channels in the run itself
— an in-loop `assert vm_post < vm_pre` between the two stress reads with no
`DoStepDynamics` between them (a correct partial map must reduce it *by construction*),
and a printed realized/commanded flow ratio so dilution is visible in `run.log` rather
than inferred from a failed witness three hours later.

**Make the mass/volume invariant falsifiable.** `GetVolume()` returns a member written
only by `ComputeVolume()` inside `SetupInitial` (`ChElementTetraCorot_4.cpp:153-156`),
which a return-map run deliberately never re-runs — so a witness that sums `GetVolume()`
reports `deviation 0.0` **by construction** across every reference rewrite and cannot see
the distortion it exists to catch. Recompute the reference volume from the live `X0`
(`|det[X1-X0, X2-X0, X3-X0]|/6`) and fail on an inverted element or a total drift bound.
Related: that same `SetupInitial` timing means any pre-loop mesh-mass baseline is `0.0` —
take the baseline **after** the first step.

### Pin `OPENBLAS_NUM_THREADS=1` before `import numpy` when the loop solves a dense system

A per-map dense solve is small and frequent — exactly the shape OpenBLAS oversubscribes.
In a plastic deformation example an unpinned 360x360 solve took **1.6 s**; pinned, 1.6 ms. Set
`os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")` before `import numpy` (MKL/Pardiso
inside Chrono are unaffected).
