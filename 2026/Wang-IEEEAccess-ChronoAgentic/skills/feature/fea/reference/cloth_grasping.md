# fea — grasping / lifting a Kirchhoff-BST shell cloth

Part of the fea skill — read when a rigid gripper (robot arm, jaws) must grasp,
pinch, or lift a `ChElementShellBST` cloth. Build the shell per
`solid_shell.md`; node↔body constraint API is in `constraints_contact.md`.

## Mass trap — the default cloth weighs ~14 kg

BST shell mass is `density × thickness` per m². Habitual defaults
(density 1000, thickness 0.02) give 20 kg/m², so a ~0.74×0.94 m "tablecloth"
is **~14 kg** — no pinch can hold that. Real fabric is ~0.3 kg/m². Use
**density ~300**: light enough to lift, heavy enough to settle. Going much
lighter (density ~60) explodes the *table* contact during settle (light FEA
nodes vs stiff penalty contact).

## DEFINITIVE negative result — rigid-finger Coulomb pinch is infeasible

A rigid finger pad on the thin BST shell **shears/inverts the element and
explodes the instant the closed pinch moves** (cloth z-extent shoots to
thousands). Verified exhaustively — none of these fixes it:

- cloth mass swept 0.8 → 14 kg
- dt down to 1.2e-4
- Rayleigh damping up to 0.35
- thicker shell, softer clamp, gentler (5 cm) lift
- a free-hanging corner flap straddled by open jaws, at a hard crush
  (gap 0.010) **and** a light kiss (gap ≈ 2× swept contact thickness)

Each measure delays or shrinks the blow-up; none removes it. Treat a true
Coulomb-friction pinch of BST cloth as **out of scope** — do not re-sweep these
parameters. (The straddle geometry itself — a dangling flap between open jaws —
is still the right way to get cloth between the jaws for either mode below.)

## Stable mode 1 — rigid node attach (fingers visual only)

Rock solid. Turn ALL finger collision OFF; when the jaws straddle the flap,
bind the caught nodes rigidly to the hand with `fea.ChLinkNodeFrame`; close the
fingers visually only. The constraint does the holding and lifting.

```python
for nd in cloth_nodes:
    if (nd.GetPos() - grip_center).Length() < 0.07:   # flap patch between the jaws
        lk = fea.ChLinkNodeFrame()
        lk.Initialize(nd, hand_body)
        sys.Add(lk)
```

## Stable mode 2 — HYBRID: finger friction + soft-spring node tether

Use when the task must involve finger contact. Keep finger-pad collision ON
(Coulomb `mu ~1.7`, moderate `Y = 3e4`, gap ~0.010). At the pinch, record each
grasped node's offset in the hand frame; every step apply a spring-damper
**node force** toward the moving target:

```python
# at pinch time:
locs = [hand.TransformPointParentToLocal(nd.GetPos()) for nd in grasp_nodes]

# every step (K ~ 12000, C ~ 80):
for nd, loc in zip(grasp_nodes, locs):
    target = hand.TransformPointLocalToParent(loc)
    nd.SetForce((target - nd.GetPos()) * K - nd.GetPosDt() * C)
```

This is a smooth node force, NOT a rigid contact, so it never shears the shell.
It makes the cloth track the gripper, which also stops the finger contact from
sliding (kills the shear) and from dragging the arm down. Too soft (K = 3000)
→ the cloth stays stuck to the table and the finger contact drags the arm;
stiffen the spring freely — a node force cannot invert the element.

## Stable parameter set

- Cloth: density 300, `E = 1e4`, thickness 0.02, Rayleigh damping 0.20
  (`fea.ChDampingKirchhoffRayleigh`); soften to `E = 4e3` when a corner must
  droop into a free-hanging flap for the straddle.
- Stepper/solver: `dt = 2e-4`,
  `chrono.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED` + Pardiso MKL.
- Contact globals: `chrono.ChCollisionInfo.SetDefaultEffectiveCurvatureRadius(1)`,
  `chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.006)`.
- Expect a single-corner grasp to lift only the corner region; a full
  table-clear needs a wider node bind or a drag.

Worked example: `history/franka_panda_tablecloth_removal/` (supports the
`franka_panda_tablecloth_removal` demo — catalog: `prompt/INDEX.md`). For
importing the arm itself (URDF, motor functions), see `../../urdf/SKILL.md`.
