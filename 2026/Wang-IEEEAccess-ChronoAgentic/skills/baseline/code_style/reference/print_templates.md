Part of the code_style skill — read when you need the exact verbatim print/log idiom for a scenario's scored-core data output (§B of SKILL.md routes you here).

# Verbatim print templates (copy, do not paraphrase)

A wrong-shaped print or a wrong getter breaks output parity with the truth demos.
Use these literally:

**(a) one-shot flag-gated log** (pendulum / mechanism with a physics log — shown in
the headless sensor-cam loop, `skills/baseline/render/SKILL.md`):
```python
log_info = True                                   # fire the physics log once
while sys.GetChTime() < time_end:                  # headless time-bounded loop
    manager.Update()                               # sensor pump once per step
    sys.DoStepDynamics(1e-3)                       # advance one step
    if log_info and sys.GetChTime() > 1:           # after 1 s of settling
        pos = body.GetPos()                        # position of the body
        print("t = ", sys.GetChTime())
        print("     ", pos.x, "  ", pos.y)
        vel = body.GetPosDt()                      # linear velocity
        print("     ", vel.x, "  ", vel.y)
        log_info = False                           # disable further logging
```
The one-shot guard (`if <flag> and sys.GetChTime() > <t>:` then `<flag> = False`) is the
signature; a naked per-step print is the classic anti-pattern (truth logs once, not
every step).

**(b) pre-loop vehicle banner** (the exact string + exact getter chain):
```python
print("VEHICLE MASS: ", vehicle.GetVehicle().GetMass())   # truth's literal banner
```

**(c) sensor diagnostic** (terse — truth keeps it to one line):
```python
if buffer.HasData():
    print('Buffer received. Resolution: {0}x{1}'.format(buffer.Width, buffer.Height))
```

**(d) DENSITY lines** (scene-layout demos — copy this format, the numeric review reads it;
values from `scene_layout.floor_fill` (indoor: floor-standing aabbs + itemized reserved zones +
wall boxes) / `land_fit` (compactness, prop aabbs only) / `surface_occupancy` (usable tops)):
```python
ff = L.floor_fill(floor_aabbs, FLOOR_BOUNDS, reserved_zones=ZONES, blocked_aabbs=WALL_BOXES,
                  floor_area=34.09, fill_target=0.50, capacity_target=0.90, max_void_m2=0.60)
print('DENSITY floor_fill: fill=%.3f/%.2f capacity_use=%.3f/%.2f void=%.2f/%.2f m2 at %s verdict=%s'
      % (ff['fill'], ff['fill_target'], ff['capacity_use'], ff['capacity_target'],
         ff['void_m2'], ff['max_void_m2'], ff['void_rect'], ff['verdict']))
lf = L.land_fit(content_aabbs, (ground_sx, ground_sy), target=0.5, fill_target=0.2)
print('DENSITY land_fit: fill=%.3f/%.2f ratio=%.3f/%.2f verdict=%s'
      % (lf['fill'], lf['fill_target'], lf['ratio'], lf['ratio_target'], lf['verdict']))
for name, occ in surface_reports:   # one per layout_density.major_surfaces instance
    print('DENSITY surface %s: occupancy=%.3f/%.2f verdict=%s'
          % (name, occ['occupancy'], occ['target'], occ['verdict']))
```
Outdoor prop scenes without a floor contract print the `land_fit` + surface lines only.

## Hard rule
Never invent a speculative `print()`. The deliverable's print tables ARE the stdout
contract: the one-shot physics log / vehicle banner / sensor diagnostic above, plus
the scene-layout validation tables (seed, AABB-overlap check, DENSITY lines, post-settle
stability — `feature/support_surfaces`) when the scene places props. A scene whose
plan calls for none of those prints nothing extra — a naked per-step print is the
classic anti-pattern, and padding stdout with unplanned logs breaks the output
contract. (The old "pure-Irrlicht systems emit no stdout" rule is moot: there are no
window-rendered scenes anymore — every scene renders headless through its sensor
camera.)
