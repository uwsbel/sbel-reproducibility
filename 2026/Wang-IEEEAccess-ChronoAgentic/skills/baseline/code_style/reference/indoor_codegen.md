# Indoor codegen contract

This supplements [the core contract](codegen_contract.md). The prepared CODEGEN
context includes it for indoor scenes or a declared top-down still. The inventory
ledger applies only to populated interiors; the top-down still applies to every
indoor scene. Copy camera values from the approved plan.

- **Populated-indoor semantic parity is executable.** Import the sanctioned
  `scene_layout.py` (shipped by ACCEPT; do not copy the helper yourself), initialize exactly one literal
  `L.InventoryLedger({<semantic-id>: <quantity>, ...})` from the validated plan,
  call `record("<literal-id>", body)` immediately after each corresponding body is
  successfully created, and call `verify()` before `ChSensorManager` construction.
  Put repeated records inside the body-creation loop; never pre-credit a requested
  bulk count. The ledger is scored core and remains in the deliverable. The
  public task contract requires actual counts to match the plan. Runtime ledger
  verification rejects missing, excess or unplanned instances, and independent
  arrangement review verifies launch-bound construction evidence. The controller
  does not prescribe these constructor/method shapes.

- **Indoor one-shot top-down bridge (MANDATORY when plan preflight says
  `indoor_top_down.required: true`):** use a second manager because OptiX
  corrupts frames when two cameras share one manager/update slot. The whole setup
  is review-only and follows this shape (copy the literal pose/FOV/resolution from
  the plan and duplicate the scene lighting on the second manager):

```python
# >>> review-only >>>
top_down_dir = os.path.relpath(rec.frame_dir("top_down", still=True))
top_down_manager = sens.ChSensorManager(sys)
# Duplicate the planned lights/background on top_down_manager.scene here.
top_down_rig = chrono.ChBody()
top_down_rig.SetFixed(True)
sys.Add(top_down_rig)
top_down_cam = sens.ChCameraSensor(
    top_down_rig,
    30.0,
    chrono.ChFramed(
        chrono.ChVector3d(cx, cy, top_down_z),
        chrono.QuatFromAngleZ(math.pi / 2.0)
        * chrono.QuatFromAngleY(math.pi / 2.0),  # +X -> -Z; image up -> +Y
    ),
    1024,
    1024,
    top_down_hfov,
)
top_down_cam.SetName("top_down")
top_down_cam.SetLag(0.0)
top_down_cam.SetCollectionWindow(0.0)
top_down_cam.PushFilter(sens.ChFilterRGBA8Access())
top_down_cam.PushFilter(sens.ChFilterSave(top_down_dir))
top_down_manager.AddSensor(top_down_cam)
top_down_manager = rec.gate_manager(top_down_manager)
top_down_pending = True
# <<< review-only <<<

while sys.GetChTime() < time_end:
    manager.Update()
    if top_down_pending:                    # review-only
        top_down_manager.Update()           # review-only
    if top_down_pending and rec.frame_available(top_down_dir):  # review-only
        top_down_pending = False            # review-only
    sys.DoStepDynamics(time_step)

# after the CSV mirror is closed/flushed and core stdout witnesses are printed
rec.physics_ready(*PIPELINE_PHYSICS_EVIDENCE_PATHS,  # review-only
                  cache_paths=PIPELINE_PHYSICS_CACHE_PATHS)  # review-only
rec.first_frame_done(sensor_dir, top_down_dir)       # review-only
```

  The camera is inside the room below an opaque ceiling (or under an explicitly
  open/cutaway top), points at the declared coverage centre, and is pumped only
  until its first PNG exists. The same barrier copies it to
  `cam/first_frame_top_down.png`; postprocessing removes its raw directory
  without creating a top-down video. Do not call another physics step or launch a
  second process for this view.
