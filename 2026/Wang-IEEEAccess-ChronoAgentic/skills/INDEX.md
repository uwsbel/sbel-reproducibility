# Skills index

PyChrono 10.0 knowledge for the builder. Each skill is a short `SKILL.md` that links
to `reference/*.md` files for sub-cases. `registry.json` is the machine-readable list;
`infra/context.py` puts the always-relevant skills in the builder prompt and lists
the rest by description.

Version notes for the installed build: `baseline/pipeline/reference/pychrono_10_deltas.md`.

| Skill | What it covers |
|---|---|
| `baseline/bodies` | Universal rigid-body factories, dimensions, mass properties, collision, and visuals. |
| `baseline/code_style` | Universal truth-style output, review-only stripping, and completeness contract. |
| `baseline/plots` | Physics output profile (no camera/GPU): numeric CSV evidence and declared diagrams instead of sensor video. |
| `baseline/render` | Universal headless OptiX sensor-camera rendering and camera-framing rules. |
| `baseline/sim_loop` | Only custom stepping or render cadence beyond the canonical loop. |
| `baseline/system` | Universal ChSystem creation, gravity, solver, data path, and collision-system setup. |
| `feature/asset_discovery` | Finding, measuring and minting mesh assets and their real-world dimensions. |
| `feature/assets` | External or generated mesh assets, scaling, collision, and placement. |
| `feature/contact` | Contact, collision, friction, restitution, and NSC/SMC material behavior. |
| `feature/fea` | Bodies that change shape: ropes, strings, cables and bands (ANCF cable), bending or buckling beams, cloth and shells, soft solids, denting/crushing thin metal cans, plasticity, and PyChrono FEA element solvers. |
| `feature/fsi` | Causal liquid or granular SPH/FSI, including CRM terrain. |
| `feature/joints` | Joints, constraints, springs, motors, shafts, and gear mechanisms. |
| `feature/ros` | ROS 2 handlers for simulation, sensor, robot, or vehicle state. |
| `feature/rotations` | Nontrivial quaternion, axis-angle, Euler, and frame transformations. |
| `feature/rover` | Built-in Viper, Curiosity, or TurtleBot rover models and controls. |
| `feature/sensor/camera` | Universal ChCameraSensor construction, mount poses, and output filter chains. |
| `feature/sensor/manager` | Universal ChSensorManager, lighting, update-loop, and recording integration. |
| `feature/support_surfaces` | Resting placement: support surfaces, stacking gaps and footing so props neither float, sink nor eject. |
| `feature/urdf` | Explicitly requested external URDF robot or arm import. |
| `feature/vehicle/driver` | Vehicle driver inputs, path following, throttle, braking, and steering. |
| `feature/vehicle/terrain` | Rigid, SCM, CRM, heightmap, or sampled-road terrain for mobile platforms. |
| `feature/vehicle/wheeled_vehicle` | Built-in PyChrono wheeled and tracked vehicle wrappers. |

Skills hold reusable mechanisms and API facts, never benchmark scenarios or
task-specific repair values. Some texts still mention the old plan/review protocol;
the builder prompt tells the model to ignore those parts.
