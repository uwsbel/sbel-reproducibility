Part of the code_style skill — the truth-only API whitelist, moved here from
`skills/INDEX.md` (this file is the single owner). Read it at CODEGEN when choosing
which classes to build a domain from; the owning leaf skill carries exact signatures.

# Truth-only API whitelist (per domain)

Stay within the APIs the 102 truth files actually use; the owning leaf carries exact signatures.

- MBS: `ChSystemNSC/SMC`, `ChBody`, `ChBodyAuxRef`, `ChBodyEasy{Box,Cylinder,Sphere}`,
  `ChLinkLock{Revolute,Prismatic,Gear,Pulley}`, `ChLinkTSDA`, `ChLinkMotorRotationSpeed`,
  `ChFramed`, `ChVector3d`, `QuatFromAngle*`, `AddVisualShape`,
  `SetGravitationalAcceleration`, `SetCollisionSystemType(Type_BULLET)`, `DoStepDynamics`.
- FEA: `pychrono.fea`, `pychrono.pardisomkl`, `ChMesh`,
  `ChBeamSection{EulerAdvanced,Cosserat}`, `ChNodeFEAxyzrot`, `ChElementBeamEuler`,
  `ChBuilderBeamIGA`, `ChLinkMate{Generic,Fix}`, `ChVisualShapeFEA(mesh)`,
  `ChSolverPardisoMKL`, HHT timestepper.
- Vehicle: `pychrono.vehicle`, catalog wrappers (`HMMWV_Full/Reduced`, `BMW_E90`,
  `CityBus`, `Kraz`, `UAZBUS`, `FEDA`, `Gator`, `MAN_*`, `M113`),
  `SetTireType(veh.TireModelType_TMEASY)`, `RigidTerrain`, `SCMTerrain`,
  `ChInteractiveDriver`/`ChDataDriver`/`ChPathFollowerDriver`, `DriverInputs`,
  `Synchronize`/`Advance`,
  `print("VEHICLE MASS: ", vehicle.GetVehicle().GetMass())`.
- Robot: `pychrono.robot` `Viper`/`Curiosity`/`Turtlebot` + DC-motor/control drivers;
  explicit `SetCollisionSystemType(Type_BULLET)`.
- Particles: `ChParticleEmitter`, `ChRandomParticle*`, `ChRandomShapeCreatorConvexHulls`,
  `EmitParticles`.
- Sensor: `pychrono.sensor`, `ChSensorManager`, `ChCameraSensor`/`ChLidarSensor`/
  `ChGPSSensor`/`ChIMUSensor`, `ChFilter{RGBA8Access,R8Access,Save,Grayscale,
  ImageResize,CameraNoiseConstNormal}`, `CameraLensModelType_PINHOLE`.
- ROS: `pychrono.ros`, `rclpy`, `ChROSPythonManager`/`ChROSInterface`, handler classes +
  `RegisterHandler` + `Update`.
