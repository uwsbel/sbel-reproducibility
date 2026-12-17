# Terrain — API Contract

Part of the terrain skill — read when you need the full allowed-API contract (classes / methods / constants) for rigid and SCM terrain.

allowed_classes:
- veh.RigidTerrain(veh_obj.GetSystem())
- veh.SCMTerrain(system)
- chrono.ChContactMaterialNSC()
- chrono.ChContactMaterialSMC()
- chrono.ChCollisionShapeCylinder(tire_mat, tire_rad, tire_w)
- chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleX(math.pi / 2))
- chrono.ChBodyEasyBox(length, width, height, density, visualize, collide, material)

allowed_methods:
- patch_mat.SetFriction(friction)
- patch_mat.SetRestitution(restitution)
- patch_mat.SetYoungModulus(young_modulus)
- terrain.AddPatch(patch_mat, chrono.CSYSNORM, terrainLength, terrainWidth)
- patch.SetTexture(veh.GetVehicleDataFile("terrain/textures/tile4.jpg"), u_tiles, v_tiles)
- patch.SetColor(chrono.ChColor(r, g, b))
- terrain.Initialize()
- terrain.Initialize(length, width, resolution)
- terrain.Initialize(heightmap_path, length, width, min_z, max_z, resolution)
- terrain.SetSoilParameters(Bekker_Kphi, Bekker_Kc, Bekker_n, Mohr_cohesion, Mohr_friction, Janosi_shear, elastic_K, damping_R)
- terrain.AddActiveDomain(hmmwv.GetChassisBody(), chrono.ChVector3d(cx, cy, cz), chrono.ChVector3d(dx, dy, dz))   # 9.0.0: AddMovingPatch
- terrain.SetMeshWireframe(False)
- terrain.SetTexture(chrono.GetChronoDataFile("vehicle/terrain/textures/dirt.jpg"), u_tiles, v_tiles)
- terrain.SetPlotType(veh.SCMTerrain.PLOT_SINKAGE, 0.0, 0.1)
- terrain.Synchronize(time)
- terrain.Advance(step_size)
- spindle.AddCollisionShape(shape, frame)
- spindle.EnableCollision(True)
- spindle.GetCollisionModel()
- sp_cm.SetFamily(family)
- sp_cm.DisallowCollisionsWith(family)
- system.GetCollisionSystem().BindAll()
- support.SetName(name)
- support.SetPos(chrono.ChVector3d(x, y, z))
- support.SetFixed(True)
- support.EnableCollision(True)
- support.GetCollisionModel()
- system.AddBody(support)
- hmmwv.GetVehicle().GetAxles()
- axle.m_wheels[iw].GetSpindle()
- axle.m_wheels[iw].GetTire().GetRadius()
- axle.m_wheels[iw].GetTire().GetWidth()
- hmmwv.GetChassisBody()
- hmmwv.Synchronize(time, driver_inputs, terrain)
- veh.GetVehicleDataFile(path)   # 9.0.0: veh.GetDataFile
- chrono.GetChronoDataFile(path)

allowed_constants:
- chrono.CSYSNORM
- chrono.VNULL
- veh.SCMTerrain.PLOT_SINKAGE
