# contact — API contract

Part of the contact skill — read when you need the authoritative list of allowed contact/collision classes and methods.

## API Contract

allowed_classes:
- chrono.ChContactMaterialNSC
- chrono.ChContactMaterialSMC
- chrono.ChCollisionShapeSphere
- chrono.ChCollisionShapeBox
- chrono.ChBodyEasySphere
- chrono.ChBodyEasyBox
- chrono.ChBodyEasyCylinder

allowed_methods:
- sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
- sys.SetContactForceModel(chrono.ChSystemSMC.Hertz)  # ChSystemSMC only; enum is the NESTED ChSystemSMC.Hertz, NOT chrono.ContactForceModel_Hertz
- body.EnableCollision(True)
- body.AddCollisionShape(shape)
- mat.SetFriction(...)
- mat.SetRestitution(...)  # SMC: tunes contact damping toward the target restitution, not a rigid-impulse ratio
- mat.SetYoungModulus(...)  # SMC only
- mat.SetPoissonRatio(...)  # SMC only

canonical_examples:
- ChSystemNSC -> chrono.ChContactMaterialNSC()
- ChSystemSMC -> chrono.ChContactMaterialSMC()
- Call sys.SetCollisionSystemType(...) before stepping collision bodies
