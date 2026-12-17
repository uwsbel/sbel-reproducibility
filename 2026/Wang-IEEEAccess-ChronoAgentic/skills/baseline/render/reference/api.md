Part of the render skill.

> **LEGACY — Irrlicht window API (out of policy).** The repo renders headless
> through the OptiX sensor camera (see `../SKILL.md`); do NOT build an Irrlicht
> window. This contract is kept only for the 9.0.x back-catalog under `history/`
> and for the rare explicit user-demanded window override.

> One fact worth keeping: OptiX live-preview filters (`ChFilterVisualize*`) segfault next to a GL window — never add them; `ChFilterSave`/`*Access` are unaffected.

## Legacy Irrlicht window: call order and absent calls

Irrlicht order is `vis.Initialize()` FIRST, then scene elements
(`AddLogo`/`AddSkyBox`/`AddCamera`/`AddTypicalLights`/`AddLightWithShadow`) AFTER — the
inverse of VSG. Bare `vis.EnableShadows()` raises TypeError on this build: keep the shadow
light (`AddLightWithShadow`) and leave the call commented.
`SetCameraAngleDeg`/`EnableSkyTexture`/`SetLightIntensity` are VSG-only and do not exist on
`ChVisualSystemIrrlicht`.
