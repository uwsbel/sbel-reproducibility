# Rendering solved motion

## Geometry and time

- The pipeline exports every body with its visual shapes, materials and recorded poses and rebuilds it in Blender, so a body is never modelled a second time there. What is not a body (fluid particles, a deformable drawn from cached nodes) is replayed at its recorded times. Check imported bounds, units, axis convention and half-extents against the collision geometry at first contact.
- Keep openings, wall thickness and contact surfaces in both the physical and visible geometry. A cap on a hollow vessel can hide the entire free surface. Separate articulated pieces at their actual joints. Give rotating bodies a surface feature that reveals rotation.
- For a fixed-topology deformable body, cache node positions at capture times and the boundary connectivity once. Skin a solid with its exterior triangles, a shell with its solved surface, and a beam or cable with a cross-section along its solved centerline. Preserve section orientation when twist matters. Update vertices and finite outward normals together. Rigid pose replay alone loses deformation.
- Choose elements with the degrees of freedom and material law needed by the visible event. Compare the loaded and unloaded geometry against a fixed support. Measure peak and residual deformation after releasing the load and allowing transients to settle. For breakup, distinguish separation of predefined pieces from generation of a crack path.

## Fluids and deposited films

- For dynamic liquid, cache full fluid markers with their spacing and timestamps. Extract only the fluid range from solver arrays that also contain boundary markers. Display stride reduces preview cost but discards surface detail if used for reconstruction. Keep solids, liquid and camera on the same clock.
- Compare particle spacing with the narrowest outlet, stream, sheet or wetted solid feature. Refine spacing and timestep together while holding geometry, forcing and camera fixed. Compare discharge, contact footprint or surface displacement across resolutions. Tune physical viscosity separately from numerical dissipation.
- The pipeline draws a single-valued liquid surface itself from the cached markers (`rec.fluid(..., cache_particles=True)`); heights taken from markers counted in grid cells draw seams and crosses on still water. Use a 3-D particle isosurface for folds, jets and detached drops, preserving disconnected components supported by the particles. The [water surface reference](../../../feature/fsi/reference/blender_water.md) gives the reconstruction and interface details.
- For a deposited film, measure contact and local coverage or thickness in the receiving surface's coordinates. Drive pigment coverage and roughness from that field. Preserve visible dry substrate, the connected stream and the advancing contact edge. Inspect the silhouette obliquely and the footprint from above before choosing the delivery view.
- Check the mechanism in particle data before changing the material. Measure wave arrival at successive distances, crest shape through a vertical section, vortex depth against the outer water level, or wake angle and downstream extent relative to the hull. A surface can show a resolved overturn or splash. Foam generation and decay, adhesion and cooling-dependent viscosity each need a corresponding modeled state to support that claim.

## Camera, sampling and materials

- Project the smallest required feature into pixels at the delivered resolution, including foreshortening and any evaluation downsampling. Inspect it at onset, peak and recovery. A side view separates deflection from a stationary support; an elevated view separates surface fronts. Frame both the moving part and its reference in the same shot when possible.
- Keep a stationary world feature in frame for translation, rotation or shadow travel. A tracking camera can cancel the very motion being shown. Add a synchronized second view only when the first hides a required relationship; check detail at the final composite size.
- Capture fast contacts finely enough to resolve approach, peak compression and rebound. When slow motion is appropriate, change playback cadence after capture, label the time scale, and retain solver timestamps. Duplicating frames cannot recover a missed peak.
- Match roughness and reflectance to the material. Use a broad off-axis highlight to reveal small changes in surface normal, a contrasting bed or backdrop for transmission, and a stable exposure across the event. Check the encoded frames for clipped highlights, lost shadow detail, denoising of fine features and temporal flicker.

## Light transport

- Attach a moving emitter to the solved body's local mount. Transform its position and direction each frame. Include a receiving surface and the actual occluding geometry in the camera view. Keep fill low enough that moving shadows retain measurable contrast.
- For the Chrono sensor, directional light angles are in radians. Point and spot lights need `const_color=False` for distance falloff. Spot cone angles are full angles; at normal incidence the outer radius is distance times the tangent of half the outer angle. On this build LEGACY accumulated multiple direct lights; PATH could retain only the last light's direct contribution.
- Distinguish an image in a mirror from reflected illumination on another surface. For the first, trace the camera path through the mirror to visible scene geometry. For the second, check the emitter–reflector–receiver path, apertures and occlusion. A ray-traced dielectric needs correctly oriented interfaces, appropriate relative IOR and enough transmission bounces. Wavelength-separated caustics require wavelength-dependent transport.
- Verify optical effects with a matched render. Keep camera, poses, exposure and lighting fixed; replace a mirror with a diffuse surface, replace a refractive medium with air, remove a lens, or block the incoming light. Compare feature displacement across an interface, local image scale, or linear intensity on the receiver. For moving shadows under uneven illumination, use a per-pixel unshadowed baseline.

## Isolating a quality regression

Compare one change at a time on identical solved frames. Inspect the cached geometry, then the rendered silhouette or contact line, then the decoded delivery frames. A missing signal in the cache calls for a model or sampling change. A signal lost between cache and image calls for a mesh, camera or lighting change. A signal lost only after encoding calls for a delivery resolution or cadence change.
