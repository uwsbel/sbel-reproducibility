# fea — visualization (ChVisualShapeFEA)

This is the legacy visualization recipe, loaded only for an explicitly requested
window under the [render policy](../../../baseline/render/SKILL.md#policy-and-backend).
On PyChrono 10.0 use `fea.ChMesh()`, not `chrono.ChMesh()`; `sys.Add(mesh)` still
attaches it. `chrono.ChVisualShapeFEA` exists, while
`pychrono.fea.ChVisualShapeFEA` does not. The OptiX sensor does not populate its
renderable triangles, so ordinary headless output uses the
[solved-state mirror path](headless_render.md). A missing sensor image is not
proof the Python class is absent.

Part of the fea skill — read when attaching `ChVisualShapeFEA` shapes to a
`ChMesh` (surface/scalar fields, node glyphs, data types, color range).

## Canonical TWO-shape pattern (legacy window recipe)

`ChVisualShapeFEA(mesh)` takes the mesh as a CONSTRUCTOR argument; there is no
no-arg form. Then still call `mesh.AddVisualShapeFEA(vis)` to register it. Every
FEA truth uses two shapes: one surface/scalar shape (coloured field) plus one
glyph shape (node markers / coordinate systems).

```python
# Shape 1 — surface/scalar field (e.g. beam bending moment Mz)
vis_surface = chrono.ChVisualShapeFEA(mesh)      # mesh is a ctor arg
vis_surface.SetFEMdataType(chrono.ChVisualShapeFEA.DataType_ELEM_BEAM_MZ)
vis_surface.SetColorscaleMinMax(-0.4, 0.4)       # TWO scalars (lo, hi) — NOT a ChVector2
vis_surface.SetSmoothFaces(True)
vis_surface.SetWireframe(False)
mesh.AddVisualShapeFEA(vis_surface)

# Shape 2 — node glyphs (coordinate systems or dots)
vis_glyph = chrono.ChVisualShapeFEA(mesh)
vis_glyph.SetFEMglyphType(chrono.ChVisualShapeFEA.GlyphType_NODE_CSYS)   # or GlyphType_NODE_DOT_POS
vis_glyph.SetFEMdataType(chrono.ChVisualShapeFEA.DataType_NONE)
vis_glyph.SetSymbolsThickness(0.006)
vis_glyph.SetSymbolsScale(0.01)
vis_glyph.SetZbufferHide(False)
mesh.AddVisualShapeFEA(vis_glyph)
```

Color range API: `vis.SetColorscaleMinMax(lo, hi)` takes two scalars.
There is no `SetColormapRange(ChVector2d)`; do not use it.

Data types (`SetFEMdataType(chrono.ChVisualShapeFEA.DataType_...)`): beam moment
fields `DataType_ELEM_BEAM_MZ` / `_MX` / `_MY`; `DataType_SURFACE` (plain deformed
surface, e.g. rotor); `DataType_NODE_SPEED_NORM`, `DataType_NODE_DISP_NORM`,
`DataType_ELEM_STRESS_VONMISES`; `DataType_NONE` on the glyph shape.

Glyph types (`SetFEMglyphType(chrono.ChVisualShapeFEA.GlyphType_...)`):
`GlyphType_NODE_CSYS` (coordinate-system triads) or `GlyphType_NODE_DOT_POS`
(dots). Other shape toggles: `SetSmoothFaces(True)`, `SetWireframe(False)`,
`SetZbufferHide(False)`, and `SetShellResolution(2)` for shells.

### Visualization — `ChVisualShapeFEA(mesh)` is a TWO-shape requirement

`ChVisualShapeFEA(mesh)` takes the mesh as a CONSTRUCTOR argument (no no-arg
form); then still call `mesh.AddVisualShapeFEA(vis)`. Every FEA truth uses **two**
shapes: one surface/scalar field shape + one node-glyph shape, both attached
before `vis.Initialize()`. Full pattern + data/glyph type tables in
[reference/visualization.md](visualization.md).
