# scripts/

Support scripts that are not part of a generation run. The pipeline itself is the
`infra/` package (`bin/chrono-agentic`).

| Script | Purpose |
|---|---|
| `runtime/setup.py` | User-run PyChrono check; writes `.runtime/capabilities.json` |
| `runtime/rag.py` | PyChrono 10.0 retrieval (CLI and MCP server); the builder's `./rag` |
| `runtime/runtime.py`, `runtime/chrono_env.sh` | Helpers used by the setup scripts and `rag.py` |
| `assets/gen_asset.py` | Mint a textured mesh from text with SAM3D (manual for now) |
| `assets/scale_obj.py`, `decompose_assets.py`, `measure_mesh_orientation.py`, `scene_layout.py` | Mesh preparation helpers |
