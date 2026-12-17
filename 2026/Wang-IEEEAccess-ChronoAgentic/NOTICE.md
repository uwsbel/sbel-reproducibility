# Third-party attributions

`chrono-agentic` is MIT-licensed (see [`LICENSE`](LICENSE)). It depends on and ships
pointers to third-party components:

## PyChrono / Project Chrono
The simulation engine. BSD-3-Clause. <https://projectchrono.org>

## chrono-rag (external dependency — user-supplied clone)
Retrieval CLI/MCP server over the real PyChrono 10.0 source/docs/demos, used by the pipeline
to ground uncertain APIs (`/rag`, `search_chrono`). BSD-3-Clause (Simulation-Based Engineering
Laboratory). <https://github.com/uwsbel/chrono-rag> — **not shipped in this repo**: clone it
yourself (the gitignored `vendor/chrono-rag/` is the conventional spot) and run its
`setup.sh`, which creates the `chrono-rag` conda env this repo's integration keys on. Fetch
the ~93MB index with `conda run -n chrono-rag chrono-rag get-index`; update via `git pull`
in your clone.

## Mesh assets (downloaded / regenerated — NOT shipped in this repo)
All asset binaries under `assets/` are gitignored; only `assets/mesh_catalog.json` (the
index) is tracked. To populate assets, see [`docs/assets.md`](docs/assets.md).

- **SAM3D-generated meshes**: produced locally via `gen_asset.py` using the vendored
  SAM3D (`vendor/sam3d`, gitignored). See that project's `LICENSE` for terms; verify the
  license before redistributing any generated mesh.

## Gemini (VLM review)
`vlm_review.py` calls Google's Gemini API via the `google-genai` SDK (Apache-2.0). Usage
is subject to Google's API terms; requires your own `GOOGLE_API_KEY`.
