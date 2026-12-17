# Truth-style fingerprint and corpus measurements

Deep reference for `skills/baseline/code_style/SKILL.md`. The fast path carries
the operative rule; read this measured rationale when style or parity is disputed.

## (A) Truth-style fingerprint, measured across all 102 `truth*.py`

Write the scored core to match these. Numbers are the actual counts.

| Feature | Truth | Rule for the scored core |
|---|---|---|
| Module docstring | 0/102 | **None.** Open straight into `import …`. |
| `# ===` / `# ---` banner headers | 2/102 | **None.** Do not use section banners. |
| Inline `#` comments | 102/102, ~31% of lines | **Comment (nearly) EVERY line**, end-of-line, restating the call/intent (`sys.SetGravitationalAcceleration(...)  # g = 9.81`). Truth comments line-by-line; anything sparser reads as under-commented. |
| `try` / `except` / `finally` | 3/102 (only tablecloth `os.mkdir`) | **No try/except** in the scored core. (Reproduce the `os.mkdir`+`OSError` guard ONLY for the tablecloth-style FEA-shell output dir.) |
| `with open(...)` / `import csv` / `os.makedirs` / matplotlib | 0/102 in scored body | **None in the scored core.** Any file I/O lives in the review-only block (see C). |
| `def` / `if __name__ == "__main__"` | ROS **and OptiX imaging-sensor** truths | **Flat top-level script** for MBS/vehicle/FEA/rover — EXCEPT (a) ROS plans and (b) **sensor-rich demos (camera/lidar beyond the review camera)**: those wrap construction in `def main(): … main()` AND keep a trailing config block (`noise_model`, `lens_model`, `update_rate`, `lag`, `exposure_time`, `save`, `out_dir`) with `if save:` filter branches. Reproduce that scaffolding — it is scored surface (flattening it is a real completeness loss); the config block is deliverable structure, not review ceremony. |
| Named-constant block at top | no formal convention | Values appear as **inline locals near use** (e.g. `beam_L = 6`, `time_step = 1e-3`), commented — NOT a grouped CONSTANTS header. |
| `AddGrid` | 0/102 | **Never call `AddGrid`** (house style: no grid). |

Net: a flat, densely-commented, top-level script; no docstring, no section banners,
no file I/O in the body, no broad try/except, no grid. These columns govern ceremony
and formatting ONLY; they never authorize deleting a simulation component.

The fingerprint above removes engineering ceremony, which trims the 2–2.7x bloat that
the legacy engineering-style codegen rules produces. It does NOT mean cut substance to
get a small file: don't pad the script with ceremony, don't strip out substance. The
completeness gauge is the PLAN, not a line count — a sensor scene that dropped its
noise model / lag / filter config, or a scene missing a planned prop or joint, is the
canonical over-deletion failure. When in doubt, include MORE of the standard setup
for the domain (per the owning feature skill), not less.

---

