#!/usr/bin/env python3
"""User-run runtime setup/checks; agents consume the saved capability report."""

import argparse
import datetime
import csv
import hashlib
import math
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from scripts.runtime import rag
from scripts.runtime.runtime import capture as probe_details, extra_report, python_command, run, setting

RAG_CHANNEL = rag.RAG_CHANNEL


def probe(argv, timeout=30):
    return probe_details(argv, timeout)["ok"]


def sensor_backend(command):
    evidence = probe_details(command + [str(Path(__file__).resolve()), "_check", "sensor-backend"])
    if evidence["ok"]:
        for line in evidence["stdout"].splitlines():
            if line.startswith("CHRONO_BACKEND="):
                try:
                    data = json.loads(line.partition("=")[2])
                    return data.get("backend"), evidence
                except (ValueError, AttributeError):
                    break
    return None, evidence


def render_status(backend, sensor_ok, gpu, system, machine):
    if not sensor_ok:
        return "unavailable"
    if backend == "metal":
        return "requires_runtime_smoke_test" if system == "Darwin" and machine.lower() in ("arm64", "aarch64") else "unknown"
    if backend == "optix":
        return "requires_runtime_smoke_test" if gpu else "unavailable"
    # Do not infer a compiled backend from the OS or presence of a GPU.
    return "unknown"


def smoke_test(command, profile="render"):
    """Only called by the user-run check; leaves no generated scene in history.

    The render profile proves physics, sensor frames and video encoding; the physics
    profile proves physics, the numeric CSV and the diagram renderer (no camera).
    """
    with tempfile.TemporaryDirectory(prefix="chrono-runtime-check-") as temporary:
        if profile == "physics":
            run = probe_details(command + [str(Path(__file__).resolve()), "_check", "physics", temporary], 120)
            if not run["ok"]:
                return {"ok": False, "stage": "physics", "physics": run}
            plots = probe_details(command + [str(ROOT / "infra/media.py"), temporary,
                                             "--plots-only"], 120)
            root = Path(temporary)
            complete = plots["ok"] and (root / "simulation_data.csv").is_file() and any(
                path.stat().st_size for path in (root / "plots").glob("*.png"))
            return {"ok": bool(complete), "stage": "complete" if complete else "plots",
                    "physics": run, "plots": plots}
        render = probe_details(command + [str(Path(__file__).resolve()), "_check", "render", temporary], 120)
        if not render["ok"]:
            return {"ok": False, "stage": "physics_render", "render": render}
        # Use the same out-of-process assembler as manual and agent runs.
        media = probe_details(command + [str(ROOT / "infra/media.py"), temporary], 60)
        root = Path(temporary)
        complete = media["ok"] and all((root / name).is_file() and (root / name).stat().st_size
            for name in ("simulation_data.csv", "cam/sensor_main.mp4", "cam/first_frame_main.png"))
        complete = bool(complete and not (root / "cam/main").exists())
        return {"ok": complete, "stage": "complete" if complete else "video_cleanup",
                "render": render, "media": media}


def requirements(report):
    caps = report["capabilities"]
    render = report.get("output_profile", "render") == "render"
    required = ["physics", "version_10", "numpy", "matplotlib", "runtime_smoke"]
    if render:
        required[2:2] = ["sensor_import", "ffmpeg"]
    required += ["rag_cli", "rag_index"]
    missing = [name for name in required if not caps.get(name)]
    if report["platform"] not in ("Linux", "Darwin"):
        missing.append("supported_platform")
    if render and report["render_status"] != "verified":
        missing.append("verified_render_backend")
    return missing


def select_profile(requested, render_status, sensor_backend):
    """Pick the output profile and say why: video when a sensor renderer can work, else diagrams."""
    if requested != "auto":
        return requested, f"--profile {requested} was requested"
    if render_status in ("verified", "requires_runtime_smoke_test"):
        return "render", f"{sensor_backend} sensor backend is available for camera video"
    return "physics", ("no usable sensor renderer (render_status: " + render_status + "); "
                       "simulations run physics only and deliver diagrams (plots/*.png) instead of video")


def configuration_steps(report, missing):
    prefix = shlex.quote(report["chrono_home"])
    steps = []
    physics_error = report.get("diagnostics", {}).get("physics", {}).get("stderr", "")
    if "physics" in missing:
        if "undefined symbol" in physics_error:
            steps.append("PyChrono core import failed: a required native symbol is unavailable. Inspect loaded libraries and package builds; matching version labels alone do not prove binary compatibility. See README.md#troubleshooting. Sensor, version and rendering results depend on this import.")
        elif "No module named 'pychrono'" in physics_error:
            steps.append("The selected Python cannot find pychrono. A chrono package/version entry alone does not prove Python bindings are installed. See README.md#2-install-pychrono.")
        else:
            steps.append("Resolve diagnostics.physics first: core import failed, so downstream version/sensor/render checks cannot establish readiness. See README.md#troubleshooting.")
    elif any(x in missing for x in ("sensor_import", "verified_render_backend")):
        backend = "Metal-enabled PyChrono 10.0 build for Apple Silicon" if report["platform"] == "Darwin" else "PyChrono 10.0 sensor build with compatible NVIDIA driver/CUDA/OptiX"
        steps.append(f"Select or configure a {backend}. See README.md#environment-setup-linux; module import alone is insufficient.")
    if "version_10" in missing and "physics" not in missing:
        steps.append("Version is unverified or outside 10.0. Inspect diagnostics.version and version_evidence. A missing version API does not imply a broken renderer; do not reinstall a verified backend just for this result.")
    packages = ["ffmpeg>=7" if x == "ffmpeg" else x for x in ("ffmpeg", "numpy", "matplotlib") if x in missing]
    if packages:
        steps.append(f"conda install -p {prefix} -c conda-forge " + " ".join(shlex.quote(p) for p in packages))
    if "rag_cli" in missing or "rag_index" in missing:
        steps.append(f"python3 scripts/runtime/setup.py configure --prefix {prefix}")
    if "runtime_smoke" in missing and "physics" not in missing and "runtime_smoke" not in report.get("diagnostics", {}):
        steps.append("The smoke test was not requested. Run the command below with --smoke-test; an unrun test is not a rendering failure.")
    elif "runtime_smoke" in missing and "physics" not in missing:
        steps.append("Read diagnostics.runtime_smoke: physics_render means physics/camera/process identity failed; video_cleanup means encoding/artifact cleanup failed. Run in a local terminal with GPU access.")
    if "supported_platform" in missing:
        steps.append("Windows: run chrono-agentic inside WSL2 (Ubuntu). With an NVIDIA GPU and the WSL CUDA driver "
                     "the render profile can work; otherwise the physics profile delivers diagrams.")
    profile = report.get("output_profile", "render")
    if missing:
        flag = "" if report.get("requested_profile", "auto") == "auto" else f" --profile {profile}"
        steps.append(f"python3 scripts/runtime/setup.py check --prefix {prefix}{flag} --smoke-test --output .runtime/capabilities.json")
    return steps


def runtime_residue(root=ROOT):
    """Transient run directories under .runtime/ whose run is already terminal.

    The controller removes .runtime/<run>/ when a run reaches accepted/blocked; anything
    still there for a terminal run is residue (a run terminated outside the controller,
    or a pre-2026-09-11 run). Reported as a warning, never as a missing requirement.
    """
    runtime = root / ".runtime"
    residue, orphans = [], []
    if not runtime.is_dir():
        return residue, orphans
    for entry in sorted(runtime.iterdir()):
        if not entry.is_dir():
            continue
        # Non-run directories under .runtime/ (RAG source cache, Blender install, scratch/workspace).
        if entry.name.startswith(("chrono-rag-source-", "blender")) or entry.name in ("smoke", "workspace", "sam3d-smoke"):
            continue
        # .runtime/<run>/ maps to history/<run>/; .runtime/history_x/<run>/ to history_x/<run>/
        pairs = [(entry, root / "history" / entry.name)]
        if entry.name.startswith("history_"):
            pairs = [(child, root / entry.name / child.name) for child in entry.iterdir() if child.is_dir()]
        for transient, run_dir in pairs:
            state = None
            for name in ("run.json", "run_state.json"):
                try:
                    state = json.loads((run_dir / name).read_text())
                    break
                except (OSError, ValueError):
                    continue
            rel = str(transient.relative_to(root))
            if state is None:
                if not run_dir.is_dir():
                    orphans.append(rel)
            elif state.get("terminal") or state.get("status") in ("accepted", "blocked"):
                residue.append(rel)
    return residue, orphans


def environments(selected_name=None):
    if not shutil.which("conda"):
        raise RuntimeError("Conda was not found on PATH. Install/initialize conda in your terminal, then run conda env list and select --env NAME.")
    result = subprocess.run(["conda", "env", "list", "--json"], capture_output=True,
                            text=True, timeout=30, check=True)
    grouped = {}
    for value in json.loads(result.stdout)["envs"]:
        path = Path(value).resolve()
        grouped.setdefault(path.name, set()).add(path)
    ambiguous = {name: paths for name, paths in grouped.items()
                 if len(paths) > 1 and (selected_name is None or name == selected_name)}
    if ambiguous:
        choices = "; ".join(f"{name}: {', '.join(str(p) for p in sorted(paths))}"
                            for name, paths in sorted(ambiguous.items()))
        raise RuntimeError(f"Ambiguous conda environment name ({choices}). Use --prefix /absolute/path; no environment was selected.")
    return {name: next(iter(paths)) for name, paths in grouped.items() if len(paths) == 1}


def check(envs, name, smoke=False, profile="auto"):
    prefix = envs.get(name)
    if prefix is None:
        raise RuntimeError(f"Selected conda environment {name!r} was not found. Available: {', '.join(sorted(envs)) or '(none)'}. No fallback selected.")
    python = str(prefix / "bin/python")
    command = python_command(prefix)
    capabilities = {}
    diagnostics = {}
    for capability, module in (("physics", "pychrono"), ("sensor_import", "pychrono.sensor"),
                         ("fsi_import", "pychrono.fsi"), ("vehicle_import", "pychrono.vehicle"),
                         ("fea_import", "pychrono.fea")):
        diagnostics[capability] = probe_details(command + ["-c", f"import {module}"])
        capabilities[capability] = diagnostics[capability]["ok"]
    for module in ("numpy", "matplotlib"):
        diagnostics[module] = probe_details(command + ["-c", f"import {module}"])
        capabilities[module] = diagnostics[module]["ok"]
    diagnostics["version"] = probe_details(command + [str(Path(__file__).resolve()), "_check", "version"])
    evidence = {"version": "unknown", "source": None, "kind": "unavailable"}
    for line in diagnostics["version"]["stdout"].splitlines():
        if line.startswith("CHRONO_VERSION_EVIDENCE="):
            evidence = json.loads(line.partition("=")[2])
    version = evidence["version"]
    capabilities["version_10"] = bool(diagnostics["version"]["ok"] and re.match(r"^10\.0(?:\D|$)", version))
    diagnostics["ffmpeg"] = probe_details(["conda", "run", "-p", str(prefix), os.environ.get("CHRONO_FFMPEG", "ffmpeg"), "-version"])
    capabilities["ffmpeg"] = diagnostics["ffmpeg"]["ok"]
    backend = None
    if capabilities["sensor_import"]:
        backend, diagnostics["sensor_backend"] = sensor_backend(command)
    capabilities["metal_sensor_backend"] = backend == "metal"
    capabilities["optix_sensor_backend"] = backend == "optix"
    gpu = probe(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    capabilities["nvidia_gpu"] = gpu
    diagnostics["rag_cli"] = probe_details(["conda", "run", "-p", str(prefix), "chrono-rag", "--help"])
    capabilities["rag_cli"] = diagnostics["rag_cli"]["ok"]
    diagnostics["rag_index"] = probe_details(
        ["conda", "run", "-p", str(prefix), "chrono-rag", "search", "ChSystemNSC"], 120
    ) if capabilities["rag_cli"] else {"ok": False, "returncode": None, "stdout": "", "stderr": "Search skipped because CLI is unavailable"}
    capabilities["rag_index"] = diagnostics["rag_index"]["ok"]
    claude_bin = shutil.which("claude")
    diagnostics["claude_cli"] = (
        probe_details([claude_bin, "--version"])
        if claude_bin
        else {"ok": False, "returncode": None, "stdout": "", "stderr": "claude executable not found on PATH"}
    )
    capabilities["claude_cli"] = diagnostics["claude_cli"]["ok"]
    # Optional stacks have their own user-run checkers; fold their verdicts in without
    # letting them touch PyChrono readiness (a missing minter/solver only narrows plans).
    extras = {}
    for name, keys in (("sam3d", ("installable", "installed", "verified", "ready", "prefix", "execution_prefix", "vram_tier")),):
        report_extra = extra_report(name)
        extras[name] = {k: report_extra.get(k) for k in keys} | {"checked_at": report_extra.get("checked_at")} if report_extra else \
            {"ready": False, "reason": f"no report; run python3 scripts/runtime/setup_{name}.py check"}
    report = {"schema_version": 3, "rag_channel": RAG_CHANNEL, "chrono_version": version, "version_evidence": evidence,
              "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "platform": platform.system(), "architecture": platform.machine(),
              "conda_env": name, "chrono_home": str(prefix),
              "execution_prefix": ["conda", "run", "-p", str(prefix)],
              "python": python, "capabilities": capabilities, "extras": extras,
              "sensor_backend": backend or "unknown", "diagnostics": diagnostics,
              "render_status": render_status(backend, capabilities["sensor_import"], gpu,
                                             platform.system(), platform.machine()),
              "notes": ["Imports do not prove backend operation or required API availability.",
                        "Backend identity comes from the installed camera base class; render_status records whether the runtime smoke test passed.",
                        "Build-header version evidence describes the adjacent installed/build tree, not a binary-exported version.",
                        "extras.sam3d summarizes the optional-stack report (.runtime/sam3d.json); it never gates ready.",
                        "Independent image review uses the active agent harness; no external reviewer API is configured.",
                        "Optional stacks are checked by setup_sam3d.py, not here.",
                        "output_profile selects the deliverable: render = sensor-camera video; physics = numeric data plus diagrams (plots/*.png), no camera or GPU."]}
    capabilities["runtime_smoke"] = False
    selected, reason = select_profile(profile, report["render_status"], report["sensor_backend"])
    if smoke and selected == "render":
        diagnostics["runtime_smoke"] = smoke_test(command)
        capabilities["runtime_smoke"] = diagnostics["runtime_smoke"]["ok"]
        if capabilities["runtime_smoke"] and report["render_status"] == "requires_runtime_smoke_test":
            report["render_status"] = "verified"
        elif not capabilities["runtime_smoke"]:
            report["render_status"] = "failed"
            if profile == "auto":
                # Keep the failed render evidence, then prove the diagram path instead.
                diagnostics["render_smoke"] = diagnostics.pop("runtime_smoke")
                selected, reason = "physics", ("sensor render smoke test failed (diagnostics.render_smoke); "
                                               "simulations run physics only and deliver diagrams (plots/*.png)")
    if smoke and selected == "physics":
        diagnostics["runtime_smoke"] = smoke_test(command, "physics")
        capabilities["runtime_smoke"] = diagnostics["runtime_smoke"]["ok"]
    report["requested_profile"] = profile
    report["output_profile"] = selected
    report["output_profile_reason"] = reason
    report["missing_requirements"] = requirements(report)
    report["ready"] = not report["missing_requirements"]
    report["next_steps"] = configuration_steps(report, report["missing_requirements"])
    if not capabilities["claude_cli"]:
        report["next_steps"].append(
            "WARNING: Claude Code CLI (`claude`) was not found on PATH. Install and sign in to `claude` "
            "(account login, not ANTHROPIC_API_KEY) before running `bin/chrono-agentic run`."
        )
    residue, orphans = runtime_residue()
    report["runtime_residue"] = {"terminal_runs": residue, "orphans": orphans}
    if residue or orphans:
        report["next_steps"].append(
            f"WARNING: .runtime/ holds transient dirs for {len(residue)} terminal run(s) and {len(orphans)} "
            f"run(s) with no history entry — safe to delete: rm -rf " + " ".join(residue + orphans))
    print(json.dumps(report, indent=2))
    return report


def version_evidence(module):
    for owner in (module, getattr(module, 'core', None)):
        if owner is None:
            continue
        for name in ('CHRONO_VERSION', '__version__', 'GetChronoVersion'):
            value = getattr(owner, name, None)
            if callable(value):
                value = value()
            if value is not None and re.match(r'^\d+\.\d+', str(value)):
                return {'version': str(value), 'source': f'{owner.__name__}.{name}', 'kind': 'binding'}
    # Source-build bindings often do not export ChVersion.h macros. Only search
    # adjacent to the loaded module, never another env or an unrelated checkout.
    location = getattr(module, '__file__', None)
    if location:
        for parent in list(Path(location).resolve().parents)[:5]:
            for relative in ('chrono/ChVersion.h', 'include/chrono/ChVersion.h'):
                header = parent / relative
                if not header.is_file():
                    continue
                data = header.read_bytes()
                match = re.search(r'^\s*#define\s+CHRONO_VERSION\s+"([^"]+)"', data.decode(), re.M)
                if match:
                    return {'version': match[1], 'source': str(header), 'kind': 'build_header',
                            'sha256': hashlib.sha256(data).hexdigest()}
    return {'version': 'unknown', 'source': None, 'kind': 'unavailable'}


def sensor_backend_evidence(sensor):
    camera = getattr(sensor, 'ChCameraSensor', None)
    bases = [cls.__name__ for cls in camera.__mro__] if camera else []
    backend = next((backend for cls, backend in (
        ('ChMetalSensor', 'metal'), ('ChOptixSensor', 'optix'),
        ('ChVulkanSensor', 'vulkan')) if cls in bases), None)
    return {'backend': backend, 'camera_bases': bases}


def render_smoke(directory):
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    import pychrono as chrono
    import pychrono.sensor as sens
    from scripts.runtime.runtime import sensor_device
    backend = sensor_backend_evidence(sens)['backend'] or 'unknown'
    device = sensor_device(backend)

    system = chrono.ChSystemNSC()
    system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
    body = chrono.ChBodyEasySphere(0.25, 1000, True, False)
    system.Add(body)
    manager = sens.ChSensorManager(system)
    manager.scene.SetAmbientLight(chrono.ChVector3f(0.6, 0.6, 0.6))
    camera = sens.ChCameraSensor(body, 10, chrono.ChFramed(chrono.ChVector3d(-2, 0, 0), chrono.QUNIT),
                                160, 120, math.pi / 3)
    camera.SetName('main')
    camera.SetLag(0)
    camera.SetCollectionWindow(0)
    Path("cam/main").mkdir(parents=True)
    camera.PushFilter(sens.ChFilterRGBA8Access())
    camera.PushFilter(sens.ChFilterSave('cam/main/'))
    manager.AddSensor(camera)
    with open('simulation_data.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time', 'z'])
        for _ in range(30):
            system.DoStepDynamics(0.01)
            manager.Update()
            writer.writerow([system.GetChTime(), body.GetPos().z])
    z = body.GetPos().z
    if not math.isfinite(z) or abs(z - (-0.5 * 9.81 * 0.3**2)) > 0.025:
        raise RuntimeError(f'Gravity integration failed: z={z}')
    # Destruction joins renderer threads before the parent processes the frames.
    del camera
    del manager
    if len(list(Path('cam/main').glob('*.png'))) < 2:
        raise RuntimeError('Camera did not save at least two frames')
    print(json.dumps({'physics_step': True, 'sensor_frames': True,
                      'device': device}))


def physics_smoke(directory):
    """Camera-free fixture for the physics profile: solve and record the numeric CSV."""
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    import pychrono as chrono

    system = chrono.ChSystemNSC()
    system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
    body = chrono.ChBodyEasySphere(0.25, 1000, True, False)
    system.Add(body)
    with open('simulation_data.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time', 'z', 'vz'])
        for _ in range(30):
            system.DoStepDynamics(0.01)
            writer.writerow([system.GetChTime(), body.GetPos().z, body.GetPosDt().z])
    z = body.GetPos().z
    if not math.isfinite(z) or abs(z - (-0.5 * 9.81 * 0.3**2)) > 0.025:
        raise RuntimeError(f'Gravity integration failed: z={z}')
    print(json.dumps({'physics_step': True, 'numeric_csv': True}))


def diagnostic_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='check', required=True)
    commands.add_parser('version', help='Read version evidence from imported PyChrono')
    commands.add_parser('sensor-backend', help='Identify the installed camera backend')
    render = commands.add_parser('render', help='Run the temporary physics/camera fixture')
    render.add_argument('directory', type=Path)
    physics = commands.add_parser('physics', help='Run the temporary camera-free physics fixture')
    physics.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    # Keep native libraries and network clients out of unrelated checks.
    if args.check == 'version':
        import pychrono
        print('CHRONO_VERSION_EVIDENCE=' + json.dumps(version_evidence(pychrono)))
    elif args.check == 'sensor-backend':
        import pychrono.sensor as sensor
        print('CHRONO_BACKEND=' + json.dumps(sensor_backend_evidence(sensor)))
    elif args.check == 'physics':
        physics_smoke(args.directory)
    else:
        render_smoke(args.directory)
    return 0


def main():
    # Each diagnostic executes in a separate selected-Python child.
    if sys.argv[1:2] == ['_check']:
        return diagnostic_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("check", "configure", "pychrono", "rag"))
    parser.add_argument("--env", help="Required for check/pychrono: user-selected conda environment name")
    parser.add_argument("--prefix", type=Path, help="Exact conda environment path instead of --env (all components)")
    parser.add_argument("--install", action="store_true", help="Explicitly download/install missing components")
    parser.add_argument("--output", type=Path, help="check only: save a machine-local JSON report")
    parser.add_argument("--smoke-test", action="store_true", help="check only: test physics, sensor frames, video encoding and cleanup")
    parser.add_argument("--profile", choices=("auto", "render", "physics"), default="auto",
                        help="check/configure: output profile. auto = render (camera video) when a sensor renderer "
                             "works, else physics (numeric data + diagrams, no GPU)")
    args = parser.parse_args()
    if args.component == "check" and args.install:
        parser.error("check never installs anything")
    if args.output and args.component not in ("check", "configure"):
        parser.error("--output is only valid with check")
    if args.smoke_test and args.component not in ("check", "configure"):
        parser.error("--smoke-test is only valid with check")
    if args.prefix is not None and args.env:
        parser.error("--prefix cannot be combined with --env")
    if not args.env and args.prefix is None:
        parser.error("--prefix PATH or --env NAME is required; use conda env list to see your environments")
    if args.env and (args.env.startswith("-") or any(c in args.env for c in "/\\ :\t\n")):
        parser.error("--env must be a conda environment name, not a path")
    if args.output and args.output.is_dir():
        parser.error("--output must name a JSON file, for example .runtime/capabilities.json")
    if args.prefix is not None:
        prefix = args.prefix.expanduser().resolve()
        if not (prefix / "conda-meta").is_dir() or not (prefix / "bin/python").is_file():
            parser.error("--prefix must identify an existing conda environment with bin/python")
        args.env = prefix.name
        envs = {args.env: prefix}
    else:
        envs = environments(args.env)
    if args.env not in envs:
        raise RuntimeError(f"Selected environment {args.env!r} does not exist. No new environment will be created.")
    prefix = envs[args.env]
    print(f"Selected runtime: {prefix} (Python: {prefix / 'bin/python'})", file=sys.stderr)
    if args.component == "configure":
        if args.env not in envs:
            raise RuntimeError(f"Selected environment {args.env!r} does not exist; configure PyChrono first.")
        command = python_command(envs[args.env])
        # Leave existing environments alone; the RAG installer owns setup/index download.
        rag_ready = probe(["conda", "run", "-p", str(prefix), "chrono-rag", "search", "ChSystemNSC"], 60)
        if not rag_ready:
            try:
                run([sys.executable, str(Path(__file__).resolve()), "rag", "--prefix", str(prefix), "--install"])
            except subprocess.CalledProcessError:
                print("RAG setup failed; continuing checks to report remaining requirements.", file=sys.stderr)
        args.smoke_test = True
        if args.output is None:
            args.output = ROOT / ".runtime/capabilities.json"
    if args.component in ("check", "configure"):
        report = check(envs, args.env, args.smoke_test, args.profile)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        if report.get("output_profile"):
            print(f"Output profile: {report['output_profile']} ({report.get('output_profile_reason', '')})",
                  file=sys.stderr)
        print("READY" if report["ready"] else "NOT READY: " + ", ".join(report["missing_requirements"]), file=sys.stderr)
        for step in report["next_steps"]:
            print("  " + step, file=sys.stderr)
        return 0 if report["ready"] or not args.smoke_test else 2
    if args.component == "rag":
        rag.configure(prefix, install=args.install)
    else:
        if not probe(python_command(prefix) + ["-c", "import pychrono"]):
            raise RuntimeError("PyChrono installation did not pass import verification.")
        print(f"Verified existing {args.env}; left unchanged.")
        print("For the pipeline, set this in your shell or the repo's gitignored .env:")
        print("CHRONO_HOME=" + shlex.quote(str(prefix)))
        print("Use Bash to source scripts/runtime/chrono_env.sh. This command does not edit .env.")
        if platform.system() == "Darwin":
            print("macOS: sensor rendering requires a Metal-enabled PyChrono build. Run check to inspect the selected build; NVIDIA is not required for Metal.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"setup: {exc}", file=sys.stderr)
        sys.exit(1)
