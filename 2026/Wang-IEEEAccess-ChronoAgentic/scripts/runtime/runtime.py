"""Daily runtime support: saved settings, selected launches, and process utilities."""
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def read_report(root=ROOT, *, require_ready=False):
    root = Path(root).resolve()
    report_path = root / '.runtime/capabilities.json'
    try:
        report = json.loads(report_path.read_text())
        python, home, prefix = (report[k] for k in ('python', 'chrono_home', 'execution_prefix'))
        if not isinstance(python, str) or not Path(python).is_file():
            raise ValueError('Selected Python is missing')
        if not isinstance(home, str) or not Path(home).is_dir():
            raise ValueError('Selected environment is missing')
        if (not isinstance(prefix, list) or not all(isinstance(p, str) for p in prefix)
                or len(prefix) != 4 or Path(prefix[0]).name != 'conda'
                or prefix[1:3] != ['run', '-p'] or Path(prefix[3]).resolve() != Path(home).resolve()):
            raise ValueError('Expected execution_prefix: conda run -p <chrono_home>')
        if require_ready and (report.get('ready') is not True or (
                output_profile(report) == 'render' and report.get('render_status') != 'verified')):
            raise ValueError('The selected runtime is not ready for simulation')
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Cannot use {report_path}: {exc}. Refresh the runtime report.') from exc
    return report


def output_profile(report):
    """'render' (sensor-camera video) or 'physics' (numeric data + diagrams, no camera/GPU).

    Reports written before profiles existed always meant render.
    """
    profile = report.get('output_profile', 'render') if isinstance(report, dict) else 'render'
    if profile not in ('render', 'physics'):
        raise ValueError(f'Unknown output_profile {profile!r}; refresh the runtime report')
    return profile


def extra_report(name, root=ROOT):
    path = Path(root).resolve() / f'.runtime/{name}.json'
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) and report.get('component') == name else None


def sam3d_python(root=ROOT):
    """argv prefix that runs a script in the minting environment.

    Prefers the prefix recorded by setup_sam3d.py (ready + prefix still on disk);
    falls back to the historical `chrono-agentic` name so an unrefreshed machine keeps
    working. The report, not this fallback, is the contract.
    """
    report = extra_report('sam3d', root)
    if report and report.get('ready') and isinstance(report.get('execution_prefix'), list) \
            and Path(report.get('prefix', '')).is_dir():
        return list(report['execution_prefix'])
    return ['conda', 'run', '-n', 'chrono-agentic', 'python']


def command(python_args, root=ROOT):
    root = Path(root).resolve()
    report = read_report(root)
    python, home, prefix = (report[k] for k in ('python', 'chrono_home', 'execution_prefix'))
    env = os.environ.copy()
    env.update(CHRONO_PY=python, CHRONO_HOME=home)
    # Source before activation: conda hooks must restore source-build PYTHONPATH.
    script = 'set -e; set -a; source "$1" 1>&2; set +a; shift; exec "$@"'
    argv = ['bash', '-c', script, 'chrono-selected', str(root / 'scripts/runtime/chrono_env.sh'),
            *prefix, '--no-capture-output', python, '-u', *map(str, python_args)]
    return argv, env


def launch(python_args, root=ROOT):
    argv, env = command(python_args, root)
    os.chdir(root)
    os.execvpe(argv[0], argv, env)


def sensor_device(backend):
    """Check device visibility in THIS process; never replace the user's report.

    A native camera class can exist while its renderer silently falls back to
    CPU. Check the driver before constructing the production scene. This checks
    visibility, not successful rendering; the normal first-frame gate still runs.
    """
    import ctypes
    import sys

    count = 0
    try:
        if backend == 'metal' and sys.platform == 'darwin':
            metal = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
            objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
            metal.MTLCopyAllDevices.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            send = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            release = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            devices = metal.MTLCopyAllDevices()
            if devices:
                try:
                    count = int(send(devices, objc.sel_registerName(b'count')))
                finally:
                    release(devices, objc.sel_registerName(b'release'))
        elif backend == 'optix' and sys.platform.startswith('linux'):
            cuda = ctypes.CDLL('libcuda.so.1')
            devices = ctypes.c_int()
            if cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(devices)) == 0:
                count = devices.value
    except (OSError, AttributeError):
        count = 0
    if count <= 0:
        raise RuntimeError(f'GPU_INACCESSIBLE: no {backend} device is visible to this process. '
                           'Use a host/launcher with GPU access; no CPU rendering fallback is allowed.')
    return {'backend': backend, 'visible_devices': count}


def setting(name, root=ROOT):
    path = root / '.env'
    found = None
    if path.is_file():
        for line in path.read_text().splitlines():
            match = re.match(r'^\s*(?:export\s+)?' + re.escape(name) + r'\s*=(.*)$', line)
            if match:
                try:
                    values = shlex.split(match[1], comments=True)
                except ValueError:
                    raise ValueError(f'Invalid quoting for {name} in .env') from None
                if len(values) > 1:
                    raise ValueError(f'Quote the value for {name} in .env')
                found = values[0] if values else ''
    return found if found is not None else os.environ.get(name, '')


def python_command(prefix):
    # Calling prefix/bin/python directly skips activate.d hooks, including
    # source-built PyChrono's PYTHONPATH and native library configuration.
    return ["conda", "run", "-p", str(prefix), str(prefix / "bin/python")]


def capture(argv, timeout=30, env=None):
    try:
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              start_new_session=True, cwd=ROOT,
                              env=dict(os.environ if env is None else env, PYTHONDONTWRITEBYTECODE="1")) as process:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                # conda run launches children: terminate the entire probe group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = process.communicate()
                return {"ok": False, "returncode": process.returncode,
                        "stdout": stdout[-8000:], "stderr": f"Timed out after {timeout}s.\n" + stderr[-8000:]}
            return {"ok": process.returncode == 0, "returncode": process.returncode,
                    "stdout": stdout[-8000:], "stderr": stderr[-8000:]}
    except OSError as exc:
        return {"ok": False, "returncode": None, "stdout": "",
                "stderr": f"Command could not start: {exc}"}


def run(argv, cwd=ROOT, env=None):
    argv = list(argv)
    if argv[:2] == ['conda', 'run'] and '--no-capture-output' not in argv:
        argv.insert(2, '--no-capture-output')
    child_env = dict(os.environ if env is None else env, PYTHONUNBUFFERED='1')
    subprocess.run(argv, cwd=cwd, env=child_env, check=True)
