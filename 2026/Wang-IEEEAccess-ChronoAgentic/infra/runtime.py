"""The selected PyChrono runtime: the user-generated capability report plus GPU binding."""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / '.runtime' / 'capabilities.json'


def report():
    if not REPORT.is_file():
        raise RuntimeError(f'missing {REPORT}: run `python3 scripts/runtime/setup.py check` yourself first')
    return json.loads(REPORT.read_text())


def python():
    """The interpreter that has PyChrono; the orchestrator runs on it too."""
    return report()['python']


def output_profile():
    """`render` when the OptiX or Metal sensor works, else `physics` (diagrams only)."""
    value = report().get('output_profile')
    if value in ('render', 'physics'):
        return value
    caps = report().get('capabilities', {})
    return 'render' if caps.get('optix_sensor_backend') or caps.get('metal_sensor_backend') else 'physics'


def blender():
    return os.environ.get('CHRONO_AGENTIC_BLENDER') or shutil.which('blender')


def blender_importer():
    """Chrono::Blender's add-on, which ships with PyChrono. The 4.4 build also loads in Blender 4.5."""
    return Path(report()['chrono_home']) / 'importer_blender/for_blender_4.4/chrono_import.py'


def gpu():
    """The one GPU this checkout may use. `CHRONO_AGENTIC_GPU` overrides; the default is 0."""
    return os.environ.get('CHRONO_AGENTIC_GPU', '0')


def worker_env(extra=None):
    """Environment for any process that may touch the GPU: pinned to one device."""
    env = dict(os.environ)
    home = report().get('chrono_home')
    env.update({
        'CUDA_VISIBLE_DEVICES': gpu(),
        'CONDA_PREFIX': home or env.get('CONDA_PREFIX', ''),
        'PYTHONUNBUFFERED': '1',
        'PYTHONDONTWRITEBYTECODE': '1',      # importing look.py must not leave files in an iteration
        '__GL_SYNC_TO_VBLANK': '0',
        'vblank_mode': '0',
        'PYTHONPATH': str(ROOT),
    })
    if home:
        env['PATH'] = f'{home}/bin:' + env.get('PATH', '')
    env.update(extra or {})
    return env
