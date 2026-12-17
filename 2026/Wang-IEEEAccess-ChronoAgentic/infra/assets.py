"""The builder's `./asset` command: meshes for scene objects.

    ./asset find WORD [WORD ...]
    ./asset NAME HEIGHT_M SOURCE [NAME HEIGHT_M SOURCE ...]

`find` lists the models that ship with Chrono whose path has every word. `SOURCE` is
one of those paths, or a description: a described object is generated once by
`scripts/assets/gen_asset.py` (text -> image -> SAM3D mesh, on the configured GPU) and
cached in `assets/` by its description. Either way the mesh is written to
`WORKSPACE/assets/NAME/NAME.obj` in metres, `HEIGHT_M` tall, ready to load as is.
A generated mesh is Z up with its longer side along X and its origin at the centre of
its base; a Chrono model keeps its own origin and orientation (`HEIGHT_M` 0 keeps its
size too).
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from infra import checks, controller, runtime

CACHE = runtime.ROOT / 'assets'
GENERATOR = runtime.ROOT / 'scripts/assets/gen_asset.py'
SAM3D_REPORT = runtime.ROOT / '.runtime/sam3d.json'
MODEL_FOLDERS = ('models', 'sensor', 'vehicle')
NOT_FOR_DISPLAY = re.compile(r'_col|collision|simple|coarse|POV-Ray')


def chrono_data():
    return Path(runtime.report()['chrono_home']) / 'share/chrono/data'


def chrono_models():
    """The display meshes that ship with Chrono, as paths relative to its data directory."""
    data = chrono_data()
    return sorted(str(path.relative_to(data)) for folder in MODEL_FOLDERS
                  for path in (data / folder).rglob('*.obj') if not NOT_FOR_DISPLAY.search(str(path)))


def find(words):
    matches = [m for m in chrono_models() if all(word.lower() in m.lower() for word in words)]
    for model in matches[:20]:
        x, y, z = checks.mesh_extents(chrono_data() / model)
        print(f'{model}: {x:.3f} x {y:.3f} x {z:.3f} m (x, y, z)')
    print(f'{len(matches)} model(s)' + (', first 20 shown' if len(matches) > 20 else ''))


def generator():
    """The user-run SAM3D setup report, or None when the generator is not ready on this machine."""
    report = json.loads(SAM3D_REPORT.read_text()) if SAM3D_REPORT.is_file() else {}
    return report if report.get('ready') else None


def slug(text):
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')


def generate(items):
    """Mint the cache entries that are missing; `items` maps cache key -> description."""
    report = generator()
    if not report:
        raise RuntimeError('the SAM3D generator is not set up on this machine: compose the object from parts')
    with tempfile.NamedTemporaryFile('w', suffix='.json') as batch, controller.gpu_slot('meshes'):
        json.dump([{'prompt': prompt, 'key': key} for key, prompt in items.items()], batch)
        batch.flush()
        command = [report['python'], str(GENERATOR), '--batch', batch.name, '--asset-root', str(CACHE)]
        done = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': runtime.gpu()},
                              capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'asset generation failed: {(done.stderr or done.stdout)[-600:]}')


def place(key, name, height, workspace):
    """Write the cached mesh into the workspace at real size; return its path and extents."""
    import trimesh
    source = CACHE / json.loads((CACHE / 'mesh_catalog.json').read_text())[key]['path']
    mesh = trimesh.load(source, force='mesh')
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))   # Y up -> Z up
    if mesh.extents[1] > mesh.extents[0]:          # the generator turns objects freely about the vertical
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
    mesh.apply_scale(height / mesh.extents[2])
    target = Path(workspace) / 'assets' / name / f'{name}.obj'
    target.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(target)
    return target.relative_to(workspace), mesh.extents


def place_model(model, name, height, workspace):
    """Copy a Chrono model, its materials and textures into the workspace at the wanted height."""
    source = chrono_data() / model
    extents = checks.mesh_extents(source)
    scale = height / extents[2] if height else 1.0
    target = Path(workspace) / 'assets' / name / f'{name}.obj'
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = source.read_text(errors='replace').splitlines()

    def scaled(line):
        x, y, z, *rest = line.split()[1:]
        return ' '.join(['v', *(f'{float(c) * scale:.6f}' for c in (x, y, z)), *rest])

    target.write_text('\n'.join(scaled(line) if line.startswith('v ') else line for line in lines) + '\n')
    libraries = [source.parent / line[7:].strip() for line in lines if line.startswith('mtllib ')]
    for library in filter(Path.is_file, libraries):
        shutil.copy2(library, target.parent)
        textures = [entry.split()[-1] for entry in library.read_text(errors='replace').splitlines()
                    if entry.strip().startswith(('map_', 'bump'))]
        for texture in textures:
            if (source.parent / texture).is_file():
                (target.parent / texture).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source.parent / texture, target.parent / texture)
    return target.relative_to(workspace), extents * scale


def main(workspace, *args):
    if args[:1] == ('find',) and len(args) > 1:
        return find(args[1:])
    if not args or len(args) % 3:
        sys.exit(__doc__)
    models = set(chrono_models())
    wanted = [(name, float(height), source, source if source in models else slug(source)[:60])
              for name, height, source in zip(args[0::3], args[1::3], args[2::3])]
    catalog = CACHE / 'mesh_catalog.json'
    cached = json.loads(catalog.read_text()) if catalog.is_file() else {}
    missing = {key: source for _, _, source, key in wanted if key not in cached and key not in models}
    if missing:
        generate(missing)
    for name, height, _, key in wanted:
        if key in models:
            path, (x, y, z) = place_model(key, name, height, workspace)
            note = 'origin and orientation as in the Chrono model'
        else:
            path, (x, y, z) = place(key, name, height, workspace)
            note = 'Z up, longer side along X, origin at the centre of the base'
        print(f'{path}: {x:.3f} x {y:.3f} x {z:.3f} m (x, y, z), {note}')


def prepare(workspace, objects):
    """Start fetching the planned meshes in the background; return the command that collects them.

    `objects` are the asset plan's rows: `name`, `height`, `source` and `model` (a Chrono
    path or a description). Rows that cannot be fetched on this machine are dropped.
    """
    models = set(chrono_models())
    args = []
    for item in objects:
        fetchable = item['model'] in models if item['source'] == 'chrono' else generator()
        if fetchable:
            args += [slug(item['name']) or 'object', f'{item["height"]:g}', item['model']]
    if not args:
        return ''
    with open(Path(workspace) / 'asset.log', 'w') as log:
        subprocess.Popen([runtime.python(), '-m', 'infra.assets', str(workspace), *args],
                         cwd=runtime.ROOT, env=runtime.worker_env(), stdout=log, stderr=log)
    return './asset ' + ' '.join(f'"{a}"' if ' ' in a else a for a in args)


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f'asset: {exc}')
