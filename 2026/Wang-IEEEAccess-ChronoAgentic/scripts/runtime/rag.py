#!/usr/bin/env python3
"""RAG retrieval/MCP entry point and user-owned installation/index support."""

import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from scripts.runtime.runtime import capture, launch, python_command, run

RAG_CHANNEL = "10.0.0"  # Match the repository's required PyChrono release.


def build_rag_with_progress(source):
    """Internal child: run the installed builder with per-batch progress."""
    import time
    from chrono_rag.preprocess import build_index
    original = build_index.get_embedder

    def get_embedder(*args, **kwargs):
        print('[progress] Loading embedding model (first use may download files)...', flush=True)
        embedder = original(*args, **kwargs)
        method = embedder.embed_documents
        completed = 0
        started = time.monotonic()

        def embed_documents(texts):
            nonlocal completed
            print(f'[progress] Embedding chunks {completed + 1}–{completed + len(texts)}...', flush=True)
            vectors = method(texts)
            completed += len(texts)
            elapsed = time.monotonic() - started
            print(f'[progress] {completed} chunks completed; elapsed {elapsed:.0f}s; '
                  f'{completed / max(elapsed, 0.001):.1f} chunks/s', flush=True)
            return vectors

        embedder.embed_documents = embed_documents
        return embedder

    build_index.get_embedder = get_embedder
    previous_argv = sys.argv
    sys.argv = [previous_argv[0], str(source)]
    try:
        build_index.main()
    finally:
        sys.argv = previous_argv
        build_index.get_embedder = original


def prepare_rag_source():
    """Keep the index's Chrono source beside the retrieval tool under vendor/."""
    source = ROOT / 'vendor' / f'chrono-source-{RAG_CHANNEL}'
    legacy = ROOT / '.runtime' / f'chrono-rag-source-{RAG_CHANNEL}'
    checkout = legacy if not source.exists() and legacy.is_dir() else source
    if not checkout.exists() or (checkout.is_dir() and not any(checkout.iterdir())):
        checkout = source
        source.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', '--depth', '1', '--branch', RAG_CHANNEL,
             'https://github.com/projectchrono/chrono.git', str(source)])
    if not (checkout / '.git').exists():
        raise RuntimeError(f'Index source is not a Git checkout: {checkout}')
    tag = capture(['git', '-C', str(checkout), 'describe', '--tags', '--exact-match', 'HEAD'])
    dirty = capture(['git', '-C', str(checkout), 'status', '--porcelain'])
    if not tag['ok'] or tag['stdout'].strip() != RAG_CHANNEL or not dirty['ok'] or dirty['stdout'].strip():
        raise RuntimeError(f'Index source must be an unchanged {RAG_CHANNEL} checkout: {checkout}')
    if checkout == legacy:
        source.parent.mkdir(parents=True, exist_ok=True)
        legacy.rename(source)
    elif legacy.is_dir() and not any(legacy.iterdir()):
        legacy.rmdir()
    return source


def build_rag_index(prefix):
    """User-run fallback: build the release index and verify before publishing it."""
    source = prepare_rag_source()
    python = python_command(prefix)
    located = capture(python + ['-c', 'from chrono_rag.core import config; import json; print("INDEX_PATH=" + json.dumps(config.index_dir()))'])
    paths = [line.partition('=')[2] for line in located['stdout'].splitlines() if line.startswith('INDEX_PATH=')]
    if not located['ok'] or len(paths) != 1:
        raise RuntimeError('Could not resolve the installed RAG index directory')
    destination = Path(json.loads(paths[0])).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Staging protects any existing index if download/model/build/search fails.
    with tempfile.TemporaryDirectory(prefix='.rag-build-', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'index'
        env = {k: v for k, v in os.environ.items() if k not in {
            'CHRONO_RAG_SHARD', 'CHRONO_RAG_REF', 'CHRONO_RAG_VERSION', 'CHRONO_RAG_REPO'}}
        env['CHRONO_RAG_INDEX'] = str(staged)
        print('No prebuilt index available; building Chrono 10.0.0 locally. Model download and embedding may take time.', flush=True)
        run(python + ['-u', str(Path(__file__).resolve()), '_build-rag-index', str(source)], env=env)
        manifest = json.loads((staged / 'manifest.json').read_text())
        if manifest.get('channel') != RAG_CHANNEL:
            raise RuntimeError('Built RAG index has the wrong release channel')
        verified = capture(['conda', 'run', '-p', str(prefix), 'chrono-rag', 'search', 'ChSystemNSC'], 180, env=env)
        if not verified['ok']:
            raise RuntimeError('Built RAG index failed search: ' + verified['stderr'][-2000:])
        backup = None
        if destination.exists():
            backup = destination.with_name(destination.name + '.backup-' + datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
            destination.rename(backup)
        try:
            staged.rename(destination)
        except OSError:
            if backup is not None:
                backup.rename(destination)
            raise
        print(f'Verified release index installed at {destination}', flush=True)


def install_rag(prefix):
    clone = ROOT / "vendor/chrono-rag"
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/uwsbel/chrono-rag", str(clone)])
    if not (clone / "pyproject.toml").is_file():
        raise RuntimeError(f"Missing packaged RAG project: {clone / 'pyproject.toml'}")
    print(f"Installing/repairing RAG in selected environment {prefix}.", flush=True)
    run(python_command(prefix) + ["-m", "pip", "install", "-e", str(clone) + "[mcp]"], cwd=clone)
    command = ["conda", "run", "-p", str(prefix), "chrono-rag", "--help"]
    result = capture(command)
    if not result["ok"]:
        raise RuntimeError("RAG installer completed but chrono-rag CLI is unavailable. "
                           "The checkout must provide the packaged CLI required by this repo. "
                           + (result["stderr"] or result["stdout"])[-2000:])


def configure(prefix, *, install=False):
    """User-run provisioning; inspect CLI/index and optionally repair them."""
    command = ['conda', 'run', '-p', str(prefix), 'chrono-rag']
    if not capture(command + ['--help'])['ok']:
        if not install:
            raise RuntimeError('RAG CLI is unavailable. Run setup.py rag with --install.')
        install_rag(prefix)
    result = capture(command + ['search', 'ChSystemNSC'], 120)
    if not result['ok'] and install:
        try:
            run(command + ['get-index', '--channel', RAG_CHANNEL])
        except subprocess.CalledProcessError:
            build_rag_index(prefix)
        result = capture(command + ['search', 'ChSystemNSC'], 120)
    if not result['ok']:
        raise RuntimeError('RAG search failed after setup: ' + (result['stderr'] or result['stdout'])[-2000:])


def main():
    args = sys.argv[1:]
    if args[:1] == ['_build-rag-index']:
        parser = argparse.ArgumentParser(description='Internal RAG builder child')
        parser.add_argument('source', type=Path)
        build_rag_with_progress(parser.parse_args(args[1:]).source)
        return 0
    module = 'chrono_rag.surfaces.cli'
    if args[:1] == ['--mcp']:
        module, args = 'chrono_rag.surfaces.mcp_server', args[1:]
    try:
        launch(['-m', module, *args])
    except (OSError, ValueError) as exc:
        print(f'chrono-rag: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
