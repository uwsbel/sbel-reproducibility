import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CHRONO_AGENTIC_GPU', '0')

from infra.sim.telemetry import BODY_COLUMNS  # noqa: E402


def body_track(times, pos, vel=(0, 0, 0), size=(0.2, 0.2, 0.2), quat=(1, 0, 0, 0)):
    """One body's telemetry rows: pos and vel may be callables of t or constants."""
    rows = []
    for t in times:
        p = np.asarray(pos(t) if callable(pos) else pos, float)
        v = np.asarray(vel(t) if callable(vel) else vel, float)
        half = np.asarray(size, float) / 2 + 0.03          # include a collision envelope
        rows.append([*p, *quat, *v, 0, 0, 0, *(p - half), *(p + half)])
    return np.asarray(rows)


def camera_track(times, eye, target, hfov=1.0, size=(1280, 720)):
    """A fixed camera at `eye` looking at `target` (Chrono convention: +X forward, +Z up)."""
    d = np.asarray(target, float) - np.asarray(eye, float)
    yaw, pitch = np.arctan2(d[1], d[0]), np.arctan2(-d[2], np.hypot(d[0], d[1]))
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    qy = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
    w1, v1, w2, v2 = qz[0], qz[1:], qy[0], qy[1:]
    q = np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])
    return np.asarray([[*eye, *q, hfov, *size] for _ in times])


@pytest.fixture
def write_telemetry(tmp_path):
    def write(times, bodies, cameras=None, fixed=(), masses=()):
        names = sorted(bodies)
        stacked = np.stack([bodies[n] for n in names], axis=1)
        assert stacked.shape[2] == len(BODY_COLUMNS)
        cams = cameras or {}
        cam_names = sorted(cams)
        views = np.stack([cams[n] for n in cam_names], axis=1) if cams else np.zeros((len(times), 0, 10))
        path = tmp_path / 'telemetry.npz'
        np.savez(path, times=np.asarray(times), body_names=np.asarray(names, dtype=str),
                 body_fixed=np.asarray([n in fixed for n in names]), bodies=stacked,
                 camera_names=np.asarray(cam_names, dtype=str), cameras=views,
                 masses=np.asarray(list(masses), dtype=str))
        return path
    return write
