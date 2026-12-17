"""Store camera-rate SPH samples for surface reconstruction and offline rendering."""
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

PARTICLES = 'fluid_particles.npz'


class ParticleTrack:
    def __init__(self, sph, count):
        self.sph, self.count = sph, count
        self.positions = tempfile.TemporaryFile(dir='.')
        self.velocities = tempfile.TemporaryFile(dir='.')

    def capture(self, positions):
        velocities = self.sph.GetParticleVelocitiesNumpy()
        for stream, values in ((self.positions, positions), (self.velocities, velocities)):
            xyz = np.asarray(values)[:self.count, :3]
            if xyz.shape != (self.count, 3):
                raise ValueError('SPH particle count changed during capture')
            np.asarray(xyz, dtype=np.float32).tofile(stream)

    def write(self, archive, name, frames):
        header = dict(descr=np.dtype(np.float32).str, fortran_order=False, shape=(frames, self.count, 3))
        for field, stream in (('positions', self.positions), ('velocities', self.velocities)):
            if stream.tell() != frames * self.count * 3 * np.dtype(np.float32).itemsize:
                raise ValueError('Particle samples and camera frames differ')
            with archive.open(f'{field}_{name}.npy', 'w', force_zip64=True) as entry:
                np.lib.format.write_array_header_1_0(entry, header)
                stream.seek(0)
                shutil.copyfileobj(stream, entry, length=1024 * 1024)
            stream.close()
        with archive.open(f'spacing_{name}.npy', 'w') as entry:
            np.save(entry, self.sph.GetInitialSpacing())
        box = self.sph.GetComputationalDomain()             # a marker beyond it is no longer solved
        with archive.open(f'domain_{name}.npy', 'w') as entry:
            np.save(entry, [[corner.x, corner.y, corner.z] for corner in (box.min, box.max)])


def save_particles(tracks, times):
    tmp = Path(PARTICLES + '.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w') as archive:
            with archive.open('times.npy', 'w') as entry:
                np.save(entry, times)
            for name, track in tracks.items():
                track.write(archive, name, len(times))
        os.replace(tmp, PARTICLES)
    finally:
        tmp.unlink(missing_ok=True)
