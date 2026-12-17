"""A rigid body's mesh, shortened and folded by the crush its solve found, for Blender.

The solve treats the crushed end of the body as one number, the length it has lost
(`rec.crumple`). Here that length is taken out of the mesh between two planes across the
body, and the skin between them is folded so that it keeps its length: the folds are drawn
from the crush, they are not solved.
"""
import numpy as np

FOLDS = 3            # half waves along the crushed zone
BUCKLE = 0.35        # how far the top of the zone peaks up, per metre of crush (a buckled bonnet)
INSIDE = 0.3         # of the zone's girth: nearer its axis than this, a point folds less
MOST = 0.9           # of the zone's length: what is left of it is never drawn thinner


def rise(length, crushed):
    """How high a strip `length` long folds in `FOLDS` straight-sided half waves (sharp creases,
    as sheet metal folds) when its ends come `crushed` closer."""
    return float(np.sqrt(max(length ** 2 - (length - crushed) ** 2, 0.0)) / (2 * FOLDS))


def crease(phase):
    """A triangle wave of period 2 between -1 and 1, zero at 0: straight panels and sharp folds."""
    return 1 - 2 * np.abs(np.mod(phase - 0.5, 2) - 1)


def folded(points, toward, start, end, crushed, up=None):
    """`points` (in the body's frame) after the zone has lost the length `crushed`.

    The zone lies between the planes `start` and `end`, measured from the body's origin
    along `toward`, the direction of its struck end. Every point beyond `start` moves back
    in proportion to how far into the zone it is, so the struck end moves back by `crushed`
    and the body behind `start` keeps its shape. The skin is pushed out and in across
    `toward` in `FOLDS` half waves, as high as a strip of the zone's length must rise when
    its ends come `crushed` closer. With `up` given, the top of the zone also buckles up into
    a ridge, highest mid-zone, as a crushed bonnet does.
    """
    points, toward = np.asarray(points, float), np.asarray(toward, float)
    toward = toward / np.linalg.norm(toward)
    length = end - start
    crushed = float(np.clip(crushed, 0.0, MOST * length))
    along = points @ toward
    depth = np.clip((along - start) / length, 0.0, 1.0)
    across = points - np.outer(along, toward)
    zone = depth > 0
    if not crushed or not zone.any():
        return points.copy()
    across = across - across[zone].mean(0)
    far = np.linalg.norm(across, axis=1)
    outward = across / np.maximum(far, INSIDE * far[zone].max())[:, None]
    wave = rise(length, crushed) * crease(FOLDS * depth)
    bent = points - np.outer(crushed * depth, toward) + outward * wave[:, None]
    if up is not None:
        up = np.asarray(up, float) - (np.asarray(up, float) @ toward) * toward
        up = up / np.linalg.norm(up)
        height = across @ up
        top = np.clip(height / max(height[zone].max(), 1e-9), 0.0, 1.0) * zone
        bent = bent + np.outer(BUCKLE * crushed * np.sin(np.pi * depth) * top, up)
    return bent


class Crumple:
    """Folds the meshes of one body in Blender, frame by frame, as `rec.crumple` recorded."""

    def __init__(self, record):
        self.record, self.rest = record, {}

    def update(self, index):
        import bpy
        from mathutils import Matrix
        name = self.record['body']
        for shape in bpy.data.collections['chrono_frame_objects'].objects:
            owner = shape.parent.name if shape.parent else ''
            if shape.type != 'MESH' or name not in (owner, owner.rpartition('.')[0]):
                continue
            mesh = shape.data                   # shared by every frame's copy of the shape
            if mesh.name not in self.rest:
                rest = np.empty(len(mesh.vertices) * 3)
                mesh.vertices.foreach_get('co', rest)
                self.rest[mesh.name] = rest.reshape(-1, 3)
                if 'custom_normal' in mesh.attributes:      # the file's normals are those of the whole body
                    mesh.attributes.remove(mesh.attributes['custom_normal'])
            placed = np.array(shape.matrix_basis)      # the shape in the body's frame
            in_body = self.rest[mesh.name] @ placed[:3, :3].T + placed[:3, 3]
            bent = folded(in_body, self.record['toward'], self.record['start'], self.record['end'],
                          self.record['amounts'][index], self.record.get('up'))
            back = np.array(Matrix(placed).inverted())
            mesh.vertices.foreach_set('co', (bent @ back[:3, :3].T + back[:3, 3]).ravel())
            mesh.update()
