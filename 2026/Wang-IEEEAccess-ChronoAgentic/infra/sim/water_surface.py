"""The free surface of a solved liquid, as a Blender mesh the pipeline moves frame by frame.

The surface is where the liquid's density falls to half of what it is deeper in the same
column. The density at a point is the sum of a smooth kernel over the markers within two
spacings, so the height changes smoothly when a marker moves and does not depend on which
cell of a grid a marker falls in. Counting or ranking markers per cell does: a lattice at
rest beats against the grid and a marker on a cell edge changes cell with a jitter of a
micrometre, which draws seams and crosses on still water.

The liquid ends where its outermost markers are: the surface passes through the centres of
the top markers and the mesh reaches the outermost markers sideways. That is the box given
to `Construct` and the level given to `DepthPressurePropertiesCallback`, so the water meets
the walls and the waterline the scene was built to, not half a spacing beyond them.

One height per horizontal position: bulk water, waves, ripples, a crater. Liquid in the air
(a crown, a jet, drops over the bank) is not drawn: the surface is the top of the liquid that
stands unbroken on the level where the liquid of that column usually lies, so spray does not
stand on it as blades.
"""
import numpy as np

PARTICLES = 'fluid_particles.npz'
REACH = 2            # kernel radius in spacings


def density(points, spacing, low, shape):
    """The kernel sum of the markers at every node of a grid of `shape`, one spacing apart from `low`."""
    at = (np.asarray(points, float) - low) / spacing
    base = np.floor(at).astype(np.int64)
    field = np.zeros(int(np.prod(shape)))
    reach = range(1 - REACH, REACH + 1)
    for offset in ((i, j, k) for i in reach for j in reach for k in reach):
        node = base + offset
        q = ((node - at) ** 2).sum(1) / REACH ** 2
        inside = (q < 1) & (node >= 0).all(1) & (node < shape).all(1)
        flat = np.ravel_multi_index(node[inside].T, shape)
        field += np.bincount(flat, (1 - q[inside]) ** 3, minlength=field.size)
    return field.reshape(shape)


WET = 0.4            # of the bulk density: a corner column of a pool has 0.65, the column one
#                      spacing beyond a wall 0.19, a lone marker 0.19


def standing(wet, first, last, ground):
    """The wet columns whose liquid, from node `first` to node `last`, is held up.

    Liquid is held up where it stands on the ground of its column, or beside liquid that is
    held up and overlaps it in height: water over a sunken body has no ground of its own.
    A clump flying over a dry bank has neither.
    """
    held = wet & (first <= ground + REACH)
    while True:
        leans = np.zeros_like(held)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            beside = [np.roll(a, step, axis) for a in (held, first, last)]
            edge = [slice(None)] * 2
            edge[axis] = 0 if step == 1 else -1
            beside[0][tuple(edge)] = False
            leans |= beside[0] & (beside[2] >= first - 1) & (beside[1] <= last + 1)
        leans &= wet & ~held
        if not leans.any():
            return held
        held |= leans


def heights(points, spacing, low, shape, bulk, ground):
    """The surface height at each column of the grid; NaN where a column holds no liquid.

    `bulk` is the density well inside the liquid and `ground` the node where the lowest liquid
    of each column usually is. The liquid of a column is its lowest unbroken run of dense
    nodes, so what is thrown into the air above it does not count, and the column is drawn
    only where that run is held up (`standing`). Within the run the surface is where the
    density falls to half of the run's own maximum, so a column at a wall, which has liquid
    on one side only, gives the same height as one in the middle.
    """
    field = density(points, spacing, low, shape)
    level = np.arange(shape[2])
    dense = field >= 0.5 * WET * bulk
    first = np.argmax(dense, 2)[:, :, None]
    run = (np.cumsum(~dense & (level >= first), 2) == 0) & (level >= first)
    most = (field * run).max(2)
    wet = most > WET * bulk
    wet = standing(wet, first[:, :, 0], first[:, :, 0] + run.sum(2) - 1, ground)
    inside = run & (field >= 0.5 * most[:, :, None])
    top = np.minimum(shape[2] - 1 - np.argmax(inside[:, :, ::-1], 2), shape[2] - 2)
    here, beyond = (np.take_along_axis(field, (top + d)[:, :, None], 2)[:, :, 0] for d in (0, 1))
    part = (here - 0.5 * most) / np.where(here > beyond, here - beyond, 1.0)
    # Half the density is half a spacing above the top markers; the surface is drawn through them.
    return np.where(wet, low[2] + (top + np.clip(part, 0, 1) - 0.5) * spacing, np.nan)


class Grid:
    """The columns that cover every recorded position of one liquid, and its bulk density.

    `domain` is the solver's computational domain (low corner, high corner). A marker that
    reaches its faces is no longer solved and stays there, in the air: it is not drawn.
    """

    def __init__(self, positions, spacing, domain=None):
        self.spacing = float(spacing)
        solved = np.ones(positions.shape[:2], bool)
        if domain is not None and (domain[0] < domain[1]).all():
            edge = 0.5 * self.spacing               # it stops on the face it crossed, to rounding
            solved = ((positions > domain[0] + edge) & (positions < domain[1] - edge)).all(2)
        self.frames = [frame[kept] for frame, kept in zip(positions, solved)]
        least, most = (np.array([f(frame, 0) for frame in self.frames]) for f in (np.min, np.max))
        least, most, start = least.min(0), most.max(0), least[0]
        # Columns stand on the markers of the first frame, however far spray flies later.
        self.low = start - self.spacing * np.append(np.ceil((start - least)[:2] / self.spacing - 1e-3), 0)
        self.low[2] = least[2] - self.spacing * REACH
        self.shape = tuple(np.ceil((most - self.low) / self.spacing - 1e-3).astype(int) + [1, 1, REACH + 1])
        self.floor = float(least[2])
        at_rest = density(self.frames[0], self.spacing, self.low, self.shape)
        self.bulk = float(np.percentile(at_rest.max(2), 90))
        self.xs, self.ys = (self.low[k] + self.spacing * np.arange(self.shape[k]) for k in (0, 1))
        self.ground = self._ground()

    def _ground(self):
        """Per column, the node where its lowest liquid usually is, over the frames it holds any.

        A marker counts for its column and the eight around it. Usually, because a marker
        that leaks through a floor or flies past once must not move the ground.
        """
        nx, ny, nz = self.shape
        lowest = np.full((len(self.frames), nx + 2, ny + 2), np.inf)
        for at, frame in zip(lowest, self.frames):
            node = np.rint((frame - self.low) / self.spacing).astype(np.int64)
            np.minimum.at(at, (node[:, 0] + 1, node[:, 1] + 1), node[:, 2])
        lowest = np.min([lowest[:, i:i + nx, j:j + ny] for i in range(3) for j in range(3)], 0)
        held = np.isfinite(lowest)
        usual = np.ma.median(np.ma.array(lowest, mask=~held), 0).filled(-nz)
        return np.where(held.sum(0) >= min(2, len(held)), usual, -nz)   # passed through once: no ground

    def heights(self, index):
        """Surface height per column in frame `index`; a dry column lies on the liquid's floor."""
        found = heights(self.frames[index], self.spacing, self.low, self.shape, self.bulk, self.ground)
        return np.where(np.isnan(found), self.floor, found)


class Surface:
    """A smooth-shaded Blender mesh of the liquid `name`, moved to each frame's solved surface."""

    def __init__(self, name, material):
        import bpy
        with np.load(PARTICLES) as stored:
            domain = stored[f'domain_{name}'] if f'domain_{name}' in stored else None
            self.grid = Grid(stored[f'positions_{name}'], stored[f'spacing_{name}'], domain)
        nx, ny = self.grid.shape[:2]
        x, y = np.meshgrid(self.grid.xs, self.grid.ys, indexing='ij')
        self.corners = np.stack([x, y, np.zeros_like(x)], 2).reshape(-1, 3)
        first = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]).ravel()
        faces = np.stack([first, first + ny, first + ny + 1, first + 1], 1)
        self.mesh = bpy.data.meshes.new(name)
        self.mesh.from_pydata(self.corners.tolist(), [], faces.tolist())
        self.mesh.polygons.foreach_set('use_smooth', [True] * len(faces))
        self.mesh.materials.append(material)
        self.object = bpy.data.objects.new(name, self.mesh)
        bpy.context.scene.collection.objects.link(self.object)
        self.update(0)

    def update(self, index):
        self.corners[:, 2] = self.grid.heights(index).ravel()
        self.mesh.vertices.foreach_set('co', self.corners.ravel())
        self.mesh.update()


class Volume:
    """A closed Blender mesh around the markers of the liquid `name`, for liquid off the ground.

    The height-field `Surface` draws liquid standing in a basin; a stream, a pour, a thread or
    a funnel into a drain has liquid over liquid and air under liquid, which it cannot show.
    Here every marker gets a sphere of about one spacing, Blender's geometry nodes turn their
    union into a volume and the volume into a mesh, and a smoothing pass takes the lumps of
    single markers out of it. Markers stopped on the computational domain's faces are dropped.
    """

    def __init__(self, name, material):
        import bpy
        with np.load(PARTICLES) as stored:
            self.positions = stored[f'positions_{name}']
            self.spacing = float(stored[f'spacing_{name}'])
            self.domain = stored[f'domain_{name}'] if f'domain_{name}' in stored else None
        count = self.positions.shape[1]
        self.mesh = bpy.data.meshes.new(name)
        self.mesh.from_pydata(np.zeros((count, 3)).tolist(), [], [])
        self.mesh.materials.append(material)
        self.object = bpy.data.objects.new(name, self.mesh)
        bpy.context.scene.collection.objects.link(self.object)
        nodes = bpy.data.node_groups.new(name + '_volume', 'GeometryNodeTree')
        nodes.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        nodes.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        given, out = nodes.nodes.new('NodeGroupInput'), nodes.nodes.new('NodeGroupOutput')
        points = nodes.nodes.new('GeometryNodeMeshToPoints')
        volume = nodes.nodes.new('GeometryNodePointsToVolume')
        mesh = nodes.nodes.new('GeometryNodeVolumeToMesh')
        smooth = nodes.nodes.new('GeometryNodeSetShadeSmooth')
        paint = nodes.nodes.new('GeometryNodeSetMaterial')
        paint.inputs['Material'].default_value = material
        for node in (volume, mesh):
            node.resolution_mode = 'VOXEL_SIZE'
            node.inputs['Voxel Size'].default_value = 0.4 * self.spacing
        volume.inputs['Density'].default_value = 1.0
        volume.inputs['Radius'].default_value = 1.1 * self.spacing
        mesh.inputs['Threshold'].default_value = 0.5
        link = nodes.links.new
        link(given.outputs[0], points.inputs['Mesh'])
        link(points.outputs['Points'], volume.inputs['Points'])
        link(volume.outputs['Volume'], mesh.inputs['Volume'])
        link(mesh.outputs['Mesh'], smooth.inputs['Geometry'])
        link(smooth.outputs['Geometry'], paint.inputs['Geometry'])
        link(paint.outputs['Geometry'], out.inputs[0])
        self.object.modifiers.new('volume', 'NODES').node_group = nodes
        relax = self.object.modifiers.new('relax', 'SMOOTH')
        relax.factor, relax.iterations = 1.0, 6
        self.update(0)

    def update(self, index):
        frame = np.array(self.positions[index], float)
        if self.domain is not None and (self.domain[0] < self.domain[1]).all():
            edge = 0.5 * self.spacing
            stopped = ~((frame > self.domain[0] + edge) & (frame < self.domain[1] - edge)).all(1)
            if stopped.all():
                return
            frame[stopped] = frame[~stopped][0]       # hidden inside the liquid, not in the air
        self.mesh.vertices.foreach_set('co', frame.ravel())
        self.mesh.update()
