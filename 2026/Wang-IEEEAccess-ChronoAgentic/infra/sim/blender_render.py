"""Blender entry point: the solved scene as the worker exported it, drawn by Cycles.

Everything comes from the solve and from `look.py`; nothing is written for Blender. The
bodies, their shapes, materials and motion are in `blender_export/`, read by the add-on
that ships with Chrono. `blender_export/scene.json` holds what that exporter leaves out:
the lights, ambient light and background `look.py` gave the Chrono camera, how often each
texture repeats, the liquids, whose surfaces are rebuilt from the recorded markers, and the
bodies whose meshes are folded by a crush the solve recorded.
"""
import importlib.util
import json
import math
import os
import runpy
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# Chrono camera forward is +X, up is +Z; Blender looks down -Z with +Y up.
CAMERA_BASIS = Matrix(((0, 0, -1), (-1, 0, 0), (0, 1, 0))).to_quaternion()


SCENE = json.loads(Path('blender_export/scene.json').read_text())


def configure():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new('World')
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.refresh_devices()
    devices = [d for d in prefs.devices if d.type == 'OPTIX']
    if len(devices) != 1:
        raise RuntimeError(f'Expected one visible OptiX GPU, found {len(devices)}')
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    scene.cycles.device = 'GPU'
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True       # on the CPU the denoiser takes ten times the render
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'     # as the Chrono camera encodes its picture
    scene.cycles.transmission_bounces = 12
    return scene


def whole_faces(box):
    """Lay a texture once over each face of a unit box, upright, as the Chrono camera shows it.

    The add-on keeps Blender's default unwrapping, which spreads one picture over all six faces.
    """
    for face in box.polygons:
        up = Vector((0, 1, 0) if abs(face.normal.z) > 0.5 else (0, 0, 1))
        across = up.cross(face.normal)
        for loop in face.loop_indices:
            corner = box.vertices[box.loops[loop].vertex_index].co
            box.uv_layers.active.data[loop].uv = (corner.dot(across) + 0.5, corner.dot(up) + 0.5)


def load_chrono():
    """Register Chrono's add-on and import the exported scene; a frame change then moves it."""
    addon = os.environ['CHRONO_AGENTIC_BLENDER_IMPORTER']
    spec = importlib.util.spec_from_file_location('chrono_import', addon)
    module = importlib.util.module_from_spec(spec)
    sys.modules['chrono_import'] = module
    spec.loader.exec_module(module)
    module.register()
    assets = Path('blender_export/exported.assets.py')
    # The exported script keeps one object per model file: a file of several parts must load as one.
    assets.write_text(assets.read_text().replace(
        'obj_import(filepath=file_loc)',
        'obj_import(filepath=file_loc, use_split_objects=False, use_split_groups=False)'))
    bpy.ops.import_chrono.data(filepath=str(assets.resolve()))
    for shape in bpy.data.collections['chrono_assets'].objects:
        if shape.type == 'MESH' and len(shape.data.polygons) == 6:
            whole_faces(shape.data)
    hide_lines()
    tiles = SCENE['tiles']
    for material in bpy.data.materials:       # the add-on shows every texture once per face
        nodes = material.node_tree.nodes if material.use_nodes else ()
        for picture in [n for n in nodes if n.type == 'TEX_IMAGE' and n.image.filepath in tiles]:
            mapping = nodes.new('ShaderNodeMapping')
            mapping.inputs['Scale'].default_value = (*tiles[picture.image.filepath], 1.0)
            link = material.node_tree.links.new
            link(nodes.new('ShaderNodeTexCoord').outputs['UV'], mapping.inputs['Vector'])
            link(mapping.outputs['Vector'], picture.inputs['Vector'])


LINES = ('GREASEPENCIL', 'GPENCIL')


def hide_lines():
    """Keep Chrono's line shapes out of the picture, as the Chrono camera does.

    They are drawing aids, not bodies: a vehicle path follower adds its path as a yellow line
    of width 10, which the add-on makes a pencil stroke 10 m wide that covers the whole frame.
    The add-on copies each shape per frame, so the copies are hidden as they appear too.
    """
    for shape in bpy.data.objects:
        if shape.type in LINES:
            shape.hide_render = True


# Blender strengths for a Chrono light of colour 1. A point, spot or directional light then
# gives a matt surface it strikes squarely the radiance albedo x colour, as the Chrono camera
# does; ambient and area lights were matched on a matt grey card. Struck at an angle, a
# surface is brighter here than in the Chrono camera, which weakens light by the cosine twice.
POINT, SUN, AREA, AMBIENT = 4 * math.pi ** 2, math.pi, 1.7, 1.95


def lamp(kind, light, strength, toward=None):
    """A Blender light of Chrono's colour. A Chrono point or spot light keeps its strength at
    any distance unless it `fades`; an area light always weakens with the square of it, which
    is Blender's own law."""
    data = bpy.data.lights.new(light['kind'], kind)
    data.energy, data.use_nodes = 1.0, True
    nodes, link = data.node_tree.nodes, data.node_tree.links.new
    emission = nodes['Emission']
    emission.inputs['Color'].default_value = (*light['color'], 1.0)
    falloff = nodes.new('ShaderNodeLightFalloff')
    faded = 0.01 * light['range'] ** 2 if light['range'] > 0 else 1.0
    fades = light.get('fades') and kind != 'AREA'
    falloff.inputs['Strength'].default_value = strength * (faded if fades else 1.0)
    law = 'Quadratic' if fades or kind == 'AREA' else 'Constant'
    link(falloff.outputs[law], emission.inputs['Strength'])
    made = bpy.data.objects.new(light['kind'], data)
    made.location = light.get('at', (0, 0, 0))
    if toward is not None:                       # a Blender light shines along its own -Z
        made.rotation_mode = 'QUATERNION'
        made.rotation_quaternion = (-Vector(toward)).to_track_quat('Z', 'Y')
    bpy.context.scene.collection.objects.link(made)
    return data


def light_scene():
    """The lights `look.py` gave the Chrono camera."""
    for light in SCENE['lights']:
        kind = light['kind']
        if kind == 'point':
            lamp('POINT', light, POINT)
        elif kind == 'sun':
            high, around = light['elevation'], light['azimuth']
            level = math.cos(high)
            comes_from = (level * math.cos(around), level * math.sin(around), math.sin(high))
            data = bpy.data.lights.new('sun', 'SUN')
            data.color, data.energy = light['color'], SUN
            made = bpy.data.objects.new('sun', data)
            made.rotation_mode = 'QUATERNION'
            made.rotation_quaternion = Vector(comes_from).to_track_quat('Z', 'Y')
            bpy.context.scene.collection.objects.link(made)
        elif kind == 'spot':
            data = lamp('SPOT', light, POINT, light['toward'])
            data.spot_size = min(2 * light['spread'], math.pi)
            data.spot_blend = 1 - min(light['start'] / light['spread'], 1.0) if light['spread'] > 0 else 0.0
        else:
            edges = [Vector(light[side]) for side in ('length', 'width')] if kind == 'rectangle' else None
            toward = edges[0].cross(edges[1]) if edges else light['toward']
            sizes = [edge.length for edge in edges] if edges else [2 * light['radius']] * 2
            data = lamp('AREA', light, AREA * sizes[0] * sizes[1], toward)
            data.shape = 'RECTANGLE' if edges else 'DISK'
            data.size, data.size_y = sizes


def world():
    """Ambient light on the scene; behind it, the background the camera sees."""
    made = bpy.context.scene.world
    made.use_nodes = True
    nodes, link = made.node_tree.nodes, made.node_tree.links.new
    ambient = nodes['Background']
    ambient.inputs['Color'].default_value = (*(SCENE['ambient'] or (0, 0, 0)), 1.0)
    ambient.inputs['Strength'].default_value = AMBIENT
    shown = SCENE['background'] or {'mode': 'solid', 'zenith': (0, 0, 0)}
    seen = nodes.new('ShaderNodeBackground')
    if shown['mode'] == 'picture' and shown['picture']:
        picture = nodes.new('ShaderNodeTexEnvironment')
        picture.image = bpy.data.images.load(shown['picture'])
        link(picture.outputs['Color'], seen.inputs['Color'])
    elif shown['mode'] == 'gradient':
        up = nodes.new('ShaderNodeSeparateXYZ')
        link(nodes.new('ShaderNodeTexCoord').outputs['Generated'], up.inputs['Vector'])
        blend = nodes.new('ShaderNodeMix')
        blend.data_type, blend.clamp_factor = 'RGBA', True
        blend.inputs['A'].default_value = (*shown['horizon'], 1.0)
        blend.inputs['B'].default_value = (*shown['zenith'], 1.0)
        link(up.outputs['Z'], blend.inputs['Factor'])
        link(blend.outputs['Result'], seen.inputs['Color'])
    else:
        seen.inputs['Color'].default_value = (*shown['zenith'], 1.0)
    choose = nodes.new('ShaderNodeMixShader')
    link(nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'], choose.inputs['Fac'])
    link(ambient.outputs['Background'], choose.inputs[1])
    link(seen.outputs['Background'], choose.inputs[2])
    link(choose.outputs['Shader'], nodes['World Output'].inputs['Surface'])


def liquids():
    """One surface per liquid, as `rec.fluid` asked: a height field or a closed volume, clear or opaque."""
    sys.path.insert(0, str(Path(__file__).parent))
    import water_surface
    surfaces = []
    for liquid in SCENE['liquids']:
        material = bpy.data.materials.new(liquid['name'])
        material.use_nodes = True
        nodes = material.node_tree.nodes
        if liquid.get('opaque'):           # a syrup, paint or mud: its own colour, glossy
            shader = nodes['Principled BSDF']
            shader.inputs['Base Color'].default_value = (*liquid['color'], 1.0)
            shader.inputs['Roughness'].default_value = 0.15
        else:                              # clear, lightly tinted with the colour given
            shader = nodes.new('ShaderNodeBsdfGlass')
            shader.inputs['IOR'].default_value, shader.inputs['Roughness'].default_value = 1.333, 0.02
            shader.inputs['Color'].default_value = (*(1 - 0.3 * (1 - c) for c in liquid['color']), 1.0)
        material.node_tree.links.new(shader.outputs['BSDF'], nodes['Material Output'].inputs['Surface'])
        kind = water_surface.Volume if liquid.get('surface') == 'volume' else water_surface.Surface
        surfaces.append(kind(liquid['name'], material))
    return surfaces


def crumples():
    sys.path.insert(0, str(Path(__file__).parent))
    import crumple
    return [crumple.Crumple(record) for record in SCENE['crumples']]


def main():
    # Blender embeds Python and may omit the project from sys.path.
    runpy.run_path(str(Path(__file__).with_name('gpu_binding.py')))['protect']()
    scene = configure()
    load_chrono()
    light_scene()
    world()
    surfaces = liquids() + crumples()
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.rotation_mode = 'QUATERNION'
    camera.data.sensor_fit = 'HORIZONTAL'
    scene.camera = camera
    scene.render.resolution_percentage = 100
    with np.load('poses.npz') as poses:          # the cameras were read with the bodies of each frame
        times, views, names = poses['times'], poses['cameras'], list(poses['camera_names'])
    if Path('spec.json').is_file():
        cameras = [c['name'] for c in json.loads(Path('spec.json').read_text())['cameras']]
    else:                                      # a script with no spec: every camera it recorded
        cameras = names
    if not len(times) or not cameras:
        raise ValueError('Blender rendering requires recorded poses and cameras')
    for name in cameras:
        directory = Path('cam') / name
        if directory.parent != Path('cam') or not directory.is_dir():
            raise ValueError(f'Invalid recorded camera directory: {name}')
        if any(directory.glob('*.png')):
            raise ValueError(f'Found native frames for {name}; use deferred capture for Blender')
    for index in range(len(times)):
        scene.frame_set(index)                 # the add-on places the bodies of this frame
        hide_lines()
        for surface in surfaces:
            surface.update(index)
        for name in cameras:
            directory = Path('cam') / name
            if index and (directory / '.pipeline_still_only').exists():
                continue
            row = views[index, names.index(name)]
            camera.location = row[:3]
            camera.rotation_quaternion = Quaternion(row[3:7]) @ CAMERA_BASIS
            camera.data.angle = row[7]
            scene.render.resolution_x, scene.render.resolution_y = map(int, row[8:])
            scene.render.filepath = str(directory.resolve() / f'frame_{index:05d}.png')
            bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()
