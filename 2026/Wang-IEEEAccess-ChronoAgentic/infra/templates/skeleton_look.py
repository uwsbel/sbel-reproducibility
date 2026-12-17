"""How the ball-on-a-table scene looks: surfaces, light and cameras.

Nothing here changes the motion. When only this file changes, the solved motion is
rendered again without solving.
"""
import pychrono as chrono
import pychrono.sensor as sens

import pipeline_runtime as rec

camera_fps = 30
image_size, fov = (1280, 720), 1.0   # fov: horizontal, radians


def surface(texture=None, color=None, roughness=0.6, tiles=1.0):
    """A visual material: a texture from Chrono's data or a colour, and how rough it is."""
    material = chrono.ChVisualMaterial()
    if texture:
        material.SetKdTexture(chrono.GetChronoDataPath() + texture)
        material.SetTextureScale(tiles, tiles)
    if color:
        material.SetDiffuseColor(chrono.ChColor(*color))
    material.SetRoughness(roughness)
    return material


def dress(system):
    """Give the built scene its look; return the function the loop calls once per step."""
    ground, wall, table, ball = (system.SearchBody(name) for name in ('ground', 'wall', 'table', 'ball'))
    rec.paint(ground, surface('sensor/textures/floor.png', roughness=0.4, tiles=6))
    rec.paint(wall, surface(color=(0.85, 0.83, 0.78), roughness=0.9))
    rec.paint(table, surface(color=(0.5, 0.33, 0.18), roughness=0.5))
    rec.paint(ball, surface('textures/redwhite.png', roughness=0.3))   # shows the spin

    # Chosen for this scene (a room): one lamp, so each object casts one shadow, and soft fill.
    manager = sens.ChSensorManager(system)
    manager.scene.AddPointLight(chrono.ChVector3f(-1.5, -2.5, 3.5), chrono.ChColor(1, 0.97, 0.92), 30)
    manager.scene.SetAmbientLight(chrono.ChVector3f(0.35, 0.35, 0.35))

    # One camera, fixed in the scene, framed on the ball's path from the front and a little
    # above, not on the whole room: the ball stays at least a tenth of the picture's height.
    path_box = (-0.9, -0.1, 0.7), (0.2, 0.1, 0.9)
    rec.camera(manager, ground, 'main', rec.view(*path_box, (0, -1, 0.35), fov=fov, size=image_size),
               fps=camera_fps, size=image_size, fov=fov)
    # Render after the physics check passes: the solve records poses, rendering follows.
    manager = rec.gate_manager(manager, system=system, fps=camera_fps, defer=True)

    return manager.Update
