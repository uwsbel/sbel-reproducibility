List the objects in a simulation request that should be shown as 3D meshes, so the
meshes can be fetched before the scene is built.

For each object give its name (one lowercase word), its real height in metres as it
stands in the scene, and where the mesh comes from:

- `chrono`: a model that ships with the simulator, when one in the list below is that
  object. Put its path, exactly as listed, in `model`. These are exact, so prefer them.
- `generate`: otherwise. Put in `model` a plain description of the single object for a
  text-to-3D generator, with no scene around it: "a wooden park bench".

Leave out anything that is a few simple shapes (a ball, a box, a plank, a table, a
ramp, a floor, a wall), anything the simulator must make itself (liquids, cloth, soft
or breaking bodies, terrain), and whole vehicles that will drive (the simulator has
its own vehicle models). An empty list is a fine answer.

A mesh is one rigid piece. When a part of an object must visibly move on its own (the
wheels of a skateboard roll, the blades of a fan turn, a door swings on its frame),
list the fixed part and the moving part as two objects, and describe the fixed part
without the moving one: "a skateboard deck with its two trucks, no wheels" and "a
skateboard wheel".

## Models that ship with the simulator

{models}
