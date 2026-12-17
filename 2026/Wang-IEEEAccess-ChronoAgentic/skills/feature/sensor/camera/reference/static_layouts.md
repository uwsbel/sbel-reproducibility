# Static and enclosed camera layouts

Read when the plan explicitly selects a cardinal `static_5` layout, or when walls
and ceilings affect its declared views. A static scene does not automatically gain
five cameras: preserve the approved camera rows and user-owned camera side.

## Declared cardinal coverage

A `static_5` layout means four cardinal directions plus a top-down view. Take eye,
target, up, FOV and resolution from the plan; use [camera construction](../SKILL.md)
with one manager per camera and matching lighting. Solve coverage from the actual
layout dimensions rather than copying example distances or room-size multipliers.
For indoor scenes the top-down row is the one-shot arrangement camera below,
not an additional permanent video camera.

## Walls and ceilings

Cardinal cameras outside an opaque room produce wall images. Keep the planned
eyes inside the shell or above the occluding walls through an explicitly open/
cutaway top; check the complete sightline to every scored subject. Interior views
from perpendicular walls can provide complementary coverage, but changing a
committed camera count or pose requires a plan amendment. Being inside the image
frustum is insufficient when a wall occludes the subject.

Every indoor plan needs exactly one near-nadir `top_down` first-frame still with an
explicit horizontal up vector. Put it below an opaque ceiling's inner face or use
the declared cutaway/open top. Its FOV/height must cover the whole floor rectangle
with a 5% edge margin. Implement the
[indoor bridge](../../../../baseline/code_style/reference/indoor_codegen.md), including
the dedicated manager, duplicated lighting, same first-frame barrier and no MP4.
