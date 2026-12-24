# Shading & Compositing

Array-level helpers behind the glyphs' relief shading and transparency. Most users never call them: pass
`data_style=DataStyle(hillshade=True)` to `ArrayGlyph`, `MeshGlyph`, or `KDEGlyph` instead (see
[Render options](render-options.md#datastyle)). They are useful when you need the shaded or blended array itself.

## Hillshade

`shade_grid` colours a 2-D elevation array and blends terrain lighting into it; `shade_rgb` lights an image that is
already coloured; `shade_faces` does the same for the triangles of a mesh. The settings, such as `azimuth`,
`altitude`, and `vert_exag`, are the ones `DataStyle(hillshade={...})` accepts.

```python
import numpy as np
from cleopatra.glyphs.base.hillshade import shade_grid

y, x = np.mgrid[-3:3:80j, -3:3:80j]
elevation = np.exp(-(x**2 + y**2)) * 1000
rgba = shade_grid(elevation, "terrain", azimuth=315, altitude=45, vert_exag=0.01)
```

::: cleopatra.glyphs.base.hillshade
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Alpha compositing

`alpha_over` stacks one semi-transparent image over another. Arrays are `(H, W, C)`.

::: cleopatra.glyphs.base.compositing.alpha_over
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3
