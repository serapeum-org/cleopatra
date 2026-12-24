# Templates — One-Call Maps

`cleopatra.templates.publication_map` builds a finished map from a 2-D array in one call. It combines an
[`ArrayGlyph`](array-glyph.md), a [data-style preset](colors-glyph.md#data-style-presets) or a colormap, an optional
`"globe"` or `"flat"` projection preset, a title, and an optional shaded-relief backdrop.

## Usage

```python
import numpy as np
from cleopatra.templates import publication_map

field = np.random.default_rng(0).random((20, 30)) * 30
fig, ax = publication_map(field, style="temperature_2m", title="2 m temperature")
```

A projection needs the `cleopatra[tiles]` extra and the grid's `(lon, lat)` vectors:

```python
lon, lat = np.linspace(-60, 60, 30), np.linspace(-40, 40, 20)
fig, ax = publication_map(field, coords=(lon, lat), style="temperature_2m", projection="globe")
```

Extra keyword arguments go to `ArrayGlyph.plot`. When you need more control than that, use `ArrayGlyph` directly.

## Function Documentation

::: cleopatra.templates.publication_map
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3
