# Cyclone Overlay — Storm Tracks on an Animation

The `cleopatra.glyphs.gridded.cyclone` module draws tropical-cyclone tracks on top of an
[`ArrayGlyph`](array-glyph.md) animation. `CycloneOverlay` is a ready-made `FrameOverlay`, so it goes into
`Animation(overlays=[...])`. On each frame it draws, for every storm:

- the track so far, coloured by storm category;
- a glow around the eye that grows with wind speed;
- the 34 / 50 / 64 kt wind radii, when the track has them;
- a ring rippling out from the eye, twice as fast while the storm intensifies rapidly;
- a tag with the name, category, and wind speed.

Each effect has its own `show_*` switch. Fetching track data is out of scope: pass it in memory, as a `dict` of arrays
or a `pandas.DataFrame` (pandas is not required).

## Usage

The track's `lon` / `lat` are drawn in the axes' data coordinates, so give the `ArrayGlyph` an `extent` in the same
units. The track has one row per animation frame:

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import Animation, ArrayGlyph
from cleopatra.glyphs.gridded.cyclone import CycloneOverlay, add_intensity_key

frames = np.random.default_rng(0).random((3, 20, 30))
track = {
    "lon": np.array([-120.0, -121.0, -122.0]),
    "lat": np.array([15.0, 16.0, 17.0]),
    "vmax_kt": np.array([35.0, 70.0, 100.0]),   # maximum wind speed, knots
    "time": np.array([0.0, 12.0, 24.0]),        # hours
}

glyph = ArrayGlyph(frames, extent=[-130, 10, -110, 25])  # west, south, east, north
anim = glyph.animate(
    time=["00 h", "12 h", "24 h"],
    playback=Animation(overlays=[CycloneOverlay({"Marie": track})], sub_frames=4),
)
add_intensity_key(glyph.ax)  # legend for the category colours
```

`sub_frames=4` renders each data frame four times, which is what lets the glow and the ripple move smoothly.

## Module Documentation

::: cleopatra.glyphs.gridded.cyclone
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3
