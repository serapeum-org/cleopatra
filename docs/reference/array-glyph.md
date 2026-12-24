# ArrayGlyph Class

The `ArrayGlyph` class visualizes 2-D and 3-D `numpy` arrays: static plots with
colorbars, cell-value labels and point overlays, faceted grids of subplots, and
animations exported to GIF / WebP / MP4 / MOV / AVI.

## Class Documentation

::: cleopatra.glyphs.gridded.array_glyph.ArrayGlyph
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## FacetGrid

`ArrayGlyph.facet(...)` returns a `FacetGrid` result object (it mirrors xarray's
`FacetGrid`): a shared `fig`, a 2-D `ndarray` of `axes`, the shared `cbar`, and
`name_dicts` (one `{dim: value}` per panel).

::: cleopatra.glyphs.gridded.array_glyph.FacetGrid
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Grouped input objects

`ArrayGlyph`'s `plot()` / `animate()` / `facet()` accept these typed objects (importable from
`cleopatra.glyphs.gridded.array_glyph`) in place of the loose keyword arguments they replaced:
`rgb_bands=RgbBands(...)` for RGB compositing, `points=PointOverlay(...)` for a point overlay,
`playback=Animation(...)` for the `animate` playback settings (frame `interval`, the
`frame_label=FrameLabel(...)` time label, `cell_value_text_colors`, the lazy `data_getter`, per-frame
`overlays`, `sub_frames`, and the `progress_bar`), and `FacetLayout(...)` for the `facet` grid, with
`labels=PanelLabels(...)` to title its panels by coordinate.

::: cleopatra.glyphs.gridded.array_glyph.RgbBands
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.PointOverlay
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.FrameLabel
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.ProgressBar
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.Animation
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.FrameOverlay
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.FacetLayout
    options:
      show_root_heading: true
      heading_level: 3

::: cleopatra.glyphs.gridded.array_glyph.PanelLabels
    options:
      show_root_heading: true
      heading_level: 3

## Feature overview

- **`plot(kind=...)`** — choose the renderer: `"auto"` (default — `pcolormesh` when
  `coords=` was given, otherwise `imshow`), `"imshow"`, `"pcolormesh"`, `"contour"`,
  `"contourf"`.
- **xarray-aligned colour kwargs** (still loose, on the constructor and `plot()`): `robust` (clip
  `vmin`/`vmax` to the 2nd/98th percentile), `center` (symmetrise around a value, auto
  `RdBu_r`), `extend` (colorbar arrows), `cbar_kwargs` (forwarded to `fig.colorbar`). Discrete
  colour bins / contour edges moved onto the `Contour` group object — pass
  `contour=Contour(levels=...)`.
- **`plot(classify=Classify(scheme=..., k=...))`** — colour the raster by discrete data classes
  (a choropleth for grids) with a stepped colorbar, using the same `Classify` object the
  scatter / vector / flow / polygon / hexbin glyphs take. Named schemes (`"quantiles"`,
  `"equal_interval"`, `"natural_breaks"`, `"boxplot"`, `"headtail_breaks"`, ... — see
  [`classify`](styles-glyph.md#classification-classify) for the full table) or explicit
  edges (`Classify(scheme=[0, 10, 50, 100, 500])`), numpy only. `facet` / `animate`
  take the same `classify=` and resolve the classes once over the whole stack so every panel /
  frame shares them. `scheme="categorical"` is rejected for a raster.
- **`ArrayGlyph(..., coords=(x, y))`** — plot curvilinear / non-uniform grids (1-D cell
  centres or 2-D meshgrids); with `kind="auto"` this routes to `pcolormesh`. Mutually
  exclusive with `extent`.
- **`ArrayGlyph.facet(FacetLayout(col=, row=, col_wrap=, labels=, figure_size=, axes=, extents=),
  *, kind=, colorbar=, color=, contour=, cells=, classify=, data_style=, compose=)`** — a grid of subplots
  from a 3-D `(N, H, W)` or 4-D `(N, M, H, W)` stack with one shared colour scale and colorbar.
  The grid layout (which dimension(s) to facet, wrapping, panel labels, per-panel extents, and
  the target figure/axes) is bundled into a `FacetLayout`; per-panel render options stay as
  `facet` keywords. Pass `labels=PanelLabels(col=..., row=...)` on the `FacetLayout` to title
  panels by coordinate value instead of the integer slice index, and `axes=` to draw the panels
  into axes you already created (see the `axes=` reference below).
- **`animate(..., playback=Animation(data_getter=callable))`** — the `Animation` object bundles
  the playback settings;
  `data_getter` supplies each frame lazily (e.g. a NetCDF time slab) instead of holding the whole
  stack in memory.
- **`Animation(overlays=[...], sub_frames=n, progress_bar=True)`** — draw your own artists on every
  frame through the `FrameOverlay` protocol (the [cyclone overlay](cyclone.md) is a ready-made one),
  hold each data frame for `n` rendered frames so overlays can move smoothly, and show a progress bar.
- **`plot(basemap=...)` / `animate(basemap=...)`** — draw relief, coastlines and borders in the same call:
  `True`, or a [`Basemap`](geo.md) for control.
- **`plot(full_bleed=True)`** — fill the whole figure with the map, with no ticks, spines or margin. Pair it
  with `add_colorbar=False`.
- **The colour scale is chosen via the `ColorScaling` group object** —
  `plot(color=ColorScaling.power(gamma=...))`, `ColorScaling.sym_log(...)`,
  `ColorScaling.log()`, `ColorScaling.midpoint(at=...)`,
  `ColorScaling.boundary(bounds=...)`, `ColorScaling.equalize()`, or a ready-made matplotlib norm (the loose
  `color_scale` keyword was removed and now raises).

!!! note "Changes from earlier versions"
    - `ArrayGlyph.plot()` returns `(fig, ax)`.
    - The cell-value count is exposed as `num_domain_cells` (previously `no_elem`, now removed).
    - `ArrayGlyph(arr)` on an all-NaN / fully-masked array raises `ValueError` instead of
      producing an unusable colour range.

## Examples

### Basic array plot

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph

array = np.random.default_rng(0).random((10, 10))
glyph = ArrayGlyph(array)
fig, ax = glyph.plot()
```

![Array Plot Example](../images/array_glyph/array-plot.png)

### Display cell values

```python
from cleopatra.styling.params import CellValues

fig, ax = glyph.plot(cells=CellValues(show=True))
```

![Display Cell Values Example](../images/array_glyph/display-cell-values.png)

### Display points

```python
from cleopatra.glyphs.gridded.array_glyph import PointOverlay

# [value, row, col] per point
points = np.array([[1, 2, 3], [2, 5, 7], [3, 8, 1]])
fig, ax = glyph.plot(points=PointOverlay(points))
```

![Display Points Example](../images/array_glyph/display-points.png)

### Render kinds and xarray-style colour kwargs

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph
from cleopatra.styling.params import Contour

data = np.linspace(-3.0, 8.0, 25).reshape(5, 5)

# filled contours, discretised into 6 levels, colorbar arrows on both ends
fig, ax = ArrayGlyph(data).plot(kind="contourf", contour=Contour(levels=6), extend="both")

# centre a diverging colormap on 0 (auto RdBu_r), clip outliers (robust)
fig, ax = ArrayGlyph(data).plot(center=0.0, robust=True)
```

### Classified raster (choropleth)

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph
from cleopatra.styling.params import Classify

field = np.arange(100.0).reshape(10, 10)

# five equal-count classes with a stepped colorbar
fig, ax = ArrayGlyph(field).plot(classify=Classify(scheme="quantiles", k=5))

# native Fisher-Jenks natural breaks (numpy only, no mapclassify)
fig, ax = ArrayGlyph(field).plot(classify=Classify(scheme="natural_breaks", k=7))

# explicit class edges (e.g. hazard bands), used verbatim
fig, ax = ArrayGlyph(field).plot(classify=Classify(scheme=[0, 10, 50, 100, 500]))
```

### Curvilinear coordinates (pcolormesh)

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph

arr = np.arange(12, dtype=float).reshape(3, 4)
x = np.linspace(0.0, 10.0, 4)   # 1-D cell centres (cols)
y = np.linspace(0.0, 5.0, 3)    # 1-D cell centres (rows)
fig, ax = ArrayGlyph(arr, coords=(x, y)).plot(kind="auto")  # -> pcolormesh
```

### Faceting a stack

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph, FacetLayout

stack = np.random.default_rng(0).random((6, 20, 20))
g = ArrayGlyph(stack).facet(FacetLayout(col="time", col_wrap=3), robust=True)
g.fig.savefig("facet.png")     # g.axes is a (2, 3) ndarray of Axes; g.cbar is shared
```

Draw into axes you already own by passing them on the `FacetLayout` (cleopatra keeps the
shared colour scale but won't resize or close your figure):

```python
import matplotlib.pyplot as plt
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph, FacetLayout

stack = np.random.default_rng(0).random((6, 20, 20))
fig, axs = plt.subplots(2, 3, figsize=(14, 7))
g = ArrayGlyph(stack).facet(FacetLayout(col="time", col_wrap=3, axes=axs))
assert g.fig is fig and g.axes[0, 0] is axs[0, 0]
```

### Animation

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph, Animation

time_series = np.stack([np.random.default_rng(i).random((10, 10)) for i in range(5)])
time_labels = ["t1", "t2", "t3", "t4", "t5"]

glyph = ArrayGlyph(time_series)
anim = glyph.animate(time=time_labels)
glyph.save_animation("animation.gif", fps=2)

# lazy frames: only frame i is materialised, on demand (playback bundles the settings)
template = np.empty((10, 10))                       # shape template only
glyph = ArrayGlyph(template)
glyph.animate(time=time_labels, playback=Animation(data_getter=lambda i: time_series[i]))
```
