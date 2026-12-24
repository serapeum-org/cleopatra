# Render options (grouped parameters)

Glyph `plot()` / `animate()` calls take these typed objects in place of loose keyword arguments.
Each bundles a family of related options and exposes `to_options()`, which the glyph flattens into
its render settings — only the fields you set are applied, so a group never clobbers a glyph's own
defaults. (The `ArrayGlyph`-specific input objects — `RgbBands`, `PointOverlay`, `FrameLabel`,
`ProgressBar`, `Animation`, `PanelLabels`, `FacetLayout` — are documented on the [ArrayGlyph page](array-glyph.md).)

## ColorScaling

The colour-scale (norm) selector: `plot(color=ColorScaling.power(gamma=0.5))`,
`ColorScaling.log()`, `ColorScaling.sym_log(...)`, `ColorScaling.boundary(bounds=[...])`,
`ColorScaling.midpoint(at=0)`, `ColorScaling.equalize()` (`ArrayGlyph` only), `ColorScaling.linear()`.
`ArrayGlyph` also accepts a ready-made matplotlib norm: `plot(color=my_norm)`.

::: cleopatra.styling.scaling.ColorScaling
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Contour

Discrete colour levels and inline contour labels: `plot(contour=Contour(levels=6, labels=True))`. Also a
hatch encoding — a *pattern* per band for marking a region without spending the colour channel; `fill=False`
draws the hatching alone, the significance/uncertainty overlay form:
`plot(kind="contourf", contour=Contour(levels=[0.5, 1.5], hatches=["///"], fill=False, hatch_color="0.2"))`.

::: cleopatra.styling.params.Contour
    options:
      show_root_heading: true
      heading_level: 3

## CellValues

Per-cell value-text overlay (`ArrayGlyph`): `plot(cells=CellValues(show=True, size=10))`.

::: cleopatra.styling.params.CellValues
    options:
      show_root_heading: true
      heading_level: 3

## DataStyle

Named preset, relief shading, and per-call preset overrides:
`plot(data_style=DataStyle(style="topography", hillshade=True))`.

::: cleopatra.styling.params.DataStyle
    options:
      show_root_heading: true
      heading_level: 3

## Classify

Classed colour schemes on the scatter / vector / flow / polygon / hexbin glyphs, on
`MeshGlyph.plot_vector_field`, and on the raster `ArrayGlyph` (`plot` / `facet` / `animate`):
`plot(classify=Classify(scheme="quantiles", k=5))`.
`ArrayGlyph` bins its 2-D field into the same discrete classes with a stepped colorbar — a named
scheme, or explicit edges `Classify(scheme=[0, 10, 50, 100, 500])` — resolving the classes once over
the whole stack when faceting / animating. Its `scheme="categorical"` is rejected (a raster's cells
are a continuous field, not nominal labels).

::: cleopatra.styling.params.Classify
    options:
      show_root_heading: true
      heading_level: 3

## ColorBar

Colorbar placement, caption, and sizing: `plot(colorbar=ColorBar(location="bottom", label="mm/day"))`.
Pass `colorbar=True`/`False` for the simple cases.

::: cleopatra.styling.colorbar.ColorBar
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Composing onto one axes (`compose=`)

By default a glyph drawn onto an axes **replaces** whatever a glyph put there
before it. That is deliberate: a second glyph bound to an existing axes would
otherwise leave the first one's artists attached and driven by nothing, which is
what once froze an animation at its first frame.

Pass `compose=True` to draw *over* what is already there instead — the classic
scalar field with wind arrows on top:

```python
import matplotlib.pyplot as plt
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph
from cleopatra.glyphs.gridded.vector_glyph import VectorGlyph
from cleopatra.styling.colorbar import ColorBar

xx, yy = np.meshgrid(np.linspace(0, 10, 40), np.linspace(0, 10, 40))
u, v = np.cos(yy / 3), np.sin(xx / 3)

fig, ax = plt.subplots()
temperature = ArrayGlyph(xx + yy, extent=[0, 0, 10, 10], ax=ax)
temperature.plot(colorbar=ColorBar(label="500 hPa T [C]"))
VectorGlyph(xx, yy, u, v, ax=ax, thin=4).plot(kind="quiver", ax=ax, compose=True)
```

These glyphs accept it: `ArrayGlyph` (`plot` / `facet` / `animate`), `MeshGlyph` (`plot` / `animate` /
`plot_outline` / `plot_vector_field`), `VectorGlyph.plot`, `BarGlyph.plot`, `PieGlyph.plot`, and every
`HistogramGlyph` chart method.

A composing render clears only the artists it put there itself, so the host's
layers, colorbar, title, ticks and projection frame all survive. A glyph
replotting onto its own axes still replaces its own artists either way, so
nothing is orphaned.

The overlay also draws no colorbar of its own, since a second colorbar would
take its space from the host axes and re-lay it out on every overlay. Pass
`add_colorbar=True` (or a `colorbar=` spec) if the overlay should have one
anyway.

## Thinning a vector field (`thin=`)

`quiver` and `barbs` draw one arrow per grid point, which on a real grid is both
unreadable and slow — a 141x321 window is 45,261 arrows. `thin=n` draws every
nth point along each axis:

```python
VectorGlyph(xx, yy, u, v, thin=4).plot(kind="quiver")
```

`thin` is a construction-time option like `density` and `scale`, not a `plot()`
argument.

It applies to `quiver` and `barbs`. `streamplot` seeds its own lines and has no
per-point arrow to drop, so `thin` warns there — use `density=` instead.
