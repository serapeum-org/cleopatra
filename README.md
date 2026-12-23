# Cleopatra

[![PyPI version](https://badge.fury.io/py/cleopatra.svg)](https://badge.fury.io/py/cleopatra)
[![Python Versions](https://img.shields.io/pypi/pyversions/cleopatra.png)](https://pypi.org/project/cleopatra)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/cleopatra.svg)](https://anaconda.org/conda-forge/cleopatra)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![codecov](https://codecov.io/github/serapeum-org/cleopatra/branch/main/graph/badge.svg?token=gHxH7ljIC3)](https://codecov.io/github/serapeum-org/cleopatra)

[![Docs](https://img.shields.io/badge/docs-latest-blue)](https://serapeum-org.github.io/cleopatra/latest/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
![GitHub last commit](https://img.shields.io/github/last-commit/serapeum-org/cleopatra)
![GitHub Repo stars](https://img.shields.io/github/stars/serapeum-org/cleopatra?style=social)

**Cleopatra** is a matplotlib utility package for visualizing 2D/3D numpy arrays, unstructured meshes, point clouds,
vector fields, polygons, lines, categorical bar/pie charts, and statistical distributions. It targets scientific and
research users working with geospatial and raster data, providing a high-level API over matplotlib with sensible
defaults and rich customization.

For the package's boundaries — what belongs here and what does not — see [`SCOPE.md`](SCOPE.md).

## Package Layout

```mermaid
graph TD
    subgraph core["Core"]
        glyph["<b>glyph</b><br/>Glyph — base class<br/>figure/axes · color norms · classification<br/>colorbars · ticks · point overlays · animation"]
    end

    subgraph geomixin["Geo mixin"]
        geo["<b>geo</b><br/>GeoMixin — crs · add_tiles<br/>add_features · add_relief<br/>add_reference_map · add_labels"]
    end

    subgraph visualizers["Visualizers — subclass Glyph"]
        array_glyph["<b>array_glyph</b><br/>ArrayGlyph · FacetGrid<br/>2D/3D rasters, facets, animation"]
        mesh_glyph["<b>mesh_glyph</b><br/>MeshGlyph<br/>unstructured meshes"]
        scatter_glyph["<b>scatter_glyph</b><br/>ScatterGlyph<br/>point clouds"]
        vector_glyph["<b>vector_glyph</b><br/>VectorGlyph<br/>vector fields"]
        flow_glyph["<b>flow_glyph</b><br/>FlowGlyph<br/>flow paths"]
        line_glyph["<b>line_glyph</b><br/>LineGlyph<br/>line / bar / band"]
        polygon_glyph["<b>polygon_glyph</b><br/>PolygonGlyph<br/>polygon collections"]
        kde_glyph["<b>kde_glyph</b><br/>KDEGlyph<br/>2D kernel density"]
        hexbin_glyph["<b>hexbin_glyph</b><br/>HexbinGlyph<br/>hexagonal binning"]
    end

    subgraph standalone["Standalone stats / categorical"]
        histogram_glyph["<b>histogram_glyph</b><br/>HistogramGlyph<br/>histogram · boxplot · multiboxplot · stripes"]
        bar_glyph["<b>bar_glyph</b><br/>BarGlyph<br/>categorical bars · stacked / grouped"]
        pie_glyph["<b>pie_glyph</b><br/>PieGlyph<br/>categorical pie wedges"]
    end

    subgraph support["Supporting utilities"]
        styles["<b>styles</b><br/>Styles · Scale · ColorScale<br/>MidpointNormalize · classify · resolve_sizes · legends"]
        colors["<b>colors</b><br/>Colors · haze data styles<br/>hex/RGB · colormaps · alpha-scaled layers"]
        animation["<b>animation</b><br/>save_animation · to_gif/mp4 · embed_gif<br/>GIF/WebP/MP4/MOV/AVI · bundled ffmpeg"]
        projection["<b>projection</b><br/>apply_projection_frame<br/>orthographic globe presets"]
        config["<b>config</b><br/>Config — matplotlib backend helper"]
    end

    subgraph optional["Optional — cleopatra[tiles]"]
        tiles["<b>tiles</b><br/>add_tiles · fetch / stitch helpers<br/>XYZ web-tile basemaps"]
        reference["<b>reference</b><br/>add_features · add_relief<br/>Natural Earth · hypsometric relief"]
    end

    array_glyph & mesh_glyph & scatter_glyph & vector_glyph & flow_glyph & line_glyph & polygon_glyph & kde_glyph ==>|extends| glyph
    histogram_glyph & bar_glyph & pie_glyph ==>|extends| glyph
    array_glyph & mesh_glyph & scatter_glyph & vector_glyph & flow_glyph & polygon_glyph -.->|mixes in| geo
    geo -->|basemap tiles| tiles
    geo -->|coastlines · relief| reference
    glyph -->|color scales · classification| styles
    glyph -->|save / embed| animation
```

- `glyph` provides the shared `Glyph` base class (figure/axes lifecycle, colorbars, color norms, ticks, classification,
  animation).
- The user-facing visualizers all subclass `Glyph` and share its colour-mapping/colorbar pipeline — `array_glyph`
  (`ArrayGlyph`, `FacetGrid`), `mesh_glyph` (`MeshGlyph`), `scatter_glyph` (`ScatterGlyph`), `vector_glyph`
  (`VectorGlyph`), `flow_glyph` (`FlowGlyph`), `line_glyph` (`LineGlyph`), `polygon_glyph` (`PolygonGlyph`),
  `kde_glyph` (`KDEGlyph`), and `hexbin_glyph` (`HexbinGlyph`). The statistical / categorical charts —
  `histogram_glyph` (`HistogramGlyph`), `bar_glyph` (`BarGlyph`), and `pie_glyph` (`PieGlyph`) — stand alone (they
  subclass `Glyph` but do not mix in `GeoMixin`).
- `geo` provides `GeoMixin`, mixed into the seven geographic visualizers — `array_glyph`, `mesh_glyph`,
  `scatter_glyph`, `vector_glyph`, `flow_glyph`, `polygon_glyph`, and `hexbin_glyph` (not `line_glyph`, `kde_glyph`,
  or `histogram_glyph`) — adding a
  settable `crs` plus one-call basemap helpers on the glyph's own axes: `add_tiles`, `add_features`, `add_relief`,
  `add_reference_map`, and `add_labels`.
- `tiles` and `reference` are the optional (`cleopatra[tiles]`) basemap data sources `geo` wraps — `tiles`
  fetches/stitches XYZ web-tile mosaics, `reference` draws fixed public Natural Earth vector layers and a hypsometric
  relief raster.
- `colors`, `styles`, `animation`, `projection`, and `config` are supporting utilities (colour conversions plus
  composable "haze"-style data layers via `apply_data_style` and alpha-scaled image/mesh rendering; predefined
  styles, `MidpointNormalize`, `ColorScale`, value→size mapping, `classify` classification schemes and legend
  builders; glyph-independent animation save/embed helpers spanning GIF/WebP/MP4/MOV/AVI with a bundled-ffmpeg
  fallback; static projected map frames plus orthographic globe reprojection presets; and the matplotlib-backend
  helper).

## Main Features

### ArrayGlyph -- Raster / Array Visualization
- Plot 2D numpy arrays with automatic colorbar and customizable color scales (linear, power, symmetric log-norm,
  boundary-norm, midpoint).
- Display cell values and overlay point markers on the plot.
- Animate 3D single-band stacks or 4D RGB/RGBA true-colour stacks over time, and export to GIF, WebP, MP4, MOV, or
  AVI (bundled ffmpeg -- no separate install needed).
- Drop in a CAMS-style basemap (coastlines, borders, graticule) with a single `add_reference_map` call.

<p align="center">
  <img src="docs/images/array_glyph/array-plot.png" width="45%" alt="Array Plot" />
  <img src="docs/images/array_glyph/display-cell-values.png" width="45%" alt="Array with cell values" />
</p>

### MeshGlyph -- Unstructured Mesh Visualization
- Visualize UGRID-style unstructured mesh data using triangulation (`tripcolor`, `tricontourf`).
- Render wireframe outlines via `LineCollection`.
- Accepts raw numpy arrays of node coordinates and face-node connectivity.
- Animate time-varying mesh data.

<p align="center">
  <img src="docs/images/mesh_glyph/mesh-face-data.png" width="45%" alt="Face-centered mesh data" />
  <img src="docs/images/mesh_glyph/mesh-wireframe.png" width="45%" alt="Mesh wireframe" />
</p>

### HistogramGlyph -- Distribution Plots
- Create histograms for 1D and 2D datasets with customizable bins, colors, and transparency.
- Draw boxplots, multi-boxplots, and strip plots.

<p align="center">
  <img src="docs/images/histogram_glyph/one-histogram.png" width="45%" alt="Histogram" />
  <img src="docs/images/histogram_glyph/three-histogram.png" width="45%" alt="Multi-Histogram" />
</p>

### BarGlyph -- Categorical Bar Charts
- Draw one bar per category from a `(categories, values)` pair, coloured from the shared palette system.
- Pass a 2D `(n_categories, n_series)` block with `mode="stacked"` or `mode="grouped"` for multi-series charts, and
  `horizontal=True` for `barh`. (For a numeric bar of a single series, use `LineGlyph.bar`.)

### PieGlyph -- Categorical Pie Charts
- Draw one wedge per category, sized by each value's share of the total, with per-wedge percentage labels or a
  category legend. Negative or all-zero values are rejected.

### ScatterGlyph -- Point Clouds
- Plot 2D point clouds, colour-mapped by a per-point `values` array with a matching colorbar.
- Encode a second quantity through per-point marker `sizes` (with an optional size legend), so colour and size carry
  two variables at once.

<p align="center">
  <img src="docs/images/scatter_glyph/scatter-values.png" width="45%" alt="Value-coloured point cloud" />
  <img src="docs/images/scatter_glyph/scatter-color-size.png" width="45%" alt="Colour and size encoding" />
</p>

### VectorGlyph -- Vector Fields
- Render 2D `(u, v)` vector fields as arrows (`quiver`), wind barbs, or streamlines.
- Colour the artist by vector magnitude `hypot(u, v)` through the shared scalar-mapping pipeline.

<p align="center">
  <img src="docs/images/vector_glyph/quiver.png" width="45%" alt="Quiver arrows" />
  <img src="docs/images/vector_glyph/streamlines.png" width="45%" alt="Streamlines" />
</p>

### FlowGlyph -- Flow Paths
- Draw a sequence of polylines as a `LineCollection`, colour-mapped by a per-path `values` array.
- Scale per-path line widths by magnitude, with an optional width legend.

<p align="center">
  <img src="docs/images/flow_glyph/flow-paths.png" width="60%" alt="Colour- and width-encoded flow paths" />
</p>

### LineGlyph -- Line / Bar / Band Plots
- Line, bar, and `fill_between` (band) plots. `line` accepts 1D or 2D `y` (one series per column); `bar` takes a
  single 1D series.

<p align="center">
  <img src="docs/images/line_glyph/lines.png" width="45%" alt="Multi-series line plot" />
  <img src="docs/images/line_glyph/bars.png" width="45%" alt="Bar chart" />
</p>

### PolygonGlyph -- Polygon Collections
- Fill and colour-map collections of polygons by a per-polygon `values` array, or draw outlines only.

<p align="center">
  <img src="docs/images/polygon_glyph/polygons-filled.png" width="45%" alt="Polygons filled by value" />
  <img src="docs/images/polygon_glyph/polygons-outline.png" width="45%" alt="Polygon outlines" />
</p>

### KDEGlyph -- Kernel Density
- Estimate a 2D Gaussian kernel density of an `(x, y)` point cloud (NumPy only, no scipy) and draw it as filled or line
  density contours.

<p align="center">
  <img src="docs/images/kde_glyph/kde-filled.png" width="45%" alt="Filled KDE contours" />
  <img src="docs/images/kde_glyph/kde-lines.png" width="45%" alt="Line KDE contours" />
</p>

### HexbinGlyph -- Hexagonal Binning
- Bin an `(x, y)` point cloud onto a hexagonal lattice and colour each cell by a per-bin count (or the `reduce` of a
  per-point `values` array) -- the discrete counterpart of `KDEGlyph`.

### Geospatial basemaps -- GeoMixin
- `ArrayGlyph`, `MeshGlyph`, `ScatterGlyph`, `VectorGlyph`, `FlowGlyph`, `PolygonGlyph`, and `HexbinGlyph` mix in
  `GeoMixin`, adding a
  settable `crs` plus one-call basemap helpers on `glyph.ax`: `add_tiles` (XYZ web-tile mosaics), `add_features` /
  `add_relief` (Natural Earth coastlines, borders, states, land, ocean, rivers, lakes, urban areas, cities, and a
  hypsometric relief backdrop), a one-call `add_reference_map` preset (`"light"`, `"dark"`, or `"auto"`), and
  `add_labels` for city/point labels.
- `tiles` and the fixed-public-dataset `reference` layers require the `cleopatra[tiles]` extra.

<p align="center">
  <img src="docs/images/reference/geo-scatter.png" width="45%" alt="ScatterGlyph with a coastline basemap" />
  <img src="docs/images/reference/world.png" width="45%" alt="Relief backdrop with coastlines and borders" />
</p>

### Composable data styles & globe projections
- `colors.apply_data_style` renders one or more layers with a named preset (currently `"haze"`, an aerosol /
  organic-matter / dust look) -- per-pixel opacity tied to value via `alpha_scaled_image` / `alpha_scaled_mesh`, plus a
  swatch legend, in one call.
- `projection.apply_projection_style` reprojects `(lon, lat, data)` onto an orthographic "globe" view (or leaves it
  flat) via named presets, pairing with `apply_data_style` to build CAMS-style globe animations in a few lines.
  The orthographic helpers require the `cleopatra[tiles]` extra (`pyproj`).

### Colors -- Color Utilities
- Convert between hex, RGB (0-255), and normalized RGB (0-1) formats.
- Extract color ramps from images and create custom matplotlib colormaps.
- Ready-made "haze" colormaps and alpha-scaled rendering helpers for the composable data styles above.

### Styling with grouped options
- Every glyph's `plot()` / `animate()` takes small, discoverable **typed objects** instead of a long list of loose
  keyword arguments: `color=ColorScaling(...)`, `contour=Contour(levels=...)`, `cells=CellValues(...)`,
  `classify=Classify(...)`, `data_style=DataStyle(style=..., hillshade=...)`, and `colorbar=ColorBar(...)`.
- `ArrayGlyph` adds `points=PointOverlay(...)`, `frame_label=FrameLabel(...)`, `facet(labels=PanelLabels(...))`, and
  `ArrayGlyph(array, rgb_bands=RgbBands([r, g, b], surface_reflectance=..., percentile=...))` for RGB composites.
- Migrating from the old loose-keyword API (e.g. `rgb=`, `cutoff=`, `col_coords=`, `text_colors=`)? See the
  [migration guide](https://serapeum-org.github.io/cleopatra/latest/migration/).

## Installation

### pip

```bash
pip install cleopatra

# with the optional web-tile basemap support (the add_tiles glyph method)
pip install "cleopatra[tiles]"
```

### conda

```bash
conda install -c conda-forge cleopatra

# with the optional web-tile basemap support
conda install -c conda-forge cleopatra-tiles
```

The conda packages are built from the
[cleopatra-feedstock](https://github.com/conda-forge/cleopatra-feedstock)
(the `cleopatra-tiles` output bundles `pillow`, `pyproj`, and `xyzservices`).

### From source (latest development version)

```bash
pip install git+https://github.com/serapeum-org/cleopatra
```

## Quick Start

### Plot a 2D array

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph

arr = np.random.rand(10, 10)
glyph = ArrayGlyph(arr)
fig, ax = glyph.plot(title="Random Array")
```

### Create a histogram

```python
import numpy as np
from cleopatra.glyphs.stats.histogram_glyph import HistogramGlyph

data = np.random.normal(0, 1, 1000)
stat = HistogramGlyph(data)
fig, ax = stat.histogram(bins=30)
```

### Plot an unstructured mesh

```python
import numpy as np
from cleopatra.glyphs.gridded.mesh_glyph import MeshGlyph

node_x = np.array([0.0, 1.0, 0.5, 1.5])
node_y = np.array([0.0, 0.0, 1.0, 1.0])
face_nodes = np.array([[0, 1, 2], [1, 3, 2]])
face_data = np.array([10.0, 20.0])

mg = MeshGlyph(node_x, node_y, face_nodes)
fig, ax = mg.plot(face_data, location="face", title="Mesh Data")
```

### Plot a value-coloured point cloud

```python
import numpy as np
from cleopatra.glyphs.primitives.scatter_glyph import ScatterGlyph

x = np.random.rand(100)
y = np.random.rand(100)
values = np.random.rand(100)
sg = ScatterGlyph(x, y, values=values)
fig, ax, sc = sg.plot(title="Scatter")
```

### Plot a vector field

```python
import numpy as np
from cleopatra.glyphs.gridded.vector_glyph import VectorGlyph

x, y = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
u, v = np.cos(x), np.sin(y)
vg = VectorGlyph(x, y, u, v)
fig, ax, artist = vg.plot(kind="quiver", title="Vector Field")
```

### Add a basemap to an array plot

```python
import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph

field = np.random.rand(80, 120)
glyph = ArrayGlyph(field, extent=[-100, 15, -40, 55])  # west, south, east, north
glyph.plot(cmap="turbo", cbar_label="anomaly")
glyph.add_reference_map("light")  # coastlines, borders, and a lon/lat graticule
```

## Requirements

- Python >= 3.11
- numpy >= 2.0.0
- matplotlib >= 3.9

Ships with a bundled ffmpeg binary (via `imageio-ffmpeg`), so `save_animation` can export MP4/MOV/AVI without a
separate system install. Geospatial basemaps and globe-projection presets (`GeoMixin`, `cleopatra.basemap.tiles`,
`cleopatra.basemap.reference`, and the orthographic helpers in `cleopatra.basemap.projection`) need the `cleopatra[tiles]` extra.

## Documentation

Full documentation is available at [serapeum-org.github.io/cleopatra](https://serapeum-org.github.io/cleopatra/latest/).
Upgrading across a breaking release? See the
[migration guide](https://serapeum-org.github.io/cleopatra/latest/migration/).

## License

Cleopatra is licensed under the [GNU General Public License v3](https://www.gnu.org/licenses/gpl-3.0).
