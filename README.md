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
        geo["<b>geo</b><br/>GeoMixin — crs · add_tiles<br/>add_features · add_relief<br/>add_reference_map · add_labels<br/>add_scale_bar · add_north_arrow"]
    end

    subgraph visualizers["Visualizers — subclass Glyph"]
        array_glyph["<b>array_glyph</b><br/>ArrayGlyph · FacetGrid<br/>2D/3D rasters, facets, animation"]
        mesh_glyph["<b>mesh_glyph</b><br/>MeshGlyph<br/>unstructured meshes"]
        scatter_glyph["<b>scatter_glyph</b><br/>ScatterGlyph<br/>point clouds"]
        vector_glyph["<b>vector_glyph</b><br/>VectorGlyph<br/>vector fields"]
        flow_glyph["<b>flow_glyph</b><br/>FlowGlyph<br/>flow paths"]
        line_glyph["<b>line_glyph</b><br/>LineGlyph<br/>line · bar · band · errorbar<br/>step · stairs · stackplot"]
        polygon_glyph["<b>polygon_glyph</b><br/>PolygonGlyph<br/>polygon collections"]
        kde_glyph["<b>kde_glyph</b><br/>KDEGlyph<br/>2D kernel density"]
        hexbin_glyph["<b>hexbin_glyph</b><br/>HexbinGlyph<br/>hexagonal binning"]
    end

    subgraph categorical["Distribution / categorical charts — subclass Glyph"]
        bar_glyph["<b>bar_glyph</b><br/>BarGlyph<br/>categorical bars · stacked / grouped"]
        pie_glyph["<b>pie_glyph</b><br/>PieGlyph<br/>categorical pie wedges"]
        violin_glyph["<b>violin_glyph</b><br/>ViolinGlyph<br/>violin plots"]
    end

    subgraph standalone["Standalone — do not subclass Glyph"]
        histogram_glyph["<b>histogram_glyph</b><br/>HistogramGlyph<br/>histogram · boxplot · multiboxplot · stripes"]
        globe_glyph["<b>textured_globe_glyph</b><br/>TexturedGlobeGlyph<br/>3-D textured globe"]
    end

    subgraph composers["Composers / overlays"]
        templates["<b>templates</b><br/>publication_map<br/>one-call styled map"]
        cyclone["<b>cyclone</b><br/>CycloneOverlay<br/>storm tracks on an animation"]
    end

    subgraph support["Supporting utilities"]
        styles["<b>styles · scaling · params · colorbar</b><br/>ColorScaling · Contour · Classify · DataStyle · ColorBar<br/>classify · resolve_sizes · legends"]
        colors["<b>colors · palettes · perceptual</b><br/>Colors · DATA_STYLES presets · palette registry<br/>hex/RGB · colormaps · alpha-scaled layers"]
        furniture["<b>furniture · graticule · watermark</b><br/>scale bar · north arrow · lon/lat ticks<br/>logo and brand text"]
        animation["<b>animation</b><br/>save_animation · to_gif/mp4 · embed_gif<br/>GIF/WebP/MP4/MOV/AVI · bundled ffmpeg"]
        projection["<b>projection</b><br/>apply_projection_frame<br/>orthographic globe presets"]
        solar["<b>solar</b><br/>day/night terminator · Tissot circles"]
        config["<b>config</b><br/>Config — backend helper · cache directory"]
    end

    subgraph basemaps["Basemap data sources"]
        tiles["<b>tiles · ogc</b> — needs cleopatra[tiles]<br/>stitch_basemap · WMSProvider · WMTSProvider<br/>XYZ / WMS / WMTS basemaps"]
        reference["<b>reference</b><br/>add_features · add_relief<br/>Natural Earth · hypsometric relief"]
    end

    array_glyph & mesh_glyph & scatter_glyph & vector_glyph & flow_glyph & line_glyph & polygon_glyph & kde_glyph & hexbin_glyph ==>|extends| glyph
    bar_glyph & pie_glyph & violin_glyph ==>|extends| glyph
    array_glyph & mesh_glyph & scatter_glyph & vector_glyph & flow_glyph & polygon_glyph & hexbin_glyph -.->|mixes in| geo
    templates -->|builds| array_glyph
    cyclone -.->|drawn by animate| array_glyph
    geo -->|basemap tiles| tiles
    geo -->|coastlines · relief| reference
    glyph -->|color scales · classification| styles
    glyph -->|save / embed| animation
```

- `glyph` provides the shared `Glyph` base class (figure/axes lifecycle, colorbars, color norms, ticks, classification,
  animation).
- The user-facing visualizers subclass `Glyph` and share its figure/axes handling and colour-mapping / colorbar
  pipeline: `array_glyph` (`ArrayGlyph`, `FacetGrid`), `mesh_glyph` (`MeshGlyph`), `scatter_glyph`
  (`ScatterGlyph`), `vector_glyph` (`VectorGlyph`), `flow_glyph` (`FlowGlyph`), `line_glyph` (`LineGlyph`),
  `polygon_glyph` (`PolygonGlyph`), `kde_glyph` (`KDEGlyph`), and `hexbin_glyph` (`HexbinGlyph`). So do the
  distribution / categorical charts `bar_glyph` (`BarGlyph`), `pie_glyph` (`PieGlyph`), and `violin_glyph`
  (`ViolinGlyph`).
- Two classes stand alone and do **not** subclass `Glyph`: `histogram_glyph` (`HistogramGlyph`) and
  `textured_globe_glyph` (`TexturedGlobeGlyph`, the one 3-D glyph).
- `geo` provides `GeoMixin`, mixed into the seven geographic visualizers — `array_glyph`, `mesh_glyph`,
  `scatter_glyph`, `vector_glyph`, `flow_glyph`, `polygon_glyph`, and `hexbin_glyph`. It adds a settable `crs` plus
  one-call helpers on the glyph's own axes: `add_tiles`, `add_features`, `add_relief`, `add_reference_map`,
  `add_labels`, `add_scale_bar`, and `add_north_arrow`.
- `tiles`, `ogc`, and `reference` are the basemap data sources `geo` wraps. `tiles` fetches and stitches XYZ web-tile
  mosaics and `ogc` serves WMS / WMTS through the same path (both need the `cleopatra[tiles]` extra); `reference`
  draws fixed public Natural Earth vector layers and a hypsometric relief raster, and needs the extra only to
  reproject them.
- `styling` holds the shared look: the grouped option objects (`ColorScaling`, `Contour`, `CellValues`, `Classify`,
  `DataStyle`, `ColorBar`), classification schemes, value→size mapping and legend builders, colour conversion and
  the `DATA_STYLES` presets, the palette registry and perceptual colormap tools, and the map furniture, graticule
  and watermark helpers.
- `animation`, `projection`, `solar`, `templates`, and `config` cover animation save/embed (GIF/WebP/MP4/MOV/AVI with a
  bundled ffmpeg), projected map frames and globe presets, the day/night terminator, the one-call `publication_map`,
  and the backend / cache-directory settings.

## Main Features

### ArrayGlyph -- Raster / Array Visualization
- Plot 2D numpy arrays with automatic colorbar and customizable color scales (linear, power, log, symmetric log,
  boundary, midpoint, histogram-equalized), or bin them into discrete classes with `Classify`.
- Render as an image, `pcolormesh`, or line / filled contours, and lay out a stack as a grid of subplots with
  `facet(FacetLayout(...))`.
- Display cell values and overlay point markers on the plot.
- Animate 3D single-band stacks or 4D RGB/RGBA true-colour stacks over time, and export to GIF, WebP, MP4, MOV, or
  AVI (bundled ffmpeg -- no separate install needed).
- Drop in a CAMS-style basemap (coastlines, borders, graticule) with a single `add_reference_map` call.
- Draw a tropical-cyclone track, or any overlay of your own, on every frame of an animation.

<p align="center">
  <img src="docs/images/array_glyph/array-plot.png" width="45%" alt="Array Plot" />
  <img src="docs/images/array_glyph/display-cell-values.png" width="45%" alt="Array with cell values" />
</p>

### MeshGlyph -- Unstructured Mesh Visualization
- Visualize UGRID-style unstructured mesh data using triangulation (`tripcolor`, `tricontourf`).
- Render wireframe outlines via `LineCollection`.
- Accepts raw numpy arrays of node coordinates and face-node connectivity.
- Draw a vector field on the mesh as arrows or wind barbs with `plot_vector_field`.
- Animate time-varying mesh data.

<p align="center">
  <img src="docs/images/mesh_glyph/mesh-face-data.png" width="45%" alt="Face-centered mesh data" />
  <img src="docs/images/mesh_glyph/mesh-wireframe.png" width="45%" alt="Mesh wireframe" />
</p>

### HistogramGlyph -- Distribution Plots
- Create histograms for 1D and 2D datasets with customizable bins, colors, and transparency.
- Draw boxplots, boxplots at explicit positions (`multiboxplot`), and warming stripes.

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

### ViolinGlyph -- Violin Plots
- Draw one violin per dataset, from a 1D array, the columns of a 2D array, or a list of arrays of different lengths,
  with optional mean, median, and extrema markers.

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

### LineGlyph -- Line, Bar, Band, Step, and Area Plots
- `line`, `step`, `fill_between` (band), and `stackplot` accept 1D or 2D `y` (one series per column); `bar`, `errorbar`,
  and `stairs` take a single 1D series.
- `glow=True` adds a soft neon halo beneath the lines.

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
  `GeoMixin`, adding a settable `crs` plus one-call basemap helpers on `glyph.ax`: `add_tiles` (XYZ web-tile mosaics, or
  a WMS / WMTS service through `WMSProvider` / `WMTSProvider`), `add_features` / `add_relief` (Natural Earth coastlines,
  borders, states, land, ocean, rivers, lakes, urban areas, cities, and a hypsometric relief backdrop), a one-call
  `add_reference_map` preset (`"light"`, `"dark"`, or `"auto"`), `add_labels` for city/point labels, and `add_scale_bar`
  / `add_north_arrow`.
- Web tiles and any reprojection (`crs=`) need the `cleopatra[tiles]` extra. Reference layers and relief on a lon/lat
  axes do not.

<p align="center">
  <img src="docs/images/reference/geo-scatter.png" width="45%" alt="ScatterGlyph with a coastline basemap" />
  <img src="docs/images/reference/world.png" width="45%" alt="Relief backdrop with coastlines and borders" />
</p>

### Composable data styles & globe projections
- About 200 named presets in `DATA_STYLES` (temperature, precipitation, wind, ocean, air quality, radar, satellite,
  topography, scientific colormaps, ...) set the colormap, value limits, and legend: pass
  `data_style=DataStyle(style="temperature_2m")` to a glyph, or call `colors.apply_data_style` on any axes.
- Multi-layer presets such as `"haze"` (organic matter + dust) tie per-pixel opacity to the value, so layers blend.
- `templates.publication_map` combines a preset, a projection, a title, and an optional relief backdrop in one call.
- `projection.apply_projection_style` reprojects `(lon, lat, data)` onto an orthographic "globe" view (or leaves it
  flat) via named presets, pairing with `apply_data_style` to build CAMS-style globe animations in a few lines.
  The orthographic helpers require the `cleopatra[tiles]` extra (`pyproj`).
- `TexturedGlobeGlyph` drapes a lon/lat texture over a tilted 3-D sphere, with optional sunlight, and can spin it.
- `basemap.solar` shades the night side of a flat map (`add_nightshade`) and draws Tissot circles (`add_tissot`).

### Map furniture and branding
- `add_scale_bar` (with metric, imperial, or astronomical units), `add_north_arrow`, and `LonLatFormatter` for
  `40.5°N`-style tick labels.
- `histogram_colorbar` draws the distribution of the values beside the colorbar.
- `glyph.stamp_mark` and `glyph.stamp_watermark` put a logo or brand text on the finished figure.

### Colors -- Color Utilities
- Convert between hex, RGB (0-255), and normalized RGB (0-1) formats.
- Extract color ramps from images and create custom matplotlib colormaps.
- A registry of named palettes, plus tools to build perceptually even sequential, diverging, and categorical ones.
- Use cmocean, cmasher, and other namespaced colormaps by name (`cmap="cmocean:thermal"`) with the
  `cleopatra[science-colors]` extra.

### Styling with grouped options
- The colour-mapped glyphs' `plot()` / `animate()` take small, discoverable **typed objects** instead of a long list of
  loose keyword arguments. Each glyph accepts the ones that apply to it: `color=ColorScaling(...)`,
  `contour=Contour(levels=...)`, `cells=CellValues(...)`, `classify=Classify(...)`, `data_style=DataStyle(style=...,
  hillshade=...)`, and `colorbar=ColorBar(...)`.
- `ArrayGlyph` adds `points=PointOverlay(...)`, `animate(playback=Animation(frame_label=FrameLabel(...)))`,
  `facet(FacetLayout(labels=PanelLabels(...)))`, and
  `ArrayGlyph(array, rgb_bands=RgbBands([r, g, b], surface_reflectance=..., percentile=...))` for RGB composites.
- Migrating from the old loose-keyword API (e.g. `rgb=`, `cutoff=`, `col_coords=`, `text_colors=`)? See the
  [migration guide](https://serapeum-org.github.io/cleopatra/latest/migration/).

## Installation

### pip

```bash
pip install cleopatra

# with web-tile basemaps, reprojection, and globe projections
pip install "cleopatra[tiles]"

# with namespaced scientific colormaps such as "cmocean:thermal"
pip install "cleopatra[science-colors]"
```

### conda

```bash
conda install -c conda-forge cleopatra

# with the optional web-tile basemap support
conda install -c conda-forge cleopatra-tiles
```

The conda packages are built from the
[cleopatra-feedstock](https://github.com/conda-forge/cleopatra-feedstock)
(the `cleopatra-tiles` output adds the `tiles` extra).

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
fig, ax, hist = stat.histogram(bins=30)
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
- matplotlib >= 3.11
- pillow >= 13.0.0
- imageio-ffmpeg >= 0.6.0
- hpc-utils >= 0.1.4

Ships with a bundled ffmpeg binary (via `imageio-ffmpeg`), so `save_animation` can export MP4/MOV/AVI without a
separate system install. Web-tile basemaps (`add_tiles`), reprojection with `crs=`, and the globe presets in
`cleopatra.basemap.projection` need the `cleopatra[tiles]` extra (`pyproj` and `xyzservices`).

## Documentation

Full documentation is available at [serapeum-org.github.io/cleopatra](https://serapeum-org.github.io/cleopatra/latest/).
Upgrading across a breaking release? See the
[migration guide](https://serapeum-org.github.io/cleopatra/latest/migration/).

## License

Cleopatra is licensed under the [GNU General Public License v3](https://www.gnu.org/licenses/gpl-3.0).
