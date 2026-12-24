# Cleopatra - Matplotlib utility package

[![PyPI version](https://img.shields.io/pypi/v/cleopatra)](https://pypi.org/project/cleopatra/)
[![conda-forge version](https://img.shields.io/conda/v/conda-forge/cleopatra?label=conda-forge)](https://anaconda.org/conda-forge/cleopatra)
[![Python versions](https://img.shields.io/pypi/pyversions/cleopatra)](https://pypi.org/project/cleopatra/)
[![GitHub forks](https://img.shields.io/github/forks/serapeum-org/cleopatra?style=social)](https://github.com/serapeum-org/cleopatra/fork)
[![Conda Downloads](https://anaconda.org/conda-forge/cleopatra/badges/downloads.svg)](https://anaconda.org/conda-forge/cleopatra)
[![Platforms](https://anaconda.org/conda-forge/cleopatra/badges/platforms.svg)](https://anaconda.org/conda-forge/cleopatra)
[![Total Downloads](https://static.pepy.tech/personalized-badge/cleopatra?period=total&units=international_system&left_color=grey&right_color=blue&left_text=Downloads)](https://pepy.tech/project/cleopatra)
[![Monthly Downloads](https://static.pepy.tech/personalized-badge/cleopatra?period=month&units=international_system&left_color=grey&right_color=blue&left_text=Downloads)](https://pepy.tech/project/cleopatra)
[![Weekly Downloads](https://static.pepy.tech/personalized-badge/cleopatra?period=week&units=international_system&left_color=grey&right_color=blue&left_text=Downloads)](https://pepy.tech/project/cleopatra)

**cleopatra** is a Python package providing a fast and flexible way to visualize data using matplotlib.
It provides a high-level API over matplotlib for 2-D/3-D `numpy` arrays, unstructured meshes, point clouds,
vector fields, polygons, lines, categorical bar/pie charts, and statistical distributions — plotting, animating,
and displaying data with sensible scientific defaults.

For the package's boundaries — what belongs here and what does not — see the [Scope](scope.md) page.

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

- `glyph` provides the shared `Glyph` base class (figure/axes lifecycle, colorbars, color norms, ticks,
  classification, animation).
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

### `ArrayGlyph` — raster / array visualization

- Plot 2-D and 3-D `numpy` arrays with automatic colorbars and selectable colour scales
  (`linear`, `power`, `sym-lognorm`, `lognorm`, `boundary-norm`, `midpoint`, `equalize`), rendered via `imshow`,
  `pcolormesh`, `contour`, or `contourf` (`plot(kind=...)`) — or pass your own matplotlib norm directly with
  `plot(norm=my_norm)` (equivalently `plot(color=my_norm)`) for any scale the built-ins don't cover.
- xarray-aligned colour options (still loose): `robust`, `center`, `extend`, `cbar_kwargs`
  (discrete `levels` moved onto `contour=Contour(levels=...)`).
- Curvilinear / non-uniform grids with `coords=(x, y)`; faceted grids of subplots with
  `facet(FacetLayout(col=, row=, col_wrap=, extents=))` → `FacetGrid`.
- Discrete classes with a stepped colorbar through `classify=Classify(...)`.
- Animate 3-D single-band stacks or 4-D RGB/RGBA true-colour stacks over time (with an optional lazy
  `data_getter` for streaming frames) and export to GIF / WebP / MP4 / MOV / AVI (bundled ffmpeg, no separate
  install).
- Overlay point markers and per-cell value labels, or draw a [cyclone track](reference/cyclone.md) (or your own
  `FrameOverlay`) on every animation frame.
- Drop in a CAMS-style basemap (coastlines, borders, graticule) with a single `add_reference_map` call.

See the [ArrayGlyph reference](reference/array-glyph.md).

### `MeshGlyph` — unstructured mesh visualization

- Visualise UGRID-style unstructured meshes with `tripcolor` / `tricontourf` and wireframe outlines, draw vector
  fields on the mesh, and animate time-varying mesh data.

See the [MeshGlyph reference](reference/mesh-glyph.md).

### `HistogramGlyph` — distribution plots

- 1-D and 2-D histograms with customizable bins, colours, and transparency.
- Boxplots, boxplots at explicit positions (`multiboxplot`), and warming stripes.

See the [HistogramGlyph reference](reference/histogram-glyph.md).

### `BarGlyph` — categorical bar charts

- One bar per category from a `(categories, values)` pair, coloured from the shared palette system.
- 2-D `(n_categories, n_series)` values with `mode="stacked"`/`"grouped"` for multi-series charts, and
  `horizontal=True` for `barh`. (For a numeric single-series bar, use `LineGlyph.bar`.)

See the [BarGlyph reference](reference/bar-glyph.md).

### `PieGlyph` — categorical pie charts

- One wedge per category, sized by each value's share of the total, with per-wedge percentage labels or a
  category legend. Negative or all-zero values are rejected.

See the [PieGlyph reference](reference/pie-glyph.md).

### `ViolinGlyph` — violin plots

- One violin per dataset, from a 1-D array, the columns of a 2-D array, or a list of arrays of different lengths, with
  optional mean, median, and extrema markers.

See the [ViolinGlyph reference](reference/violin-glyph.md).

### `ScatterGlyph` — point clouds

- 2-D point clouds colour-mapped by a per-point `values` array, with an independent per-point
  `sizes` encoding (and optional size legend) so colour and size carry two variables at once.

See the [ScatterGlyph reference](reference/scatter-glyph.md).

### `VectorGlyph` — vector fields

- 2-D `(u, v)` fields as arrows (`quiver`), wind barbs, or streamlines, coloured by magnitude.

See the [VectorGlyph reference](reference/vector-glyph.md).

### `FlowGlyph` — flow paths

- A sequence of polylines as a `LineCollection`, colour-mapped by value and width-scaled by magnitude.

See the [FlowGlyph reference](reference/flow-glyph.md).

### `LineGlyph` — line, bar, band, step, and area plots

- `line`, `step`, `fill_between` (band), and `stackplot` accept 1-D or 2-D `y` (one series per column); `bar`,
  `errorbar`, and `stairs` take a single 1-D series.
- `glow=True` adds a soft neon halo beneath the lines.

See the [LineGlyph reference](reference/line-glyph.md).

### `PolygonGlyph` — polygon collections

- Value-coloured or outline-only collections of polygons (`PolyCollection`).

See the [PolygonGlyph reference](reference/polygon-glyph.md).

### `KDEGlyph` — kernel density

- 2-D Gaussian kernel-density contours (filled or line), NumPy only — no scipy.

See the [KDEGlyph reference](reference/kde-glyph.md).

### `HexbinGlyph` — hexagonal binning

- Bin an `(x, y)` cloud onto a hexagonal lattice, coloured by a per-bin count (or the `reduce` of a per-point
  `values` array) — the discrete counterpart of `KDEGlyph`.

See the [HexbinGlyph reference](reference/hexbin-glyph.md).

### Geospatial basemaps — `GeoMixin`

- `ArrayGlyph`, `MeshGlyph`, `ScatterGlyph`, `VectorGlyph`, `FlowGlyph`, `PolygonGlyph`, and `HexbinGlyph` mix in
  `GeoMixin`, adding a settable `crs` plus one-call basemap helpers on `glyph.ax`: `add_tiles` (XYZ web-tile mosaics,
  or a WMS / WMTS service through the [OGC providers](reference/ogc.md)),
  `add_features` / `add_relief` (Natural Earth coastlines, borders, states, land, ocean, rivers, lakes, urban
  areas, cities, and a hypsometric relief backdrop), a one-call `add_reference_map` preset (`"light"`, `"dark"`, or
  `"auto"`), `add_labels` for city/point labels, and `add_scale_bar` / `add_north_arrow`.

See the [Geo basemap methods reference](reference/geo.md), [Tiles reference](reference/tiles.md), and
[Reference data reference](reference/reference-data.md).

### `cleopatra.basemap.tiles` / `cleopatra.basemap.reference` — basemaps

- The `add_tiles` glyph method overlays an XYZ web-tile basemap (OpenStreetMap, CartoDB, Esri, …) underneath your data —
  pure Python, no GDAL.
- `reference.add_features` / `reference.add_relief` draw fixed public Natural Earth vector layers and a global
  hypsometric relief raster (the `cartopy` `ax.coastlines()` / `stock_img()` niche).
- Web tiles and any reprojection (`crs=`) need the `cleopatra[tiles]` extra
  (`conda install -c conda-forge cleopatra-tiles`). Reference layers and relief on a lon/lat axes do not.

See the [Tiles reference](reference/tiles.md) and [Reference data reference](reference/reference-data.md).

### Composable data styles & globe projections

- About 200 named presets in `DATA_STYLES` (temperature, precipitation, wind, ocean, air quality, radar, satellite,
  topography, scientific colormaps, …) set the colormap, value limits, and legend: pass
  `data_style=DataStyle(style="temperature_2m")` to a glyph, or call `colors.apply_data_style` on any axes.
- Multi-layer presets such as `"haze"` (organic matter + dust) tie per-pixel opacity to the value, so layers blend.
- [`templates.publication_map`](reference/templates.md) combines a preset, a projection, a title, and an optional
  relief backdrop in one call.
- `projection.apply_projection_style` reprojects `(lon, lat, data)` onto an orthographic "globe" view (or leaves it
  flat) via named presets, pairing with `apply_data_style` to build CAMS-style globe animations in a few
  lines. The orthographic helpers need the `cleopatra[tiles]` extra (`pyproj`).

See the [Data-style presets example](notebooks/presets/data_style_presets_examples.ipynb), the
[Haze-style presets example](notebooks/presets/haze_preset_examples.ipynb), and the
[Projection reference](reference/projection.md).

### `TexturedGlobeGlyph` — 3-D globe

- Drape a lon/lat RGB(A) texture over a tilted sphere, light it from a sun direction, and spin it for an animation.

See the [TexturedGlobeGlyph reference](reference/textured-globe-glyph.md).

### Day/night terminator & Tissot indicatrix — `cleopatra.basemap.solar`

- `subsolar_point` / `terminator` / `night_polygon` compute the sun's overhead point, the terminator small
  circle, and the filled night region for a datetime — CRS-free lon/lat maths, no ephemeris dependency.
- `add_nightshade` shades the night region on a plain lon/lat axes (or via a `transform=`/`crs=` mapping), and
  `add_tissot` draws distortion circles (from `tissot_circles`) that you have projected yourself. cleopatra
  computes lon/lat and draws; it never resolves a projection.

See the [Solar (terminator/Tissot) reference](reference/solar.md).

### Map furniture and branding

- `add_scale_bar` (with metric, imperial, or astronomical units), `add_north_arrow`, and `LonLatFormatter` for
  `40.5°N`-style tick labels.
- `histogram_colorbar` draws the distribution of the values beside the colorbar.
- `glyph.stamp_mark` and `glyph.stamp_watermark` put a logo or brand text on the finished figure.

See the [Furniture](reference/furniture.md), [Graticule](reference/graticule.md), and
[Watermark](reference/watermark.md) references.

### `Colors`, `palettes`, `styles`, `config`

- `Colors` — convert between hex / RGB(0–255) / normalized-RGB(0–1) and build colormaps from images.
- `resolve_colormap` — use cmocean, cmasher, and other namespaced colormaps by name (`cmap="cmocean:thermal"`) with the
  `cleopatra[science-colors]` extra.
- `palettes` / `perceptual` — a registry of named palettes, and tools to build perceptually even ones.
- `styles` — predefined line/marker styles, `ColorScale`, `MidpointNormalize`, value→size mapping
  (`resolve_sizes`), `classify` classification schemes, reusable legend builders, and the `apply_blank_canvas`
  chrome helper.
- `config` — an opt-in helper for picking the matplotlib backend (importing `cleopatra` does not change it), and the
  basemap cache directory.

See the [Styles](reference/styles-glyph.md), [Colors](reference/colors-glyph.md), [Palettes](reference/palettes.md),
[Perceptual](reference/perceptual.md), and [Config](reference/config.md) references.
