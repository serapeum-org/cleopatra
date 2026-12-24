# Reference Data — Coastlines, Borders & Relief

The `cleopatra.basemap.reference` module draws public cartographic reference data
*underneath* your own plot — the `cartopy` `ax.coastlines()` /
`GeoAxes.stock_img()` niche, and the vector/raster sibling of
[`add_tiles`](tiles.md):

- **`add_features`** — a Natural Earth vector layer: `coastline`, `borders`,
  `states`, `land`, `ocean`, `rivers`, `lakes`, `urban_areas`, or
  `populated_places`.
- **`add_relief`** — a global hypsometric relief backdrop.

Both fetch a small, **fixed public dataset** that cleopatra re-hosts as a
dependency-light artifact (gzipped GeoJSON / PNG), cache it on disk, and render
it with matplotlib. They acquire reference data only — they never read your
files and **never import GDAL or geopandas**.

## Dependencies

On a lon/lat (EPSG:4326) axes, both functions work with a plain `cleopatra` install:
the vector layers are gzipped GeoJSON read with the standard library, and the relief
PNG is decoded with Pillow, a core dependency.

Passing any other `crs=` to `add_features` or `add_relief` reprojects with **pyproj**,
which comes with the optional `cleopatra[tiles]` extra:

=== "pip"

    ```bash
    pip install "cleopatra[tiles]"
    ```

=== "conda"

    ```bash
    conda install -c conda-forge cleopatra-tiles
    ```

Without it, the call raises a clear `ImportError` with the install hint.

## Usage

Draw a relief backdrop with coastlines and country borders on a global
lon/lat (EPSG:4326) map:

```python
import matplotlib
matplotlib.use("Agg")  # any backend; Agg shown for headless rendering
import matplotlib.pyplot as plt

from cleopatra.basemap.reference import add_relief, add_features

fig, ax = plt.subplots(figsize=(8, 4))
ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_aspect("equal")   # 1° lon == 1° lat, so the map is not stretched

add_relief(ax, resolution="low")                 # hypsometric backdrop
add_features(ax, "coastline", "110m", colors="black")
add_features(ax, "borders", "110m", colors="0.4")

fig.savefig("world.png", dpi=100)
```

![Relief backdrop with coastline and borders](../images/reference/world.png)

A regional map with a filled land layer and higher-resolution coastline:

```python
fig, ax = plt.subplots()
ax.set_xlim(-20, 40)   # Europe / N. Africa, in lon/lat
ax.set_ylim(0, 60)
ax.set_aspect("equal")

add_features(ax, "ocean", "50m", facecolors="#bdd7e7")
add_features(ax, "land", "50m", facecolors="0.9", edgecolors="0.5")
add_features(ax, "coastline", "50m", colors="navy", linewidths=0.8)

fig.savefig("europe.png")
```

![Filled land and ocean over Europe and North Africa](../images/reference/europe.png)

State lines, urban areas and cities are layers too:

```python
add_features(ax, "states", "50m", colors="0.6")
add_features(ax, "urban_areas", "50m", facecolors="orange")
add_features(ax, "populated_places", "50m", s=12, color="crimson")
```

Natural Earth does not publish everything at every resolution:

| Layer | `110m` | `50m` | `10m` |
| --- | --- | --- | --- |
| `states` | United States only | Australia, Brazil, Canada, China, India, Indonesia, Russia, South Africa, United States | worldwide |
| `urban_areas` | not published (raises `ValueError`) | 2,143 areas | 11,877 areas |
| `populated_places` | 243 places | 1,251 places | 7,342 places |

If your data is in a projected CRS, pass `crs=` so the vectors are reprojected
to match (requires `pyproj`):

```python
add_features(ax, "coastline", "50m", crs=3857)   # Web Mercator axes
```

The raw data is also available without drawing:

```python
from cleopatra.basemap.reference import natural_earth, natural_earth_polygons, relief

parts = natural_earth("coastline", "110m")   # list of (N, 2) lon/lat arrays
rgb = relief("low")                          # (H, W, 3) uint8 RGB array
```

`natural_earth` returns exterior rings only, which is right for line layers and
polygon outlines. For a correct filled polygon on a non-matplotlib tier, use
`natural_earth_polygons(layer, resolution)` on the polygon layers (`land`,
`ocean`, `lakes`, `urban_areas`): it returns each polygon as `[exterior_ring, *hole_rings]`, so
ocean's continent-shaped holes and land's lake-shaped holes are preserved rather
than filled over.

```python
polys = natural_earth_polygons("ocean", "110m")   # list of [exterior, *holes]
```

`add_features` draws the cities as markers without names. To label them, or to
keep only some, use `natural_earth_points`: it returns the coordinates together
with one array per attribute (`name`, `adm0name`, `featurecla`, `scalerank`,
`pop_max`), all in the same order:

```python
from cleopatra.basemap.geo import add_point_labels
from cleopatra.basemap.reference import natural_earth_points

lonlat, places = natural_earth_points("populated_places", "50m")
big = places["pop_max"] > 10_000_000
add_point_labels(ax, dict(zip(places["name"][big], lonlat[big])), color="black")
```

To discover the valid arguments, call `available_layers()` and
`available_resolutions()` for the vector layers, and
`available_relief_resolutions()` for the relief products.

!!! note
    `add_features` / `add_relief` read the axes' current `xlim`/`ylim` and
    preserve them, so **plot your data first**. Polygon layers
    (`land`/`ocean`/`lakes`/`urban_areas`) are drawn as a filled `PathCollection` with
    interior holes cut out (style with `facecolors` / `edgecolors` /
    `linewidths`); line layers (`coastline`/`rivers`/`borders`/`states`) as a
    `LineCollection` (style with `colors` / `linewidths`); `populated_places` as
    scatter markers (style with `s` / `color` / `marker`). Coordinates are
    EPSG:4326 unless you pass `crs=`. Set `ax.set_aspect("equal")` on lon/lat
    maps so degrees render at the same scale (matplotlib's default
    `aspect="auto"` otherwise stretches the map to fill the figure).

!!! tip "Caching"
    The first call downloads the asset from the cleopatra
    [`basemap-data-v1`](https://github.com/serapeum-org/cleopatra/releases/tag/basemap-data-v1)
    release and caches it under `~/.cleopatra/naturalearth`; subsequent calls
    work offline. Override the location with the `CLEOPATRA_CACHE_DIR`
    environment variable, or discover/resolve it programmatically with
    [`Config.get_cache_dir()`](config.md). Downloads are restricted to `http(s)` URLs.

## Migrating from `pyramids.basemap`

This data used to live in `pyramids.basemap` (`natural_earth` / `relief`). It
has moved to `cleopatra.basemap.reference`, which is the matplotlib map-decoration layer
— the same boundary the web-tile basemaps already follow (`pyramids.basemap`
forwarded to [`cleopatra.basemap.tiles`](tiles.md)). cleopatra hosts its own copy of the
assets and has **no dependency on pyramids**.

| Old (`pyramids.basemap`) | New (`cleopatra.basemap.reference`) | Notes |
| --- | --- | --- |
| `natural_earth(layer, resolution)` → `FeatureCollection` | `natural_earth(layer, resolution)` → `list[np.ndarray]` | Now returns plain `(N, 2)` lon/lat arrays (exterior rings for polygons), not a GIS feature object. |
| `relief(resolution)` → GDAL `Dataset` | `relief(resolution)` → `(H, W, 3)` uint8 array | Now a NumPy RGB array; the asset is a PNG (no GeoTIFF / GDAL). |
| *(draw it yourself)* | `add_features(ax, layer, resolution)` | New axes helper — the `ax.coastlines()` analogue. |
| *(draw it yourself)* | `add_relief(ax, resolution)` | New axes helper — the `stock_img()` analogue. |
| `PYRAMIDS_CACHE_DIR`, `~/.pyramids/naturalearth` | `CLEOPATRA_CACHE_DIR`, `~/.cleopatra/naturalearth` | Cache env var and default directory renamed. |

The `pyramids.basemap.natural_earth` / `relief` entry points are deprecated and
emit a `DeprecationWarning`; update imports to `cleopatra.basemap.reference`. Resolutions
are unchanged (`110m` / `50m` / `10m` for vectors; `low` / `medium` for relief),
as are the six layer names.

## Module Documentation

::: cleopatra.basemap.reference
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3
