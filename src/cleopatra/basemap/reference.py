"""Reference-basemap backdrops for matplotlib axes.

Two axes-level helpers that draw public cartographic reference data
*underneath* your own plotted data -- the `cartopy`
`GeoAxes.stock_img()` / `ax.coastlines()` niche, and the vector/raster
sibling of `cleopatra.basemap.tiles._add_tiles`:

* `add_relief` -- a global hypsometric relief image (the
    `stock_img()` analogue).
* `add_features` -- a Natural Earth vector layer: coastline, borders,
    states, land, ocean, rivers, lakes, urban areas, or populated places
    (the `coastlines()` analogue).

Both fetch a small, **fixed public dataset** that cleopatra re-hosts as a
dependency-light artifact, cache it on disk, and render it with
matplotlib. They acquire reference data only; they never read user files
and never touch GDAL/geopandas:

* Relief is re-hosted as a plain **PNG**, so decoding needs only Pillow
    (already part of the `cleopatra[tiles]` extra). Every relief product
    is a global EPSG:4326 raster, so its extent is hardcoded rather than
    read from a geotransform.
* Natural Earth layers are pre-converted (offline, maintainer-side) to
    gzipped **GeoJSON**, so reading them needs only the standard library
    (`json` + `gzip`) plus numpy. Drawing in EPSG:4326 needs nothing
    beyond matplotlib; reprojecting to another CRS lazily uses `pyproj`
    (also in the `[tiles]` extra).

The cache directory defaults to `~/.cleopatra/naturalearth` and can be
overridden with the `CLEOPATRA_CACHE_DIR` environment variable; it is
resolved by `cleopatra.config.Config.get_cache_dir`, where the setting is
also discoverable. Downloads are restricted to `http(s)` URLs.

Examples:
    Draw a relief backdrop and a coastline over data plotted in
    lon/lat (EPSG:4326):

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from cleopatra.basemap.reference import add_relief, add_features
    >>> fig, ax = plt.subplots()
    >>> ax.set_xlim(-20, 40); ax.set_ylim(0, 60)  # doctest: +SKIP
    >>> _ = add_relief(ax, resolution="low")            # doctest: +SKIP
    >>> _ = add_features(ax, "coastline", "50m")        # doctest: +SKIP
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import logging
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.path import Path as MplPath

from cleopatra import __version__
from cleopatra.basemap._net import urlopen_http
from cleopatra.config import Config

logger = logging.getLogger(__name__)

#: `User-Agent` sent on every reference-data download, identifying
#: cleopatra and its version so asset hosts can attribute the traffic.
USER_AGENT = f"cleopatra/{__version__} (+https://github.com/serapeum-org/cleopatra)"

_PILLOW_HINT = (
    "Relief backdrops require Pillow, provided by the [tiles] extra. "
    "Install with `pip install cleopatra[tiles]`."
)
#: True when Pillow is importable. Probed with `find_spec` so importing
#: this module never pulls Pillow in for callers who only use
#: `add_features` (which needs no third-party dependency).
_PILLOW_AVAILABLE = importlib.util.find_spec("PIL") is not None


# --------------------------------------------------------------------------
# Shared download / cache helpers
# --------------------------------------------------------------------------


def _cache_dir() -> Path:
    """Resolve (and create) the on-disk cache directory.

    Resolution is delegated to `cleopatra.config.Config.get_cache_dir`
    (honours the `CLEOPATRA_CACHE_DIR` environment variable; defaults to
    `~/.cleopatra/naturalearth`), which is the single, user-discoverable
    home for this setting. This helper additionally ensures the directory
    exists, since it is called on the download path.

    Returns:
        pathlib.Path: The existing cache directory.
    """
    base = Config.get_cache_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base


def _download(
    url: str,
    dest: Path,
    *,
    timeout: int = 60,
    retries: int = 3,
    backoff: float = 0.5,
) -> Path:
    """Download `url` to `dest`, skipping the fetch if already cached.

    The body is streamed to a `.part` sibling and renamed onto `dest`
    only after a complete download, so an interrupted fetch never leaves
    a half-written cache file and the response is not buffered whole in
    memory. Transient failures (`URLError`/`OSError`, e.g. a dropped
    connection or a DNS hiccup) are retried with exponential backoff
    before giving up.

    Args:
        url: Source URL. Must use the `http` or `https` scheme.
        dest: Destination path in the cache.
        timeout: Per-request timeout in seconds.
        retries: Maximum number of attempts before raising, by default 3.
        backoff: Base delay in seconds between attempts, doubled after
            each failure (0.5, 1.0, 2.0, ...), by default 0.5.

    Returns:
        pathlib.Path: `dest`, now present on disk.

    Raises:
        ValueError: If `url` is not an `http(s)` URL.
        ConnectionError: If every attempt fails.
    """
    if dest.exists():
        return dest
    if urllib.parse.urlsplit(url).scheme.lower() not in ("http", "https"):
        raise ValueError(f"Refusing to fetch non-http(s) URL: {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        logger.debug(
            "Fetching reference asset %s (attempt %d/%d)", url, attempt + 1, retries
        )
        try:
            with urlopen_http(request, timeout=timeout) as response:
                with open(tmp, "wb") as handle:
                    shutil.copyfileobj(response, handle)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, OSError) as e:
            last_error = e
            tmp.unlink(missing_ok=True)
            if attempt < retries - 1:
                time.sleep(backoff * (2**attempt))
    raise ConnectionError(
        f"Failed to download reference asset {url!r} after {retries} attempts: {last_error}"
    ) from last_error


def _validate_axes(ax: Any) -> None:
    """Raise `TypeError` if `ax` is not a matplotlib Axes.

    Args:
        ax: Candidate axes object.

    Raises:
        TypeError: If `ax` lacks the `get_xlim`/`get_ylim` interface.
    """
    if not hasattr(ax, "get_xlim") or not hasattr(ax, "get_ylim"):
        raise TypeError(
            f"ax must be a matplotlib.axes.Axes instance, got {type(ax).__name__}"
        )


# --------------------------------------------------------------------------
# Relief (raster backdrop)
# --------------------------------------------------------------------------

#: Global EPSG:4326 extent shared by every relief product
#: (west, south, east, north).
_RELIEF_EXTENT_4326 = (-180.0, -90.0, 180.0, 90.0)

#: Re-hosted on a cleopatra release as PNG (no GeoTIFF -> no GDAL).
_RELIEF_BASE_URL = (
    "https://github.com/serapeum-org/cleopatra/releases/download/basemap-data-v1/"
)

#: Relief resolution -> PNG asset name.
_RELIEF_PRODUCTS = {
    "low": "ne_hypso_rgb_720x360.png",  # ~0.5 deg
    "medium": "ne_hypso_rgb_1440x720.png",  # ~0.25 deg
}


def available_relief_resolutions() -> list[str]:
    """Return the relief resolutions that can be requested.

    Returns:
        list[str]: The valid `resolution` values for `relief` /
            `add_relief` (`"low"`, `"medium"`).

    Examples:
        ```python
        >>> from cleopatra.basemap.reference import available_relief_resolutions
        >>> available_relief_resolutions()
        ['low', 'medium']

        ```
    """
    return list(_RELIEF_PRODUCTS)


def relief(resolution: str = "low") -> np.ndarray:
    """Fetch (and cache) a hypsometric relief product as an RGB array.

    Args:
        resolution: `"low"` (720x360) or `"medium"` (1440x720).

    Returns:
        numpy.ndarray: An `(H, W, 3)` uint8 RGB array in EPSG:4326,
            north-up (row 0 is the northern edge).

    Raises:
        ImportError: If Pillow (the `[tiles]` extra) is not installed.
        ValueError: If `resolution` is not a known product.
        ConnectionError: If the asset must be downloaded and the fetch
            fails.
        OSError: If the cached file cannot be decoded as an image (the
            poisoned file is removed first so a retry re-downloads).

    Examples:
        - Unknown resolutions raise `ValueError` before any download:
            ```python
            >>> from cleopatra.basemap.reference import relief
            >>> relief("ultra")
            Traceback (most recent call last):
                ...
            ValueError: Unknown relief resolution 'ultra'. Choose from ['low', 'medium'].

            ```
    """
    if resolution not in _RELIEF_PRODUCTS:
        raise ValueError(
            f"Unknown relief resolution {resolution!r}. "
            f"Choose from {available_relief_resolutions()}."
        )
    if not _PILLOW_AVAILABLE:
        raise ImportError(_PILLOW_HINT)
    from PIL import Image, UnidentifiedImageError

    name = _RELIEF_PRODUCTS[resolution]
    path = _download(_RELIEF_BASE_URL + name, _cache_dir() / name)
    try:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as e:
        path.unlink(missing_ok=True)
        raise OSError(
            f"Cached relief asset {path} could not be decoded ({e}); removed "
            "it -- retry to re-download."
        ) from e


def add_relief(
    ax: Any,
    resolution: str = "low",
    *,
    extent: tuple[float, float, float, float] | None = None,
    alpha: float = 1.0,
    zorder: int = -1,
    interpolation: str = "bilinear",
    crs: int | str | None = None,
) -> Any:
    """Draw a global hypsometric relief backdrop under existing data.

    The `cartopy` `GeoAxes.stock_img()` analogue. Assumes the axes are in
    EPSG:4326 (lon/lat) unless `crs` says otherwise, in which case the relief
    is warped into that CRS. The current axis limits are preserved so adding
    the backdrop never changes the view.

    Note:
        The relief image is equirectangular (EPSG:4326). On an EPSG:4326 axis
        (the default, `crs=None`) a lon/lat `extent` within the global bounds
        is **cropped** out of the global image and placed over that box, so a
        regional call shows that region's terrain rather than the whole world
        squashed into it (the recurring #177 footgun). The crop is placed at
        its **snapped pixel edges** so the terrain registers at true scale; the
        axis limits (preserved below) then clip to the requested view.
        `extent=None` places the whole globe. An `extent` OUTSIDE the global
        lon/lat bounds on a 4326 axis is instead stretched by `imshow` to fit
        -- visually acceptable for small extents but not a true reprojection.

        For a **non-EPSG:4326 `crs`** the relief is **warped** into the axis
        CRS (per-pixel inverse reprojection via pyproj) so it lines up under
        data plotted in that CRS, exactly like `add_features` / `add_tiles`.
        The placement box defaults to the current axis view; parts of the box
        that fall outside the CRS's domain are left transparent. The box (and
        the axis view it defaults from) is assumed non-inverted -- `west <
        east`, `south < north`. This path needs pyproj (the `[tiles]` extra).

    Args:
        ax: A matplotlib `Axes` with data already plotted (so its limits
            define the view).
        resolution: `"low"` or `"medium"` (see
            `available_relief_resolutions`).
        extent: `(west, south, east, north)` placement in axis units. On an
            EPSG:4326 axis, `None` (default) uses the whole global relief
            `(-180, -90, 180, 90)`, and a box within the global bounds is
            cropped out and placed at true scale (a regional view shows only
            that region); see `Note` for crop-vs-stretch. For a non-4326 `crs`,
            `None` fills the current axis view and any box is interpreted in the
            axis CRS's units.
        alpha: Backdrop opacity in `[0, 1]`.
        zorder: Matplotlib draw order (`-1` puts it behind all data).
        interpolation: Interpolation passed to `ax.imshow`.
        crs: CRS of the data on the axis. `None` or EPSG:4326 places the
            relief in lon/lat with no reprojection; any other CRS (int EPSG
            code or CRS string) warps the relief into it.

    Returns:
        matplotlib.axes.Axes: The same axes, for chaining.

    Raises:
        ImportError: If Pillow (the `[tiles]` extra) is not installed, or if
            a non-EPSG:4326 `crs` is requested without pyproj (also `[tiles]`).
        TypeError: If `ax` is not a matplotlib Axes.
        ValueError: If `resolution` or `crs` is unknown.
        ConnectionError: If the asset must be downloaded and the fetch
            fails.

    Examples:
        - Draw a relief backdrop under data already plotted in lon/lat
            (downloads the asset on first use, then caches it):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.basemap.reference import add_relief
            >>> fig, ax = plt.subplots()
            >>> ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)  # doctest: +SKIP
            >>> ax = add_relief(ax, "low")  # doctest: +SKIP
            >>> len(ax.images)  # doctest: +SKIP
            1

            ```
        - Unknown resolutions are rejected before any download:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.basemap.reference import add_relief
            >>> fig, ax = plt.subplots()
            >>> add_relief(ax, "high")
            Traceback (most recent call last):
                ...
            ValueError: Unknown relief resolution 'high'. Choose from ['low', 'medium'].

            ```
    """
    _validate_axes(ax)
    rgb = relief(resolution)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    if _is_4326(crs):
        if extent is None:
            west, south, east, north = _RELIEF_EXTENT_4326
        else:
            west, south, east, north = extent
            gw, gs, ge, gn = _RELIEF_EXTENT_4326
            if gw <= west < east <= ge and gs <= south < north <= gn:
                rows, cols = rgb.shape[:2]
                c0 = max(0, int(np.floor((west - gw) / (ge - gw) * cols)))
                c1 = min(
                    cols, max(c0 + 1, int(np.ceil((east - gw) / (ge - gw) * cols)))
                )
                r0 = max(0, int(np.floor((gn - north) / (gn - gs) * rows)))
                r1 = min(
                    rows, max(r0 + 1, int(np.ceil((gn - south) / (gn - gs) * rows)))
                )
                rgb = rgb[r0:r1, c0:c1]
                west = gw + c0 / cols * (ge - gw)
                east = gw + c1 / cols * (ge - gw)
                north = gn - r0 / rows * (gn - gs)
                south = gn - r1 / rows * (gn - gs)
        ax.imshow(
            rgb,
            extent=[west, east, south, north],
            origin="upper",
            alpha=alpha,
            zorder=zorder,
            interpolation=interpolation,
            aspect=ax.get_aspect(),
        )
    else:
        if extent is None:
            west, east = xlim
            south, north = ylim
        else:
            west, south, east, north = extent
        warped = _warp_relief(rgb, (west, south, east, north), crs, alpha)  # type: ignore[arg-type]
        ax.imshow(
            warped,
            extent=[west, east, south, north],
            origin="upper",
            zorder=zorder,
            interpolation=interpolation,
            aspect=ax.get_aspect(),
        )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return ax


def _warp_relief(
    rgb: np.ndarray,
    box: tuple[float, float, float, float],
    crs: int | str,
    alpha: float,
    *,
    max_side: int = 1024,
) -> np.ndarray:
    """Warp the global EPSG:4326 relief into a non-4326 CRS placement box.

    Builds an output grid over `box` in the target CRS's units, inverse-
    transforms each cell centre to lon/lat with pyproj, and samples the
    global relief (nearest neighbour). Cells whose inverse transform falls
    outside the CRS's domain (non-finite) are left transparent, so partial
    coverage -- an orthographic disc, a UTM band -- degrades gracefully.

    Args:
        rgb: The global EPSG:4326 relief, an `(H, W, 3)` uint8 array
            (north-up, west-to-east).
        box: `(west, south, east, north)` placement in the target CRS units.
        crs: The target (axis) CRS -- an int EPSG code or CRS string.
        alpha: Backdrop opacity in `[0, 1]`, baked into the alpha channel.
        max_side: Longest side of the output grid, in pixels.

    Returns:
        numpy.ndarray: An `(out_h, out_w, 4)` uint8 RGBA array to `imshow`
        at `box` with `origin="upper"`.
    """
    west, south, east, north = box
    rows, cols = rgb.shape[:2]
    gw, gs, ge, gn = _RELIEF_EXTENT_4326

    span_x = abs(east - west)
    span_y = abs(north - south)
    aspect = span_x / span_y if span_y else 1.0
    if aspect >= 1.0:
        out_w, out_h = max_side, max(1, round(max_side / aspect))
    else:
        out_w, out_h = max(1, round(max_side * aspect)), max_side

    transformer = _make_transformer(crs)
    xs = west + (np.arange(out_w) + 0.5) / out_w * (east - west)
    ys = north - (np.arange(out_h) + 0.5) / out_h * (north - south)
    grid_x, grid_y = np.meshgrid(xs, ys)
    lon, lat = transformer.transform(
        grid_x.ravel(), grid_y.ravel(), direction="INVERSE"
    )
    lon = np.asarray(lon, dtype=float).reshape(out_h, out_w)
    lat = np.asarray(lat, dtype=float).reshape(out_h, out_w)

    valid = np.isfinite(lon) & np.isfinite(lat)
    lon_wrapped = ((np.where(valid, lon, 0.0) - gw) % (ge - gw)) + gw
    lat_safe = np.where(valid, lat, gn)
    col = np.clip(((lon_wrapped - gw) / (ge - gw) * cols).astype(int), 0, cols - 1)
    row = np.clip(((gn - lat_safe) / (gn - gs) * rows).astype(int), 0, rows - 1)

    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    out[..., :3] = np.where(valid[..., None], rgb[row, col], np.uint8(0))
    fill = np.uint8(round(float(np.clip(alpha, 0.0, 1.0)) * 255))
    out[..., 3] = np.where(valid, fill, np.uint8(0))
    return out


# --------------------------------------------------------------------------
# Features (Natural Earth vectors)
# --------------------------------------------------------------------------

#: layer -> (Natural Earth dataset stem, geometry kind). The stem is the
#: artifact filename component; the kind selects the matplotlib collection
#: and default styling.
_LAYERS = {
    "coastline": ("coastline", "line"),
    "land": ("land", "polygon"),
    "ocean": ("ocean", "polygon"),
    "rivers": ("rivers_lake_centerlines", "line"),
    "lakes": ("lakes", "polygon"),
    "borders": ("admin_0_boundary_lines_land", "line"),
    "states": ("admin_1_states_provinces_lines", "line"),
    "urban_areas": ("urban_areas", "polygon"),
    "populated_places": ("populated_places", "point"),
}
_RESOLUTIONS = ("110m", "50m", "10m")

#: Layers that Natural Earth does not publish at every resolution.
_LAYER_RESOLUTIONS = {"urban_areas": ("50m", "10m")}

#: Preprocessed (gzipped GeoJSON) layers re-hosted on a cleopatra release.
_FEATURE_BASE_URL = _RELIEF_BASE_URL

#: Per-kind default styling, merged under caller `**style` overrides. Keys
#: match the target collection's constructor (`PathCollection` /
#: `LineCollection`), or `Axes.scatter` for points.
_FEATURE_STYLE = {
    "line": {"colors": "0.2", "linewidths": 0.6},
    "polygon": {"facecolors": "0.85", "edgecolors": "0.4", "linewidths": 0.4},
    "point": {"s": 9, "color": "0.2", "linewidths": 0.5},
}


def available_layers() -> list[str]:
    """Return the Natural Earth layers that can be requested.

    Returns:
        list[str]: Valid `layer` names for `natural_earth` /
            `add_features`.

    Examples:
        ```python
        >>> from cleopatra.basemap.reference import available_layers
        >>> available_layers()
        ['coastline', 'land', 'ocean', 'rivers', 'lakes', 'borders', 'states', 'urban_areas', 'populated_places']

        ```
    """
    return list(_LAYERS)


def available_resolutions() -> list[str]:
    """Return the supported Natural Earth resolutions.

    Every layer is available at all of them except `urban_areas`, which
    Natural Earth does not publish at `"110m"`.

    Returns:
        list[str]: `["110m", "50m", "10m"]`.

    Examples:
        ```python
        >>> from cleopatra.basemap.reference import available_resolutions
        >>> available_resolutions()
        ['110m', '50m', '10m']

        ```
    """
    return list(_RESOLUTIONS)


def _paths(geometry: dict) -> list[np.ndarray]:
    """Flatten a GeoJSON geometry into a list of `(N, 2)` float arrays.

    A point is a single `(1, 2)` array. Polygons contribute their exterior
    ring only (interior holes are dropped). This is the coordinate view used
    by `natural_earth` and the line- and point-layer renderers; the
    filled-polygon renderer uses `_polygons`, which keeps holes. `Multi*`
    geometries expand to one array per part.

    Args:
        geometry: A GeoJSON geometry object with `type` and
            `coordinates`.

    Returns:
        list[numpy.ndarray]: One `(N, 2)` coordinate array per part.

    Raises:
        ValueError: If the geometry type is not a Point, (Multi)LineString
            or (Multi)Polygon.

    Examples:
        - A polygon yields its exterior ring; holes are ignored:
            ```python
            >>> from cleopatra.basemap.reference import _paths
            >>> geom = {
            ...     "type": "Polygon",
            ...     "coordinates": [
            ...         [[0, 0], [2, 0], [2, 2], [0, 0]],
            ...         [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 0.5]],
            ...     ],
            ... }
            >>> [p.shape for p in _paths(geom)]
            [(4, 2)]

            ```
        - A MultiLineString expands to one array per line:
            ```python
            >>> from cleopatra.basemap.reference import _paths
            >>> geom = {
            ...     "type": "MultiLineString",
            ...     "coordinates": [[[0, 0], [1, 1]], [[2, 2], [3, 3], [4, 4]]],
            ... }
            >>> [p.shape for p in _paths(geom)]
            [(2, 2), (3, 2)]

            ```
    """
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Point":
        return [np.asarray([coords], dtype=float)]
    if gtype == "LineString":
        return [np.asarray(coords, dtype=float)]
    if gtype == "MultiLineString":
        return [np.asarray(line, dtype=float) for line in coords]
    if gtype == "Polygon":
        return [np.asarray(coords[0], dtype=float)]
    if gtype == "MultiPolygon":
        return [np.asarray(poly[0], dtype=float) for poly in coords]
    raise ValueError(f"Unsupported geometry type: {gtype!r}")


def _polygons(geometry: dict) -> list[list[np.ndarray]]:
    """Return a GeoJSON geometry's polygons, each as `[exterior, *holes]`.

    Unlike `_paths`, interior rings (holes) are preserved so a filled
    polygon can be cut out correctly. Non-polygon geometries return an
    empty list.

    Args:
        geometry: A GeoJSON geometry object.

    Returns:
        list[list[numpy.ndarray]]: One entry per polygon part; each entry
            is `[exterior_ring, hole_ring, ...]` of `(N, 2)` arrays.

    Examples:
        - A polygon with one hole keeps both rings:
            ```python
            >>> from cleopatra.basemap.reference import _polygons
            >>> geom = {
            ...     "type": "Polygon",
            ...     "coordinates": [
            ...         [[0, 0], [2, 0], [2, 2], [0, 0]],
            ...         [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 0.5]],
            ...     ],
            ... }
            >>> [len(p) for p in _polygons(geom)]
            [2]

            ```
    """
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Polygon":
        return [[np.asarray(ring, dtype=float) for ring in coords]]
    if gtype == "MultiPolygon":
        return [[np.asarray(ring, dtype=float) for ring in poly] for poly in coords]
    return []


def _signed_area(ring: np.ndarray) -> float:
    """Return the signed area of a ring (positive when counter-clockwise)."""
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _orient(ring: np.ndarray, ccw: bool) -> np.ndarray:
    """Return `ring` wound counter-clockwise when `ccw`, else clockwise.

    Source GeoJSON winding is not guaranteed (GDAL does not enforce RFC
    7946), so exterior rings are forced CCW and holes CW. With opposite
    windings the nonzero fill rule cuts the holes out of the exterior.
    """
    if (_signed_area(ring) > 0) != ccw:
        return ring[::-1]
    return ring


def _finite_runs(arr: np.ndarray) -> list[np.ndarray]:
    """Split `arr` into maximal runs of finite `(x, y)` rows (length >= 2).

    Reprojection (`crs=`) can map points at a projection's singularity
    (e.g. the poles in Web Mercator) to non-finite values; emitting those
    to matplotlib produces broken paths and warnings. Splitting keeps the
    finite spans and drops the non-finite breaks.
    """
    if arr.size == 0:
        return []
    mask = np.isfinite(arr).all(axis=1)
    if mask.all():
        return [arr] if len(arr) >= 2 else []
    runs: list[np.ndarray] = []
    start: int | None = None
    for i, ok in enumerate(mask):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 2:
                runs.append(arr[start:i])
            start = None
    if start is not None and len(arr) - start >= 2:
        runs.append(arr[start:])
    return runs


def _require_kind(layer: str, kind: str) -> None:
    """Reject a known `layer` whose geometry is not of `kind`.

    An unknown layer passes, so `_load_features` can report it with the full
    list of layers.

    Args:
        layer: Requested layer name.
        kind: Required geometry kind (`"polygon"` or `"point"`).

    Raises:
        ValueError: If `layer` is known and is of another kind.
    """
    actual = _LAYERS.get(layer, (None, kind))[1]
    if actual != kind:
        valid = [name for name, (_, k) in _LAYERS.items() if k == kind]
        raise ValueError(
            f"Layer {layer!r} is a {actual} layer, not a {kind} layer; use "
            f"natural_earth for it. {kind.capitalize()} layers: {valid}."
        )


def _load_features(layer: str, resolution: str) -> list[dict]:
    """Download/cache a layer and return its GeoJSON features.

    Args:
        layer: One of `available_layers()`.
        resolution: One of `available_resolutions()`.

    Returns:
        list[dict]: Every GeoJSON feature that has a geometry.

    Raises:
        ValueError: If `layer` or `resolution` is unknown, or Natural Earth
            does not publish `layer` at `resolution`.
        ConnectionError: If the asset must be downloaded and the fetch
            fails.
        OSError: If the cached file cannot be parsed (the poisoned file is
            removed first so a retry re-downloads).
    """
    if layer not in _LAYERS:
        raise ValueError(f"Unknown layer {layer!r}. Choose from {available_layers()}.")
    if resolution not in _RESOLUTIONS:
        raise ValueError(
            f"Unknown resolution {resolution!r}. Choose from {available_resolutions()}."
        )
    published = _LAYER_RESOLUTIONS.get(layer, _RESOLUTIONS)
    if resolution not in published:
        raise ValueError(
            f"Layer {layer!r} is not published at {resolution!r}. "
            f"Choose from {list(published)}."
        )
    stem = _LAYERS[layer][0]
    name = f"ne_{resolution}_{stem}.geojson.gz"
    path = _download(_FEATURE_BASE_URL + name, _cache_dir() / name)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            collection = json.load(fh)
        features = collection["features"]
        return [feature for feature in features if feature.get("geometry") is not None]
    except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
        path.unlink(missing_ok=True)
        raise OSError(
            f"Cached layer asset {path} could not be parsed ({e}); removed "
            "it -- retry to re-download."
        ) from e


def natural_earth(
    layer: str = "coastline", resolution: str = "110m"
) -> list[np.ndarray]:
    """Fetch (and cache) a Natural Earth layer as coordinate arrays.

    The layer is downloaded as preprocessed gzipped GeoJSON and parsed
    with the standard library only -- no GDAL/geopandas. Coordinates are
    EPSG:4326 lon/lat. Polygon layers return exterior rings only; use
    `natural_earth_polygons` for hole-aware coordinate data, or `add_features`
    for hole-aware filled rendering. Point layers return one `(1, 2)` array per
    point, without its name; use `natural_earth_points` for the attributes.

    The `states` lines do not cover every country at the coarser resolutions:
    Natural Earth has only the United States at `"110m"` and nine large
    countries at `"50m"`. Use `"10m"` for the whole world.

    Args:
        layer: One of `available_layers()`.
        resolution: One of `available_resolutions()`
            (`"110m"`/`"50m"`/`"10m"`).

    Returns:
        list[numpy.ndarray]: One `(N, 2)` lon/lat array per geometry part
            (exterior rings for polygon layers).

    Raises:
        ValueError: If `layer` or `resolution` is unknown, or `layer` is not
            published at `resolution` (`urban_areas` at `"110m"`).
        ConnectionError: If the asset must be downloaded and the fetch
            fails.

    Examples:
        - Fetch coastlines and inspect the parts (downloads on first use,
            then reads from the cache):
            ```python
            >>> from cleopatra.basemap.reference import natural_earth
            >>> parts = natural_earth("coastline", "110m")  # doctest: +SKIP
            >>> parts[0].shape[1]  # each part is an (N, 2) lon/lat array  # doctest: +SKIP
            2

            ```
        - Unknown layers are rejected before any download:
            ```python
            >>> from cleopatra.basemap.reference import natural_earth
            >>> natural_earth("countries")
            Traceback (most recent call last):
                ...
            ValueError: Unknown layer 'countries'. Choose from ['coastline', 'land', 'ocean', 'rivers', 'lakes', 'borders', 'states', 'urban_areas', 'populated_places'].

            ```
    """
    parts: list[np.ndarray] = []
    for feature in _load_features(layer, resolution):
        parts.extend(_paths(feature["geometry"]))
    return parts


def natural_earth_points(
    layer: str = "populated_places", resolution: str = "110m"
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fetch (and cache) a Natural Earth point layer with its attributes.

    `natural_earth` returns coordinates only. This also returns what each point
    is, so a caller can label the cities or keep only some of them. All the
    arrays share one row order, so a mask built from an attribute selects the
    matching coordinates.

    Args:
        layer: One of the point layers in `available_layers()`; currently only
            `"populated_places"`.
        resolution: One of `available_resolutions()`. A finer resolution has
            more places: 243 at `"110m"`, 1251 at `"50m"`, 7342 at `"10m"`.

    Returns:
        tuple[numpy.ndarray, dict[str, numpy.ndarray]]: The `(N, 2)` lon/lat
            coordinates, and one length-`N` array per attribute. For
            `populated_places` these are `name`, `adm0name` (country),
            `featurecla` (e.g. `"Admin-0 capital"`), `scalerank` (0 is the
            most prominent) and `pop_max` (population; `-99` for a few
            places at `"10m"` that have no figure).

    Raises:
        ValueError: If `layer` is unknown or is not a point layer, or if
            `resolution` is unknown.
        ConnectionError: If the asset must be downloaded and the fetch fails.

    Examples:
        - Keep only the national capitals (downloads on first use, then reads
            from the cache):
            ```python
            >>> from cleopatra.basemap.reference import natural_earth_points
            >>> lonlat, places = natural_earth_points("populated_places", "110m")  # doctest: +SKIP
            >>> capitals = places["featurecla"] == "Admin-0 capital"  # doctest: +SKIP
            >>> len(lonlat), len(places["name"][capitals])  # doctest: +SKIP
            (243, 202)

            ```
        - Other layers have no points and are rejected before any download:
            ```python
            >>> from cleopatra.basemap.reference import natural_earth_points
            >>> natural_earth_points("coastline")
            Traceback (most recent call last):
                ...
            ValueError: Layer 'coastline' is a line layer, not a point layer; use natural_earth for it. Point layers: ['populated_places'].

            ```
    """
    _require_kind(layer, "point")
    features = _load_features(layer, resolution)
    coordinates = np.array([f["geometry"]["coordinates"] for f in features])
    rows = [feature["properties"] for feature in features]
    return coordinates, {key: np.array([row[key] for row in rows]) for key in rows[0]}


def natural_earth_polygons(
    layer: str, resolution: str = "110m"
) -> list[list[np.ndarray]]:
    """Fetch (and cache) a Natural Earth polygon layer as hole-aware rings.

    The engine-neutral data analogue of `add_features`: where `natural_earth`
    returns one flat `(N, 2)` array per part and keeps exterior rings only, this
    returns each polygon as `[exterior_ring, *hole_rings]`, so a consumer that is
    not matplotlib (a web/MapLibre tier, a 3-D tier, a GeoJSON builder) can draw
    a correct filled polygon. The holes matter: ocean polygons carry
    continent-shaped holes and land polygons carry lake-shaped holes, so a fill
    built from exterior rings alone paints over them.

    Only the polygon layers (`land`, `ocean`, `lakes`, `urban_areas`) are
    accepted; the line and point layers have no fillable interior, so use
    `natural_earth` for those. Coordinates are EPSG:4326 lon/lat and the ring
    winding is the source GeoJSON's (not normalised); a renderer that needs a
    specific winding should orient the rings itself, as `add_features` does.

    Args:
        layer: One of the polygon layers in `available_layers()` -- `"land"`,
            `"ocean"`, `"lakes"`, or `"urban_areas"`.
        resolution: One of `available_resolutions()`
            (`"110m"`/`"50m"`/`"10m"`).

    Returns:
        list[list[numpy.ndarray]]: One entry per polygon part; each entry is
            `[exterior_ring, *hole_rings]` of `(N, 2)` lon/lat arrays. A
            polygon with no holes is a single-element list `[exterior_ring]`.

    Raises:
        ValueError: If `layer` is unknown or is not a polygon layer, if
            `resolution` is unknown, or if `layer` is not published at
            `resolution` (`urban_areas` at `"110m"`).
        ConnectionError: If the asset must be downloaded and the fetch fails.

    Examples:
        - Fetch ocean polygons hole-aware (downloads on first use, then reads
            from the cache); the 110m ocean comes back as two parts -- a small
            hole-free polygon and the main ocean, which carries one exterior
            ring plus a hole per landmass:
            ```python
            >>> from cleopatra.basemap.reference import natural_earth_polygons
            >>> polys = natural_earth_polygons("ocean", "110m")  # doctest: +SKIP
            >>> [len(rings) for rings in polys]  # [exterior, *holes] per part  # doctest: +SKIP
            [1, 121]

            ```
        - Line layers have no fillable interior and are rejected before any
            download:
            ```python
            >>> from cleopatra.basemap.reference import natural_earth_polygons
            >>> natural_earth_polygons("coastline")
            Traceback (most recent call last):
                ...
            ValueError: Layer 'coastline' is a line layer, not a polygon layer; use natural_earth for it. Polygon layers: ['land', 'ocean', 'lakes', 'urban_areas'].

            ```
    """
    _require_kind(layer, "polygon")
    polygons: list[list[np.ndarray]] = []
    for feature in _load_features(layer, resolution):
        polygons.extend(_polygons(feature["geometry"]))
    return polygons


def _is_4326(crs: int | str | None) -> bool:
    """Return True when `crs` denotes EPSG:4326 (or is unspecified)."""
    if crs is None:
        return True
    return str(crs).upper().replace("EPSG:", "") == "4326"


def _make_transformer(crs: int | str) -> Any:
    """Build a pyproj transformer from EPSG:4326 to `crs`.

    Args:
        crs: Target CRS -- an int EPSG code or a CRS string/WKT.

    Returns:
        pyproj.Transformer: An `always_xy` transformer.

    Raises:
        ImportError: If `pyproj` (the `[tiles]` extra) is not installed.
        ValueError: If `crs` cannot be interpreted as a CRS.
    """
    if importlib.util.find_spec("pyproj") is None:
        raise ImportError(
            "Reprojecting reference layers to a non-EPSG:4326 CRS requires "
            "pyproj, provided by the [tiles] extra. Install with "
            "`pip install cleopatra[tiles]`, or plot your data in EPSG:4326."
        )
    from pyproj import Transformer
    from pyproj.exceptions import CRSError

    dst = f"EPSG:{crs}" if isinstance(crs, int) else str(crs)
    try:
        return Transformer.from_crs("EPSG:4326", dst, always_xy=True)
    except CRSError as e:
        raise ValueError(
            f"Invalid CRS {crs!r}: {e}. Provide a valid EPSG code or CRS string."
        ) from e


def _reproject_arr(arr: np.ndarray, transformer: Any) -> np.ndarray:
    """Reproject an `(N, 2)` lon/lat array with `transformer`."""
    x, y = transformer.transform(arr[:, 0], arr[:, 1])
    return np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])


def _line_segments(geoms: list[dict], transformer: Any) -> list[np.ndarray]:
    """Build LineCollection segments from line geometries.

    Each part is reprojected (when `transformer` is set) and split into
    finite runs so projection singularities do not introduce broken
    segments.
    """
    segments: list[np.ndarray] = []
    for geometry in geoms:
        for part in _paths(geometry):
            if transformer is not None:
                part = _reproject_arr(part, transformer)
            segments.extend(_finite_runs(part))
    return segments


def _polygon_paths(geoms: list[dict], transformer: Any) -> list[MplPath]:
    """Build hole-aware compound `Path`s from polygon geometries.

    Each polygon becomes one compound path: the exterior ring forced
    counter-clockwise and every hole clockwise, so the nonzero fill rule
    renders the holes as cut-outs. Rings are reprojected (when
    `transformer` is set) and stripped of non-finite vertices first.
    """
    paths: list[MplPath] = []
    for geometry in geoms:
        for polygon in _polygons(geometry):
            oriented: list[np.ndarray] = []
            for index, ring in enumerate(polygon):
                if transformer is not None:
                    ring = _reproject_arr(ring, transformer)
                ring = ring[np.isfinite(ring).all(axis=1)]
                if len(ring) >= 3:
                    oriented.append(_orient(ring, ccw=(index == 0)))
            path = _compound_path(oriented)
            if path is not None:
                paths.append(path)
    return paths


def _point_offsets(geoms: list[dict], transformer: Any) -> np.ndarray:
    """Return point geometries as `(N, 2)` offsets.

    Points are reprojected (when `transformer` is set), and those with no
    finite position in the target CRS are dropped.
    """
    offsets = np.concatenate([part for g in geoms for part in _paths(g)])
    if transformer is not None:
        offsets = _reproject_arr(offsets, transformer)
    return offsets[np.isfinite(offsets).all(axis=1)]


def _compound_path(rings: list[np.ndarray]) -> MplPath | None:
    """Assemble `[exterior, *holes]` rings into one compound `Path`.

    Returns None when there is no drawable exterior ring.
    """
    if not rings:
        return None
    verts: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    for ring in rings:
        n = len(ring)
        ring_codes = np.full(n + 1, MplPath.LINETO, dtype=np.uint8)
        ring_codes[0] = MplPath.MOVETO
        ring_codes[-1] = MplPath.CLOSEPOLY
        verts.append(np.vstack([ring, ring[0]]))
        codes.append(ring_codes)
    return MplPath(np.concatenate(verts), np.concatenate(codes))


def add_features(
    ax: Any,
    layer: str = "coastline",
    resolution: str = "110m",
    *,
    crs: int | str | None = None,
    zorder: int = 0,
    **style: Any,
) -> Any:
    """Draw a Natural Earth reference layer on an Axes.

    The `cartopy` `ax.coastlines()` analogue. Polygon layers
    (`land`/`ocean`/`lakes`/`urban_areas`) are drawn hole-aware as a filled
    `PathCollection` (so `ocean`'s continent cut-outs and islands-in-lakes
    render correctly); line layers (`coastline`/`rivers`/`borders`/`states`)
    as a `LineCollection`; and `populated_places` as scatter markers, without
    labels (`natural_earth_points` has the names). The source data is
    EPSG:4326; pass `crs` to reproject the geometry into the axes' CRS
    (requires `pyproj`). The current axis limits are preserved.

    Args:
        ax: A matplotlib `Axes` with data already plotted.
        layer: One of `available_layers()`.
        resolution: One of `available_resolutions()`. `urban_areas` needs
            `"50m"` or `"10m"`.
        crs: CRS of the data on `ax`. `None` or `4326`/`"EPSG:4326"`
            draws the lon/lat coordinates directly; any other value
            reprojects from EPSG:4326 first. Places with no position in that
            CRS (the far side of a globe) are left out.
        zorder: Matplotlib draw order for the layer.
        **style: Overrides merged over the per-kind defaults and
            forwarded to the underlying collection. Use polygon keys for
            polygon layers (`facecolors`, `edgecolors`, `linewidths`),
            line keys for line layers (`colors`, `linewidths`), and
            `Axes.scatter` keys for `populated_places` (`s`, `color`,
            `marker`).

    Returns:
        matplotlib.axes.Axes: The same axes, for chaining.

    Raises:
        TypeError: If `ax` is not a matplotlib Axes.
        ValueError: If `layer` or `resolution` is unknown, `layer` is not
            published at `resolution` (`urban_areas` at `"110m"`), or `crs`
            is not a valid CRS.
        ImportError: If `crs` requires reprojection but `pyproj` is not
            installed.
        ConnectionError: If the asset must be downloaded and the fetch
            fails.

    Examples:
        - Overlay a coastline and country borders on a lon/lat map
            (downloads each layer on first use, then caches it):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.basemap.reference import add_features
            >>> fig, ax = plt.subplots()
            >>> ax.set_xlim(-20, 40); ax.set_ylim(0, 60)  # doctest: +SKIP
            >>> ax = add_features(ax, "coastline", "50m", colors="navy")  # doctest: +SKIP
            >>> ax = add_features(ax, "borders", "50m")  # doctest: +SKIP

            ```
        - Mark the cities, styled with `Axes.scatter` keywords:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.basemap.reference import add_features
            >>> fig, ax = plt.subplots()
            >>> ax.set_xlim(-20, 40); ax.set_ylim(0, 60)  # doctest: +SKIP
            >>> ax = add_features(ax, "populated_places", s=4, color="red")  # doctest: +SKIP
            >>> len(ax.collections[0].get_offsets())  # doctest: +SKIP
            243

            ```
        - Unknown layers are rejected before any download:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.basemap.reference import add_features
            >>> fig, ax = plt.subplots()
            >>> add_features(ax, "countries")
            Traceback (most recent call last):
                ...
            ValueError: Unknown layer 'countries'. Choose from ['coastline', 'land', 'ocean', 'rivers', 'lakes', 'borders', 'states', 'urban_areas', 'populated_places'].

            ```
    """
    _validate_axes(ax)
    geoms = [feature["geometry"] for feature in _load_features(layer, resolution)]
    transformer = None if _is_4326(crs) else _make_transformer(crs)  # type: ignore[arg-type]

    kind = _LAYERS[layer][1]
    opts = {**_FEATURE_STYLE[kind], **style}

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    collection: Any
    if kind == "point":
        # `scatter` refuses two spellings of one property, so a default gives
        # way when the caller uses another name for it.
        if "c" in style:
            opts.pop("color", None)
        if {"linewidth", "lw"} & style.keys():
            opts.pop("linewidths", None)
        ax.scatter(*_point_offsets(geoms, transformer).T, zorder=zorder, **opts)
    elif kind == "polygon":
        collection = PathCollection(
            _polygon_paths(geoms, transformer), zorder=zorder, **opts
        )
        collection.set_transform(ax.transData)
        ax.add_collection(collection)
    else:
        collection = LineCollection(
            _line_segments(geoms, transformer), zorder=zorder, **opts
        )
        ax.add_collection(collection)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return ax
