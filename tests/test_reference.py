"""Tests for cleopatra.basemap.reference.

Covers `add_relief` / `add_features` and their helpers. No test hits the
network: assets are pre-written into a temporary cache directory
(`CLEOPATRA_CACHE_DIR`) so `_download` short-circuits to the cached file
and the real read/parse/draw path is exercised offline.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.plot

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402

from cleopatra.basemap import reference  # noqa: E402
from cleopatra.basemap.reference import (  # noqa: E402
    _cache_dir,
    _is_4326,
    _paths,
    add_features,
    add_relief,
    available_layers,
    available_relief_resolutions,
    available_resolutions,
    natural_earth,
    natural_earth_points,
    natural_earth_polygons,
    relief,
)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the reference cache at a temp dir for the duration of a test."""
    monkeypatch.setenv("CLEOPATRA_CACHE_DIR", str(tmp_path))
    return tmp_path


def test_cache_dir_delegates_to_config_and_creates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_cache_dir` resolves via `Config.get_cache_dir` and creates the dir.

    The resolution is owned by `cleopatra.config.Config`; this download-path
    helper adds only the create-on-use `mkdir`.
    """
    target = tmp_path / "nested" / "cache"
    monkeypatch.setenv("CLEOPATRA_CACHE_DIR", str(target))
    assert not target.exists(), "precondition: cache dir does not exist yet"

    result = _cache_dir()

    assert result == target, "should resolve to the CLEOPATRA_CACHE_DIR target"
    assert target.is_dir(), "_cache_dir should create the directory on use"


def _write_layer(cache: Path, stem: str, resolution: str, geometry: dict) -> None:
    """Write a one-feature gzipped GeoJSON asset into the cache."""
    collection = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": geometry}],
    }
    path = cache / f"ne_{resolution}_{stem}.geojson.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(collection, fh)


@pytest.fixture
def places(cache: Path) -> Path:
    """Cache a three-city 50m populated-places asset, attributes included."""
    rows = [
        (12.4814, 41.8979, "Rome", "Italy", "Admin-0 capital", 0, 3339000),
        (32.5335, 0.5835, "Bombo", "Uganda", "Admin-1 region capital", 10, 75000),
        (-73.982, 40.752, "New York", "United States of America", "Populated place")
        + (0, 19040000),
    ]
    keys = ("name", "adm0name", "featurecla", "scalerank", "pop_max")
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": dict(zip(keys, attributes, strict=True)),
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
            }
            for lon, lat, *attributes in rows
        ],
    }
    path = cache / "ne_50m_populated_places.geojson.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(collection, fh)
    return cache


# --- discovery helpers ------------------------------------------------------


def test_available_layers():
    assert available_layers() == [
        "coastline",
        "land",
        "ocean",
        "rivers",
        "lakes",
        "borders",
        "states",
        "urban_areas",
        "populated_places",
    ]


def test_available_resolutions():
    assert available_resolutions() == ["110m", "50m", "10m"]


def test_available_relief_resolutions():
    assert available_relief_resolutions() == ["low", "medium"]


# --- geometry flattening ----------------------------------------------------


def test_paths_polygon_drops_holes():
    geom = {
        "type": "Polygon",
        "coordinates": [
            [[0, 0], [2, 0], [2, 2], [0, 0]],
            [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 0.5]],
        ],
    }
    parts = _paths(geom)
    assert len(parts) == 1
    assert parts[0].shape == (4, 2)


def test_paths_multipolygon_one_per_part():
    geom = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[0, 0], [1, 0], [1, 1], [0, 0]]],
            [[[5, 5], [6, 5], [6, 6], [5, 5]]],
        ],
    }
    assert [p.shape for p in _paths(geom)] == [(4, 2), (4, 2)]


def test_paths_multilinestring():
    geom = {
        "type": "MultiLineString",
        "coordinates": [[[0, 0], [1, 1]], [[2, 2], [3, 3], [4, 4]]],
    }
    assert [p.shape for p in _paths(geom)] == [(2, 2), (3, 2)]


def test_paths_unsupported_type_raises():
    with pytest.raises(ValueError, match="Unsupported geometry type"):
        _paths({"type": "GeometryCollection", "coordinates": []})


def test_is_4326():
    assert _is_4326(None)
    assert _is_4326(4326)
    assert _is_4326("EPSG:4326")
    assert _is_4326("epsg:4326")
    assert not _is_4326(3857)
    assert not _is_4326("EPSG:3857")


# --- natural_earth ----------------------------------------------------------


def test_natural_earth_reads_cached_lines(cache: Path):
    _write_layer(
        cache,
        "coastline",
        "110m",
        {
            "type": "MultiLineString",
            "coordinates": [[[0, 0], [10, 10]], [[5, 5], [6, 7]]],
        },
    )
    parts = natural_earth("coastline", "110m")
    assert len(parts) == 2
    assert all(p.ndim == 2 and p.shape[1] == 2 for p in parts)


def test_natural_earth_skips_null_geometry(cache: Path):
    collection = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": None},
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
            },
        ],
    }
    with gzip.open(
        cache / "ne_110m_coastline.geojson.gz", "wt", encoding="utf-8"
    ) as fh:
        json.dump(collection, fh)
    parts = natural_earth("coastline", "110m")
    assert len(parts) == 1


def test_natural_earth_unknown_layer():
    with pytest.raises(ValueError, match="Unknown layer"):
        natural_earth("rivers_and_roads", "110m")


def test_natural_earth_unknown_resolution():
    with pytest.raises(ValueError, match="Unknown resolution"):
        natural_earth("coastline", "1m")


def test_natural_earth_reads_state_lines(cache: Path):
    """`states` reads the admin-1 boundary-lines asset."""
    _write_layer(
        cache,
        "admin_1_states_provinces_lines",
        "50m",
        {"type": "LineString", "coordinates": [[-104, 41], [-104, 45]]},
    )
    parts = natural_earth("states", "50m")
    assert [p.tolist() for p in parts] == [[[-104, 41], [-104, 45]]]


def test_natural_earth_places_are_single_vertex_parts(places: Path):
    """A point layer gives one `(1, 2)` part per point."""
    parts = natural_earth("populated_places", "50m")
    assert [p.shape for p in parts] == [(1, 2)] * 3
    assert parts[0].tolist() == [[12.4814, 41.8979]]


@pytest.mark.parametrize("fetch", [natural_earth, natural_earth_polygons])
def test_unpublished_resolution_is_rejected_before_download(
    cache: Path, monkeypatch: pytest.MonkeyPatch, fetch
):
    """Natural Earth has no 110m urban areas: say so instead of failing on a 404."""

    def no_download(*args, **kwargs):
        raise AssertionError("must not try to download")

    monkeypatch.setattr(reference, "_download", no_download)
    with pytest.raises(
        ValueError, match="'urban_areas' is not published at '110m'"
    ) as exc:
        fetch("urban_areas", "110m")
    assert "['50m', '10m']" in str(exc.value), "should list what is available"


# --- natural_earth_points ---------------------------------------------------


def test_natural_earth_points_returns_coordinates_and_attributes(places: Path):
    """Coordinates and attributes line up, one row per place."""
    lonlat, attributes = natural_earth_points("populated_places", "50m")
    assert lonlat.shape == (3, 2)
    assert lonlat[1].tolist() == [32.5335, 0.5835]
    assert attributes["name"].tolist() == ["Rome", "Bombo", "New York"]
    assert attributes["pop_max"].tolist() == [3339000, 75000, 19040000]


def test_natural_earth_points_can_be_filtered_with_a_mask(places: Path):
    """The attribute arrays index the coordinates, e.g. to keep only capitals."""
    lonlat, attributes = natural_earth_points("populated_places", "50m")
    capitals = attributes["featurecla"] == "Admin-0 capital"
    assert attributes["name"][capitals].tolist() == ["Rome"]
    assert lonlat[capitals].tolist() == [[12.4814, 41.8979]]


@pytest.mark.parametrize("layer", ["coastline", "land"])
def test_natural_earth_points_rejects_other_layers(cache: Path, layer: str):
    """Line and polygon layers have no points and are rejected before download."""
    with pytest.raises(ValueError, match="not a point layer") as exc:
        natural_earth_points(layer)
    assert "['populated_places']" in str(exc.value), "should list the point layers"


def test_natural_earth_points_skips_rows_without_geometry(cache: Path):
    """A feature with no geometry drops its attributes too, so rows stay aligned."""
    features = [
        {"properties": {"name": "Nowhere"}, "geometry": None},
        {
            "properties": {"name": "Rome"},
            "geometry": {"type": "Point", "coordinates": [12.5, 41.9]},
        },
    ]
    path = cache / "ne_110m_populated_places.geojson.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": features}, fh)
    lonlat, attributes = natural_earth_points()
    assert lonlat.tolist() == [[12.5, 41.9]]
    assert attributes["name"].tolist() == ["Rome"]


def test_natural_earth_points_unknown_resolution(cache: Path):
    """An unknown resolution is rejected with the list of valid ones."""
    with pytest.raises(ValueError, match="Unknown resolution '1m'"):
        natural_earth_points("populated_places", "1m")


def test_natural_earth_points_unknown_layer(cache: Path):
    """An unknown layer is rejected with the shared 'Unknown layer' message."""
    with pytest.raises(ValueError, match="Unknown layer"):
        natural_earth_points("continents")


# --- natural_earth_polygons -------------------------------------------------


def test_natural_earth_polygons_keeps_holes(cache: Path):
    """A polygon layer returns `[exterior, *holes]`, unlike `natural_earth`."""
    geom = {
        "type": "Polygon",
        "coordinates": [
            [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
            [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]],
        ],
    }
    _write_layer(cache, "ocean", "110m", geom)
    polys = natural_earth_polygons("ocean", "110m")
    assert len(polys) == 1, "one ring-group for the single polygon part"
    assert polys[0][0].tolist() == [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], (
        "the exterior ring comes first, with its coordinates preserved"
    )
    assert polys[0][1].tolist() == [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]], (
        "the hole ring follows the exterior, with its coordinates preserved"
    )
    exterior_only = natural_earth("ocean", "110m")
    assert len(exterior_only) == 1, "natural_earth yields one part for the polygon"
    assert exterior_only[0].shape == (5, 2), (
        "natural_earth returns the exterior ring only (no hole) for the same geometry"
    )


def test_natural_earth_polygons_no_holes_is_single_ring(cache: Path):
    """A hole-free polygon yields a one-element `[exterior]` group."""
    geom = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
    }
    _write_layer(cache, "land", "110m", geom)
    polys = natural_earth_polygons("land", "110m")
    assert [len(group) for group in polys] == [1], "no holes -> single exterior ring"


def test_natural_earth_polygons_multipolygon_one_group_per_part(cache: Path):
    """A MultiPolygon returns one `[exterior, *holes]` group per sub-polygon."""
    geom = {
        "type": "MultiPolygon",
        "coordinates": [
            [
                [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
                [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]],
            ],
            [[[6, 6], [7, 6], [7, 7], [6, 7], [6, 6]]],
        ],
    }
    _write_layer(cache, "ocean", "110m", geom)
    polys = natural_earth_polygons("ocean", "110m")
    assert [len(group) for group in polys] == [2, 1], (
        "first part has one hole, second part none"
    )


def test_natural_earth_polygons_aggregates_across_features(cache: Path):
    """Separate features in one layer are concatenated into one result list."""
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                },
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[5, 5], [8, 5], [8, 8], [5, 5]],
                        [[6, 6], [7, 6], [7, 7], [6, 6]],
                    ],
                },
            },
        ],
    }
    with gzip.open(cache / "ne_110m_land.geojson.gz", "wt", encoding="utf-8") as fh:
        json.dump(collection, fh)
    polys = natural_earth_polygons("land", "110m")
    assert [len(group) for group in polys] == [1, 2], (
        "two features aggregate to two ring-groups (second feature carries a hole)"
    )


@pytest.mark.parametrize(
    "layer", ["coastline", "rivers", "borders", "states", "populated_places"]
)
def test_natural_earth_polygons_rejects_other_layers(cache: Path, layer: str):
    """Line and point layers have no interior and are rejected before download."""
    with pytest.raises(ValueError, match="not a polygon layer") as exc:
        natural_earth_polygons(layer)
    assert "['land', 'ocean', 'lakes', 'urban_areas']" in str(exc.value), (
        "the error lists the valid polygon layers"
    )


def test_natural_earth_polygons_unknown_layer(cache: Path):
    """An unknown layer is rejected with the shared 'Unknown layer' message."""
    with pytest.raises(ValueError, match="Unknown layer"):
        natural_earth_polygons("continents", "110m")


def test_natural_earth_polygons_unknown_resolution(cache: Path):
    """A known polygon layer with a bad resolution is rejected."""
    with pytest.raises(ValueError, match="Unknown resolution"):
        natural_earth_polygons("ocean", "1m")


# --- add_features -----------------------------------------------------------


def test_add_features_line_layer(cache: Path):
    _write_layer(
        cache,
        "coastline",
        "110m",
        {"type": "MultiLineString", "coordinates": [[[0, 0], [10, 10], [20, 5]]]},
    )
    fig, ax = plt.subplots()
    ax.plot([0, 20], [0, 10])
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    out = add_features(ax, "coastline", "110m", colors="navy")
    assert out is ax
    lcs = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(lcs) == 1
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    plt.close(fig)


def test_add_features_polygon_layer(cache: Path):
    _write_layer(
        cache,
        "land",
        "110m",
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]],
        },
    )
    fig, ax = plt.subplots()
    ax.plot([0, 10], [0, 10])
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    add_features(ax, "land", "110m", facecolors="0.7")
    assert any(isinstance(c, PathCollection) for c in ax.collections)
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    plt.close(fig)


def test_add_features_polygon_hole_renders_as_cutout(cache: Path):
    """A polygon with a hole must leave the hole unfilled (H1 regression)."""
    _write_layer(
        cache,
        "ocean",
        "110m",
        {
            "type": "Polygon",
            "coordinates": [
                [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],  # exterior
                [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]],  # hole
            ],
        },
    )
    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")
    add_features(ax, "ocean", "110m", facecolors="black", edgecolors="none")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    height, width, _ = buf.shape

    def pixel(x_frac: float, y_frac: float) -> np.ndarray:
        # y is flipped: buffer row 0 is the top of the figure.
        return buf[int((1 - y_frac) * height) - 1, int(x_frac * width) - 1, :3]

    # The exterior ring is filled (dark); the hole's centre is the white
    # background — i.e. the hole is cut out, not painted over (H1).
    assert pixel(0.1, 0.1).sum() < 60
    assert pixel(0.5, 0.5).sum() > 600
    plt.close(fig)


def test_add_features_zorder_and_style_passthrough(cache: Path):
    """`zorder` and `**style` overrides reach the underlying collection."""
    _write_layer(
        cache,
        "coastline",
        "110m",
        {"type": "LineString", "coordinates": [[0, 0], [10, 10]]},
    )
    fig, ax = plt.subplots()
    ax.plot([0, 10], [0, 10])
    add_features(ax, "coastline", "110m", zorder=5, linewidths=2.5)
    lc = next(c for c in ax.collections if isinstance(c, LineCollection))
    assert lc.get_zorder() == 5, f"zorder not forwarded: {lc.get_zorder()}"
    assert lc.get_linewidths()[0] == 2.5, (
        f"linewidth not forwarded: {lc.get_linewidths()}"
    )
    plt.close(fig)


def test_add_features_bad_axes():
    with pytest.raises(TypeError, match="matplotlib.axes.Axes"):
        add_features(object(), "coastline", "110m")


def test_add_features_unknown_layer():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="Unknown layer"):
        add_features(ax, "nope", "110m")
    plt.close(fig)


def test_add_features_urban_areas(cache: Path):
    """Urban areas draw as filled polygons."""
    _write_layer(
        cache,
        "urban_areas",
        "50m",
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
    )
    fig, ax = plt.subplots()
    add_features(ax, "urban_areas", "50m")
    assert len(ax.collections[0].get_paths()) == 1
    plt.close(fig)


def test_add_features_places_draw_one_marker_each(places: Path):
    """Places draw as markers at their coordinates, leaving the limits alone."""
    fig, ax = plt.subplots()
    ax.set(xlim=(-10, 40), ylim=(-5, 50))
    assert add_features(ax, "populated_places", "50m", zorder=4) is ax
    markers = ax.collections[0]
    np.testing.assert_allclose(
        markers.get_offsets(),
        [[12.4814, 41.8979], [32.5335, 0.5835], [-73.982, 40.752]],
    )
    assert markers.get_zorder() == 4
    assert ax.get_xlim() == (-10, 40), "x limits must not move to fit New York"
    assert ax.get_ylim() == (-5, 50), "y limits must not move"
    plt.close(fig)


@pytest.mark.parametrize("key", ["color", "facecolors", "c"])
def test_add_features_places_style_overrides_default(places: Path, key: str):
    """Marker colour and size can be overridden with the usual scatter keys."""
    fig, ax = plt.subplots()
    add_features(ax, "populated_places", "50m", s=25, **{key: "red"})
    markers = ax.collections[0]
    assert markers.get_facecolor()[0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert markers.get_sizes().tolist() == [25]
    plt.close(fig)


@pytest.mark.parametrize("key", ["linewidths", "linewidth", "lw"])
def test_add_features_places_accept_every_line_width_spelling(places: Path, key: str):
    """The default width gives way to any of matplotlib's names for it."""
    fig, ax = plt.subplots()
    add_features(ax, "populated_places", "50m", **{key: 2})
    assert ax.collections[0].get_linewidths().tolist() == [2]
    plt.close(fig)


@pytest.mark.parametrize("marker", ["o", "+", "x"])
def test_add_features_places_are_visible_with_any_marker(places: Path, marker: str):
    """Line-only markers such as `+` have no face, so they need a line width."""
    fig, ax = plt.subplots()
    ax.set(xlim=(-180, 180), ylim=(-90, 90))
    ax.axis("off")
    add_features(ax, "populated_places", "50m", marker=marker, s=100)
    fig.canvas.draw()
    assert (np.asarray(fig.canvas.buffer_rgba())[..., 0] < 200).any(), "drew nothing"
    plt.close(fig)


def test_add_features_places_override_does_not_change_the_default(places: Path):
    """Overriding the style in one call leaves the next call's default alone."""
    fig, ax = plt.subplots()
    add_features(ax, "populated_places", "50m", c="red", lw=2)
    add_features(ax, "populated_places", "50m")
    default = ax.collections[1]
    np.testing.assert_allclose(default.get_facecolor()[0], [0.2, 0.2, 0.2, 1.0])
    assert default.get_linewidths().tolist() == [0.5]
    plt.close(fig)


def test_add_features_reprojects_places(cache: Path):
    """A place lands at its Web Mercator position, x from lon and y from lat."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _write_layer(
        cache, "populated_places", "50m", {"type": "Point", "coordinates": [10, 45]}
    )
    fig, ax = plt.subplots()
    add_features(ax, "populated_places", "50m", crs=3857)
    np.testing.assert_allclose(
        ax.collections[0].get_offsets(), [[1113194.9, 5621521.5]], atol=1.0
    )
    plt.close(fig)


def test_add_features_reproject_places_drops_nonfinite(cache: Path):
    """A place on the far side of an orthographic globe is left out."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _write_layer(
        cache, "populated_places", "50m", {"type": "Point", "coordinates": [180, 0]}
    )
    fig, ax = plt.subplots()
    add_features(ax, "populated_places", "50m", crs="+proj=ortho +lat_0=0 +lon_0=0")
    assert len(ax.collections[0].get_offsets()) == 0
    plt.close(fig)


def test_add_features_reproject(cache: Path):
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _write_layer(
        cache,
        "coastline",
        "110m",
        {"type": "LineString", "coordinates": [[0, 0], [10, 0]]},
    )
    fig, ax = plt.subplots()
    ax.plot([0, 2e6], [0, 1e6])
    add_features(ax, "coastline", "110m", crs=3857)
    verts = ax.collections[0].get_paths()[0].vertices
    # lon=0 maps to x=0 in EPSG:3857; lon=10 maps to ~1.11e6 m.
    assert abs(verts[0][0]) < 1.0
    assert verts[1][0] > 1.0e6
    plt.close(fig)


def test_add_features_reproject_polygon_drops_nonfinite_at_poles(cache: Path):
    """Reprojecting a pole-touching polygon to 3857 must not emit inf (M1)."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _write_layer(
        cache,
        "land",
        "110m",
        {
            "type": "Polygon",
            "coordinates": [[[-10, -90], [10, -90], [10, -80], [-10, -80], [-10, -90]]],
        },
    )
    fig, ax = plt.subplots()
    ax.plot([0, 1e6], [0, 1e6])
    add_features(ax, "land", "110m", crs=3857)
    pc = next(c for c in ax.collections if isinstance(c, PathCollection))
    for path in pc.get_paths():
        assert np.isfinite(path.vertices).all()
    plt.close(fig)


def test_add_features_reproject_line_drops_nonfinite_at_poles(cache: Path):
    """A meridian line through the pole keeps only its finite span (M1)."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _write_layer(
        cache,
        "coastline",
        "110m",
        {"type": "LineString", "coordinates": [[0, -90], [0, -80], [0, 0], [0, 80]]},
    )
    fig, ax = plt.subplots()
    ax.plot([0, 1e6], [0, 1e6])
    add_features(ax, "coastline", "110m", crs=3857)
    lc = next(c for c in ax.collections if isinstance(c, LineCollection))
    segments = lc.get_segments()
    assert segments  # the finite span survived
    for seg in segments:
        assert np.isfinite(seg).all()
    plt.close(fig)


def test_natural_earth_corrupt_cache_self_heals(cache: Path):
    """A poisoned (non-gzip) cache file is removed so a retry re-fetches (L1)."""
    bad = cache / "ne_110m_coastline.geojson.gz"
    bad.write_bytes(b"this is not gzip data")
    with pytest.raises(OSError, match="removed"):
        natural_earth("coastline", "110m")
    assert not bad.exists()


def test_natural_earth_non_featurecollection_cache_self_heals(cache: Path):
    """Valid gzip+JSON that is not a FeatureCollection is also removed (L1)."""
    bad = cache / "ne_110m_coastline.geojson.gz"
    with gzip.open(bad, "wt", encoding="utf-8") as fh:
        json.dump({"message": "Not Found"}, fh)
    with pytest.raises(OSError, match="removed"):
        natural_earth("coastline", "110m")
    assert not bad.exists()


# --- relief -----------------------------------------------------------------


def test_relief_unknown_resolution():
    with pytest.raises(ValueError, match="Unknown relief resolution"):
        relief("ultra")


def test_add_relief(cache: Path):
    Image = pytest.importorskip(
        "PIL.Image", reason="Pillow not installed (tiles extra)"
    )
    arr = (np.random.default_rng(0).random((10, 20, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(cache / "ne_hypso_rgb_720x360.png")

    fig, ax = plt.subplots()
    ax.set_xlim(-20, 40)
    ax.set_ylim(0, 60)
    out = add_relief(ax, "low")
    assert out is ax
    assert len(ax.images) == 1
    assert ax.get_xlim() == (-20.0, 40.0)
    img = ax.images[0]
    assert tuple(img.get_extent()) == (-180.0, 180.0, -90.0, 90.0)
    plt.close(fig)


def test_add_relief_passes_imshow_params(cache: Path):
    """`alpha`, `zorder`, and `interpolation` are forwarded to `imshow`."""
    Image = pytest.importorskip(
        "PIL.Image", reason="Pillow not installed (tiles extra)"
    )
    arr = (np.random.default_rng(2).random((4, 8, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(cache / "ne_hypso_rgb_720x360.png")

    fig, ax = plt.subplots()
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    add_relief(ax, "low", alpha=0.5, zorder=-3, interpolation="nearest")
    img = ax.images[0]
    assert img.get_alpha() == 0.5, f"alpha not forwarded: {img.get_alpha()}"
    assert img.get_zorder() == -3, f"zorder not forwarded: {img.get_zorder()}"
    assert img.get_interpolation() == "nearest", (
        f"interpolation not forwarded: {img.get_interpolation()}"
    )
    plt.close(fig)


def test_add_relief_custom_extent(cache: Path):
    Image = pytest.importorskip(
        "PIL.Image", reason="Pillow not installed (tiles extra)"
    )
    arr = (np.random.default_rng(1).random((4, 8, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(cache / "ne_hypso_rgb_720x360.png")

    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    add_relief(ax, "low", extent=(0, 0, 10, 10))
    # (0, 0, 10, 10) is in-bounds, so it exercises the crop branch: the
    # degree-scale box crops the 4x8 fixture to a single pixel, placed at that
    # pixel's SNAPPED edges (true scale) -- which extend past the raw request,
    # pinning the #177 true-scale registration.
    assert np.asarray(ax.images[0].get_array()).shape[:2] == (1, 1)
    assert tuple(ax.images[0].get_extent()) == (0.0, 45.0, 0.0, 45.0)
    plt.close(fig)


def _blue_west_red_east_relief(cache: Path) -> None:
    """Write a synthetic relief PNG: blue western half, red eastern half."""
    Image = pytest.importorskip(
        "PIL.Image", reason="Pillow not installed (tiles extra)"
    )
    # The filename is the fixed relief cache key; the tiny 8x4 array stands in
    # for the real 720x360 asset (dimensions are read from content, not name).
    arr = np.zeros((4, 8, 3), dtype="uint8")
    arr[:, :4] = (0, 0, 255)  # western half blue
    arr[:, 4:] = (255, 0, 0)  # eastern half red
    Image.fromarray(arr).save(cache / "ne_hypso_rgb_720x360.png")


def test_add_relief_lonlat_extent_crops_not_stretches(cache: Path):
    """A lon/lat sub-region extent crops the relief (issue #177) rather than
    stretching the whole global image onto the box."""
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(0, 180)
    ax.set_ylim(-90, 90)
    add_relief(ax, "low", extent=(0, -90, 180, 90))  # eastern hemisphere
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[1] < 8, f"extent should crop, got full width {placed.shape}"
    assert placed.shape[0] == 4, (
        f"full-latitude extent must not crop rows, got {placed.shape}"
    )
    assert (placed[..., 0] == 255).all() and (placed[..., 2] == 0).all(), (
        "the cropped region should be the red eastern half only"
    )
    plt.close(fig)


def _red_north_blue_south_relief(cache: Path) -> None:
    """Write a synthetic relief PNG: red northern (top) rows, blue southern."""
    Image = pytest.importorskip(
        "PIL.Image", reason="Pillow not installed (tiles extra)"
    )
    # The filename is the fixed relief cache key; the tiny 8x4 array stands in
    # for the real 720x360 asset (dimensions are read from content, not name).
    arr = np.zeros((4, 8, 3), dtype="uint8")
    arr[:2] = (255, 0, 0)  # northern (top) rows red
    arr[2:] = (0, 0, 255)  # southern (bottom) rows blue
    Image.fromarray(arr).save(cache / "ne_hypso_rgb_720x360.png")


def test_add_relief_lonlat_extent_crops_northern_rows(cache: Path):
    """A northern-hemisphere extent crops the top rows (north-up +
    `origin="upper"`) rather than flipping or stretching latitude."""
    _red_north_blue_south_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-180, 180)
    ax.set_ylim(0, 90)
    add_relief(ax, "low", extent=(-180, 0, 180, 90))  # northern hemisphere
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[0] < 4, (
        f"extent should crop rows, got full height {placed.shape}"
    )
    assert placed.shape[1] == 8, "full-longitude extent keeps all columns"
    assert (placed[..., 0] == 255).all() and (placed[..., 2] == 0).all(), (
        "the cropped region should be the red northern rows only"
    )
    plt.close(fig)


def test_add_relief_non_lonlat_extent_still_stretches(cache: Path):
    """An extent outside the lon/lat bounds (e.g. projected metres) keeps the
    whole-image stretch placement."""
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(1e6, 2e6)
    ax.set_ylim(6e6, 7e6)
    add_relief(ax, "low", extent=(1e6, 6e6, 2e6, 7e6))  # metres, out of bounds
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[:2] == (
        4,
        8,
    ), f"non-lon/lat extent should keep full image, got {placed.shape}"
    assert tuple(ax.images[0].get_extent()) == (1e6, 2e6, 6e6, 7e6)
    plt.close(fig)


def test_add_relief_crs_4326_places_without_warp(cache: Path):
    """An explicit crs=4326 keeps the lon/lat path (RGB, no reprojection)."""
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    add_relief(ax, "low", crs=4326)
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[2] == 3, f"4326 path should stay RGB, got {placed.shape}"
    plt.close(fig)


def test_add_relief_non_4326_crs_warps_and_aligns(cache: Path):
    """A non-4326 crs warps the relief into that CRS, keeping the west/east
    (longitude) order of the source."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-2e7, 2e7)  # ~full-world EPSG:3857 metres
    ax.set_ylim(-1e7, 1e7)
    add_relief(ax, "low", crs=3857)
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[2] == 4, f"warp path should be RGBA, got {placed.shape}"
    w = placed.shape[1]
    west = placed[:, : w // 4].reshape(-1, 4)
    east = placed[:, -(w // 4) :].reshape(-1, 4)
    west = west[west[:, 3] > 0]
    east = east[east[:, 3] > 0]
    assert west.size and east.size, "expected opaque cells on both strips"
    assert (west[:, 2] > west[:, 0]).all(), "western strip should stay blue"
    assert (east[:, 0] > east[:, 2]).all(), "eastern strip should stay red"
    plt.close(fig)


def test_add_relief_non_4326_explicit_extent_tall_box(cache: Path):
    """A non-4326 crs with an explicit, taller-than-wide extent warps to that
    box (exercises the explicit-extent and aspect<1 grid-sizing branches)."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-1e6, 1e6)
    ax.set_ylim(-2e7, 2e7)
    add_relief(ax, "low", extent=(-1e6, -2e7, 1e6, 2e7), crs=3857)
    placed = np.asarray(ax.images[0].get_array())
    assert placed.shape[2] == 4, f"warp path should be RGBA, got {placed.shape}"
    assert placed.shape[0] > placed.shape[1], "a tall box should be taller than wide"
    assert tuple(ax.images[0].get_extent()) == (-1e6, 1e6, -2e7, 2e7)
    plt.close(fig)


def test_add_relief_non_4326_masks_out_of_domain(cache: Path):
    """Cells outside the target CRS's domain (an orthographic disc) are left
    transparent instead of crashing."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-1e7, 1e7)
    ax.set_ylim(-1e7, 1e7)
    add_relief(ax, "low", crs="+proj=ortho +lat_0=0 +lon_0=0 +datum=WGS84")
    alpha = np.asarray(ax.images[0].get_array())[..., 3]
    assert (alpha == 0).any(), "corners outside the ortho disc should be transparent"
    assert (alpha > 0).any(), "the disc centre should be opaque"
    plt.close(fig)


def test_add_relief_non_4326_bakes_alpha(cache: Path):
    """On the warp path, alpha is baked into the RGBA alpha channel (imshow
    gets no scalar alpha=)."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    _blue_west_red_east_relief(cache)
    fig, ax = plt.subplots()
    ax.set_xlim(-2e7, 2e7)
    ax.set_ylim(-1e7, 1e7)
    add_relief(ax, "low", crs=3857, alpha=0.5)
    alpha = np.asarray(ax.images[0].get_array())[..., 3]
    # This full-world 3857 box is entirely in-domain, so every cell is opaque
    # at the baked byte round(0.5 * 255) == 128 -- assert that exactly.
    assert set(np.unique(alpha)) == {128}, f"alpha not baked to 128: {np.unique(alpha)}"
    assert ax.images[0].get_alpha() is None, "warp path must not set a scalar alpha"
    plt.close(fig)


def test_add_relief_non_4326_requires_pyproj(
    cache: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without pyproj, a non-4326 crs raises an actionable ImportError."""
    _blue_west_red_east_relief(cache)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "pyproj" else real_find_spec(name),
    )
    fig, ax = plt.subplots()
    ax.set_xlim(-2e7, 2e7)
    ax.set_ylim(-1e7, 1e7)
    with pytest.raises(ImportError, match="pyproj"):
        add_relief(ax, "low", crs=3857)
    plt.close(fig)


def test_add_relief_bad_axes():
    with pytest.raises(TypeError, match="matplotlib.axes.Axes"):
        add_relief(object())


def test_relief_corrupt_cache_self_heals(cache: Path):
    """A poisoned (non-image) relief cache file is removed on read (L1)."""
    pytest.importorskip("PIL.Image", reason="Pillow not installed (tiles extra)")
    bad = cache / "ne_hypso_rgb_720x360.png"
    bad.write_bytes(b"this is not a png")
    with pytest.raises(OSError, match="removed"):
        relief("low")
    assert not bad.exists()


# --- download guard ---------------------------------------------------------


def test_download_rejects_non_http(tmp_path: Path):
    with pytest.raises(ValueError, match="non-http"):
        reference._download("ftp://example.com/x.gz", tmp_path / "x.gz")


def test_download_returns_cached(tmp_path: Path):
    dest = tmp_path / "cached.bin"
    dest.write_bytes(b"already here")
    # No network: a cached file is returned untouched even for a bogus URL.
    assert reference._download("https://nope.invalid/cached.bin", dest) == dest
    assert dest.read_bytes() == b"already here"


def test_download_streams_to_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A successful download is streamed to `dest`, leaving no `.part` file."""
    payload = b"reference-asset-bytes"
    monkeypatch.setattr(
        reference,
        "urlopen_http",
        lambda request, timeout=None: io.BytesIO(payload),
    )
    dest = tmp_path / "asset.bin"
    out = reference._download("https://example.com/asset.bin", dest)
    assert out == dest
    assert dest.read_bytes() == payload
    assert not (tmp_path / "asset.bin.part").exists()


def test_download_failure_raises_and_cleans_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A persistent failure retries, then raises ConnectionError and cleans up."""
    calls = []

    def boom(request, timeout=None):
        calls.append(1)
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(reference, "urlopen_http", boom)
    monkeypatch.setattr(reference.time, "sleep", lambda seconds: None)
    dest = tmp_path / "asset.bin"
    with pytest.raises(ConnectionError, match="Failed to download"):
        reference._download("https://example.com/asset.bin", dest, retries=3)
    assert len(calls) == 3
    assert not dest.exists()
    assert not (tmp_path / "asset.bin.part").exists()


def test_download_retries_transient_failure_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A transient failure on the first attempt is retried and then succeeds."""
    payload = b"reference-asset-bytes"
    attempts = []

    def flaky_then_ok(request, timeout=None):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.URLError("temporary hiccup")
        return io.BytesIO(payload)

    monkeypatch.setattr(reference, "urlopen_http", flaky_then_ok)
    monkeypatch.setattr(reference.time, "sleep", lambda seconds: None)
    dest = tmp_path / "asset.bin"
    out = reference._download("https://example.com/asset.bin", dest, retries=3)
    assert out == dest
    assert dest.read_bytes() == payload
    assert len(attempts) == 2
    assert not (tmp_path / "asset.bin.part").exists()


# --- helpers: geometry, orientation, finite runs ----------------------------


def test_polygons_multipolygon_keeps_rings():
    geom = {
        "type": "MultiPolygon",
        "coordinates": [
            [
                [[0, 0], [1, 0], [1, 1], [0, 0]],
                [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.2]],
            ],
            [[[5, 5], [6, 5], [6, 6], [5, 5]]],
        ],
    }
    polys = reference._polygons(geom)
    assert [len(p) for p in polys] == [2, 1]


def test_polygons_non_polygon_returns_empty():
    assert (
        reference._polygons({"type": "LineString", "coordinates": [[0, 0], [1, 1]]})
        == []
    )


def test_signed_area_sign():
    ccw = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    assert reference._signed_area(ccw) > 0
    assert reference._signed_area(ccw[::-1]) < 0


def test_orient_forces_requested_winding():
    ccw = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    assert reference._signed_area(reference._orient(ccw, ccw=True)) > 0
    assert reference._signed_area(reference._orient(ccw, ccw=False)) < 0
    # Already-correct winding is returned unchanged (no needless copy/flip).
    assert np.array_equal(reference._orient(ccw, ccw=True), ccw)


@pytest.mark.parametrize(
    "rows, expected_lengths",
    [
        ([], []),
        ([[0, 0]], []),
        ([[0, 0], [1, 1]], [2]),
        ([[0, 0], [1, 1], [np.inf, 0], [2, 2], [3, 3]], [2, 2]),
        ([[np.inf, np.inf], [1, 1], [2, 2]], [2]),
        ([[0, 0], [1, 1], [np.inf, 0], [2, 2]], [2]),
        ([[0, 0], [np.inf, 0], [2, 2], [3, 3]], [2]),
    ],
)
def test_finite_runs(rows, expected_lengths):
    """`_finite_runs` keeps maximal finite spans of length >= 2."""
    arr = np.array(rows, dtype=float).reshape(-1, 2) if rows else np.empty((0, 2))
    runs = reference._finite_runs(arr)
    assert [len(r) for r in runs] == expected_lengths
    for run in runs:
        assert np.isfinite(run).all()


def test_compound_path_empty_returns_none():
    assert reference._compound_path([]) is None


def test_polygon_paths_skips_degenerate_rings():
    """A polygon whose only ring has < 3 points yields no drawable path."""
    geom = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]}
    assert reference._polygon_paths([geom], None) == []


# --- dependency guards ------------------------------------------------------


def test_relief_requires_pillow(monkeypatch: pytest.MonkeyPatch):
    """`relief` raises a helpful ImportError when Pillow is unavailable."""
    monkeypatch.setattr(reference, "_PILLOW_AVAILABLE", False)
    with pytest.raises(ImportError, match="Pillow"):
        relief("low")


def test_make_transformer_requires_pyproj(monkeypatch: pytest.MonkeyPatch):
    """`_make_transformer` raises ImportError when pyproj is unavailable."""
    real_find_spec = reference.importlib.util.find_spec
    monkeypatch.setattr(
        reference.importlib.util,
        "find_spec",
        lambda name: None if name == "pyproj" else real_find_spec(name),
    )
    with pytest.raises(ImportError, match="pyproj"):
        reference._make_transformer(3857)


def test_make_transformer_invalid_crs_raises_valueerror():
    """An unparseable CRS surfaces a wrapped ValueError, not a pyproj error (L2)."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    with pytest.raises(ValueError, match="Invalid CRS"):
        reference._make_transformer("not-a-real-crs")


def test_reproject_arr_roundtrip():
    """`_reproject_arr` maps EPSG:4326 lon/lat into the target CRS."""
    pytest.importorskip("pyproj", reason="pyproj not installed (tiles extra)")
    transformer = reference._make_transformer(3857)
    out = reference._reproject_arr(np.array([[0.0, 0.0], [10.0, 0.0]]), transformer)
    assert out.shape == (2, 2)
    assert abs(out[0, 0]) < 1.0
    assert out[1, 0] > 1.0e6
