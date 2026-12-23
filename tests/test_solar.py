"""Tests for `cleopatra.basemap.solar`.

Covers the CRS-free solar geometry (`subsolar_point`, `terminator`,
`night_polygon`), the artists (`tissot_circles`, `add_nightshade`, `add_tissot`),
the module constants, and the antimeridian/pole helpers.

Astronomical expectations are checked against tolerances that comfortably exceed
the low-precision NOAA/Meeus model's error budget: solar declination reaches the
obliquity (~23.44 deg) at the solstices and ~0 deg at the equinoxes, the
subsolar point tracks apparent solar time (~15 deg/hour westward), and the night
region always covers ~half the sphere.
"""

import warnings
from datetime import UTC, datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.path import Path as MplPath

from cleopatra.basemap import solar
from cleopatra.basemap.solar import (
    DEFAULT_REFRACTION,
    DEFAULT_TERMINATOR_SAMPLES,
    DEFAULT_TISSOT_SAMPLES,
    MEAN_EARTH_RADIUS_M,
    add_nightshade,
    add_tissot,
    night_mask,
    night_polygon,
    solar_altitude,
    subsolar_point,
    terminator,
    tissot_circles,
)

# 2026 solstices/equinoxes (UTC), accurate to a few minutes -- fine for the
# tolerances used below.
MAR_EQUINOX = datetime(2026, 3, 20, 14, 46, tzinfo=UTC)
JUN_SOLSTICE = datetime(2026, 6, 21, 8, 25, tzinfo=UTC)
SEP_EQUINOX = datetime(2026, 9, 23, 0, 5, tzinfo=UTC)
DEC_SOLSTICE = datetime(2026, 12, 21, 20, 50, tzinfo=UTC)

# Obliquity of the ecliptic (max |declination|) in degrees.
OBLIQUITY_DEG = 23.44


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to bound memory."""
    yield
    plt.close("all")


def _angular_distance_deg(lon0, lat0, lon, lat):
    """Return the great-circle distance (deg) from ``(lon0, lat0)`` to points.

    Args:
        lon0: Centre longitude in degrees (scalar).
        lat0: Centre latitude in degrees (scalar).
        lon: Longitude(s) in degrees (scalar or array).
        lat: Latitude(s) in degrees (scalar or array).

    Returns:
        numpy.ndarray: Angular distance(s) in degrees.
    """
    lon0r, lat0r, lonr, latr = (np.radians(v) for v in (lon0, lat0, lon, lat))
    cos_d = np.sin(lat0r) * np.sin(latr) + np.cos(lat0r) * np.cos(latr) * np.cos(
        lonr - lon0r
    )
    return np.degrees(np.arccos(np.clip(cos_d, -1.0, 1.0)))


def _great_circle_altitude(lon, lat, when):
    """Return the solar altitude (deg) via an independent haversine oracle.

    Oracle for `solar_altitude`: the altitude equals 90 deg minus the
    great-circle distance from the subsolar point, with the distance computed by
    the haversine formula -- a structurally different expression from the
    production law-of-cosines, so a swapped term or sign error is not mirrored.

    Args:
        lon: Longitude(s) in degrees (scalar or array).
        lat: Latitude(s) in degrees (scalar or array).
        when: The instant whose subsolar point anchors the distance.

    Returns:
        numpy.ndarray: Solar altitude(s) in degrees.
    """
    sub_lon, sub_lat = subsolar_point(when)
    lat_r = np.radians(np.asarray(lat, dtype=float))
    sub_lat_r = np.radians(sub_lat)
    half_dlat = (lat_r - sub_lat_r) / 2.0
    half_dlon = np.radians(np.asarray(lon, dtype=float) - sub_lon) / 2.0
    hav = (
        np.sin(half_dlat) ** 2
        + np.cos(lat_r) * np.cos(sub_lat_r) * np.sin(half_dlon) ** 2
    )
    return 90.0 - np.degrees(2.0 * np.arcsin(np.sqrt(hav)))


def _sphere_fraction(rings):
    """Return the fraction of the sphere enclosed by lon/lat ``rings``.

    Uses the spherical-excess ("shoelace on the sphere") formula, wrapping each
    longitude step into ``(-pi, pi]`` so antimeridian seam edges do not blow up.

    Args:
        rings: Sequence of ``(m, 2)`` lon/lat arrays.

    Returns:
        float: Enclosed area as a fraction of the full sphere.
    """
    total = 0.0
    for ring in rings:
        lon = np.radians(ring[:, 0])
        lat = np.radians(ring[:, 1])
        if not (np.isclose(lon[0], lon[-1]) and np.isclose(lat[0], lat[-1])):
            lon = np.append(lon, lon[0])
            lat = np.append(lat, lat[0])
        dlon = np.diff(lon)
        dlon = (dlon + np.pi) % (2 * np.pi) - np.pi
        total += np.sum(dlon * (2 + np.sin(lat[:-1]) + np.sin(lat[1:]))) / 2.0
    return abs(total) / (4 * np.pi)


def _fill_night_fraction(rings):
    """Return the rasterised night fraction of the sphere by filling ``rings``.

    Unlike `_sphere_fraction` (a shoelace on lon/lat that cancels an
    antimeridian smear), this does a real point-in-polygon fill on a lon/lat
    grid, cos-lat weighted, so a ring smeared across the map inflates the result.

    Args:
        rings: Sequence of ``(m, 2)`` lon/lat arrays.

    Returns:
        float: Filled area as a cos-lat-weighted fraction of the sphere.
    """
    lon = np.linspace(-179.5, 179.5, 720)
    lat = np.linspace(-89.5, 89.5, 360)
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    points = np.column_stack([grid_lon.ravel(), grid_lat.ravel()])
    inside = np.zeros(len(points), dtype=bool)
    for ring in rings:
        inside |= MplPath(ring).contains_points(points)
    weights = np.cos(np.radians(grid_lat)).ravel()
    return float((inside * weights).sum() / weights.sum())


class TestModuleConstants:
    """Tests for the module-level default constants."""

    @pytest.mark.parametrize(
        "name, value",
        [
            ("DEFAULT_REFRACTION", -0.83),
            ("DEFAULT_TERMINATOR_SAMPLES", 720),
            ("DEFAULT_TISSOT_SAMPLES", 64),
            ("MEAN_EARTH_RADIUS_M", 6_371_008.8),
        ],
    )
    def test_constant_values(self, name, value):
        """Test the public constants hold their documented values.

        Args:
            name: Attribute name on the module.
            value: Expected value.

        Test scenario:
            Each constant should keep the value the API advertises so callers
            can rely on the defaults.
        """
        actual = getattr(solar, name)
        assert actual == value, f"{name} expected {value}, got {actual}"

    def test_earth_radius_is_realistic(self):
        """Test the mean Earth radius is a plausible metre value.

        Test scenario:
            The IUGG mean radius should sit between 6.36e6 and 6.38e6 m.
        """
        assert 6.36e6 < MEAN_EARTH_RADIUS_M < 6.38e6, (
            f"MEAN_EARTH_RADIUS_M out of range: {MEAN_EARTH_RADIUS_M}"
        )


class TestSubsolarPoint:
    """Tests for subsolar_point."""

    @pytest.mark.parametrize(
        "when, expected_lat",
        [
            (JUN_SOLSTICE, OBLIQUITY_DEG),
            (DEC_SOLSTICE, -OBLIQUITY_DEG),
            (MAR_EQUINOX, 0.0),
            (SEP_EQUINOX, 0.0),
        ],
    )
    def test_declination_at_solstices_and_equinoxes(self, when, expected_lat):
        """Test the subsolar latitude equals the solar declination.

        Args:
            when: Datetime of a solstice or equinox.
            expected_lat: Expected declination in degrees.

        Test scenario:
            Declination should reach +/-23.44 deg at the solstices and ~0 deg at
            the equinoxes, within 0.1 deg of the expected value.
        """
        _, lat = subsolar_point(when)
        assert abs(lat - expected_lat) < 0.1, f"declination {lat} != {expected_lat}"

    @pytest.mark.parametrize("month", [3, 6, 9, 12])
    def test_longitude_near_zero_at_noon_utc(self, month):
        """Test the subsolar longitude is near 0 at 12:00 UTC.

        Args:
            month: Month to test at day 21, 12:00 UTC.

        Test scenario:
            At solar-clock noon UTC the subsolar meridian is near Greenwich; the
            equation of time keeps it within ~5 deg of 0.
        """
        lon, _ = subsolar_point(datetime(2026, month, 21, 12, 0, tzinfo=UTC))
        assert abs(lon) < 5.0, f"noon subsolar lon should be near 0, got {lon}"

    def test_longitude_moves_west_with_time(self):
        """Test the subsolar longitude moves ~15 deg west per hour.

        Test scenario:
            One hour of rotation moves the subsolar meridian ~15 deg westward
            (Earth turns 360 deg/24 h), within 0.1 deg over a non-wrapping step.
        """
        t0 = datetime(2026, 6, 21, 12, 0, tzinfo=UTC)
        lon0, _ = subsolar_point(t0)
        lon1, _ = subsolar_point(t0 + timedelta(hours=1))
        assert abs((lon1 - lon0) - (-15.0)) < 0.1, f"hourly step {lon1 - lon0} != -15"

    @pytest.mark.parametrize(
        "when",
        [
            datetime(2026, 1, 1, 3, 30, tzinfo=UTC),
            datetime(2026, 6, 21, 8, 25, tzinfo=UTC),
            datetime(2026, 11, 15, 23, 59, tzinfo=UTC),
        ],
    )
    def test_output_ranges_and_types(self, when):
        """Test subsolar_point returns floats in the documented ranges.

        Args:
            when: Datetime to evaluate.

        Test scenario:
            Longitude in (-180, 180], latitude in [-90, 90], both plain floats.
        """
        lon, lat = subsolar_point(when)
        assert isinstance(lon, float), f"lon not a float: {type(lon)}"
        assert isinstance(lat, float), f"lat not a float: {type(lat)}"
        assert -180.0 < lon <= 180.0, f"lon out of range: {lon}"
        assert -90.0 <= lat <= 90.0, f"lat out of range: {lat}"

    def test_naive_datetime_treated_as_utc(self):
        """Test a naive datetime is interpreted as UTC.

        Test scenario:
            A tz-naive datetime should give the same result as the identical
            UTC-aware datetime.
        """
        naive = datetime(2026, 6, 21, 12, 0)
        aware = datetime(2026, 6, 21, 12, 0, tzinfo=UTC)
        assert subsolar_point(naive) == pytest.approx(subsolar_point(aware)), (
            "naive datetime should be treated as UTC"
        )

    def test_aware_non_utc_datetime_is_converted(self):
        """Test an aware non-UTC datetime is converted to UTC first.

        Test scenario:
            14:00 at UTC+02:00 is the same instant as 12:00 UTC and must give the
            same subsolar point.
        """
        plus_two = datetime(2026, 6, 21, 14, 0, tzinfo=timezone(timedelta(hours=2)))
        utc = datetime(2026, 6, 21, 12, 0, tzinfo=UTC)
        assert subsolar_point(plus_two) == pytest.approx(subsolar_point(utc)), (
            "non-UTC datetime should convert to UTC"
        )


class TestSolarAltitude:
    """Tests for solar_altitude."""

    def test_peaks_at_the_subsolar_point(self):
        """Test the altitude is +90 degrees directly under the sun.

        Test scenario:
            At the subsolar point the sun is overhead, so its altitude must be
            +90 degrees.
        """
        when = JUN_SOLSTICE
        sub_lon, sub_lat = subsolar_point(when)
        # arcsin has near-infinite slope at 1, so the ~1e-16 roundoff in
        # sin^2+cos^2 amplifies to ~1e-6 deg (platform-dependent); 1e-4 clears it.
        assert float(solar_altitude(sub_lon, sub_lat, when)) == pytest.approx(
            90.0, abs=1e-4
        ), "the sun is overhead at the subsolar point"

    def test_is_minus_90_at_the_antipode(self):
        """Test the altitude is -90 degrees at the antipode of the sun.

        Test scenario:
            The point opposite the subsolar point is the solar nadir, where the
            altitude is -90 degrees.
        """
        when = JUN_SOLSTICE
        sub_lon, sub_lat = subsolar_point(when)
        # arcsin has near-infinite slope at -1; the sin^2+cos^2 roundoff amplifies
        # to ~1e-6 deg (platform-dependent), so allow 1e-4 as at the subsolar peak.
        assert float(solar_altitude(sub_lon + 180.0, -sub_lat, when)) == pytest.approx(
            -90.0, abs=1e-4
        ), "the solar nadir is at the subsolar point's antipode"

    def test_is_zero_on_the_geometric_terminator(self):
        """Test the altitude is ~0 along the refraction=0 terminator.

        Test scenario:
            The geometric terminator (refraction 0) is the locus where the sun is
            exactly on the horizon, so the altitude there must be ~0 everywhere.
        """
        when = MAR_EQUINOX
        ring = terminator(when, refraction=0.0, n=180)
        altitudes = solar_altitude(ring[:, 0], ring[:, 1], when)
        assert np.allclose(altitudes, 0.0, atol=1e-6), (
            "the geometric terminator is where the sun sits on the horizon"
        )

    @pytest.mark.parametrize("shape", [(), (5,), (4, 3)])
    def test_broadcasts_to_the_input_shape(self, shape):
        """Test the result takes the broadcast shape of lon and lat.

        Test scenario:
            Scalar, 1-D, and 2-D lon/lat inputs should each yield a result of the
            matching broadcast shape.
        """
        rng = np.random.default_rng(0)
        lon = rng.uniform(-180.0, 180.0, size=shape)
        lat = rng.uniform(-90.0, 90.0, size=shape)
        altitude = solar_altitude(lon, lat, JUN_SOLSTICE)
        assert altitude.shape == shape, "result should take the broadcast shape"
        assert np.all(np.abs(altitude) <= 90.0 + 1e-9), "altitude stays in [-90, 90]"

    def test_broadcasts_scalar_against_array(self):
        """Test a scalar lon broadcasts against an array lat, element for element.

        Test scenario:
            A single longitude paired with a column of latitudes broadcasts to
            the array's shape, and each value must equal the per-element altitude
            of the manually broadcast pair (not merely have the right shape).
        """
        when = JUN_SOLSTICE
        lon, lat = 0.0, np.linspace(-90.0, 90.0, 7)
        altitude = solar_altitude(lon, lat, when)
        lon_b, lat_b = np.broadcast_arrays(np.asarray(lon), lat)
        expected = _great_circle_altitude(lon_b, lat_b, when)
        assert altitude.shape == (7,), "scalar lon broadcasts against the lat array"
        assert np.allclose(altitude, expected, atol=1e-9), (
            "each broadcast value equals the independent great-circle altitude"
        )

    def test_non_finite_input_yields_nan(self):
        """Test a non-finite lon/lat propagates to nan without warning.

        Test scenario:
            An off-globe pixel (inf/nan coordinate) should come back as nan at
            that position while finite neighbours keep real altitudes.
        """
        lon = np.array([0.0, np.inf, np.nan])
        lat = np.array([0.0, 10.0, 10.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            altitude = solar_altitude(lon, lat, JUN_SOLSTICE)
        assert np.isfinite(altitude[0]), "a finite input keeps a real altitude"
        assert np.all(np.isnan(altitude[1:])), "non-finite inputs become nan"

    def test_matches_the_great_circle_altitude(self):
        """Test the altitude equals 90 deg minus the great-circle distance to the sun.

        Test scenario:
            For a spread of points the altitude must equal the independent
            haversine oracle (90 deg minus the angular distance to the subsolar
            point), which does not reuse the production law-of-cosines, so a
            swapped term or sign error would be caught.
        """
        when = JUN_SOLSTICE
        lon = np.array([-120.0, -30.0, 45.0, 170.0])
        lat = np.array([-60.0, -10.0, 25.0, 80.0])
        expected = _great_circle_altitude(lon, lat, when)
        assert np.allclose(solar_altitude(lon, lat, when), expected, atol=1e-9), (
            "altitude should be 90 deg minus the haversine distance to the subsolar point"
        )

    def test_subsolar_altitude_stays_finite_across_instants(self):
        """Test the subsolar altitude is a finite +90 across many instants.

        Test scenario:
            The clip(-1, 1) guard exists so a 1-ULP overshoot of the dot product
            at the subsolar point cannot turn arcsin into nan; across a year of
            instants the altitude at each instant's own subsolar point must be a
            finite ~90 deg, with no warning.
        """
        base = datetime(2026, 1, 1, tzinfo=UTC)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for days in range(0, 366):
                when = base + timedelta(days=days, hours=(days * 7) % 24)
                sub_lon, sub_lat = subsolar_point(when)
                altitude = solar_altitude(sub_lon, sub_lat, when)
                assert np.isfinite(altitude), f"finite subsolar altitude at {when}"
                # arcsin has near-infinite slope at 1, so the ~1e-16 roundoff in
                # sin^2+cos^2 amplifies to ~1e-6 deg here; 1e-4 stays well clear of
                # that platform-dependent noise while still catching a gross error.
                assert float(altitude) == pytest.approx(90.0, abs=1e-4), (
                    f"subsolar altitude is ~90 deg at {when}"
                )

    def test_returns_ndarray_for_scalar_inputs(self):
        """Test a scalar call returns a 0-D ndarray, matching the annotation.

        Test scenario:
            The declared return type is np.ndarray; a scalar lon/lat must give a
            genuine 0-D ndarray (not a bare numpy scalar) while staying usable as
            a float.
        """
        result = solar_altitude(0.0, 0.0, JUN_SOLSTICE)
        assert isinstance(result, np.ndarray), f"expected ndarray, got {type(result)}"
        assert result.ndim == 0, f"a scalar call is 0-D, got ndim {result.ndim}"
        assert np.isfinite(float(result)), "the 0-D result is still usable as a float"


class TestNightMask:
    """Tests for night_mask."""

    def test_day_at_subsolar_night_at_antipode(self):
        """Test the subsolar point is day and its antipode is night.

        Test scenario:
            The sun is overhead at the subsolar point (not night) and at the
            nadir at the antipode (night).
        """
        when = JUN_SOLSTICE
        sub_lon, sub_lat = subsolar_point(when)
        assert not bool(night_mask(sub_lon, sub_lat, when)), "subsolar point is day"
        assert bool(night_mask(sub_lon + 180.0, -sub_lat, when)), "antipode is night"

    def test_classifies_rings_of_known_altitude(self):
        """Test night_mask against an independently-built ring of known altitude.

        Test scenario:
            A `terminator` ring built at -30 deg altitude (via `_small_circle`'s
            bearing geometry, not the solar_altitude dot-product) must be all
            night for a -6 deg threshold and all day for a -45 deg threshold --
            an oracle that does not restate night_mask's own implementation.
        """
        when = JUN_SOLSTICE
        ring = terminator(when, refraction=-30.0, n=120)
        lon, lat = ring[:, 0], ring[:, 1]
        assert np.all(night_mask(lon, lat, when, refraction=-6.0)), (
            "-30 deg altitude is below a -6 deg threshold -> night"
        )
        assert not np.any(night_mask(lon, lat, when, refraction=-45.0)), (
            "-30 deg altitude is above a -45 deg threshold -> day"
        )

    def test_mask_fills_about_half_the_grid(self):
        """Test roughly half of an equal-area-ish grid is in night.

        Test scenario:
            On a dense lon/lat grid near the equator the terminator splits day
            from night, so the night fraction should be about one half.
        """
        when = MAR_EQUINOX
        lon, lat = np.meshgrid(
            np.linspace(-180.0, 180.0, 361), np.linspace(-10.0, 10.0, 21)
        )
        fraction = float(np.mean(night_mask(lon, lat, when)))
        assert 0.4 < fraction < 0.6, "about half of the near-equator grid is in night"

    @pytest.mark.parametrize("refraction", [-0.83, -6.0, -12.0, -18.0])
    def test_lower_refraction_shrinks_the_night(self, refraction):
        """Test a deeper twilight threshold never grows the night region.

        Test scenario:
            As refraction drops (civil -> nautical -> astronomical) fewer points
            count as night, so the night count is monotonically non-increasing.
        """
        when = JUN_SOLSTICE
        lon, lat = np.meshgrid(
            np.linspace(-180.0, 180.0, 73), np.linspace(-85.0, 85.0, 37)
        )
        count_default = int(np.sum(night_mask(lon, lat, when, refraction=-0.83)))
        count_here = int(np.sum(night_mask(lon, lat, when, refraction=refraction)))
        assert count_here <= count_default, (
            "a deeper terminator threshold cannot enlarge the night region"
        )

    def test_non_finite_input_is_not_night(self):
        """Test an off-globe (non-finite) sample is left out of the mask.

        Test scenario:
            A nan/inf coordinate has a nan altitude, and ``nan < refraction`` is
            False, so it must not be masked as night.
        """
        lon = np.array([0.0, np.inf, np.nan])
        lat = np.array([0.0, 0.0, 0.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mask = night_mask(lon + 180.0, lat, JUN_SOLSTICE)
        assert not np.any(mask[1:]), "non-finite samples are never night"

    def test_result_is_boolean(self):
        """Test the mask dtype is boolean.

        Test scenario:
            The returned field is a mask, so its dtype must be bool for scalar
            and array inputs alike.
        """
        assert night_mask(0.0, 0.0, JUN_SOLSTICE).dtype == bool, "scalar mask is bool"
        grid = night_mask(np.zeros(3), np.zeros(3), JUN_SOLSTICE)
        assert grid.dtype == bool, "array mask is bool"

    @pytest.mark.parametrize("refraction", [0.5, 1.0, -90.0, -120.0])
    def test_invalid_refraction_raises(self, refraction):
        """Test an out-of-range refraction is rejected.

        Test scenario:
            refraction must be in (-90, 0]; a positive value or <= -90 raises
            ValueError, matching terminator.
        """
        with pytest.raises(ValueError, match="refraction must be in"):
            night_mask(0.0, 0.0, JUN_SOLSTICE, refraction=refraction)

    def test_zero_refraction_is_accepted(self):
        """Test refraction=0 (the geometric terminator) is a valid threshold.

        Test scenario:
            0 is the inclusive upper bound of the valid range, so it must not
            raise and must classify the sub-horizon side as night.
        """
        when = JUN_SOLSTICE
        sub_lon, sub_lat = subsolar_point(when)
        assert bool(night_mask(sub_lon + 180.0, -sub_lat, when, refraction=0.0)), (
            "refraction=0 is accepted and the nadir is below the horizon"
        )

    def test_returns_ndarray_for_scalar_inputs(self):
        """Test a scalar call returns a 0-D boolean ndarray, matching the annotation.

        Test scenario:
            night_mask is annotated np.ndarray; a scalar lon/lat must give a
            genuine 0-D bool ndarray (not a bare numpy scalar) while staying
            usable as a bool.
        """
        result = night_mask(0.0, 0.0, JUN_SOLSTICE)
        assert isinstance(result, np.ndarray), f"expected ndarray, got {type(result)}"
        assert result.ndim == 0, f"a scalar call is 0-D, got ndim {result.ndim}"
        assert result.dtype == bool, f"the mask is boolean, got {result.dtype}"


class TestTerminator:
    """Tests for terminator."""

    def test_default_shape_and_closed_ring(self):
        """Test the default terminator shape and that the ring is closed.

        Test scenario:
            Default n=720 gives a (720, 2) array whose last vertex equals the
            first (a closed curve).
        """
        term = terminator(JUN_SOLSTICE)
        assert term.shape == (DEFAULT_TERMINATOR_SAMPLES, 2), f"shape {term.shape}"
        assert np.allclose(term[0], term[-1]), "terminator ring is not closed"

    @pytest.mark.parametrize("n", [8, 90, 360])
    def test_custom_sample_count(self, n):
        """Test the sample count is honoured.

        Args:
            n: Requested number of vertices.

        Test scenario:
            The returned array should have exactly ``n`` rows.
        """
        term = terminator(JUN_SOLSTICE, n=n)
        assert term.shape == (n, 2), f"expected ({n}, 2), got {term.shape}"

    def test_longitudes_within_range(self):
        """Test terminator longitudes are wrapped to (-180, 180].

        Test scenario:
            No vertex longitude may fall outside the half-open lon range.
        """
        term = terminator(DEC_SOLSTICE)
        assert np.all(term[:, 0] > -180.0), "terminator longitude <= -180"
        assert np.all(term[:, 0] <= 180.0), "terminator longitude > 180"
        assert np.all(np.abs(term[:, 1]) <= 90.0), (
            "terminator latitudes out of [-90, 90]"
        )

    @pytest.mark.parametrize("refraction", [0.0, DEFAULT_REFRACTION, -6.0, -18.0])
    def test_points_lie_at_expected_distance(self, refraction):
        """Test every terminator point is 90-refraction deg from the subsolar point.

        Args:
            refraction: Solar altitude defining the terminator.

        Test scenario:
            By definition the terminator is the small circle at angular distance
            ``90 - refraction`` from the subsolar point; all vertices must match
            to numerical precision.
        """
        lon_s, lat_s = subsolar_point(JUN_SOLSTICE)
        term = terminator(JUN_SOLSTICE, refraction=refraction, n=180)
        dist = _angular_distance_deg(lon_s, lat_s, term[:, 0], term[:, 1])
        assert np.allclose(dist, 90.0 - refraction, atol=1e-6), (
            f"distances not {90.0 - refraction}: min {dist.min()}, max {dist.max()}"
        )

    def test_passes_through_poles_at_equinox(self):
        """Test the geometric terminator reaches both poles at an equinox.

        Test scenario:
            The refraction=0 terminator is the great circle whose pole is the
            subsolar point, so its extreme latitudes are +/-(90 - |lat_s|). At an
            equinox (declination ~0) that is ~+/-90, i.e. it passes through the
            poles. ``n=721`` is odd so bearings 0 and pi (the extremes) are both
            sampled exactly.
        """
        _, lat_s = subsolar_point(MAR_EQUINOX)
        reach = 90.0 - abs(lat_s)
        term = terminator(MAR_EQUINOX, refraction=0.0, n=721)
        assert reach > 89.9, f"equinox subsolar lat too large: {lat_s}"
        assert term[:, 1].max() == pytest.approx(reach, abs=0.05), (
            f"north extreme {term[:, 1].max()} != {reach}"
        )
        assert term[:, 1].min() == pytest.approx(-reach, abs=0.05), (
            f"south extreme {term[:, 1].min()} != {-reach}"
        )

    @pytest.mark.parametrize("refraction", [0.1, 5.0, -90.0, -100.0])
    def test_invalid_refraction_raises(self, refraction):
        """Test out-of-domain refraction values are rejected.

        Args:
            refraction: An invalid solar altitude in degrees.

        Test scenario:
            Positive refraction is not a terminator and -90 or below is
            degenerate; both must raise ValueError rather than mis-branch.
        """
        with pytest.raises(ValueError, match="refraction"):
            terminator(JUN_SOLSTICE, refraction=refraction)

    @pytest.mark.parametrize("n", [0, 1, 2, 3])
    def test_too_few_samples_raises(self, n):
        """Test a sample count below 4 is rejected.

        Args:
            n: An invalid vertex count.

        Test scenario:
            The ring's duplicated endpoint means n=3 gives only 2 distinct
            vertices (a line), so the fewest that form a real ring is n=4;
            anything below must raise ValueError.
        """
        with pytest.raises(ValueError, match="at least 4"):
            terminator(JUN_SOLSTICE, n=n)

    def test_minimum_valid_sample_count(self):
        """Test n=4 is accepted and yields 3 distinct vertices plus the closure.

        Test scenario:
            n=4 is the smallest non-degenerate ring; its first three vertices are
            distinct and the fourth duplicates the first.
        """
        ring = terminator(JUN_SOLSTICE, n=4)
        assert ring.shape == (4, 2), f"expected (4, 2), got {ring.shape}"
        assert np.allclose(ring[0], ring[-1]), (
            "n=4 ring should close (endpoint duplicates start)"
        )
        assert not np.allclose(ring[0], ring[1]), "vertices 0 and 1 should differ"
        assert not np.allclose(ring[1], ring[2]), "vertices 1 and 2 should differ"
        assert not np.allclose(ring[0], ring[2]), "vertices 0 and 2 should differ"

    def test_finite_at_terminator_through_pole(self):
        """Test the terminator stays finite when it grazes a pole.

        Test scenario:
            Setting refraction to the subsolar latitude places the terminator
            exactly through a pole (lat_s == refraction), where the arcsin
            argument reaches +/-1 and a missing clip would emit NaN vertices.
        """
        lat_s = subsolar_point(DEC_SOLSTICE)[1]
        ring = terminator(DEC_SOLSTICE, refraction=lat_s, n=721)
        assert np.isfinite(ring).all(), (
            "terminator produced non-finite vertices at the pole"
        )
        assert np.all(np.abs(ring[:, 1]) <= 90.0 + 1e-9), (
            "latitude out of range at the pole"
        )


class TestNightPolygon:
    """Tests for night_polygon."""

    def test_returns_list_of_lonlat_rings(self):
        """Test the return type is a list of (m, 2) arrays.

        Test scenario:
            Every element is a 2-column numpy array of vertices.
        """
        rings = night_polygon(JUN_SOLSTICE)
        assert isinstance(rings, list), f"not a list: {rings!r}"
        assert len(rings) >= 1, f"no rings returned: {rings!r}"
        for ring in rings:
            assert ring.ndim == 2, f"ring not 2-D: {ring.shape}"
            assert ring.shape[1] == 2, f"ring not (m, 2): {ring.shape}"

    def test_single_ring_and_dark_pole_when_pole_enclosed(self):
        """Test a solstice yields one ring closed along the dark pole edge.

        Test scenario:
            At the June solstice the south pole is dark, so the night region
            wraps every longitude as a single ring that reaches lat = -90.
        """
        rings = night_polygon(JUN_SOLSTICE)
        assert len(rings) == 1, f"expected 1 ring, got {len(rings)}"
        assert rings[0][:, 1].min() == pytest.approx(-90.0), "south pole edge missing"

    def test_north_pole_dark_at_december_solstice(self):
        """Test the December solstice darkens the north pole.

        Test scenario:
            At the December solstice the north pole is dark, so the single ring
            reaches lat = +90.
        """
        rings = night_polygon(DEC_SOLSTICE)
        assert len(rings) == 1, f"expected 1 ring, got {len(rings)}"
        assert rings[0][:, 1].max() == pytest.approx(90.0), "north pole edge missing"

    def test_two_rings_when_straddling_antimeridian(self):
        """Test an equinox with the antisolar point near +/-180 splits into two rings.

        Test scenario:
            At the March equinox at 12:00 UTC the subsolar point is near lon 0,
            so the night region centres on the antimeridian and splits into two.
        """
        rings = night_polygon(datetime(2026, 3, 20, 12, 0, tzinfo=UTC))
        assert len(rings) == 2, (
            f"expected 2 rings across the antimeridian, got {len(rings)}"
        )

    def test_single_ring_when_not_straddling(self):
        """Test an equinox with the antisolar point near lon 0 stays one ring.

        Test scenario:
            At the March equinox at 00:00 UTC the subsolar point is near +/-180,
            so the night region centres on lon 0 and does not split.
        """
        rings = night_polygon(datetime(2026, 3, 20, 0, 0, tzinfo=UTC))
        assert len(rings) == 1, f"expected 1 ring, got {len(rings)}"

    @pytest.mark.parametrize(
        "when",
        [
            JUN_SOLSTICE,
            DEC_SOLSTICE,
            datetime(2026, 3, 20, 12, 0, tzinfo=UTC),
            datetime(2026, 3, 20, 0, 0, tzinfo=UTC),
            datetime(2026, 9, 23, 6, 0, tzinfo=UTC),
        ],
    )
    def test_night_area_is_about_half_the_sphere(self, when):
        """Test the night region covers ~half the sphere for varied dates.

        Args:
            when: Datetime to evaluate.

        Test scenario:
            The night cap radius is ~89 deg, so its area is ~0.49 of the sphere
            regardless of the pole-enclosed / straddling / single-ring regime.
        """
        frac = _sphere_fraction(night_polygon(when))
        assert 0.47 < frac < 0.51, f"night fraction {frac} not ~0.49 for {when}"

    def test_rings_stay_within_longitude_range(self):
        """Test all ring longitudes stay within [-180, 180].

        Test scenario:
            After the antimeridian split no vertex may exceed the map bounds.
        """
        for when in (JUN_SOLSTICE, datetime(2026, 3, 20, 12, 0, tzinfo=UTC)):
            for ring in night_polygon(when):
                assert np.all(ring[:, 0] >= -180.0 - 1e-9), f"lon < -180 for {when}"
                assert np.all(ring[:, 0] <= 180.0 + 1e-9), f"lon > 180 for {when}"

    def test_custom_sample_count_still_valid(self):
        """Test a small sample count still produces a valid ~half-sphere region.

        Test scenario:
            n=180 should still yield a night area close to half the sphere.
        """
        frac = _sphere_fraction(night_polygon(JUN_SOLSTICE, n=180))
        assert 0.47 < frac < 0.51, f"night fraction {frac} not ~0.49 at n=180"

    @pytest.mark.parametrize(
        "when",
        [
            datetime(2026, 3, 20, 0, 0, tzinfo=UTC),
            datetime(2026, 3, 20, 12, 0, tzinfo=UTC),
            datetime(2026, 3, 20, 18, 0, tzinfo=UTC),
            JUN_SOLSTICE,
            DEC_SOLSTICE,
        ],
    )
    def test_rings_fill_about_half_the_sphere(self, when):
        """Test a real point-in-polygon fill covers ~half the sphere.

        Args:
            when: Datetime to evaluate.

        Test scenario:
            Rasterising the returned rings (not the shoelace area, which cancels
            an antimeridian smear) must give ~0.49, catching the class of bug
            where a straddling ring is smeared across the whole map.
        """
        frac = _fill_night_fraction(night_polygon(when))
        assert 0.46 < frac < 0.52, f"filled night fraction {frac} not ~0.49 for {when}"

    def test_straddling_pieces_do_not_span_the_map(self):
        """Test each straddling piece stays a narrow seam strip, not a whole band.

        Test scenario:
            When the night region splits at the antimeridian, neither piece may
            span close to 360 deg of longitude (that would be the smear bug); the
            two seam-hugging halves are each well under 200 deg wide.
        """
        rings = night_polygon(datetime(2026, 3, 20, 12, 0, tzinfo=UTC))
        assert len(rings) == 2, f"expected 2 straddling rings, got {len(rings)}"
        for ring in rings:
            span = float(ring[:, 0].max() - ring[:, 0].min())
            assert span < 200.0, f"ring spans {span} deg -- smeared across the map"

    @pytest.mark.parametrize("day", [20, 21, 22, 23, 25])
    def test_transition_regime_near_equinox_fills_half(self, day):
        """Test dates straddling the pole-enclosure boundary still fill ~half.

        Args:
            day: Day in March 2026, sweeping the subsolar latitude from ~0 deg
                (equinox, no pole enclosed) past the ``|lat_s| > |refraction|``
                boundary into the pole-enclosed regime a few days later.

        Test scenario:
            The switch between the antimeridian-split and pole-cap branches
            happens near ``|lat_s| == |refraction|`` (~0.83 deg). A real fill must
            stay ~0.49 across that transition, not just at the far-from-boundary
            solstices the other area tests cover.
        """
        frac = _fill_night_fraction(
            night_polygon(datetime(2026, 3, day, 12, 0, tzinfo=UTC))
        )
        assert 0.46 < frac < 0.52, (
            f"filled night fraction {frac} not ~0.49 on 2026-03-{day}"
        )

    def test_invalid_refraction_propagates(self):
        """Test night_polygon rejects out-of-domain refraction via terminator.

        Test scenario:
            refraction > 0 would mis-branch (both poles dark); it must raise
            rather than return a wrong region.
        """
        with pytest.raises(ValueError, match="refraction"):
            night_polygon(JUN_SOLSTICE, refraction=30.0)

    @pytest.mark.parametrize("n", [2, 3])
    def test_too_few_samples_propagates(self, n):
        """Test night_polygon rejects n < 4 via terminator.

        Args:
            n: An invalid vertex count.

        Test scenario:
            A non-degenerate ring needs n >= 4; fewer must raise ValueError.
        """
        with pytest.raises(ValueError, match="at least 4"):
            night_polygon(JUN_SOLSTICE, n=n)


class TestTissotCircles:
    """Tests for tissot_circles."""

    def test_one_ring_per_centre(self):
        """Test one (n, 2) ring is returned per centre, in input order.

        Test scenario:
            Two centres with the default sample count give two 64-vertex rings.
        """
        rings = tissot_circles([0.0, 30.0], [0.0, 45.0], 5e5)
        assert len(rings) == 2, f"expected 2 rings, got {len(rings)}"
        for ring in rings:
            assert ring.shape == (DEFAULT_TISSOT_SAMPLES, 2), f"bad shape {ring.shape}"

    def test_ground_radius_sets_angular_radius(self):
        """Test the ground radius maps to the expected angular radius.

        Test scenario:
            A 500 km circle at the equator origin reaches ~4.5 deg north and
            south (radius_m / MEAN_EARTH_RADIUS_M, in degrees).
        """
        ring = tissot_circles([0.0], [0.0], 5e5, n=361)[0]
        expected = np.degrees(5e5 / MEAN_EARTH_RADIUS_M)
        assert ring[:, 1].max() == pytest.approx(expected, abs=0.05), (
            "north extent wrong"
        )
        assert ring[:, 1].min() == pytest.approx(-expected, abs=0.05), (
            "south extent wrong"
        )

    @pytest.mark.parametrize("n", [8, 32, 128])
    def test_sample_count_honoured(self, n):
        """Test the vertex count matches n.

        Args:
            n: Requested vertices per circle.

        Test scenario:
            The single returned ring has exactly n rows.
        """
        ring = tissot_circles([10.0], [20.0], 3e5, n=n)[0]
        assert ring.shape == (n, 2), f"expected ({n}, 2), got {ring.shape}"

    def test_mismatched_lengths_raise(self):
        """Test unequal lons/lats lengths raise ValueError.

        Test scenario:
            Two longitudes but one latitude is a caller error.
        """
        with pytest.raises(ValueError, match="same shape"):
            tissot_circles([0.0, 10.0], [0.0], 5e5)

    @pytest.mark.parametrize("radius_m", [0.0, -1.0, 1e9])
    def test_invalid_radius_raises(self, radius_m):
        """Test non-positive or super-antipodal radii raise ValueError.

        Args:
            radius_m: An out-of-domain ground radius in metres.

        Test scenario:
            radius_m must be positive and below the antipode (pi * R).
        """
        with pytest.raises(ValueError, match="radius_m"):
            tissot_circles([0.0], [0.0], radius_m)

    @pytest.mark.parametrize("as_type", [list, tuple, np.array])
    def test_one_radius_per_centre(self, as_type):
        """Test each centre is drawn at its own radius, in input order.

        Args:
            as_type: Container the radii are passed in.

        Test scenario:
            100 km and 500 km circles on the equator reach 0.8993 and 4.4966 deg
            north, whichever sequence type carries the radii.
        """
        rings = tissot_circles([0.0, 20.0], [0.0, 0.0], as_type([1e5, 5e5]))
        norths = [round(float(ring[:, 1].max()), 4) for ring in rings]
        assert norths == [0.8993, 4.4966], f"wrong extents: {norths}"

    def test_every_vertex_is_its_own_radius_away(self):
        """Test each ring keeps its own ground distance from its own centre.

        Test scenario:
            Centres at different latitudes with different radii; the haversine
            distance from a centre to each vertex of its ring is that radius.
        """
        lons, lats, radii = [10.0, -60.0], [60.0, -35.0], [2e5, 8e5]
        rings = tissot_circles(lons, lats, radii)
        for lon, lat, radius, ring in zip(lons, lats, radii, rings, strict=True):
            dlon, dlat = np.radians(ring - [lon, lat]).T
            h = (
                np.sin(dlat / 2) ** 2
                + np.cos(np.radians(lat))
                * np.cos(np.radians(ring[:, 1]))
                * np.sin(dlon / 2) ** 2
            )
            distance = 2 * solar.MEAN_EARTH_RADIUS_M * np.arcsin(np.sqrt(h))
            np.testing.assert_allclose(distance, radius, rtol=1e-6)

    def test_invalid_radius_raises_without_centres(self):
        """Test a bad scalar radius raises even when there is nothing to draw."""
        with pytest.raises(ValueError, match="sub-antipodal"):
            tissot_circles([], [], -1.0)

    def test_single_radius_matches_repeated_radius(self):
        """Test one radius gives exactly the rings of that radius repeated.

        Test scenario:
            A scalar applies to every centre, so spelling it out per centre
            must not change a single vertex.
        """
        scalar = tissot_circles([0.0, 30.0], [0.0, 45.0], 5e5)
        repeated = tissot_circles([0.0, 30.0], [0.0, 45.0], [5e5, 5e5])
        for one, other in zip(scalar, repeated, strict=True):
            np.testing.assert_array_equal(one, other)

    @pytest.mark.parametrize("radii", [[1e5, 2e5, 3e5], [1e5], [[1e5, 2e5]]])
    def test_radius_count_must_match_centres(self, radii):
        """Test a radius count that is neither one number nor one per centre raises.

        Args:
            radii: Radii whose shape does not match two centres.

        Test scenario:
            The error names the shape received and the number of centres.
        """
        with pytest.raises(ValueError, match="one per centre") as exc:
            tissot_circles([0.0, 20.0], [0.0, 0.0], radii)
        assert str(np.shape(radii)) in str(exc.value), "should name the radii shape"
        assert "2 centres" in str(exc.value), "should name the number of centres"

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf, 1e9])
    def test_invalid_radius_anywhere_in_the_list_raises(self, bad):
        """Test one bad radius among good ones raises and is named.

        Args:
            bad: An out-of-domain ground radius in metres.

        Test scenario:
            Only the last radius is invalid; the error reports that value.
        """
        with pytest.raises(ValueError, match="sub-antipodal") as exc:
            tissot_circles([0.0, 20.0], [0.0, 0.0], [1e5, bad])
        assert str(exc.value).endswith(f"got {bad}."), f"unexpected: {exc.value}"

    def test_too_few_samples_raise(self):
        """Test n < 4 raises ValueError.

        Test scenario:
            A ring needs at least 4 samples.
        """
        with pytest.raises(ValueError, match="at least 4"):
            tissot_circles([0.0], [0.0], 5e5, n=3)

    def test_circle_crossing_a_pole_stays_finite(self):
        """Test a circle whose radius reaches past a pole is finite and in range.

        Test scenario:
            A ~500 km circle (angular radius ~4.5 deg) centred at 89 deg N
            extends over the north pole; every vertex must be finite, with
            latitude clamped to [-90, 90] and longitude wrapped to (-180, 180].
        """
        ring = tissot_circles([0.0], [89.0], 5e5, n=180)[0]
        assert np.isfinite(ring).all(), (
            "pole-crossing circle produced non-finite vertices"
        )
        assert np.all(np.abs(ring[:, 1]) <= 90.0 + 1e-9), "latitude out of range"
        assert np.all(ring[:, 0] > -180.0), "longitude <= -180"
        assert np.all(ring[:, 0] <= 180.0), "longitude > 180"

    def test_two_dimensional_input_raises(self):
        """Test 2-D lons/lats of matching shape raise a clean ValueError.

        Test scenario:
            Equal-shape 2-D arrays pass the shape check but are not a sequence of
            centres; the ndim guard must raise ValueError, not a bare TypeError.
        """
        with pytest.raises(ValueError, match="1-D"):
            tissot_circles(np.zeros((2, 2)), np.zeros((2, 2)), 5e5)


class TestAddNightshade:
    """Tests for add_nightshade."""

    def test_returns_artist_added_to_axes(self):
        """Test a PolyCollection is returned and registered on the axes.

        Test scenario:
            The night-shade artist is a PolyCollection on the axes with at least
            one polygon.
        """
        _, ax = plt.subplots()
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        art = add_nightshade(ax, JUN_SOLSTICE)
        assert isinstance(art, PolyCollection), f"not a PolyCollection: {type(art)}"
        assert art in ax.collections, "artist not added to the axes"
        assert len(art.get_paths()) >= 1, "no polygons drawn"

    def test_preserves_axis_limits(self):
        """Test the artist does not disturb existing axis limits.

        Test scenario:
            Limits set before the call are unchanged after it.
        """
        _, ax = plt.subplots()
        ax.set_xlim(-20, 40)
        ax.set_ylim(0, 60)
        add_nightshade(ax, MAR_EQUINOX)
        assert ax.get_xlim() == (-20.0, 40.0), f"xlim changed: {ax.get_xlim()}"
        assert ax.get_ylim() == (0.0, 60.0), f"ylim changed: {ax.get_ylim()}"

    def test_transform_is_applied(self):
        """Test a transform callable maps the rings into axes coordinates.

        Test scenario:
            A transform shifting every vertex by +1000 pushes all drawn vertices
            far outside the lon/lat range.
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, JUN_SOLSTICE, transform=lambda a: a + 1000.0)
        verts = np.vstack([p.vertices for p in art.get_paths()])
        assert verts.min() > 800.0, f"transform not applied: min {verts.min()}"

    def test_transform_and_crs_are_mutually_exclusive(self):
        """Test passing both transform and crs raises ValueError.

        Test scenario:
            The two coordinate-mapping paths cannot be combined.
        """
        _, ax = plt.subplots()
        with pytest.raises(ValueError, match="one of"):
            add_nightshade(ax, JUN_SOLSTICE, transform=lambda a: a, crs=3857)

    @pytest.mark.tiles
    def test_crs_reprojects_to_metres(self):
        """Test the crs shortcut reprojects lon/lat into projected coordinates.

        Test scenario:
            crs=3857 (Web Mercator) yields metre-scale vertices well beyond the
            lon/lat range (an equinox is used so no ring reaches the poles, which
            Mercator cannot represent).
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, MAR_EQUINOX, crs=3857)
        verts = np.vstack([p.vertices for p in art.get_paths()])
        assert np.abs(verts[:, 0]).max() > 1e6, "x not reprojected to metres"

    @pytest.mark.tiles
    def test_crs_nonglobal_projection_stays_finite(self):
        """Test a non-global crs drops the out-of-domain far side, staying finite.

        Test scenario:
            An orthographic CRS is undefined for the hemisphere facing away from
            its centre; the solstice night region spans that far side, so pyproj
            returns non-finite (inf) coordinates there. add_nightshade must drop
            those and still draw a non-empty, all-finite fill.
        """
        _, ax = plt.subplots()
        art = add_nightshade(
            ax, JUN_SOLSTICE, crs="+proj=ortho +lat_0=0 +lon_0=0 +datum=WGS84"
        )
        assert len(art.get_paths()) >= 1, "orthographic nightshade drew nothing"
        verts = np.vstack([p.vertices for p in art.get_paths()])
        assert np.isfinite(verts).all(), (
            "reprojected fill still contains non-finite vertices"
        )

    @pytest.mark.tiles
    def test_crs_3857_at_solstice_stays_finite(self):
        """Test the pole-enclosed solstice case reprojects to finite Web Mercator.

        Test scenario:
            At a solstice the night region reaches a pole; EPSG:3857 maps that to
            a large but finite y, so the fill stays finite (a smoke test for the
            pole-enclosed branch the solar.md note warns about).
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, JUN_SOLSTICE, crs=3857)
        verts = np.vstack([p.vertices for p in art.get_paths()])
        assert np.isfinite(verts).all(), (
            "solstice crs=3857 produced non-finite vertices"
        )

    def test_color_keyword_sets_fill(self):
        """Test the `color` shorthand actually colours the fill.

        Test scenario:
            Passing color= must not clash with the default facecolor/edgecolor
            and must set the face colour to the requested value (not the default
            black), so the assertion fails if color= is silently ignored.
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, JUN_SOLSTICE, color="navy")
        assert len(art.get_facecolor()) >= 1, "color= should produce a fill"
        np.testing.assert_allclose(
            art.get_facecolor()[0][:3],
            to_rgba("navy")[:3],
            err_msg="facecolor is not navy (rgb)",
        )

    def test_rejects_non_axes(self):
        """Test a non-Axes first argument raises TypeError.

        Test scenario:
            add_nightshade validates its axes like the other basemap artists.
        """
        with pytest.raises(TypeError):
            add_nightshade("not an axes", JUN_SOLSTICE)

    def test_crs_4326_is_a_noop(self):
        """Test crs=4326 draws the raw lon/lat rings (no reprojection).

        Test scenario:
            EPSG:4326 is the source CRS, so crs=4326 must yield the same vertices
            as the default (no crs), staying within the lon/lat range.
        """
        _, ax_default = plt.subplots()
        _, ax_4326 = plt.subplots()
        default = add_nightshade(ax_default, JUN_SOLSTICE).get_paths()[0].vertices
        as_4326 = (
            add_nightshade(ax_4326, JUN_SOLSTICE, crs=4326).get_paths()[0].vertices
        )
        assert np.allclose(default, as_4326), "crs=4326 should not reproject"
        assert np.abs(as_4326[:, 0]).max() <= 180.0 + 1e-9, (
            "crs=4326 left lon/lat range"
        )

    def test_each_call_returns_its_own_artist(self):
        """Test several calls on one axes each add a distinct artist.

        Test scenario:
            Two calls register two different PolyCollections on the same axes.
        """
        _, ax = plt.subplots()
        first = add_nightshade(ax, JUN_SOLSTICE)
        second = add_nightshade(ax, DEC_SOLSTICE)
        assert first is not second, "calls returned the same artist"
        assert first in ax.collections, "first artist not registered"
        assert second in ax.collections, "second artist not registered"

    def test_zorder_and_style_passthrough(self):
        """Test style kwargs are forwarded to the artist.

        Test scenario:
            zorder and alpha passed by the caller land on the PolyCollection.
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, JUN_SOLSTICE, zorder=7, alpha=0.2)
        assert art.get_zorder() == 7, f"zorder not forwarded: {art.get_zorder()}"
        assert art.get_alpha() == pytest.approx(0.2), (
            f"alpha not forwarded: {art.get_alpha()}"
        )

    def test_transform_may_return_a_plain_list(self):
        """Test a transform returning a non-ndarray (list) is accepted.

        Test scenario:
            The transform result is coerced with np.asarray, so a callable that
            returns a nested list still draws correctly (here shifted by +500).
        """
        _, ax = plt.subplots()
        art = add_nightshade(ax, JUN_SOLSTICE, transform=lambda a: (a + 500.0).tolist())
        verts = np.vstack([p.vertices for p in art.get_paths()])
        assert verts.min() > 300.0, (
            f"list-returning transform not applied: {verts.min()}"
        )

    def test_transform_returning_non_finite_is_dropped(self):
        """Test non-finite vertices from a transform are filtered out.

        Test scenario:
            A transform that maps the northern half of each ring to NaN (as a
            real projection does outside its domain) must be stripped, leaving a
            non-empty, all-finite fill from the southern vertices.
        """
        _, ax = plt.subplots()
        art = add_nightshade(
            ax, JUN_SOLSTICE, transform=lambda a: np.where(a[:, 1:2] > 0.0, np.nan, a)
        )
        paths = art.get_paths()
        assert paths, "expected a fill from the finite (southern) vertices"
        verts = np.vstack([p.vertices for p in paths])
        assert np.isfinite(verts).all(), "non-finite transform output not dropped"

    def test_all_vertices_dropped_yields_empty_artist(self):
        """Test a fully out-of-domain mapping yields a registered but empty artist.

        Test scenario:
            A transform that maps every vertex to NaN leaves each ring with < 3
            finite vertices, so all are dropped; add_nightshade still returns a
            registered PolyCollection, just with zero paths, rather than raising.
        """
        _, ax = plt.subplots()
        art = add_nightshade(
            ax, JUN_SOLSTICE, transform=lambda a: np.full_like(a, np.nan)
        )
        assert len(art.get_paths()) == 0, (
            f"expected 0 paths, got {len(art.get_paths())}"
        )
        assert art in ax.collections, "empty artist not registered"


class TestAddTissot:
    """Tests for add_tissot."""

    @staticmethod
    def _rings():
        """Return two unit-square rings in axes coordinates."""
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        return [square, square + 3.0]

    def test_draws_supplied_rings(self):
        """Test the supplied rings are drawn and the artist registered.

        Test scenario:
            Two rings produce a PolyCollection of two paths on the axes.
        """
        _, ax = plt.subplots()
        art = add_tissot(ax, self._rings())
        assert isinstance(art, PolyCollection), f"not a PolyCollection: {type(art)}"
        assert len(art.get_paths()) == 2, (
            f"expected 2 paths, got {len(art.get_paths())}"
        )
        assert art in ax.collections, "artist not added to the axes"

    def test_outline_only_by_default(self):
        """Test the default style is unfilled (outline only).

        Test scenario:
            With no style overrides the polygons carry no face colour.
        """
        _, ax = plt.subplots()
        art = add_tissot(ax, self._rings())
        face = art.get_facecolor()
        assert len(face) == 0 or np.allclose(face[:, 3], 0.0), (
            "default should be unfilled"
        )

    def test_preserves_axis_limits(self):
        """Test drawing does not disturb existing axis limits.

        Test scenario:
            Limits set before the call are unchanged after it.
        """
        _, ax = plt.subplots()
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        add_tissot(ax, self._rings())
        assert ax.get_xlim() == (-5.0, 5.0), f"xlim changed: {ax.get_xlim()}"
        assert ax.get_ylim() == (-5.0, 5.0), f"ylim changed: {ax.get_ylim()}"

    def test_color_keyword_overrides_outline_default(self):
        """Test the `color` shorthand replaces the split outline defaults.

        Test scenario:
            Passing color= must not clash with the default facecolor/edgecolor.
        """
        _, ax = plt.subplots()
        art = add_tissot(ax, self._rings(), color="crimson")
        assert len(art.get_facecolor()) >= 1, "color= should set a face colour"
        np.testing.assert_allclose(
            art.get_facecolor()[0][:3],
            to_rgba("crimson")[:3],
            err_msg="facecolor is not crimson (rgb)",
        )

    def test_rejects_non_axes(self):
        """Test a non-Axes first argument raises TypeError.

        Test scenario:
            add_tissot validates its axes.
        """
        with pytest.raises(TypeError):
            add_tissot("not an axes", [])

    def test_empty_ellipses_draws_nothing(self):
        """Test an empty ring list yields an artist with no polygons.

        Test scenario:
            add_tissot([]) still returns a registered PolyCollection, just with
            zero paths, rather than raising.
        """
        _, ax = plt.subplots()
        art = add_tissot(ax, [])
        assert len(art.get_paths()) == 0, (
            f"expected 0 paths, got {len(art.get_paths())}"
        )
        assert art in ax.collections, "empty artist not registered"

    def test_rings_with_differing_vertex_counts(self):
        """Test rings of different lengths are all drawn.

        Test scenario:
            A triangle and a pentagon (3 and 5 vertices) produce two paths.
        """
        tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
        theta = np.linspace(0, 2 * np.pi, 5, endpoint=False)
        pentagon = np.column_stack([np.cos(theta), np.sin(theta)]) + 5.0
        _, ax = plt.subplots()
        art = add_tissot(ax, [tri, pentagon])
        assert len(art.get_paths()) == 2, (
            f"expected 2 paths, got {len(art.get_paths())}"
        )

    def test_zorder_passthrough(self):
        """Test style kwargs are forwarded to the artist.

        Test scenario:
            A caller-supplied zorder lands on the PolyCollection.
        """
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        _, ax = plt.subplots()
        art = add_tissot(ax, [square], zorder=9)
        assert art.get_zorder() == 9, f"zorder not forwarded: {art.get_zorder()}"


class TestWrapLongitude:
    """Tests for the private _wrap_longitude helper."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (0.0, 0.0),
            (190.0, -170.0),
            (-190.0, 170.0),
            (180.0, 180.0),
            (-180.0, 180.0),
            (360.0, 0.0),
            (540.0, 180.0),
        ],
    )
    def test_scalar_wrapping(self, value, expected):
        """Test scalar longitudes wrap into (-180, 180].

        Args:
            value: Input longitude in degrees.
            expected: Expected wrapped longitude.

        Test scenario:
            The half-open convention keeps +180 and maps -180 to +180.
        """
        assert float(solar._wrap_longitude(value)) == pytest.approx(expected), (
            f"_wrap_longitude({value}) != {expected}"
        )

    def test_array_wrapping(self):
        """Test array inputs wrap element-wise.

        Test scenario:
            A vector of out-of-range longitudes maps into (-180, 180] with -180
            promoted to +180.
        """
        out = solar._wrap_longitude(
            np.array([-181.0, 181.0, 360.0, -360.0, 180.0, -180.0])
        )
        expected = np.array([179.0, -179.0, 0.0, 0.0, 180.0, 180.0])
        assert np.allclose(out, expected), f"array wrap wrong: {out}"


class TestSplitAntimeridian:
    """Tests for the private _split_antimeridian helper."""

    def test_straddling_ring_splits_in_two(self):
        """Test a ring around the antimeridian splits into two pieces.

        Test scenario:
            A box centred on lon 180 (given wrapped) unwraps to a continuous
            polygon and clips into two rings, one on each side of +/-180.
        """
        ring = np.array(
            [
                [178.0, 10.0],
                [-178.0, 10.0],
                [-178.0, -10.0],
                [178.0, -10.0],
                [178.0, 10.0],
            ]
        )
        rings = solar._split_antimeridian(ring)
        assert len(rings) == 2, f"expected 2 rings, got {len(rings)}"
        for piece in rings:
            assert np.all(piece[:, 0] >= -180.0 - 1e-9), (
                f"piece lon < -180: {piece[:, 0]}"
            )
            assert np.all(piece[:, 0] <= 180.0 + 1e-9), (
                f"piece lon > 180: {piece[:, 0]}"
            )

    def test_non_straddling_ring_stays_single(self):
        """Test a ring away from the antimeridian is returned as one piece.

        Test scenario:
            A box centred on lon 0 clips to a single ring.
        """
        ring = np.array(
            [[-10.0, 10.0], [10.0, 10.0], [10.0, -10.0], [-10.0, -10.0], [-10.0, 10.0]]
        )
        rings = solar._split_antimeridian(ring)
        assert len(rings) == 1, f"expected 1 ring, got {len(rings)}"


class TestClipAndCapHelpers:
    """Direct unit tests for the private clip and pole-cap helpers."""

    @pytest.mark.parametrize(
        "p, q, x, expected",
        [
            ([0.0, 0.0], [10.0, 10.0], 5.0, [5.0, 5.0]),
            ([0.0, 0.0], [4.0, 8.0], 2.0, [2.0, 4.0]),
            ([-2.0, 3.0], [2.0, -1.0], 0.0, [0.0, 1.0]),
        ],
    )
    def test_intersect_x(self, p, q, x, expected):
        """Test the segment/vertical-line intersection point.

        Args:
            p: Segment start ``[x, y]``.
            q: Segment end ``[x, y]``.
            x: Vertical line to cross.
            expected: Expected ``[x, y]`` crossing point.

        Test scenario:
            The crossing latitude is linearly interpolated at the given x.
        """
        out = solar._intersect_x(np.array(p), np.array(q), x)
        assert np.allclose(out, expected), f"_intersect_x -> {out}, expected {expected}"

    def test_clip_halfplane_keeps_inside_part(self):
        """Test half-plane clipping keeps the inside and adds the boundary crossing.

        Test scenario:
            Clipping a unit square spanning x in [0, 10] to x <= 5 leaves a
            polygon bounded by x = 5.
        """
        square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]])
        clipped = solar._clip_halfplane(square, 5.0, keep_below=True)
        assert len(clipped) >= 3, f"expected a polygon, got {clipped}"
        assert clipped[:, 0].max() == pytest.approx(5.0), "not clipped at x=5"
        assert clipped[:, 0].min() == pytest.approx(0.0), "left edge lost"

    def test_clip_halfplane_empty_when_all_outside(self):
        """Test half-plane clipping returns empty when nothing is inside.

        Test scenario:
            A square entirely at x > 5 clipped to x <= 5 yields no vertices.
        """
        square = np.array([[6.0, 0.0], [10.0, 0.0], [10.0, 4.0], [6.0, 4.0]])
        clipped = solar._clip_halfplane(square, 5.0, keep_below=True)
        assert len(clipped) == 0, f"expected empty, got {clipped}"

    def test_clip_lon_strip_bounds_longitudes(self):
        """Test strip clipping bounds a wide polygon to [-180, 180].

        Test scenario:
            A polygon spanning lon -250..250 is clipped to the map strip.
        """
        poly = np.array(
            [[-250.0, 10.0], [250.0, 10.0], [250.0, -10.0], [-250.0, -10.0]]
        )
        clipped = solar._clip_lon_strip(poly, -180.0, 180.0)
        assert clipped[:, 0].min() == pytest.approx(-180.0), "left not clipped"
        assert clipped[:, 0].max() == pytest.approx(180.0), "right not clipped"

    @pytest.mark.parametrize("dark_lat", [90.0, -90.0])
    def test_pole_cap_ring_closes_on_pole_edge(self, dark_lat):
        """Test the pole-cap closure runs the ring to the dark pole across the map.

        Args:
            dark_lat: The dark pole's latitude (+90 or -90).

        Test scenario:
            Closing a terminator ring adds the dark pole's map edge, so the ring
            reaches ``dark_lat`` and spans the full [-180, 180] longitude range.
        """
        ring = terminator(JUN_SOLSTICE, n=180)
        cap = solar._pole_cap_ring(ring, dark_lat)
        edge = cap[:, 1].max() if dark_lat > 0 else cap[:, 1].min()
        assert edge == pytest.approx(dark_lat), f"cap did not reach {dark_lat}"
        assert cap[:, 0].min() == pytest.approx(-180.0), "cap missing left edge"
        assert cap[:, 0].max() == pytest.approx(180.0), "cap missing right edge"
