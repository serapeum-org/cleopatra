"""Tests for the longitude/latitude tick formatter -- issue #427."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from cleopatra.styling.graticule import LonLatFormatter


class TestLonLatFormatter:
    """Tests for `LonLatFormatter`."""

    @pytest.mark.parametrize(
        "axis, value, expected",
        [
            ("lon", -75, "75°W"),
            ("lon", 10, "10°E"),
            ("lon", 0, "0°"),
            ("lon", 180, "180°"),
            ("lon", -180, "180°"),
            ("lon", 200, "160°W"),
            ("lon", 179.9999, "180°"),
            ("lon", -179.9999, "180°"),
            ("lat", 40.5, "40.5°N"),
            ("lat", -20, "20°S"),
            ("lat", 0, "0°"),
            ("lat", 1e-17, "0°"),
        ],
    )
    def test_decimal(self, axis, value, expected):
        """Decimal labels carry a hemisphere except where there is none.

        Args:
            axis: The coordinate being labelled.
            value: The tick position in degrees.
            expected: The label.
        """
        assert LonLatFormatter(axis)(value) == expected

    @pytest.mark.parametrize(
        "axis, value, expected",
        [
            ("lat", 40.5, "40°30'00\"N"),
            ("lon", -3.25, "3°15'00\"W"),
            ("lat", -33.8568, "33°51'24\"S"),
            ("lon", 200, "160°00'00\"W"),
            ("lon", 0.0, "0°"),
            ("lon", 180, "180°"),
            ("lat", 1.99999, "2°00'00\"N"),
            ("lon", 179.99999, "180°"),
            ("lon", 179.9997, "179°59'59\"E"),
            ("lat", 1 / 3600, "0°00'01\"N"),
            ("lon", -0.0001, "0°"),
        ],
    )
    def test_dms(self, axis, value, expected):
        """DMS labels carry rounding into minutes and degrees.

        Args:
            axis: The coordinate being labelled.
            value: The tick position in degrees.
            expected: The label.

        Test scenario:
            A value rounding to the equator, meridian or antimeridian loses
            its hemisphere, and 60 seconds never appears.
        """
        assert LonLatFormatter(axis, style="dms")(value) == expected

    @pytest.mark.parametrize("style", ["decimal", "dms"])
    def test_non_finite_is_blank(self, style):
        """A NaN or infinite position has no label.

        Args:
            style: The label style.
        """
        formatter = LonLatFormatter("lat", style=style)
        assert formatter(float("nan")) == formatter(float("inf")) == ""

    def test_labels_a_real_axis(self):
        """The formatter survives being attached to a matplotlib axis.

        Test scenario:
            matplotlib overwrites a formatter's own `axis` attribute, which
            must not disturb which coordinate it labels.
        """
        fig, ax = plt.subplots()
        ax.set_xlim(-4, -2)
        ax.set_xticks([-3.25])
        ax.xaxis.set_major_formatter(LonLatFormatter("lon", style="dms"))
        fig.canvas.draw()
        assert [t.get_text() for t in ax.get_xticklabels()] == ["3°15'00\"W"]
        plt.close(fig)

    def test_bad_arguments_raise(self):
        """An unknown axis or style is rejected."""
        with pytest.raises(ValueError, match="axis must be one of"):
            LonLatFormatter("x")
        with pytest.raises(ValueError, match="style must be one of"):
            LonLatFormatter("lon", style="dm")
