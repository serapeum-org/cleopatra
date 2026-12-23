"""Tests for the histogram colorbar -- issue #429."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cleopatra.styling.colorbar import histogram_colorbar


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def skewed():
    """Provide a right-skewed 100x100 field.

    Returns:
        np.ndarray: Seeded gamma samples.
    """
    return np.random.default_rng(0).gamma(2.0, size=(100, 100))


def _bar_values(hist_ax, along="y"):
    """Return each bar's `(low, high)` extent on the value axis."""
    if along == "y":
        return [(p.get_y(), p.get_y() + p.get_height()) for p in hist_ax.patches]
    return [(p.get_x(), p.get_x() + p.get_width()) for p in hist_ax.patches]


class TestHistogramColorbar:
    """Tests for `histogram_colorbar`."""

    def test_bars_share_range_and_colours(self, skewed):
        """The histogram spans the colour range in the mappable's colours.

        Args:
            skewed: The skewed field.

        Test scenario:
            20 bins cover vmin..vmax, count every cell, and are coloured by
            the cmap/norm at their centres.
        """
        _, ax = plt.subplots()
        image = ax.imshow(skewed, cmap="magma")
        cbar, hist_ax = histogram_colorbar(image, bins=20, label="depth")
        assert cbar.ax.get_ylabel() == "depth"
        assert len(hist_ax.patches) == 20
        extents = _bar_values(hist_ax)
        assert extents[0][0] == pytest.approx(image.norm.vmin)
        assert extents[-1][1] == pytest.approx(image.norm.vmax)
        assert hist_ax.get_ylim() == cbar.ax.get_ylim()
        assert sum(p.get_width() for p in hist_ax.patches) == skewed.size
        for patch, (low, high) in zip(hist_ax.patches, extents):
            expected = image.cmap(image.norm((low + high) / 2))
            assert patch.get_facecolor() == pytest.approx(expected)

    @pytest.mark.parametrize(
        "norm",
        [
            mcolors.LogNorm(0.01, 20),
            mcolors.BoundaryNorm([0, 1, 2, 5, 20], 256),
            mcolors.PowerNorm(0.5, 0, 20),
        ],
        ids=["log", "boundary", "power"],
    )
    def test_bars_line_up_on_non_linear_scales(self, skewed, norm):
        """Bars are evenly spaced along the bar whatever the norm.

        Args:
            skewed: The skewed field.
            norm: A norm that gives the colorbar a non-linear axis.
        """
        fig, ax = plt.subplots()
        cbar, hist_ax = histogram_colorbar(ax.imshow(skewed, norm=norm), bins=12)
        fig.canvas.draw()
        heights = [p.get_window_extent().height for p in hist_ax.patches]
        assert len(heights) == 12
        assert np.allclose(heights, cbar.ax.get_window_extent().height / 12, atol=0.5)

    @pytest.mark.parametrize("layout", [None, "constrained", "tight"])
    @pytest.mark.parametrize("location", ["right", "left", "top", "bottom"])
    def test_histogram_overlaps_neither_plot_nor_bar(self, skewed, location, layout):
        """The histogram sits in the gap between the plot and the bar.

        Args:
            skewed: The skewed field.
            location: The side of the plot the colorbar is on.
            layout: The figure's layout engine.
        """
        fig, ax = plt.subplots(layout=layout)
        image = ax.imshow(skewed, aspect="auto")
        cbar, hist_ax = histogram_colorbar(image, location=location)
        fig.canvas.draw()
        hist = hist_ax.get_window_extent()
        assert not hist.overlaps(ax.get_window_extent()), "histogram covers the plot"
        middle = (hist.x0 + hist.x1) / 2, (hist.y0 + hist.y1) / 2
        assert not cbar.ax.get_window_extent().contains(*middle)
        for text in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            if text.get_visible() and text.get_text():
                assert not hist.overlaps(text.get_window_extent()), text
        assert fig.bbox.contains(hist.x0, hist.y0), "histogram leaves the figure"
        assert fig.bbox.contains(hist.x1, hist.y1), "histogram leaves the figure"

    @pytest.mark.parametrize(
        "figsize, grid, location",
        [
            ((10, 3), (1, 1), "bottom"),
            ((10, 2), (1, 1), "top"),
            ((6.4, 4.8), (3, 1), "bottom"),
            ((6.4, 4.8), (1, 6), "right"),
        ],
    )
    def test_plot_keeps_room_on_elongated_axes(self, skewed, figsize, grid, location):
        """The default gap never squeezes the plot away.

        Args:
            skewed: The skewed field.
            figsize: The figure size in inches.
            grid: The subplot rows and columns.
            location: A side whose colorbar runs along the longer axes edge.

        Test scenario:
            The first panel keeps at least 45% of its size across the bar (a
            plain colorbar leaves 70-80%), and the histogram still clears it.
        """
        fig, axes = plt.subplots(*grid, figsize=figsize, squeeze=False)
        ax = axes[0, 0]
        across = "width" if location == "right" else "height"
        before = getattr(ax.get_position(), across)
        _, hist_ax = histogram_colorbar(
            ax.imshow(skewed, aspect="auto"), location=location
        )
        fig.canvas.draw()
        assert getattr(ax.get_position(), across) > 0.45 * before
        assert not hist_ax.get_window_extent().overlaps(ax.get_window_extent())

    @pytest.mark.parametrize("location", ["right", "bottom"])
    def test_clears_the_plot_after_an_earlier_draw(self, skewed, location):
        """A figure that was already drawn is laid out the same way.

        Args:
            skewed: The skewed field.
            location: The side of the plot the colorbar is on.

        Test scenario:
            Drawing an equal-aspect image shrinks its axes, which must not be
            mistaken for the space the colorbar is taken from.
        """
        size = (8, 4) if location == "bottom" else (4, 8)
        gaps = []
        for draw_first in (False, True):
            fig, ax = plt.subplots(figsize=size)
            image = ax.imshow(skewed)
            if draw_first:
                fig.canvas.draw()
            _, hist_ax = histogram_colorbar(image, location=location)
            fig.canvas.draw()
            assert not hist_ax.get_window_extent().overlaps(ax.get_window_extent())
            gaps.append(hist_ax.get_window_extent().bounds)
        assert gaps[0] == pytest.approx(gaps[1])

    def test_horizontal_orientation(self, skewed):
        """`orientation="horizontal"` lays the bars along x.

        Args:
            skewed: The skewed field.
        """
        _, ax = plt.subplots()
        image = ax.imshow(skewed)
        cbar, hist_ax = histogram_colorbar(image, bins=8, orientation="horizontal")
        assert cbar.orientation == "horizontal"
        assert _bar_values(hist_ax, "x")[-1][1] == pytest.approx(image.norm.vmax)
        assert hist_ax.get_xlim() == cbar.ax.get_xlim()

    def test_masked_and_out_of_range_values_are_not_counted(self):
        """Masked, NaN and beyond-limit cells are left out of the bars.

        Test scenario:
            Of six cells one is masked nodata, one NaN and one above vmax.
        """
        field = np.ma.masked_equal([[1.0, 2.0, -9999.0], [3.0, np.nan, 50.0]], -9999.0)
        _, ax = plt.subplots()
        image = ax.imshow(field, vmin=0, vmax=10)
        _, hist_ax = histogram_colorbar(image, bins=5)
        assert sum(p.get_width() for p in hist_ax.patches) == 3

    def test_caller_controls_placement(self, skewed):
        """An explicit `cax` is used as is and a bad `location` is reported.

        Args:
            skewed: The skewed field.
        """
        _, (ax, cax) = plt.subplots(1, 2)
        image = ax.imshow(skewed)
        cbar, _ = histogram_colorbar(image, cax=cax)
        assert cbar.ax is cax
        with pytest.raises(ValueError, match="middle"):
            histogram_colorbar(image, location="middle")

    def test_spans_a_row_of_axes(self, skewed):
        """A sequence of axes gets one bar, clear of every panel.

        Args:
            skewed: The skewed field.
        """
        fig, axes = plt.subplots(1, 3)
        images = [ax.imshow(skewed, aspect="auto") for ax in axes]
        _, hist_ax = histogram_colorbar(images[0], ax=axes)
        fig.canvas.draw()
        hist = hist_ax.get_window_extent()
        assert not any(hist.overlaps(ax.get_window_extent()) for ax in axes)

    def test_detached_mappable_needs_axes(self, skewed):
        """A mappable on no axes works only when `ax` is given.

        Args:
            skewed: The skewed field.
        """
        mappable = plt.cm.ScalarMappable(cmap="magma")
        mappable.set_array(skewed)
        with pytest.raises(ValueError, match="Cannot determine an axes"):
            histogram_colorbar(mappable)
        _, ax = plt.subplots()
        _, hist_ax = histogram_colorbar(mappable, ax=ax, bins=4)
        assert len(hist_ax.patches) == 4

    def test_axes_stay_shared_after_a_limit_change(self, skewed):
        """Changing the colour limits keeps both axes on the same range.

        Args:
            skewed: The skewed field.
        """
        _, ax = plt.subplots()
        image = ax.imshow(skewed)
        cbar, hist_ax = histogram_colorbar(image)
        image.set_clim(1, 4)
        assert hist_ax.get_ylim() == cbar.ax.get_ylim() == (1, 4)

    def test_contours_need_explicit_values(self, skewed):
        """A contour set carries its levels, so the data must be passed.

        Args:
            skewed: The skewed field.
        """
        _, ax = plt.subplots()
        contours = ax.contourf(skewed, levels=[0, 2, 4, 20])
        with pytest.raises(ValueError, match="pass the data as `values`"):
            histogram_colorbar(contours)
        _, hist_ax = histogram_colorbar(contours, values=skewed, bins=6)
        assert sum(p.get_width() for p in hist_ax.patches) == skewed.size

    @pytest.mark.parametrize(
        "field, kwargs, match",
        [
            (np.ones((2, 2)), {"bins": 0}, "bins must be >= 1"),
            (np.full((2, 2), np.nan), {}, "No finite values"),
        ],
    )
    def test_bad_input_leaves_the_figure_untouched(self, field, kwargs, match):
        """Invalid input raises before a colorbar is added.

        Args:
            field: The mapped data.
            kwargs: Extra arguments.
            match: The expected message.
        """
        fig, ax = plt.subplots()
        image = ax.imshow(field, vmin=0, vmax=1)
        with pytest.raises(ValueError, match=match):
            histogram_colorbar(image, **kwargs)
        assert fig.axes == [ax]
