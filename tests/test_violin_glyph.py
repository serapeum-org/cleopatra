"""Tests for cleopatra.glyphs.stats.violin_glyph.ViolinGlyph."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to bound memory."""
    yield
    plt.close("all")


@pytest.fixture()
def datasets():
    """Two fixed-seed normal distributions (the issue's violin data).

    Returns:
        list[np.ndarray]: Two 100-point 1D arrays.
    """
    return [
        np.random.default_rng(0).normal(0, 1, 100),
        np.random.default_rng(1).normal(2, 0.5, 100),
    ]


class TestViolinGlyphInit:
    """Tests for ViolinGlyph.__init__ / dataset coercion."""

    def test_single_1d_array_is_one_dataset(self):
        """A 1D array becomes a single-element dataset list.

        Test scenario:
            One vector in means one violin out.
        """
        glyph = ViolinGlyph(np.arange(10.0))

        assert len(glyph.datasets) == 1
        assert glyph.datasets[0].shape == (10,)

    def test_2d_array_splits_into_columns(self):
        """A 2D array becomes one dataset per column.

        Test scenario:
            `(n_points, n_series)` input yields `n_series` violins.
        """
        glyph = ViolinGlyph(np.random.default_rng(3).normal(0, 1, (50, 3)))

        assert len(glyph.datasets) == 3
        assert all(d.shape == (50,) for d in glyph.datasets)

    def test_ragged_sequence_kept_per_element(self):
        """A sequence of unequal-length vectors is kept element by element.

        Test scenario:
            Ragged datasets (a 10-point and a 5-point vector) must not be
            forced into one array; each becomes its own violin.
        """
        glyph = ViolinGlyph([np.arange(10.0), np.arange(5.0)])

        assert [d.shape for d in glyph.datasets] == [(10,), (5,)]

    def test_empty_input_raises(self):
        """An empty dataset list is rejected.

        Test scenario:
            There is nothing to draw, so construction raises.
        """
        with pytest.raises(ValueError, match="at least one dataset"):
            ViolinGlyph([])

    def test_empty_ndarray_raises(self):
        """An empty numpy array is rejected like an empty list.

        Test scenario:
            `np.array([])` has no data, so construction raises rather than
            silently building a degenerate empty violin — the __init__
            docstring advertises this ValueError for empty input.
        """
        with pytest.raises(ValueError, match="at least one dataset"):
            ViolinGlyph(np.array([]))

    def test_three_dimensional_array_raises(self):
        """An array with more than two dimensions is rejected.

        Test scenario:
            A 3D array has no violin interpretation, so it raises.
        """
        with pytest.raises(ValueError, match="1D or 2D"):
            ViolinGlyph(np.zeros((2, 2, 2)))

    def test_plain_scalar_list_is_one_dataset(self):
        """A plain Python list of numbers becomes a single dataset.

        Test scenario:
            `[1.0, 2.0, 3.0]` is one vector (its first element is a scalar),
            so it yields exactly one violin rather than three.
        """
        glyph = ViolinGlyph([1.0, 2.0, 3.0, 4.0])

        assert len(glyph.datasets) == 1
        assert glyph.datasets[0].shape == (4,)


class TestViolinGlyphViolin:
    """Tests for ViolinGlyph.violin."""

    def test_returns_one_body_per_dataset(self, datasets):
        """Two datasets draw two violin bodies.

        Test scenario:
            The canonical call returns `(fig, ax, dict)` with one body per
            distribution.
        """
        fig, ax, parts = ViolinGlyph(datasets).violin()

        assert len(parts["bodies"]) == 2

    def test_median_shown_mean_hidden_by_default(self, datasets):
        """By default the median is drawn and the mean is not.

        Test scenario:
            `showmedians` defaults True and `showmeans` defaults False, so
            the returned dict carries `cmedians` but not `cmeans`.
        """
        _, _, parts = ViolinGlyph(datasets).violin()

        assert "cmedians" in parts
        assert "cmeans" not in parts

    def test_showmeans_toggles_mean_line(self, datasets):
        """Enabling showmeans adds the mean collection.

        Test scenario:
            `violin(showmeans=True, showmedians=False)` yields `cmeans` and
            drops `cmedians`.
        """
        _, _, parts = ViolinGlyph(datasets).violin(
            showmeans=True, showmedians=False
        )

        assert "cmeans" in parts
        assert "cmedians" not in parts

    def test_color_and_alpha_applied_to_bodies(self, datasets):
        """The color/alpha arguments reach the violin bodies.

        Test scenario:
            `color="#112233"` with `alpha=0.4` sets each body's facecolor
            RGB and opacity.
        """
        _, _, parts = ViolinGlyph(datasets).violin(color="#112233", alpha=0.4)

        rgba = parts["bodies"][0].get_facecolor()[0]
        assert tuple(round(float(c), 3) for c in rgba[:3]) == (0.067, 0.133, 0.2)
        assert round(float(rgba[3]), 3) == 0.4

    def test_positions_are_forwarded(self, datasets):
        """Explicit positions place the violins at the given x.

        Test scenario:
            `positions=[1, 4]` must put the two bodies' means at x≈1 and x≈4.
        """
        _, ax, parts = ViolinGlyph(datasets).violin(positions=[1, 4])

        centres = sorted(
            float(np.mean(body.get_paths()[0].vertices[:, 0]))
            for body in parts["bodies"]
        )
        assert round(centres[0]) == 1
        assert round(centres[1]) == 4

    def test_draws_on_supplied_axes(self, datasets):
        """A caller-supplied axes is used (composition).

        Test scenario:
            Passing `ax=` draws onto that axes and returns it unchanged.
        """
        fig, ax = plt.subplots()

        _, returned_ax, _ = ViolinGlyph(datasets).violin(ax=ax)

        assert returned_ax is ax

    def test_reuses_construction_axes_when_ax_omitted(self, datasets):
        """An axes bound at construction is reused when `violin()` gets no ax.

        Test scenario:
            `ViolinGlyph(datasets, ax=ax).violin()` draws on `ax` without a
            per-call axes, exercising the "axes already resolved" path.
        """
        fig, ax = plt.subplots()

        _, returned_ax, _ = ViolinGlyph(datasets, ax=ax).violin()

        assert returned_ax is ax

    def test_title_is_applied(self, datasets):
        """A title override is set on the axes.

        Test scenario:
            `violin(title="Spread")` writes the title onto the axes.
        """
        _, ax, _ = ViolinGlyph(datasets).violin(title="Spread")

        assert ax.get_title() == "Spread"
