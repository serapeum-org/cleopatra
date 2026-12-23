"""Tests for cleopatra.glyphs.primitives.line_glyph.LineGlyph (T7.3c)."""

from __future__ import annotations

import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import StepPatch

from cleopatra.glyphs.primitives.line_glyph import LINE_DEFAULT_OPTIONS, LineGlyph
from cleopatra.styling.params import DataStyle


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to bound memory."""
    yield
    plt.close("all")


@pytest.fixture()
def xy():
    """A single 1D series.

    Returns:
        tuple[np.ndarray, np.ndarray]: x and y arrays.
    """
    return np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 1.0, 4.0, 9.0])


class TestLineGlyphInit:
    """Tests for LineGlyph.__init__."""

    def test_stores_arrays(self, xy):
        """x and y are stored as numpy arrays.

        Test scenario:
            Lists are accepted and converted.
        """
        glyph = LineGlyph([0, 1, 2], [3, 4, 5])
        assert isinstance(glyph.x, np.ndarray) and isinstance(glyph.y, np.ndarray)

    def test_line_specific_options(self, xy):
        """Line-specific option keys are present.

        Test scenario:
            marker/linestyle/alpha defaults exist.
        """
        glyph = LineGlyph(*xy)
        assert glyph.default_options["linestyle"] == "-", "Default linestyle '-'"
        assert glyph.default_options["alpha"] == 1.0, "Default alpha 1.0"

    def test_mismatched_lengths_raise(self):
        """x length not matching y rows raises ValueError.

        Test scenario:
            len(x) != y.shape[0] is rejected.
        """
        with pytest.raises(ValueError, match="must match the number of rows"):
            LineGlyph([0, 1, 2], [0, 1])

    def test_invalid_kwarg_raises(self, xy):
        """An unknown kwarg is rejected by the strict merge."""
        with pytest.raises(ValueError, match="not correct"):
            LineGlyph(*xy, nope=1)

    def test_numeric_list_coerced_to_array(self):
        """Ordinary numeric x is coerced to a numpy array.

        Test scenario:
            A plain list of numbers is stored as a numeric ``np.ndarray`` (the
            datetime normalisation path does not apply).
        """
        glyph = LineGlyph([0, 1, 2], [3, 4, 5])
        assert isinstance(glyph.x, np.ndarray), f"Expected ndarray, got {type(glyph.x)}"
        assert glyph.x.dtype.kind in "iuf", (
            f"Expected numeric dtype, got {glyph.x.dtype}"
        )

    def test_datetime64_array_normalised_to_datetime_objects(self):
        """A ``datetime64`` ndarray is normalised to an object array of datetimes.

        Test scenario:
            ``_coerce_x`` turns a high-resolution ``datetime64[ns]`` array into
            an object array of ``datetime.datetime`` (so ``bar`` keeps width in
            days); the result is a fresh ndarray, not the caller's object.
        """
        x = np.array(["1999-01-01", "1999-02-01", "1999-03-01"], dtype="datetime64[ns]")
        glyph = LineGlyph(x, np.array([1.0, 2.0, 3.0]))
        assert isinstance(glyph.x, np.ndarray), f"Expected ndarray, got {type(glyph.x)}"
        assert glyph.x.dtype == object, f"Expected object dtype, got {glyph.x.dtype}"
        assert isinstance(glyph.x[0], datetime.datetime), (
            f"Expected datetime elements, got {type(glyph.x[0])}"
        )

    def test_datetime_length_mismatch_raises(self):
        """A datetime x whose length differs from y is rejected.

        Test scenario:
            After normalisation the length check still fires for datetime input.
        """
        x = np.array(["1999-01-01", "1999-02-01"], dtype="datetime64[D]")
        with pytest.raises(ValueError, match=r"x length \(2\) must match"):
            LineGlyph(x, np.array([1.0, 2.0, 3.0]))


class TestLineGlyphLine:
    """Tests for LineGlyph.line."""

    def test_single_series_one_line(self, xy):
        """A 1D series yields a single Line2D with the right data.

        Test scenario:
            One line is drawn whose y-data matches the input.
        """
        glyph = LineGlyph(*xy)
        _, _, lines = glyph.line()
        assert len(lines) == 1, f"Expected 1 line, got {len(lines)}"
        assert isinstance(lines[0], Line2D), "Should be a Line2D"
        np.testing.assert_array_almost_equal(lines[0].get_ydata(), xy[1])

    def test_multi_series_multiple_lines(self):
        """2D y draws one line per column.

        Test scenario:
            A (3, 2) y array yields two lines.
        """
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([[0.0, 5.0], [1.0, 6.0], [2.0, 7.0]])
        glyph = LineGlyph(x, y)
        _, _, lines = glyph.line()
        assert len(lines) == 2, f"Expected 2 lines, got {len(lines)}"

    def test_labels_applied(self, xy):
        """A label is attached to the drawn line.

        Test scenario:
            label='obs' surfaces on the line.
        """
        glyph = LineGlyph(*xy)
        _, _, lines = glyph.line(label="obs")
        assert lines[0].get_label() == "obs", (
            f"Unexpected label: {lines[0].get_label()}"
        )

    def test_flat_color_applied(self, xy):
        """A plain colour string sets the line colour directly.

        Test scenario:
            Unlike ScatterGlyph/PolygonGlyph, line() has no grouped
            `color=ColorScaling(...)` parameter to conflict with, so a flat
            colour string is accepted as-is (#405).
        """
        glyph = LineGlyph(*xy)
        _, _, lines = glyph.line(color="navy")
        assert lines[0].get_color() == "navy", (
            f"Unexpected colour: {lines[0].get_color()}"
        )

    def test_flat_color_defaults_to_color_1_option(self, xy):
        """With no explicit colour, line() falls back to the color_1 option.

        Test scenario:
            A construction-time color_1 override reaches the drawn line
            without an explicit color= at call time.
        """
        glyph = LineGlyph(*xy, color_1="#123456")
        _, _, lines = glyph.line()
        assert lines[0].get_color() == "#123456", (
            f"Unexpected colour: {lines[0].get_color()}"
        )

    def test_title_override(self, xy):
        """A title passed to line is applied to the axes."""
        glyph = LineGlyph(*xy)
        _, ax, _ = glyph.line(title="Series")
        assert ax.get_title() == "Series", f"Unexpected title: {ax.get_title()}"

    def test_plot_on_supplied_axes(self, xy):
        """Plotting onto a supplied axes reuses that axes/figure."""
        fig, ax = plt.subplots()
        glyph = LineGlyph(*xy)
        out_fig, out_ax, _ = glyph.line(ax=ax)
        assert out_ax is ax and out_fig is fig, "Should reuse supplied axes/figure"

    def test_alpha_keyword(self, xy):
        """An explicit ``alpha`` on ``.line()`` is honoured without a TypeError.

        Test scenario:
            ``line(alpha=0.5)`` previously collided with the option-sourced alpha
            and raised ``TypeError``; it now sets the line opacity.
        """
        glyph = LineGlyph(*xy)
        _, _, lines = glyph.line(alpha=0.5)
        assert lines[0].get_alpha() == 0.5, (
            f"Expected alpha 0.5, got {lines[0].get_alpha()}"
        )


class TestLineGlyphBar:
    """Tests for LineGlyph.bar."""

    def test_one_bar_per_point(self, xy):
        """A bar chart draws one bar per x value.

        Test scenario:
            Four x values -> four bars.
        """
        glyph = LineGlyph(*xy)
        _, _, bars = glyph.bar()
        assert isinstance(bars, BarContainer), (
            f"Expected BarContainer, got {type(bars)}"
        )
        assert len(bars) == 4, f"Expected 4 bars, got {len(bars)}"

    def test_bar_rejects_2d(self):
        """A 2D y is rejected by bar.

        Test scenario:
            bar requires a single series.
        """
        x = np.array([0.0, 1.0])
        y = np.array([[0.0, 1.0], [1.0, 2.0]])
        glyph = LineGlyph(x, y)
        with pytest.raises(ValueError, match="bar requires 1D"):
            glyph.bar()

    def test_bar_datetime_width_in_data_units_stdlib(self):
        """A pandas-free ``list[datetime]`` draws bars with width in data units.

        Test scenario:
            x is a list of ``datetime.datetime`` (an object array that bypasses
            the datetime64 normalisation); ``width=20`` draws 20-day bars. This
            documents parity with native ``Axes.bar`` on already-object input --
            it is not a regression guard (it passes on ``main`` too); the raw
            ``datetime64`` guards are the ``_pandas`` and ``_datetime64_array``
            tests.
        """
        x = [
            datetime.datetime(1999, 1, 1) + datetime.timedelta(days=30 * i)
            for i in range(12)
        ]
        glyph = LineGlyph(x, np.arange(12.0))
        _, _, bars = glyph.bar(width=20)
        assert round(bars[0].get_width(), 1) == 20.0, (
            f"Expected 20-day bars, got {bars[0].get_width()}"
        )

    def test_bar_datetime_width_in_data_units_pandas(self):
        """A pandas ``DatetimeIndex`` keeps its day-unit width scaling.

        Test scenario:
            The issue's reproduction -- a monthly ``DatetimeIndex`` with
            ``width=20`` -- draws 20-day-wide bars rather than 20 nanoseconds.
        """
        pd = pytest.importorskip("pandas")
        idx = pd.date_range("1999-01-01", periods=12, freq="MS")
        glyph = LineGlyph(idx, np.arange(12.0))
        _, _, bars = glyph.bar(width=20)
        assert round(bars[0].get_width(), 1) == 20.0, (
            f"Expected 20-day bars, got {bars[0].get_width()}"
        )

    def test_bar_datetime64_array_width_in_data_units(self):
        """A raw high-resolution ``datetime64[ns]`` array keeps day-unit width.

        Test scenario:
            A ``datetime64[ns]`` ndarray (the form a NumPy-first caller passes,
            and what pandas stores internally) with ``width=20`` draws 20-day
            bars. Without the normalisation ``Axes.bar`` reads the width as 20
            nanoseconds and the bars collapse to ~0 -- this is the real
            regression guard (it fails on ``main``).
        """
        x = (
            np.datetime64("1999-01-01") + np.arange(12) * np.timedelta64(30, "D")
        ).astype("datetime64[ns]")
        glyph = LineGlyph(x, np.arange(12.0))
        _, _, bars = glyph.bar(width=20)
        assert round(bars[0].get_width(), 1) == 20.0, (
            f"Expected 20-day bars, got {bars[0].get_width()}"
        )

    def test_bar_with_nat_does_not_crash(self):
        """A ``NaT`` in a datetime x is tolerated (coerced to ``None``).

        Test scenario:
            ``_coerce_x`` maps ``NaT`` to ``None``; ``bar`` still draws one bar
            per row without raising (the ``None`` bar's position is undefined,
            not masked -- a documented limitation).
        """
        x = np.array(["1999-01-01", "NaT", "1999-03-01"], dtype="datetime64[ns]")
        glyph = LineGlyph(x, np.array([1.0, 2.0, 3.0]))
        assert glyph.x[1] is None, f"Expected NaT -> None, got {glyph.x[1]!r}"
        _, _, bars = glyph.bar(width=5)
        assert len(bars) == 3, f"Expected 3 bars, got {len(bars)}"

    def test_bar_accepts_timedelta_width(self):
        """A ``timedelta`` width works on a normalised ``datetime64`` array.

        Test scenario:
            A raw ``datetime64[ns]`` array with ``width=timedelta(days=20)``
            draws 20-day bars. On ``main`` this raises a matplotlib
            ``ConversionError`` (a timedelta cannot be added to a datetime64
            axis position), so the test guards that normalisation makes a
            timedelta width usable.
        """
        x = (
            np.datetime64("1999-01-01") + np.arange(12) * np.timedelta64(30, "D")
        ).astype("datetime64[ns]")
        glyph = LineGlyph(x, np.arange(12.0))
        _, _, bars = glyph.bar(width=datetime.timedelta(days=20))
        assert round(bars[0].get_width(), 1) == 20.0, (
            f"Expected 20-day bars, got {bars[0].get_width()}"
        )

    def test_bar_alpha_keyword(self, xy):
        """An explicit ``alpha`` on ``.bar()`` is honoured without a TypeError.

        Test scenario:
            ``bar(alpha=0.5)`` previously collided with the option-sourced alpha
            and raised ``TypeError``; it now sets the bar opacity.
        """
        glyph = LineGlyph(*xy)
        _, _, bars = glyph.bar(alpha=0.5)
        assert bars[0].get_alpha() == 0.5, (
            f"Expected alpha 0.5, got {bars[0].get_alpha()}"
        )


class TestLineGlyphFillBetween:
    """Tests for LineGlyph.fill_between."""

    def test_returns_polycollection(self, xy):
        """fill_between returns a PolyCollection band.

        Test scenario:
            A band between y and a scalar baseline is drawn.
        """
        glyph = LineGlyph(*xy)
        _, ax, band = glyph.fill_between(y2=0.0)
        assert isinstance(band, PolyCollection), (
            f"Expected PolyCollection, got {type(band)}"
        )
        assert band in ax.collections, "Band should be added to the axes"

    def test_array_lower_bound(self, xy):
        """An array lower bound is accepted for an envelope.

        Test scenario:
            y2 as an array matching x draws without error.
        """
        glyph = LineGlyph(*xy)
        lower = xy[1] - 1.0
        _, _, band = glyph.fill_between(y2=lower)
        assert isinstance(band, PolyCollection), "Should accept an array lower bound"

    def test_fill_between_rejects_2d(self):
        """A 2D y is rejected by fill_between.

        Test scenario:
            fill_between requires a single series.
        """
        x = np.array([0.0, 1.0])
        y = np.array([[0.0, 1.0], [1.0, 2.0]])
        glyph = LineGlyph(x, y)
        with pytest.raises(ValueError, match="fill_between requires 1D"):
            glyph.fill_between()


def test_line_default_options_extend_style_defaults():
    """LINE_DEFAULT_OPTIONS is a superset of the shared style defaults.

    Test scenario:
        The module-level options dict carries both base style keys and
        the line-specific additions.
    """
    assert "figsize" in LINE_DEFAULT_OPTIONS, "Should inherit base style keys"
    assert "linestyle" in LINE_DEFAULT_OPTIONS, "Should add line keys"


class TestAxesReuseAcrossCalls:
    """`LineGlyph` keeps drawing on the axes it created the first time."""

    def test_second_call_without_ax_reuses_the_first_axes(self, xy):
        """A second `line()` overlays the first instead of opening a figure.

        Test scenario:
            With no `ax` given and an axes already stored from an earlier
            call, the glyph must reuse it -- otherwise each call would leak
            a new figure and the series would not compose.
        """
        x, y = xy
        glyph = LineGlyph(x, y)

        glyph.line()
        first_ax, first_fig = glyph.ax, glyph.fig
        glyph.line()

        assert glyph.ax is first_ax, "the stored axes should be reused"
        assert glyph.fig is first_fig, "no new figure should be created"


class TestConstructionTimeAlphaCollision:
    """`alpha` is the one option settable both loosely and through the group.

    Every other `DataStyle` field is rejected as a loose keyword, but `alpha`
    stays legitimate on `LineGlyph` / `HistogramGlyph`, so those are the only
    classes where a real collision can happen. The group is merged second and
    wins; this pins that on the actual class rather than on a synthetic
    option dict.
    """

    def test_group_wins_on_line_glyph(self, xy):
        """A grouped `alpha` overrides a loose one on a real `LineGlyph`.

        Test scenario:
            The group is merged after the loose kwargs, so it wins. Pinned on
            `LineGlyph` because the base `Glyph` option dict has no `alpha`
            key at all -- the collision cannot occur there.
        """
        x, y = xy

        glyph = LineGlyph(x, y, alpha=0.9, data_style=DataStyle(alpha=0.3))

        assert glyph.default_options["alpha"] == 0.3, (
            f"the group should win; got {glyph.default_options['alpha']}"
        )

    def test_loose_alpha_alone_is_still_honoured(self, xy):
        """Without a group, the loose keyword is untouched.

        Test scenario:
            The control for the collision case: `alpha` stays a legitimate
            loose option on this glyph, so adding the group parameter must
            not have changed the ordinary path.
        """
        x, y = xy

        glyph = LineGlyph(x, y, alpha=0.9)

        assert glyph.default_options["alpha"] == 0.9

    def test_unmodelled_group_key_is_not_recorded_as_explicit(self, xy):
        """`alpha_range` is dropped, so it must not appear in `_explicit_options`.

        Test scenario:
            `LineGlyph` has no `alpha_range` option, so the merge refuses to
            write it. Recording it as explicitly passed anyway would make the
            two mechanisms disagree about what the glyph is carrying.
        """
        x, y = xy

        glyph = LineGlyph(x, y, data_style=DataStyle(alpha=0.3))

        assert "alpha" in glyph._explicit_options
        assert "alpha_range" not in glyph._explicit_options, (
            f"a dropped key must not be recorded; got {sorted(glyph._explicit_options)}"
        )


@pytest.fixture()
def series5():
    """A single 1D series of five points.

    Returns:
        tuple[np.ndarray, np.ndarray]: x = 0..4 and a five-point y.
    """
    return np.arange(5), np.array([1.0, 3.0, 2.0, 4.0, 3.5])


class TestLineGlyphErrorbar:
    """Tests for LineGlyph.errorbar."""

    def test_returns_errorbar_container(self, series5):
        """A symmetric yerr yields an ErrorbarContainer with y errors.

        Test scenario:
            The canonical Digital-Earth call `LineGlyph(x, y).errorbar(yerr=0.5)`
            must return `(fig, ax, ErrorbarContainer)` with vertical error.
        """
        x, y = series5

        fig, ax, container = LineGlyph(x, y).errorbar(yerr=0.5)

        assert isinstance(container, ErrorbarContainer)
        assert container.has_yerr
        assert not container.has_xerr

    def test_xerr_and_yerr_together(self, series5):
        """Both xerr and yerr populate the container.

        Test scenario:
            Passing both error kinds forwards them to `Axes.errorbar`.
        """
        x, y = series5

        _, _, container = LineGlyph(x, y).errorbar(yerr=0.5, xerr=0.1)

        assert container.has_xerr
        assert container.has_yerr

    def test_color_applies_to_line(self, series5):
        """The color argument colours the central line.

        Test scenario:
            `color="#123456"` must reach the drawn line, mirroring `line`.
        """
        x, y = series5

        _, _, container = LineGlyph(x, y).errorbar(yerr=0.5, color="#123456")

        line = container.lines[0]
        assert line.get_color() == "#123456"

    def test_2d_y_raises(self):
        """A 2D y is rejected (errorbar is single-series).

        Test scenario:
            errorbar has no meaning for several stacked series, so a 2D y
            raises before reaching matplotlib.
        """
        x = np.arange(5)

        with pytest.raises(ValueError, match="errorbar requires 1D y"):
            LineGlyph(x, np.zeros((5, 2))).errorbar(yerr=0.5)


class TestLineGlyphStep:
    """Tests for LineGlyph.step."""

    def test_single_series_returns_one_line(self, series5):
        """1D y draws exactly one step line.

        Test scenario:
            `step(where="post")` returns `(fig, ax, [Line2D])` for 1D y.
        """
        x, y = series5

        fig, ax, lines = LineGlyph(x, y).step(where="post")

        assert len(lines) == 1
        assert isinstance(lines[0], Line2D)

    def test_2d_y_draws_one_line_per_column(self, series5):
        """2D y draws one step line per series.

        Test scenario:
            Two stacked columns draw two step lines, matching `line`.
        """
        x, y = series5

        _, _, lines = LineGlyph(x, np.column_stack([y, y + 1.0])).step()

        assert len(lines) == 2

    def test_where_is_forwarded(self, series5):
        """The `where` argument reaches matplotlib (drawstyle recorded).

        Test scenario:
            `where="mid"` must set the line's step drawstyle to steps-mid.
        """
        x, y = series5

        _, _, lines = LineGlyph(x, y).step(where="mid")

        assert lines[0].get_drawstyle() == "steps-mid"

    def test_honours_shared_style_options(self, series5):
        """step forwards the shared line_width/linestyle/marker options.

        Test scenario:
            The class docstring advertises `line_width`/`linestyle`/`marker`
            as the shared styling contract, and `line` honours them; `step`
            ("like line, but stepped") must honour the same construction
            options rather than silently dropping them.
        """
        x, y = series5

        _, _, lines = LineGlyph(
            x, y, line_width=3, linestyle="--", marker="o"
        ).step()

        line = lines[0]
        assert line.get_linewidth() == 3
        assert line.get_linestyle() == "--"
        assert line.get_marker() == "o"

    def test_glow_adds_underlay_lines(self, series5):
        """A glow option draws extra underlay lines beneath the step line.

        Test scenario:
            `LineGlyph(x, y, glow=True).step()` applies the glow halo (like
            `line`), so the axes carries the single step line plus its glow
            copies rather than just one line.
        """
        x, y = series5

        _, ax, lines = LineGlyph(x, y, glow=True).step()

        assert len(lines) == 1
        assert len(ax.get_lines()) > 1


class TestLineGlyphStairs:
    """Tests for LineGlyph.stairs."""

    def test_returns_step_patch(self, series5):
        """Default (unit) bins draw a StepPatch.

        Test scenario:
            `stairs()` over five bin values returns `(fig, ax, StepPatch)`.
        """
        x, y = series5

        fig, ax, patch = LineGlyph(x, y).stairs()

        assert isinstance(patch, StepPatch)
        assert patch.get_path().vertices.shape[0] > 0

    def test_explicit_edges_accepted(self, series5):
        """An N+1 edge array is accepted.

        Test scenario:
            Five bin values with six edges draw without error.
        """
        x, y = series5

        _, _, patch = LineGlyph(x, y).stairs(edges=np.arange(6))

        assert isinstance(patch, StepPatch)

    def test_wrong_edge_count_raises(self, series5):
        """Edges that are not len(y)+1 are rejected.

        Test scenario:
            Four edges for five values cannot define the bins, so stairs
            raises before reaching matplotlib.
        """
        x, y = series5

        with pytest.raises(ValueError, match=r"edges must have len\(y\) \+ 1"):
            LineGlyph(x, y).stairs(edges=np.arange(4))

    def test_2d_y_raises(self):
        """A 2D y is rejected (stairs takes a single set of bin values).

        Test scenario:
            stairs draws one step outline, so a 2D y raises.
        """
        x = np.arange(5)

        with pytest.raises(ValueError, match="stairs requires 1D y"):
            LineGlyph(x, np.zeros((5, 2))).stairs()


class TestLineGlyphStackplot:
    """Tests for LineGlyph.stackplot."""

    def test_explicit_series_list(self):
        """An explicit list of series stacks one area each.

        Test scenario:
            Three 1D arrays over a shared x produce three PolyCollections.
        """
        x = np.arange(4)
        ys = [
            np.array([1, 2, 3, 4]),
            np.array([2, 1, 2, 1]),
            np.array([1, 1, 1, 1]),
        ]

        fig, ax, areas = LineGlyph(x, np.zeros(4)).stackplot(ys=ys)

        assert len(areas) == 3
        assert all(isinstance(a, PolyCollection) for a in areas)

    def test_columns_of_constructor_y_when_ys_omitted(self):
        """Without `ys`, the columns of a 2D construction y are stacked.

        Test scenario:
            A 2D `y` `(n_points, n_series)` stacks its columns, mirroring
            how `line` treats 2D y.
        """
        x = np.arange(4)
        y2d = np.column_stack(
            [np.array([1, 2, 3, 4]), np.array([2, 1, 2, 1])]
        )

        _, _, areas = LineGlyph(x, y2d).stackplot()

        assert len(areas) == 2

    def test_labels_and_colors_forwarded(self):
        """labels and colors reach matplotlib without the None-labels crash.

        Test scenario:
            matplotlib's stackplot rejects `labels=None`; the wrapper must
            translate the default and still forward explicit labels/colors.
        """
        x = np.arange(4)

        _, ax, areas = LineGlyph(x, np.zeros(4)).stackplot(
            ys=[np.ones(4), np.ones(4)], labels=["a", "b"], colors=["r", "g"]
        )

        assert len(areas) == 2
        assert ax.get_legend_handles_labels()[1] == ["a", "b"]

    def test_two_d_ys_argument_treated_as_rows(self):
        """A 2D `ys` argument stacks its rows (matplotlib convention).

        Test scenario:
            Passing `ys` as a `(n_series, n_points)` array stacks each row.
        """
        x = np.arange(4)
        ys = np.array([[1, 2, 3, 4], [2, 1, 2, 1]])

        _, _, areas = LineGlyph(x, np.zeros(4)).stackplot(ys=ys)

        assert len(areas) == 2
