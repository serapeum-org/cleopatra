"""Line, bar, and band visualization.

Provides `LineGlyph` for the non-colour-mapped 1D plot family: line and
marker series (`line`), bar charts (`bar`), filled bands between two
curves (`fill_between`, used for envelopes / quantile spreads), error
bars (`errorbar`), step lines (`step`), piecewise-constant stairs
(`stairs`), and stacked areas (`stackplot`). Unlike the colour-by-value
glyphs, `LineGlyph` does not use the scalar-mapping pipeline; it
subclasses `Glyph` for the figure/axes lifecycle and the shared style
options.

Examples:
    - Plot a single line series:
        ```python
        >>> import numpy as np
        >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
        >>> x = np.array([0.0, 1.0, 2.0, 3.0])
        >>> y = np.array([0.0, 1.0, 4.0, 9.0])
        >>> glyph = LineGlyph(x, y)
        >>> fig, ax, lines = glyph.line()

        ```
    - Fill an envelope band between two curves:
        ```python
        >>> lower = np.array([-1.0, 0.0, 3.0, 8.0])
        >>> glyph = LineGlyph(x, y)
        >>> fig, ax, band = glyph.fill_between(y2=lower)

        ```
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import StepPatch

from cleopatra.glyphs.base.glyph import Glyph, _root_figure
from cleopatra.styling.colors import add_line_glow, resolve_glow_options
from cleopatra.styling.styles import DEFAULT_OPTIONS as STYLE_DEFAULTS

#: Option keys for LineGlyph (no scalar-mapping keys; this glyph does
#: not colour by value).
LINE_DEFAULT_OPTIONS = {
    "marker": None,
    "linestyle": "-",
    "alpha": 1.0,
    "glow": False,
}
LINE_DEFAULT_OPTIONS = STYLE_DEFAULTS | LINE_DEFAULT_OPTIONS


class LineGlyph(Glyph):
    """Visualization class for line, bar, and band plots.

    Wraps `Axes.plot`, `Axes.bar`, `Axes.fill_between`, `Axes.errorbar`,
    `Axes.step`, `Axes.stairs`, and `Axes.stackplot`. For `line`, `step`
    (and `fill_between`), `y` may be 1D (a single series) or 2D
    `(n_points, n_series)` — one series per column. `bar`, `errorbar`,
    and `stairs` accept only a 1D `y` (a single series) and raise
    `ValueError` for 2D input. `stackplot` stacks the columns of a 2D `y`
    (or an explicit list of series).
    Styling comes from the shared options (`color_1`, `line_width`,
    `marker`, `linestyle`, `alpha`).

    Unlike `ScatterGlyph`/`PolygonGlyph`, this glyph never colour-maps a
    value, so it has no grouped `color=ColorScaling(...)` parameter to
    conflict with: `line`/`bar`/`fill_between` already take a plain flat
    `color=` keyword (defaulting to the `color_1` option) for a single
    draw colour.

    Args:
        x: 1D array of x-coordinates.
        y: y-values. 1D for a single series, or 2D `(n_points,
            n_series)` for multiple series.
        ax: Pre-existing axes to draw on. Default is None.
        fig: Pre-existing figure. Default is None.
        **kwargs (Any): Override any key in `LINE_DEFAULT_OPTIONS`
            (e.g. `marker`, `linestyle`, `alpha`, `color_1`,
            `line_width`, `figsize`, `title`).

    Other Parameters:
        glow (bool or dict): Add a soft neon halo beneath the plotted line(s). `True` uses the
            defaults; a dict overrides `cleopatra.styling.colors.add_line_glow`'s
            `n_glow` / `alpha` / `linewidth_step`. Default is False.

    Raises:
        ValueError: If the length of `x` does not match the number of
            rows in `y`.

    Examples:
        - Read back the y-data of the drawn line:
            ```python
            >>> import numpy as np
            >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
            >>> glyph = LineGlyph(np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 2.0]))
            >>> fig, ax, lines = glyph.line()
            >>> [float(v) for v in lines[0].get_ydata()]
            [1.0, 3.0, 2.0]

            ```
    """

    #: Option keys this glyph accepts (see `Glyph.option_keys`/`filter_kwargs`).
    DEFAULT_OPTIONS = LINE_DEFAULT_OPTIONS

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        ax: Axes | None = None,
        fig: Figure | None = None,
        **kwargs,
    ):
        super().__init__(default_options=LINE_DEFAULT_OPTIONS, fig=fig, ax=ax, **kwargs)
        self.x = self._coerce_x(x)
        self.y = np.asarray(y)
        n_rows = self.y.shape[0]
        if self.x.shape[0] != n_rows:
            raise ValueError(
                f"x length ({self.x.shape[0]}) must match the number of rows "
                f"in y ({n_rows})."
            )

    @staticmethod
    def _coerce_x(x: np.ndarray) -> np.ndarray:
        """Return `x` as a plotting-ready array, keeping datetime width in days.

        Only a `datetime64`-backed `x` is rewritten: a `datetime64` array of any
        resolution, or a tz-naive pandas `DatetimeIndex` (whose `np.asarray` is
        `datetime64`). Such input is normalised to an **object array of
        `datetime.datetime`**, because a high-resolution `datetime64` array
        (`[ns]`/`[us]`) makes `Axes.bar` read a numeric `width` as that many
        nanoseconds -- collapsing the bars to zero width -- whereas the object
        form keeps `width` in data units, so `width=20` means 20 days (matching
        native `Axes.bar` on a `DatetimeIndex`). The `.astype(object)` step, not
        the `[us]` cast, is what fixes it: `Axes._convert_dx` can then no longer
        do `datetime64 + width`. The detection is pandas-free -- it inspects the
        coerced dtype's kind (`"M"`) rather than importing pandas, which is not a
        dependency.

        Everything else is returned as a plain `np.asarray`, unchanged. That
        covers ordinary numeric input and also already-object datetime inputs --
        a list of python `datetime.datetime`, or a tz-aware `DatetimeIndex`
        (whose elements are `Timestamp`) -- which `np.asarray` leaves as an
        object array (kind `"O"`) that already plots with data-unit width, so no
        rewrite is needed. Edge cases within the `datetime64` branch: a `NaT`
        becomes `None` (its bar position is undefined, not masked), and a date
        beyond `datetime.datetime`'s year 9999 falls back to an integer (losing
        the datetime axis); both are exotic and left as-is.

        Args:
            x: The x-coordinates as passed to the constructor.

        Returns:
            np.ndarray: An object array of `datetime.datetime` for a
                `datetime64`-backed `x`, otherwise `np.asarray(x)` unchanged.
        """
        arr = np.asarray(x)
        if arr.dtype.kind == "M":
            return arr.astype("datetime64[us]").astype(object)
        return arr

    def _series(self) -> list[np.ndarray]:
        """Split `y` into one 1D array per series (column for 2D)."""
        if self.y.ndim == 1:
            return [self.y]
        return [self.y[:, i] for i in range(self.y.shape[1])]

    def _resolve_ax(self, ax: Axes | None) -> Axes:
        """Set up and return the axes to draw on, creating one if needed."""
        if ax is not None:
            self.ax = ax
            self.fig = _root_figure(ax)
        elif self.ax is None:
            self.fig, self.ax = self.create_figure_axes()
        return self.ax

    def _apply_title(self, ax: Axes, title: str | None) -> None:
        """Apply a title override (or the option default) and the axis styling.

        The axis options travel with the title because they are declared in the
        same `DEFAULT_OPTIONS` block and validated together -- applying one set
        without the other is what made `xlabel` and friends silently dead.
        """
        if title is not None:
            self.default_options["title"] = title
        if self.default_options["title"]:
            ax.set_title(
                self.default_options["title"],
                fontsize=self.default_options["title_size"],
            )
        self._apply_axis_style(ax)

    def line(
        self,
        ax: Axes | None = None,
        title: str | None = None,
        label: str | list[str] | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, list[Line2D]]:
        """Draw line/marker series with `Axes.plot`.

        Args:
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            label: Legend label(s); a single string for 1D `y` or one
                per series for 2D `y`.
            color (color-like): Line colour. Defaults to the `color_1` option.
            alpha: Line opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.plot`.

        Returns:
            tuple[Figure, Axes, list[Line2D]]: The figure, the axes, and
                the list of drawn lines (one per series).

        Examples:
            - Two series produce two lines:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> x = np.array([0.0, 1.0, 2.0])
                >>> y = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
                >>> glyph = LineGlyph(x, y)
                >>> fig, ax, lines = glyph.line()
                >>> len(lines)
                2

                ```
        """
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        series = self._series()
        labels = label if isinstance(label, (list, tuple)) else [label] * len(series)
        lines = []
        for col, lab in zip(series, labels):
            drawn = ax.plot(
                self.x,
                col,
                linestyle=opts["linestyle"],
                marker=opts["marker"],
                linewidth=opts["line_width"],
                alpha=alpha,
                label=lab,
                **({"color": color} if len(series) == 1 else {}),
                **kwargs,
            )
            lines.extend(drawn)
        if opts["glow"]:
            add_line_glow(ax, lines, **resolve_glow_options(opts["glow"]))
        self._apply_title(ax, title)
        return self.fig, ax, lines

    def bar(
        self,
        ax: Axes | None = None,
        title: str | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, BarContainer]:
        """Draw a bar chart of a single series with `Axes.bar`.

        Bars are drawn at the data's own x-coordinates, so a numeric or
        datetime x keeps a real (non-categorical) axis and `width` is in those
        data units: for any datetime x (a pandas `DatetimeIndex`, a `datetime64`
        array, or a list of datetimes -- see `LineGlyph._coerce_x`), `width=20`
        is 20 days (a `datetime.timedelta` width is also accepted). This is
        unlike `cleopatra.glyphs.stats.bar_glyph.BarGlyph`, whose x is
        categorical.

        Args:
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            color (color-like): Bar colour. Defaults to the `color_1` option.
            alpha: Bar opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.bar` (e.g. `width`, `bottom`).

        Returns:
            tuple[Figure, Axes, BarContainer]: The figure, the axes, and
                the bar container.

        Raises:
            ValueError: If `y` is not 1D (bar charts take a single
                series).

        Examples:
            - One bar per x value:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> glyph = LineGlyph(np.array([0.0, 1.0, 2.0]), np.array([3.0, 1.0, 2.0]))
                >>> fig, ax, bars = glyph.bar()
                >>> len(bars)
                3

                ```
            - On a datetime axis, `width` is in data units (days):
                ```python
                >>> import datetime, numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> x = [datetime.datetime(1999, m, 1) for m in (1, 2, 3)]
                >>> _, _, bars = LineGlyph(x, np.array([3.0, 1.0, 2.0])).bar(width=20)
                >>> round(bars[0].get_width())
                20

                ```
        """
        if self.y.ndim != 1:
            raise ValueError(
                f"bar requires 1D y (a single series); got {self.y.ndim}D."
            )
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        bars = ax.bar(self.x, self.y, color=color, alpha=alpha, **kwargs)
        self._apply_title(ax, title)
        return self.fig, ax, bars

    def fill_between(
        self,
        y2: float | np.ndarray = 0.0,
        ax: Axes | None = None,
        title: str | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, PolyCollection]:
        """Fill the band between `y` and `y2` with `Axes.fill_between`.

        Useful for envelopes and quantile spreads: `y` is the upper
        curve and `y2` the lower (a scalar baseline or a matching
        array). Requires 1D `y`.

        Args:
            y2: Lower curve, scalar or array matching `x`. Default is
                0.0.
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            color (color-like): Fill colour. Defaults to the `color_1` option.
            alpha: Fill transparency. Defaults to `0.3` for a band look
                (overrides the glyph's `alpha` option for the fill).
            **kwargs (Any): Forwarded to `Axes.fill_between`.

        Returns:
            tuple[Figure, Axes, PolyCollection]: The figure, the axes,
                and the filled band collection.

        Raises:
            ValueError: If `y` is not 1D.

        Examples:
            - Band between an upper curve and a scalar baseline:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> glyph = LineGlyph(np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 2.0]))
                >>> fig, ax, band = glyph.fill_between(y2=0.0)
                >>> band.get_paths() is not None
                True

                ```
        """
        if self.y.ndim != 1:
            raise ValueError(f"fill_between requires 1D y; got {self.y.ndim}D.")
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else 0.3
        band = ax.fill_between(self.x, self.y, y2, color=color, alpha=alpha, **kwargs)
        self._apply_title(ax, title)
        return self.fig, ax, band

    def errorbar(
        self,
        yerr: float | np.ndarray | None = None,
        xerr: float | np.ndarray | None = None,
        ax: Axes | None = None,
        title: str | None = None,
        label: str | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, ErrorbarContainer]:
        """Draw a series with error bars via `Axes.errorbar`.

        Plots `y` against `x` with symmetric or asymmetric error bars.
        `yerr` / `xerr` follow matplotlib's convention: a scalar (one
        value for every point), a 1D array (per-point symmetric error),
        or a `(2, N)` array (lower/upper asymmetric error). Requires 1D
        `y`.

        Args:
            yerr: Vertical error, scalar / 1D / `(2, N)`. Default None.
            xerr: Horizontal error, scalar / 1D / `(2, N)`. Default None.
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            label: Legend label for the series.
            color (color-like): Marker/line/bar colour. Defaults to the `color_1`
                option.
            alpha: Opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.errorbar` (e.g. `fmt`,
                `capsize`, `elinewidth`).

        Returns:
            tuple[Figure, Axes, ErrorbarContainer]: The figure, the axes,
                and the errorbar container (line, caps, and bar segments).

        Raises:
            ValueError: If `y` is not 1D (a single series).

        Examples:
            - Symmetric vertical error bars on a single series:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> x = np.arange(5)
                >>> y = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
                >>> fig, ax, container = LineGlyph(x, y).errorbar(yerr=0.5)
                >>> bool(container.has_yerr)
                True

                ```
        """
        if self.y.ndim != 1:
            raise ValueError(
                f"errorbar requires 1D y (a single series); got {self.y.ndim}D."
            )
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        container = ax.errorbar(
            self.x,
            self.y,
            yerr=yerr,
            xerr=xerr,
            color=color,
            alpha=alpha,
            label=label,
            **kwargs,
        )
        self._apply_title(ax, title)
        return self.fig, ax, container

    def step(
        self,
        where: str = "pre",
        ax: Axes | None = None,
        title: str | None = None,
        label: str | list[str] | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, list[Line2D]]:
        """Draw piecewise-constant step line(s) via `Axes.step`.

        Like `line`, but the series is drawn as horizontal steps joined
        by vertical risers rather than sloped segments. `y` may be 1D (a
        single series) or 2D `(n_points, n_series)` — one step line per
        column.

        Args:
            where: Where the step occurs relative to each x — `"pre"`,
                `"post"`, or `"mid"`. Default `"pre"`.
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            label: Legend label(s); a single string for 1D `y` or one
                per series for 2D `y`.
            color (color-like): Line colour (single-series only). Defaults to the
                `color_1` option.
            alpha: Line opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.step`.

        Returns:
            tuple[Figure, Axes, list[Line2D]]: The figure, the axes, and
                the list of drawn step lines (one per series).

        Notes:
            Like `line`, `step` honours the shared style options
            (`line_width`, `linestyle`, `marker`, and `glow`), so a glyph
            constructed with those options draws them on the step line too.

        Examples:
            - A single step series with post-step placement:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> x = np.arange(5)
                >>> y = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
                >>> fig, ax, lines = LineGlyph(x, y).step(where="post")
                >>> len(lines)
                1

                ```
        """
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        series = self._series()
        labels = label if isinstance(label, (list, tuple)) else [label] * len(series)
        lines: list[Line2D] = []
        for col, lab in zip(series, labels):
            drawn = ax.step(
                self.x,
                col,
                where=where,
                linestyle=opts["linestyle"],
                marker=opts["marker"],
                linewidth=opts["line_width"],
                alpha=alpha,
                label=lab,
                **({"color": color} if len(series) == 1 else {}),
                **kwargs,
            )
            lines.extend(drawn)
        if opts["glow"]:
            add_line_glow(ax, lines, **resolve_glow_options(opts["glow"]))
        self._apply_title(ax, title)
        return self.fig, ax, lines

    def stairs(
        self,
        edges: np.ndarray | None = None,
        ax: Axes | None = None,
        title: str | None = None,
        label: str | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, StepPatch]:
        """Draw a piecewise-constant stair plot via `Axes.stairs`.

        Treats `y` as `N` bin values and draws them as a step outline
        (the histogram-step idiom). `edges` gives the `N + 1` bin
        boundaries; when omitted, unit bins `0..N` are used. (The glyph's
        `x` is not reused as the edges — the constructor requires
        `len(x) == len(y)`, so `x` can never be the `N + 1` edge array.)
        Requires 1D `y`.

        Args:
            edges: The `N + 1` bin edges. Default None (use unit bins
                `0..N`).
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            label: Legend label for the stair outline.
            color (color-like): Outline/fill colour. Defaults to the `color_1`
                option.
            alpha: Opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.stairs` (e.g. `fill`,
                `orientation`, `baseline`).

        Returns:
            tuple[Figure, Axes, StepPatch]: The figure, the axes, and the
                drawn step patch.

        Raises:
            ValueError: If `y` is not 1D, or if `edges` (or a derived
                edge array) does not have exactly `len(y) + 1` elements.

        Examples:
            - Five bin values drawn as a stair outline with unit bins:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> y = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
                >>> fig, ax, patch = LineGlyph(np.arange(5), y).stairs()
                >>> patch.get_path().vertices.shape[0] > 0
                True

                ```
        """
        if self.y.ndim != 1:
            raise ValueError(
                f"stairs requires 1D y (bin values); got {self.y.ndim}D."
            )
        n = self.y.shape[0]
        if edges is not None:
            edges = np.asarray(edges)
            if edges.shape[0] != n + 1:
                raise ValueError(
                    f"edges must have len(y) + 1 = {n + 1} elements; got "
                    f"{edges.shape[0]}."
                )
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        patch = ax.stairs(
            self.y,
            edges,
            color=color,
            alpha=alpha,
            label=label,
            **kwargs,
        )
        self._apply_title(ax, title)
        return self.fig, ax, patch

    def stackplot(
        self,
        ys: np.ndarray | list[np.ndarray] | None = None,
        labels: list[str] | None = None,
        ax: Axes | None = None,
        title: str | None = None,
        colors: list | None = None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, list[PolyCollection]]:
        """Draw a stacked area chart via `Axes.stackplot`.

        Stacks several y-series on top of one another over the shared
        `x`. By default the series are the columns of the glyph's `y`
        (so a 2D `y` `(n_points, n_series)` stacks its columns); pass
        `ys` as an explicit list of 1D arrays (each matching `x`) to
        stack a different set.

        Args:
            ys: Explicit list of 1D series to stack (each matching `x`),
                or a 2D array `(n_series, n_points)`. Default None (use
                the columns of the glyph's `y`).
            labels: Legend label per stacked series. Default None.
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            colors (list of color-like): One colour per series. Default None (use
                the axes' colour cycle).
            alpha: Fill opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.stackplot` (e.g.
                `baseline`).

        Returns:
            tuple[Figure, Axes, list[PolyCollection]]: The figure, the
                axes, and the stacked area collections (one per series).

        Examples:
            - Stack three unit-width series over a shared x:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.primitives.line_glyph import LineGlyph
                >>> x = np.arange(4)
                >>> ys = [np.array([1, 2, 3, 4]), np.array([2, 1, 2, 1]), np.array([1, 1, 1, 1])]
                >>> fig, ax, areas = LineGlyph(x, np.zeros(4)).stackplot(ys=ys)
                >>> len(areas)
                3

                ```
        """
        ax = self._resolve_ax(ax)
        opts = self.default_options
        alpha = alpha if alpha is not None else opts["alpha"]
        if ys is None:
            series: list[np.ndarray] = self._series()
        elif isinstance(ys, np.ndarray) and ys.ndim == 2:
            series = [ys[i] for i in range(ys.shape[0])]
        else:
            series = [np.asarray(s) for s in ys]
        areas = ax.stackplot(
            self.x,
            *series,
            labels=labels if labels is not None else (),
            alpha=alpha,
            **({"colors": colors} if colors is not None else {}),
            **kwargs,
        )
        self._apply_title(ax, title)
        return self.fig, ax, areas
