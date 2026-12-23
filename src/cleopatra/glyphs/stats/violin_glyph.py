"""Violin-plot visualization.

Provides `ViolinGlyph` for drawing one or more distributions as violins
(a mirrored kernel-density silhouette per dataset) via `Axes.violinplot`.
It sits beside `HistogramGlyph` and `KDEGlyph` in the stats-glyph layer:
a distribution summary that takes plain NumPy datasets and returns a
matplotlib artist. Unlike the colour-by-value glyphs it does not use the
scalar-mapping pipeline; it subclasses `Glyph` for the figure/axes
lifecycle and the shared style options.

Examples:
    - Two distributions side by side:
        ```python
        >>> import numpy as np
        >>> from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph
        >>> datasets = [
        ...     np.random.default_rng(0).normal(0, 1, 100),
        ...     np.random.default_rng(1).normal(2, 0.5, 100),
        ... ]
        >>> fig, ax, parts = ViolinGlyph(datasets).violin()
        >>> len(parts["bodies"])
        2

        ```
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from cleopatra.glyphs.base.glyph import Glyph, _root_figure
from cleopatra.styling.styles import DEFAULT_OPTIONS as STYLE_DEFAULTS

#: Option keys for ViolinGlyph (no scalar-mapping keys; this glyph does
#: not colour by value).
VIOLIN_DEFAULT_OPTIONS = {
    "alpha": 0.7,
}
VIOLIN_DEFAULT_OPTIONS = STYLE_DEFAULTS | VIOLIN_DEFAULT_OPTIONS


class ViolinGlyph(Glyph):
    """Visualization class for violin plots of one or more distributions.

    Wraps `Axes.violinplot`. Each input dataset is drawn as a violin: a
    mirrored kernel-density silhouette, optionally annotated with the
    median, mean, and extrema. Styling comes from the shared options
    (`color_1`, `alpha`).

    Args:
        datasets: The distribution(s) to draw. Accepts a single 1D
            array/list (one violin), a 2D array `(n_points, n_series)`
            (one violin per column), or a sequence of 1D arrays which
            may have different lengths (one violin each).
        ax: Pre-existing axes to draw on. Default is None.
        fig: Pre-existing figure. Default is None.
        **kwargs (Any): Override any key in `VIOLIN_DEFAULT_OPTIONS`
            (e.g. `alpha`, `color_1`, `figsize`, `title`).

    Raises:
        ValueError: If `datasets` is empty, or an array with more than
            two dimensions.

    Examples:
        - A single distribution:
            ```python
            >>> import numpy as np
            >>> from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph
            >>> data = np.random.default_rng(0).normal(0, 1, 100)
            >>> glyph = ViolinGlyph(data)
            >>> len(glyph.datasets)
            1

            ```
    """

    #: Option keys this glyph accepts (see `Glyph.option_keys`/`filter_kwargs`).
    DEFAULT_OPTIONS = VIOLIN_DEFAULT_OPTIONS

    def __init__(
        self,
        datasets: np.ndarray | Sequence,
        *,
        ax: Axes | None = None,
        fig: Figure | None = None,
        **kwargs,
    ):
        super().__init__(
            default_options=VIOLIN_DEFAULT_OPTIONS, fig=fig, ax=ax, **kwargs
        )
        self.datasets = self._coerce_datasets(datasets)

    @staticmethod
    def _coerce_datasets(datasets: np.ndarray | Sequence) -> list[np.ndarray]:
        """Normalise the input into a list of 1D float arrays, one per violin.

        A 1D array/list becomes a single-element list; a 2D array becomes one
        array per column; a sequence of vectors (possibly ragged) becomes one
        float array per element. Returning an explicit list keeps the ragged
        case working -- `np.asarray` on vectors of unequal length would raise
        or build an object array.

        Args:
            datasets: The datasets as passed to the constructor.

        Returns:
            list[np.ndarray]: One 1D float array per distribution.

        Raises:
            ValueError: If `datasets` is empty, or is an array with more than
                two dimensions.
        """
        if isinstance(datasets, np.ndarray):
            arr = np.asarray(datasets, dtype=float)
            if arr.ndim not in (1, 2):
                raise ValueError(
                    f"datasets array must be 1D or 2D; got {arr.ndim}D."
                )
            if arr.size == 0:
                raise ValueError(
                    "violin needs at least one dataset; got an empty input."
                )
            if arr.ndim == 1:
                return [arr]
            return [arr[:, i] for i in range(arr.shape[1])]
        seq = list(datasets)
        if len(seq) == 0:
            raise ValueError("violin needs at least one dataset; got an empty input.")
        if np.isscalar(seq[0]):
            return [np.asarray(seq, dtype=float)]
        return [np.asarray(vector, dtype=float) for vector in seq]

    def _resolve_ax(self, ax: Axes | None) -> Axes:
        """Set up and return the axes to draw on, creating one if needed."""
        if ax is not None:
            self.ax = ax
            self.fig = _root_figure(ax)
        elif self.ax is None:
            self.fig, self.ax = self.create_figure_axes()
        return self.ax

    def _apply_title(self, ax: Axes, title: str | None) -> None:
        """Apply a title override (or the option default) and the axis styling."""
        if title is not None:
            self.default_options["title"] = title
        if self.default_options["title"]:
            ax.set_title(
                self.default_options["title"],
                fontsize=self.default_options["title_size"],
            )
        self._apply_axis_style(ax)

    def violin(
        self,
        positions: Sequence[float] | None = None,
        showmeans: bool = False,
        showmedians: bool = True,
        showextrema: bool = True,
        ax: Axes | None = None,
        title: str | None = None,
        color=None,
        alpha: float | None = None,
        **kwargs,
    ) -> tuple[Figure, Axes, dict]:
        """Draw a violin plot of the stored distribution(s) with `Axes.violinplot`.

        One violin is drawn per dataset. The body (density silhouette) is
        filled with `color`; the median/mean/extrema annotations are drawn
        when their flags are set.

        Args:
            positions: x positions for the violins, one per dataset.
                Defaults to `1..n`.
            showmeans: Draw the mean marker line. Default is False.
            showmedians: Draw the median marker line. Default is True.
            showextrema: Draw the min/max whisker lines. Default is True.
            ax: Axes to draw on. Falls back to the construction axes or
                a new figure/axes.
            title: Plot title override.
            color (color-like): Violin body colour. Defaults to the `color_1`
                option.
            alpha: Body opacity for this call. Defaults to None, which keeps the
                glyph's `alpha` option. Pass it here rather than in `**kwargs`
                (which would collide with the option-sourced alpha).
            **kwargs (Any): Forwarded to `Axes.violinplot` (e.g. `widths`,
                `vert`, `bw_method`).

        Returns:
            tuple[Figure, Axes, dict]: The figure, the axes, and the dict
                returned by `Axes.violinplot` (keys: `bodies`, and the
                present line collections among `cmeans`, `cmedians`,
                `cmins`, `cmaxes`, `cbars`).

        Examples:
            - Two distributions, median shown, mean hidden:
                ```python
                >>> import numpy as np
                >>> from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph
                >>> datasets = [
                ...     np.random.default_rng(0).normal(0, 1, 100),
                ...     np.random.default_rng(1).normal(2, 0.5, 100),
                ... ]
                >>> fig, ax, parts = ViolinGlyph(datasets).violin()
                >>> len(parts["bodies"])
                2
                >>> "cmedians" in parts
                True

                ```
        """
        ax = self._resolve_ax(ax)
        opts = self.default_options
        color = color if color is not None else opts["color_1"]
        alpha = alpha if alpha is not None else opts["alpha"]
        violin_kwargs: dict = {
            "showmeans": showmeans,
            "showmedians": showmedians,
            "showextrema": showextrema,
        }
        if positions is not None:
            violin_kwargs["positions"] = list(positions)
        parts = ax.violinplot(self.datasets, **violin_kwargs, **kwargs)
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(alpha)
        self._apply_title(ax, title)
        return self.fig, ax, parts
