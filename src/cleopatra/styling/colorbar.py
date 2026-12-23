"""Typed colorbar configuration shared by every glyph.

`ColorBar` bundles the colorbar layout / caption / sizing choices into one value
passed as `plot(colorbar=...)` / `animate(colorbar=...)`. `_resolve_colorbar`
maps it onto the internal `cbar_*` / `ticks_spacing` options that the base
`Glyph.create_color_bar` renders.

Kept in its own module (rather than in any single glyph) so every glyph type can
import it without depending on `array_glyph`. `cleopatra.glyphs.gridded.array_glyph` re-exports
`ColorBar` for backwards compatibility.
"""

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import to_rgb
from matplotlib.contour import ContourSet

from cleopatra.styling.styles import DEFAULT_OPTIONS as STYLE_DEFAULTS
from cleopatra.styling.styles import colorbar_legend, histogram_legend

#: Depth of the `histogram_colorbar` histogram, in colorbar thicknesses.
_HISTOGRAM_DEPTH = 3.0

#: Most of the plot (as a fraction across the bar) the histogram may take, so an
#: elongated plot gets a shallower histogram instead of being squeezed away.
_MAX_HISTOGRAM_SHARE = 0.2

#: Gap between that histogram and the colorbar, in colorbar thicknesses.
_HISTOGRAM_GAP = 0.15

#: Matplotlib's default colorbar `pad` on each side of the plot.
_DEFAULT_PADS = {"right": 0.05, "left": 0.10, "top": 0.05, "bottom": 0.15}


def _implied_orientation(location: str | None) -> str | None:
    """Orientation a valid `location` edge fixes, else `None`.

    Left/right imply `"vertical"`, top/bottom `"horizontal"`; `None` or an
    invalid location implies nothing.
    """
    if location in ("left", "right"):
        return "vertical"
    if location in ("top", "bottom"):
        return "horizontal"
    return None


def _validate_orientation(orientation: str | None) -> None:
    """Reject an `orientation` that is not `'vertical'` / `'horizontal'`."""
    if orientation is not None and orientation not in ("vertical", "horizontal"):
        raise ValueError(
            "ColorBar orientation must be 'vertical' or 'horizontal', got "
            f"{orientation!r}."
        )


def _warn_orientation_conflict(location: str | None, orientation: str | None) -> None:
    """Warn when an explicit `orientation` disagrees with what `location` fixes.

    Only a valid edge implies an orientation; an invalid `location` is left for
    `create_color_bar` to reject with a clearer message (issue #235).
    """
    implied = _implied_orientation(location)
    if implied is not None and orientation is not None and orientation != implied:
        warnings.warn(
            f"ColorBar(orientation={orientation!r}) is ignored because "
            f"location={location!r} already fixes the orientation to "
            f"{implied!r}; set only one.",
            UserWarning,
            stacklevel=3,
        )


def _validate_label_location(
    location: str | None, orientation: str | None, label_location: str | None
) -> None:
    """Reject a `label_location` incompatible with the spec's pinned orientation.

    Validate only when the spec pins the orientation (via `location` or an
    explicit `orientation`); with neither set the rendered orientation comes from
    the glyph's (sticky) default, which a `ColorBar` cannot know, so skip rather
    than risk a false rejection (issue #241).
    """
    effective = _implied_orientation(location) or orientation
    if effective is None or label_location is None:
        return
    valid = (
        ("bottom", "center", "top")
        if effective == "vertical"
        else ("left", "center", "right")
    )
    if label_location not in valid:
        raise ValueError(
            f"label_location={label_location!r} is not valid for a "
            f"{effective} colorbar; use one of {list(valid)}."
        )


class ColorBar:
    """Placement (and backing box) for the colorbar `plot` / `animate` draws.

    Bundles the colorbar-layout choices -- which edge it sits on, whether it
    is inset *inside* the frame, and its backing box -- into one value passed
    as `plot(colorbar=...)` / `animate(colorbar=...)`, mirroring `FrameLabel`.
    Pass `colorbar=True` / `False` / `None` for the simple cases and a
    `ColorBar` for placement control.

    Attributes:
        location: Edge the colorbar sits on -- `"left"`, `"right"`, `"top"`,
            or `"bottom"`. `None` (default) keeps matplotlib's placement
            (right of a vertical bar). Left/right force a vertical bar,
            top/bottom a horizontal one.
        orientation: Bar orientation -- `"vertical"` or `"horizontal"`. `None`
            (default) lets `location` decide, and yields a vertical bar when
            `location` is `None` too. Because a set `location` fixes the
            orientation, an `orientation` that disagrees with it is ignored
            (with a `UserWarning`) -- set only one. The resolved orientation is
            sticky on a reused glyph: a later `ColorBar()` with `orientation`
            unset does not reset a previously applied one.
        inside: When `True`, the colorbar is inset *inside* the frame at
            `location` (overlaying the data) rather than in an outside gutter,
            by default `False`. An inset is a child of the data axes, so it
            tracks the axes through `full_bleed`.
        box: Backing panel behind the scale, so the data does not show through
            its labels. `False` draws none; `True` an opaque white panel; a
            colour string a panel of that colour; a dict of
            `matplotlib.patches.Rectangle` kwargs for full control. Defaults to
            `None`, which becomes `True` when `inside` is set (an inset over
            moving data almost always wants a panel) and stays off otherwise.
            For a real colorbar the panel backs an *inside* colorbar only (it is
            ignored when `inside=False`, which sits in its own gutter); for a
            `style` preset's swatch legend it backs the swatch regardless of
            placement, and the swatch title/values then default to a colour that
            contrasts with the panel (an explicit `label_color`/`tick_color`
            still wins).
        label_color: Colour of the scale's title text -- the colorbar's axis
            label and, for a `style` preset, the swatch legend's title (the
            endpoint values take `tick_color`, not this). `None` (default) keeps
            the default: matplotlib's for a colorbar label; for the swatch, a
            colour that contrasts with `box`, else white.
        tick_color: Colour of the tick labels (the numbers) of a real colorbar
            and, for a `style` preset, the swatch legend's endpoint values.
            `None` (default) keeps matplotlib's default for a colorbar; for the
            swatch it defaults to a colour that contrasts with `box`, else white.
        label: Caption text for the scale (the colorbar's title). `None`
            (default) keeps the current default caption.
        length: Bar length as a fraction of the axis (e.g. `0.8`). `None`
            (default) keeps the default length.
        label_size: Font size of the caption. `None` (default) keeps the
            default.
        label_rotation: Rotation of the caption in degrees. `None` (default)
            leaves matplotlib's own label orientation; pass a value to rotate
            the caption (e.g. `0` for a horizontal caption).
        label_location: Where the caption sits along the bar (e.g. `"center"`).
            Distinct from `location`, which is the bar's *edge*. Valid values
            depend on orientation (vertical bar: `"top"`/`"center"`/`"bottom"`;
            horizontal bar: `"left"`/`"center"`/`"right"`). `None` (default)
            keeps the default.
        ticks_spacing: Spacing between the colorbar's ticks. `None` (default)
            keeps the default.

    Examples:
        - An inside colorbar on the right -- its box defaults on:
            ```python
            >>> from cleopatra.styling.colorbar import ColorBar
            >>> spec = ColorBar(location="right", inside=True)
            >>> spec.inside, spec.box
            (True, True)

            ```
        - Black title + tick numbers, outside on the bottom (no box):
            ```python
            >>> from cleopatra.styling.colorbar import ColorBar
            >>> spec = ColorBar(location="bottom", label_color="black", tick_color="black")
            >>> (spec.box, spec.label_color, spec.tick_color)
            (None, 'black', 'black')

            ```
        - A captioned bar, fully specified through the spec (no loose kwargs):
            ```python
            >>> from cleopatra.styling.colorbar import ColorBar
            >>> spec = ColorBar(location="bottom", label="Rainfall mm/day", length=0.8)
            >>> (spec.label, spec.length)
            ('Rainfall mm/day', 0.8)

            ```
    """

    def __init__(
        self,
        *,
        location: Literal["left", "right", "top", "bottom"] | None = None,
        orientation: Literal["vertical", "horizontal"] | None = None,
        inside: bool = False,
        box: bool | str | dict | None = None,
        label_color: str | None = None,
        tick_color: str | None = None,
        label: str | None = None,
        length: float | None = None,
        label_size: float | None = None,
        label_rotation: float | None = None,
        label_location: str | None = None,
        ticks_spacing: float | None = None,
    ) -> None:
        """Initialise a `ColorBar`.

        Args:
            location: Edge to sit on (`"left"`/`"right"`/`"top"`/`"bottom"`),
                or `None` for matplotlib's default placement.
            orientation: Bar orientation (`"vertical"`/`"horizontal"`), or
                `None` to let `location` decide (a vertical bar when neither is
                set). Ignored (with a `UserWarning`) when it disagrees with the
                orientation `location` implies.
            inside: Inset the colorbar inside the frame, by default `False`.
            box: Backing panel for an inside colorbar (`True` / colour / dict),
                or `None` to default it on when `inside` is set.
            label_color: Colour of the scale title / colorbar label (and the
                swatch title for a `style` preset); `None` keeps the default.
            tick_color: Colour of the colorbar's tick numbers; `None` keeps
                matplotlib's default.
            label: Caption text (scale title); `None` keeps the default.
            length: Bar length as a fraction of the axis; `None` keeps the
                default.
            label_size: Caption font size; `None` keeps the default.
            label_rotation: Caption rotation in degrees; `None` leaves
                matplotlib's own label orientation.
            label_location: Caption placement along the bar (distinct from
                `location`, the bar's edge); valid values depend on orientation
                (vertical: top/center/bottom, horizontal: left/center/right);
                `None` keeps the default.
            ticks_spacing: Spacing between the colorbar's ticks; `None` keeps
                the default.
        """
        _validate_orientation(orientation)
        _warn_orientation_conflict(location, orientation)
        _validate_label_location(location, orientation, label_location)
        self.location = location
        self.orientation = orientation
        self.inside = inside
        self.box = True if (inside and box is None) else box
        self.label_color = label_color
        self.tick_color = tick_color
        self.label = label
        self.length = length
        self.label_size = label_size
        self.label_rotation = label_rotation
        self.label_location = label_location
        self.ticks_spacing = ticks_spacing

    def to_options(self) -> dict:
        """Map this spec's fields onto the `cbar_*` `default_options` keys.

        Mirrors the other grouped styling objects' `to_options`: the object
        owns the translation from its own fields to the flat render options
        `create_color_bar` reads. Placement fields are always emitted (so a
        reused glyph's prior placement is overwritten); the caption / sizing /
        orientation / tick-spacing fields are emitted only when set, leaving an
        unset field at the existing default.

        Returns:
            dict: `default_options` updates for this spec, always including
                `add_colorbar=True`.

        Examples:
            - Placement maps onto `cbar_*`; unset caption fields are omitted:
                ```python
                >>> from cleopatra.styling.colorbar import ColorBar
                >>> ColorBar(location="left", inside=True).to_options()["cbar_location"]
                'left'
                >>> "cbar_label" in ColorBar(location="right").to_options()
                False

                ```
        """
        updates = {
            "add_colorbar": True,
            "cbar_location": self.location,
            "cbar_inside": self.inside,
            "cbar_box": self.box,
            "cbar_label_color": self.label_color,
            "cbar_tick_color": self.tick_color,
        }
        optional: dict[str, Any] = {
            "cbar_label": self.label,
            "cbar_length": self.length,
            "cbar_label_size": self.label_size,
            "cbar_label_rotation": self.label_rotation,
            "cbar_label_location": self.label_location,
            "cbar_orientation": self.orientation,
            "ticks_spacing": self.ticks_spacing,
        }
        updates.update({k: v for k, v in optional.items() if v is not None})
        return updates

    def specifies_placement(self) -> bool:
        """Whether this spec explicitly requests a placement or orientation.

        `True` when any of `location`, `inside`, or `orientation` is set -- the
        spec asks for a specific colorbar rather than leaving the default. Used
        to decide whether a styled (preset) render should still draw a colorbar.

        Returns:
            bool: `True` if `location`, `inside`, or `orientation` is set.

        Examples:
            - A placement edge counts as specified; a bare spec does not:
                ```python
                >>> from cleopatra.styling.colorbar import ColorBar
                >>> ColorBar(location="bottom").specifies_placement()
                True
                >>> ColorBar().specifies_placement()
                False

                ```
        """
        return self.location is not None or self.inside or self.orientation is not None

    @classmethod
    def reset_options(cls) -> dict:
        """`default_options` updates for a default, sticky-clearing colorbar.

        The dict `colorbar=True` applies: it draws a default bar and resets the
        resettable `cbar_*` family to `STYLE_DEFAULTS`, so a reused glyph does
        not inherit a prior sticky spec's placement or caption. Distinct from
        `to_options`, which maps a *specific* spec's fields and omits unset
        ones; this resets the whole `cbar_*` family to the defaults.
        `ticks_spacing` is deliberately excluded: it is glyph-specific
        (`KDEGlyph`, for one, auto-derives it from the data range when unset),
        so a single shared reset value could not restore each glyph's own
        default -- it is therefore left untouched by `colorbar=True`.

        Returns:
            dict: `default_options` updates for a default colorbar.

        Examples:
            - The reset always enables the bar and clears the placement:
                ```python
                >>> from cleopatra.styling.colorbar import ColorBar
                >>> opts = ColorBar.reset_options()
                >>> opts["add_colorbar"]
                True
                >>> opts["cbar_location"] is None
                True

                ```
        """
        return {
            "add_colorbar": True,
            "cbar_location": None,
            "cbar_inside": False,
            "cbar_box": None,
            "cbar_label_color": None,
            "cbar_tick_color": None,
            "cbar_orientation": STYLE_DEFAULTS["cbar_orientation"],
            "cbar_label": STYLE_DEFAULTS["cbar_label"],
            "cbar_length": STYLE_DEFAULTS["cbar_length"],
            "cbar_label_size": STYLE_DEFAULTS["cbar_label_size"],
            "cbar_label_rotation": STYLE_DEFAULTS["cbar_label_rotation"],
            "cbar_label_location": STYLE_DEFAULTS["cbar_label_location"],
        }

    @classmethod
    def resolve(cls, colorbar: "bool | ColorBar | None") -> dict:
        """Translate a `colorbar=` argument into `default_options` updates.

        Owns the full `None` / `False` / `True` / `ColorBar` dispatch: `None`
        leaves the colorbar options untouched; `False` suppresses the bar;
        `True` resets to a default bar via `reset_options`; a `ColorBar`
        instance maps its fields via `to_options`.

        Args:
            colorbar: `None`, `False`, `True`, or a `ColorBar` instance.

        Returns:
            dict: Updates to merge into `default_options` (empty for `None`).

        Raises:
            TypeError: If `colorbar` is not a bool, `ColorBar`, or `None`.

        Examples:
            ```python
            >>> from cleopatra.styling.colorbar import ColorBar
            >>> ColorBar.resolve(False)
            {'add_colorbar': False}
            >>> ColorBar.resolve(ColorBar(location="left", inside=True))["cbar_location"]
            'left'
            >>> "cbar_label" in ColorBar.resolve(ColorBar(location="right"))
            False

            ```
        """
        if colorbar is None:
            return {}
        if colorbar is False:
            return {"add_colorbar": False}
        if colorbar is True:
            return cls.reset_options()
        if isinstance(colorbar, cls):
            return colorbar.to_options()
        raise TypeError(
            f"colorbar must be a bool, ColorBar, or None, got {type(colorbar).__name__}."
        )


def _swatch_text_default(box: bool | str | dict | None) -> str:
    """Default swatch title/value colour that stays legible over `box`.

    With no backing panel the swatch sits directly on the map, where white
    reads on the usual dark relief/data backgrounds (the historical default).
    With a panel, choose black or white by the panel's luminance so the title
    and endpoint values never render invisibly (e.g. white-on-white when the
    default `box=True` draws a white panel).

    Args:
        box: The resolved `cbar_box` -- `None`/`False` (no panel), `True` (a
            white panel), a colour string, or a dict of `Rectangle` kwargs
            (its `facecolor` decides).

    Returns:
        str: `"white"` when there is no panel or the panel is dark, `"black"`
            when the panel is light.
    """
    if not box:
        return "white"
    if box is True:
        facecolor: Any = "white"
    elif isinstance(box, dict):
        facecolor = box.get("facecolor", "white")
    else:
        facecolor = box
    try:
        r, g, b = to_rgb(facecolor)
    except (ValueError, TypeError):
        return "white"
    # Rec. 709 relative luminance: dark text on a light panel and vice versa.
    return "black" if (0.2126 * r + 0.7152 * g + 0.0722 * b) > 0.5 else "white"


def _resolve_colorbar(colorbar: bool | ColorBar | None) -> dict:
    """Translate a `colorbar=` argument into `default_options` updates.

    Args:
        colorbar: `None` (default) leaves the colorbar options untouched --
            matplotlib's placement, honouring the legacy `add_colorbar`;
            `False` suppresses the colorbar; `True` draws a default one,
            resetting the resettable `cbar_*` family to defaults so it does not
            inherit a prior sticky spec (unlike `None`, which leaves them); a
            `ColorBar` sets its placement, caption, and sizing.

    Returns:
        dict: Updates to merge into `default_options` (empty for `None`).

    Raises:
        TypeError: If `colorbar` is not a bool, `ColorBar`, or `None`.

    Examples:
        - `False` suppresses the colorbar; a `ColorBar` maps onto the
            internal `cbar_*` keys `create_color_bar` reads:
            ```python
            >>> from cleopatra.styling.colorbar import _resolve_colorbar, ColorBar
            >>> _resolve_colorbar(False)
            {'add_colorbar': False}
            >>> _resolve_colorbar(ColorBar(location="left", inside=True))["cbar_location"]
            'left'

            ```
        - Caption / sizing fields map onto their `cbar_*` keys only when set,
            so an unset field is omitted (leaving the existing default):
            ```python
            >>> from cleopatra.styling.colorbar import _resolve_colorbar, ColorBar
            >>> _resolve_colorbar(ColorBar(label="Depth [m]", length=0.8))["cbar_label"]
            'Depth [m]'
            >>> "cbar_label" in _resolve_colorbar(ColorBar(location="right"))
            False

            ```
    """
    return ColorBar.resolve(colorbar)


def _finite_mapped_values(
    mappable: ScalarMappable, values: np.ndarray | None
) -> np.ndarray:
    """Return the unmasked finite data a colorbar histogram should count.

    Args:
        mappable: The mappable whose array is used when `values` is `None`.
        values: Explicit data, overriding the mappable's own array.

    Returns:
        np.ndarray: The 1-D finite values.

    Raises:
        ValueError: If the mappable carries no data of its own (including a
            contour set, whose array is its levels), or none is finite.
    """
    if values is None:
        values = None if isinstance(mappable, ContourSet) else mappable.get_array()
        if values is None:
            raise ValueError(
                "The mappable does not carry the plotted data; pass the data as "
                "`values`."
            )
    finite = np.ma.masked_invalid(np.ma.asarray(values, dtype=float)).compressed()
    if finite.size == 0:
        raise ValueError("No finite values to histogram.")
    return finite


def _histogram_layout(
    parents: Axes | Sequence[Axes], location: str, cbar_kw: dict
) -> tuple[float, dict[str, float]]:
    """Size the histogram and the gap that holds it.

    Args:
        parents: The axes (one or several) the colorbar takes space from.
        location: The side of the plot the colorbar is on.
        cbar_kw: The caller's colorbar options (`shrink`, `aspect` and
            `fraction` set the bar thickness).

    Returns:
        tuple[float, dict[str, float]]: The histogram depth in colorbar
        thicknesses, and the colorbar `pad` option that makes room for it --
        empty when the caller set `pad` or the figure's layout engine already
        makes room.
    """
    axes = [parents] if isinstance(parents, Axes) else list(np.ravel(parents))
    if not axes or location not in _DEFAULT_PADS or "cax" in cbar_kw:
        return _HISTOGRAM_DEPTH, {}
    # The original position: a draw shrinks the active one to an image's aspect,
    # but the colorbar takes its space from the full slot.
    boxes = [parent.get_position(original=True) for parent in axes]
    figure = axes[0].figure.bbox
    width = figure.width * (max(b.x1 for b in boxes) - min(b.x0 for b in boxes))
    height = figure.height * (max(b.y1 for b in boxes) - min(b.y0 for b in boxes))
    vertical = _implied_orientation(location) == "vertical"
    along, across = (height, width) if vertical else (width, height)
    # Matplotlib caps the thickness at `fraction` of the axes, which is what
    # binds when the bar runs along the long side of an elongated plot.
    thickness = min(
        along * cbar_kw.get("shrink", 1.0) / cbar_kw.get("aspect", 20) / across,
        cbar_kw.get("fraction", 0.15),
    )
    room = min((_HISTOGRAM_DEPTH + _HISTOGRAM_GAP) * thickness, _MAX_HISTOGRAM_SHARE)
    depth = room / thickness - _HISTOGRAM_GAP
    engine = axes[0].figure.get_layout_engine()
    if "pad" in cbar_kw or (engine is not None and not engine.colorbar_gridspec):
        return depth, {}
    return depth, {"pad": _DEFAULT_PADS[location] + room}


def histogram_colorbar(
    mappable: ScalarMappable,
    *,
    ax: Axes | Sequence[Axes] | None = None,
    values: np.ndarray | None = None,
    bins: int = 50,
    orientation: str | None = None,
    **cbar_kw: Any,
) -> tuple[Colorbar, Axes]:
    """Draw a colorbar with the distribution of the values beside it.

    The histogram shares the colorbar's value axis and takes its colours from
    the same colormap and norm, so each bar sits next to the colour it counts.
    It is drawn on the side of the bar facing away from the tick labels. Bins
    are evenly spaced along the bar on linear, log, power and classified scales;
    a norm without an inverse (`MidpointNormalize`) gets bins of equal value
    width instead. On elongated axes the histogram is drawn shallower, to leave
    room for the plot.

    Set the colour limits before calling this: the bars are drawn once, so a
    later `set_clim` moves the shared axis but not their bins or colours.

    Args:
        mappable: The artist to describe, e.g. the result of `ax.imshow`.
        ax: The axes to take space from, or a sequence of axes for a bar that
            spans them. Defaults to the mappable's own axes.
        values: The data to count. Defaults to the mappable's array; required
            for a contour set, which carries only its levels. Masked and
            non-finite entries, and values outside the colour limits, are not
            counted.
        bins: The number of histogram bars. Must be `>= 1`.
        orientation: `"vertical"` or `"horizontal"`. `None` follows a
            `location` in `cbar_kw` and is otherwise vertical.
        **cbar_kw (Any): Forwarded to `Figure.colorbar` (e.g. `label`,
            `location`, `shrink`, `extend`). `pad` defaults to a gap wide
            enough for the histogram.

    Returns:
        tuple[Colorbar, Axes]: The colorbar and the histogram's axes.

    Raises:
        ValueError: If `bins < 1`, `orientation` is unknown, there is no finite
            data to count, a contour set is given without `values`, or no axes
            can be determined.

    Examples:
        - A skewed field, with one bar per bin:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> import numpy as np
            >>> from cleopatra.styling.colorbar import histogram_colorbar
            >>> field = np.random.default_rng(0).gamma(2.0, size=(100, 100))
            >>> fig, ax = plt.subplots()
            >>> image = ax.imshow(field, cmap="viridis")
            >>> cbar, hist_ax = histogram_colorbar(image, bins=20, label="depth [m]")
            >>> cbar.ax.get_ylabel()
            'depth [m]'
            >>> len(hist_ax.patches)
            20
            >>> plt.close(fig)

            ```
        - Below the plot, for filled contours:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> import numpy as np
            >>> from cleopatra.styling.colorbar import histogram_colorbar
            >>> field = np.random.default_rng(0).gamma(2.0, size=(20, 20))
            >>> fig, ax = plt.subplots()
            >>> contours = ax.contourf(field)
            >>> cbar, hist_ax = histogram_colorbar(
            ...     contours, values=field, bins=10, location="bottom"
            ... )
            >>> cbar.orientation
            'horizontal'
            >>> plt.close(fig)

            ```
        - A contour set does not carry its data, so leaving it out is an error:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.colorbar import histogram_colorbar
            >>> fig, ax = plt.subplots()
            >>> histogram_colorbar(ax.contourf([[0, 1], [2, 3]]))
            Traceback (most recent call last):
                ...
            ValueError: The mappable does not carry the plotted data; pass the data as `values`.
            >>> plt.close(fig)

            ```

    See Also:
        cleopatra.styling.styles.colorbar_legend: The plain colorbar.
        cleopatra.styling.styles.histogram_legend: The histogram on its own.
    """
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins!r}.")
    data = _finite_mapped_values(mappable, values)
    location = cbar_kw.get("location")
    if orientation is None:
        orientation = _implied_orientation(location) or "vertical"
    _validate_orientation(orientation)
    vertical = orientation == "vertical"
    parents = ax if ax is not None else getattr(mappable, "axes", None)
    side = location or ("right" if vertical else "bottom")
    depth, pad = _histogram_layout([] if parents is None else parents, side, cbar_kw)
    cbar_kw.update(pad)
    cbar = colorbar_legend(mappable, ax, orientation=orientation, **cbar_kw)

    # Work in the colorbar axis' own scale rather than with `norm.inverse`,
    # which a `BoundaryNorm` does not have.
    scale = cbar.long_axis.get_transform()
    lo, hi = scale.transform(np.array([cbar.vmin, cbar.vmax], dtype=float))
    edges = np.sort(scale.inverted().transform(np.linspace(lo, hi, bins + 1)))
    # The colorbar rounds its ends through the norm's inverse; snap them back to
    # the exact limits so the extreme values stay inside the end bins.
    ends = np.array([cbar.vmin, cbar.vmax], dtype=float)
    limits = np.array([cbar.norm.vmin, cbar.norm.vmax], dtype=float)
    snapped = np.where(np.isclose(ends, limits, rtol=1e-9, atol=0.0), limits, ends)
    edges[[0, -1]] = np.sort(snapped)

    start = -(depth + _HISTOGRAM_GAP)
    if cbar.long_axis.get_ticks_position() in ("left", "bottom"):
        start = 1.0 + _HISTOGRAM_GAP
    if vertical:
        bounds, shared = (start, 0.0, depth, 1.0), {"sharey": cbar.ax}
    else:
        bounds, shared = (0.0, start, 1.0, depth), {"sharex": cbar.ax}
    hist_ax = cbar.ax.inset_axes(bounds, **shared)
    histogram_legend(
        hist_ax,
        data,
        cmap=cbar.cmap,
        norm=cbar.norm,
        bins=edges,
        orientation="horizontal" if vertical else "vertical",
    )
    if start < 0:  # keep the bars growing away from the colorbar
        (hist_ax.xaxis if vertical else hist_ax.yaxis).set_inverted(True)
    hist_ax.axis("off")
    return cbar, hist_ax
