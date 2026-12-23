"""Tick formatting for longitude / latitude axes.

`LonLatFormatter` is a plain `matplotlib.ticker.Formatter`: it turns a tick
position that is already in degrees into text such as `40.5°N` or
`40°30'00"N`. It does no projection work, so an axis in projected units needs
its tick positions converted to degrees by the caller first.
"""

from __future__ import annotations

import math

from matplotlib.ticker import Formatter

__all__ = ["LonLatFormatter"]

#: The `(positive, negative)` hemisphere suffixes of each coordinate.
_HEMISPHERES = {"lon": ("E", "W"), "lat": ("N", "S")}

#: The label styles `LonLatFormatter` accepts.
_STYLES = ("decimal", "dms")


class LonLatFormatter(Formatter):
    """Label ticks as degrees with a hemisphere suffix.

    Longitudes are wrapped to `[-180, 180]` first. The equator, the prime
    meridian and the antimeridian belong to no hemisphere, so they are labelled
    `0°` and `180°`. A non-finite position gets an empty label.

    Args:
        axis: The coordinate the ticks measure, `"lon"` or `"lat"`.
        style: `"decimal"` for `40.5°N`, or `"dms"` for degrees, minutes and
            whole seconds, `40°30'00"N`.

    Raises:
        ValueError: If `axis` or `style` is not one of the values above.

    Examples:
        - Decimal degrees, the default:
            ```python
            >>> from cleopatra.styling.graticule import LonLatFormatter
            >>> LonLatFormatter("lat")(40.5)
            '40.5°N'
            >>> LonLatFormatter("lon")(200)
            '160°W'

            ```
        - Degrees, minutes and seconds:
            ```python
            >>> from cleopatra.styling.graticule import LonLatFormatter
            >>> print(LonLatFormatter("lon", style="dms")(-3.25))
            3°15'00"W

            ```
        - Label the ticks of a map in degrees:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.graticule import LonLatFormatter
            >>> fig, ax = plt.subplots()
            >>> ax.set_xlim(-10, 10)
            (-10.0, 10.0)
            >>> _ = ax.set_xticks([-10, 0, 10])
            >>> ax.xaxis.set_major_formatter(LonLatFormatter("lon"))
            >>> [label.get_text() for label in ax.get_xticklabels()]
            ['10°W', '0°', '10°E']
            >>> plt.close(fig)

            ```

    See Also:
        cleopatra.basemap.geo.GeoMixin.add_reference_map: Labels its graticule
            with this formatter.
    """

    def __init__(self, axis: str = "lon", *, style: str = "decimal"):
        if axis not in _HEMISPHERES:
            raise ValueError(f"axis must be one of {list(_HEMISPHERES)}, got {axis!r}.")
        if style not in _STYLES:
            raise ValueError(f"style must be one of {list(_STYLES)}, got {style!r}.")
        # Not `self.axis`: matplotlib stores the Axis it is attached to there.
        self._coordinate = axis
        self._style = style

    def __call__(self, value: float, pos: int | None = None) -> str:
        """Return the label for a tick position.

        Args:
            value: The tick position in degrees.
            pos: The tick index matplotlib passes; unused.

        Returns:
            str: The label, or `""` for a non-finite position.

        Examples:
            - Longitudes past the antimeridian wrap, and 180° has no hemisphere:
                ```python
                >>> from cleopatra.styling.graticule import LonLatFormatter
                >>> label = LonLatFormatter("lon")
                >>> label(190), label(180), label(0)
                ('170°W', '180°', '0°')

                ```
            - Seconds are rounded and carried into the minutes:
                ```python
                >>> from cleopatra.styling.graticule import LonLatFormatter
                >>> print(LonLatFormatter("lat", style="dms")(-33.8568))
                33°51'24"S
                >>> print(LonLatFormatter("lat", style="dms")(1.99999))
                2°00'00"N

                ```
        """
        if not math.isfinite(value):
            return ""
        value = float(value)  # matplotlib passes numpy scalars
        if self._coordinate == "lon":
            value = (value + 180.0) % 360.0 - 180.0
        # Compare the text as displayed, so a value that rounds onto the equator,
        # meridian or antimeridian drops its hemisphere too.
        if self._style == "decimal":
            shown, bare = f"{round(abs(value), 9):g}°", ("0°", "180°")
        else:
            minutes, second = divmod(round(abs(value) * 3600.0), 60)
            degree, minute = divmod(minutes, 60)
            shown = f"{degree}°{minute:02d}'{second:02d}\""
            bare = ("0°00'00\"", "180°00'00\"")
        if shown == bare[0]:
            return "0°"
        if self._coordinate == "lon" and shown == bare[1]:
            return "180°"
        suffix = _HEMISPHERES[self._coordinate][value < 0]
        return f"{shown}{suffix}"
