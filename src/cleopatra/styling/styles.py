"""style related functionality"""

from __future__ import annotations

import copy
import logging
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, cast

import matplotlib as mpl
import matplotlib.colors as colors
import matplotlib.patheffects as mpe
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.container import BarContainer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


class ColorScale(StrEnum):
    """Accepted values for the `color_scale` option of cleopatra glyphs.

    Members are plain strings (`StrEnum`), so `ColorScale.LINEAR == "linear"`
    holds and any code that treats the value as a string keeps working
    whether the caller passes the enum member or the bare string. Lookup is
    case-insensitive: `ColorScale("Linear") is ColorScale.LINEAR`.

    Examples:
        - The members behave like their string values:
            ```python
            >>> from cleopatra.styling.styles import ColorScale
            >>> ColorScale.LINEAR == "linear"
            True
            >>> str(ColorScale.POWER)
            'power'

            ```
        - Construction is case-insensitive; bad values raise `ValueError`:
            ```python
            >>> from cleopatra.styling.styles import ColorScale
            >>> ColorScale("Boundary-Norm") is ColorScale.BOUNDARY_NORM
            True
            >>> ColorScale("nope")
            Traceback (most recent call last):
                ...
            ValueError: 'nope' is not a valid ColorScale

            ```
    """

    LINEAR = "linear"
    POWER = "power"
    SYM_LOGNORM = "sym-lognorm"
    LOGNORM = "lognorm"
    BOUNDARY_NORM = "boundary-norm"
    MIDPOINT = "midpoint"
    EQUALIZE = "equalize"

    @classmethod
    def _missing_(cls, value: object) -> ColorScale | None:
        """Resolve a case-insensitive string to a member, else `None`.

        Called by `enum.Enum` when a direct value lookup fails. Only
        strings are coerced (lower-cased and re-matched); anything else
        (an int, `None`, …) returns `None` so `ColorScale(value)`
        raises the usual `ValueError`.

        Args:
            value: The value passed to `ColorScale(value)` that did not
                match a member directly.

        Returns:
            ColorScale or None: The matching member, or `None` to let
                `Enum` raise `ValueError`.
        """
        if isinstance(value, str):
            lowered = value.lower()
            for member in cls:
                if member.value == lowered:
                    return member
        return None


DEFAULT_OPTIONS: dict[str, Any] = {
    "figsize": (8, 8),
    "title": None,
    "title_size": 15,
    "ylabel": "",
    "ylabel_font_size": 11,
    "xlabel": "",
    "xlabel_font_size": 11,
    "xtick_font_size": 11,
    "ytick_font_size": 11,
    "legend": "",
    "legend_size": 10,
    "color_1": "#3D59AB",
    "color_2": "#DC143C",
    "line_width": 3,
    "cbar_length": 0.75,
    "cbar_orientation": "vertical",
    "cmap": "coolwarm_r",
    "cbar_label_size": 12,
    "cbar_label": None,
    "cbar_label_rotation": None,
    "cbar_label_location": "center",
    "ticks_spacing": 5,
    "color_scale": "linear",
    "gamma": 0.5,
    "line_scale": None,
    "line_threshold": None,
    "bounds": None,
    "midpoint": 0,
    "samples": 512,
    "norm": None,
    "grid_alpha": 0.75,
}

#: Classification options (`scheme` selects a `classify` scheme, explicit
#: bin edges, or the literal `"categorical"` for a `styles.categorize`
#: distinct-value mapping — supported only by glyphs whose values are
#: nominal, see `Glyph._SUPPORTS_CATEGORICAL_SCHEME`; `k` is the class count,
#: ignored by `"categorical"`; `category_legend_kwargs` is forwarded to the
#: `disjoint_legend` a `"categorical"` scheme draws, e.g. `loc`/`ncol`/
#: `bbox_to_anchor`/`title` — see `Glyph.create_categorical_legend`).
#: Mixed into the option dicts of glyphs that classify their data — those
#: whose colour mapping routes through `Glyph._prepare_scalar_mapping`, plus
#: `ArrayGlyph`, which bypasses that pipeline but wires `scheme` into its own
#: raster norm path (`_norm_cbar_and_ticks`). Kept out of the shared
#: `DEFAULT_OPTIONS` so a glyph that neither routes through the pipeline nor
#: wires it in (e.g. `MeshGlyph`) rejects `scheme` instead of silently
#: ignoring it.
CLASSIFY_OPTIONS = {
    "scheme": None,
    "k": 5,
    "category_legend_kwargs": None,
}


class Styles:
    """A class providing line and marker styles for matplotlib plots.

    This class contains collections of predefined line styles and marker styles
    that can be used to customize matplotlib plots. It provides static methods
    to retrieve these styles by name or index.

    Attributes:
        line_styles: A dictionary of line style definitions, mapping style names to
            matplotlib line style tuples. Each tuple defines the line style pattern.
        marker_style_list: A list of marker style strings that combine line styles with markers.

    Methods:
        get_line_style(style): Get a line style tuple by name or index.
        get_marker_style(style): Get a marker style string by index.

    Notes:
        Line styles define the pattern of the line (solid, dashed, dotted, etc.),
        while marker styles define both the line pattern and the marker shape
        (circle, square, triangle, etc.) used at data points.

    Examples:
    ```python
    >>> from cleopatra.styling.styles import Styles
    >>> # Get a line style by name
    >>> solid_line = Styles.get_line_style("solid")
    >>> # Get a line style by index
    >>> dashed_line = Styles.get_line_style(5)  # "dashed"
    >>> # Get a marker style
    >>> marker_style = Styles.get_marker_style(0)  # "--o"

    ```
    """

    line_styles = OrderedDict(
        [
            ("solid", (0, ())),  # 0
            ("loosely dotted", (0, (1, 10))),  # 1
            ("dotted", (0, (1, 5))),  # 2
            ("densely dotted", (0, (1, 1))),  # 3
            ("loosely dashed", (0, (5, 10))),  # 4
            ("dashed", (0, (5, 5))),  # 5
            ("densely dashed", (0, (5, 1))),  # 6
            ("loosely dashdotted", (0, (3, 10, 1, 10))),  # 7
            ("dashdotted", (0, (3, 5, 1, 5))),  # 8
            ("densely dashdotted", (0, (3, 1, 1, 1))),  # 9
            ("loosely dashdotdotted", (0, (3, 10, 1, 10, 1, 10))),  # 10
            ("dashdotdotted", (0, (3, 5, 1, 5, 1, 5))),  # 11
            ("densely dashdotdotted", (0, (3, 1, 1, 1, 1, 1))),  # 12
            ("densely dashdotdottededited", (0, (6, 1, 1, 1, 1, 1))),  # 13
        ]
    )

    marker_style_list = [
        "--o",
        ":D",
        "-.H",
        "--x",
        ":v",
        "--|",
        "-+",
        "-^",
        "--s",
        "-.*",
        "-.h",
    ]

    @staticmethod
    def get_line_style(
        style: str | int = "loosely dotted",
    ) -> tuple[int, tuple[int, ...]] | None:
        """Get a matplotlib line style tuple by name or index.

        This method retrieves a line style tuple that can be used with matplotlib
        plotting functions to customize the appearance of lines. The style can be
        specified either by name (string) or by index (integer).

        Args:
            style: The line style to retrieve, by default "loosely dotted".
                If a string, it should be one of the keys in the `line_styles` dictionary.
                If an integer, it should be an index into the `line_styles` dictionary.
                Available style names:
                - "solid"
                - "loosely dotted"
                - "dotted"
                - "densely dotted"
                - "loosely dashed"
                - "dashed"
                - "densely dashed"
                - "loosely dashdotted"
                - "dashdotted"
                - "densely dashdotted"
                - "loosely dashdotdotted"
                - "dashdotdotted"
                - "densely dashdotdotted"
                - "densely dashdotdottededited"

        Returns:
            A matplotlib line style tuple that can be used with plot functions.
            The tuple format is (offset, (on_off_seq)) where:
            - offset is usually 0
            - on_off_seq is a sequence of on/off lengths in points

        Raises:
            KeyError: If the style name provided does not exist in the `line_styles`
                dictionary. In this case, a message is printed and the available styles
                are listed.

        Examples:
        Get a line style by name:
        ```python
        >>> from cleopatra.styling.styles import Styles
        >>> solid = Styles.get_line_style("solid")
        >>> solid
        (0, ())

        ```
        Get a line style by index:
        ```python
        >>> dashed = Styles.get_line_style(5)  # "dashed"
        >>> dashed
        (0, (5, 5))

        ```
        Use a line style in a matplotlib plot:
        ```python
        >>> import matplotlib.pyplot as plt
        >>> import numpy as np
        >>> x = np.linspace(0, 10, 100)
        >>> y = np.sin(x)
        >>> plt.plot(x, y, linestyle=Styles.get_line_style("dashed"))  # doctest: +SKIP

        ```
        """
        if isinstance(style, str):
            try:
                return Styles.line_styles[style]
            except KeyError:
                msg = (
                    f" The style name you entered-{style}-does not exist please"
                    "choose from the available styles"
                )
                print(msg)
                print(list(Styles.line_styles))
                return None
        else:
            return list(Styles.line_styles.items())[style][1]

    @staticmethod
    def get_marker_style(style: int) -> str:
        """Get a matplotlib marker style string by index.

        This method retrieves a marker style string that can be used with matplotlib
        plotting functions to customize the appearance of markers and lines. The style
        is specified by an index into the `marker_style_list`.

        Args:
            style: The index of the marker style to retrieve from the `marker_style_list`.
                If the index is out of range, it will be wrapped around using modulo
                operation to ensure a valid style is always returned.

        Returns:
            A matplotlib marker style string that combines line style and marker.
            Examples: "--o" (dashed line with circle markers), ":D" (dotted line with
            diamond markers), etc.

        Notes:
            The marker style strings use matplotlib's shorthand notation:
            - Line styles: "-" (solid), "--" (dashed), "-." (dash-dot), ":" (dotted)
            - Markers: "o" (circle), "D" (diamond), "s" (square), "^" (triangle up), etc.

        Examples:
        Get a marker style by index:
        ```python
        >>> from cleopatra.styling.styles import Styles
        >>> # Get the first marker style
        >>> style0 = Styles.get_marker_style(0)
        >>> style0
        '--o'

        >>> # Get another marker style
        >>> style1 = Styles.get_marker_style(1)
        >>> style1
        ':D'

        ```
        Handle index out of range (wraps around):
        ```python
        >>> # If we have 11 styles and request index 15, we get style at index 15 % 11 = 4
        >>> len(Styles.marker_style_list)
        11
        >>> style15 = Styles.get_marker_style(15)  # Same as style4
        >>> style4 = Styles.get_marker_style(4)
        >>> style15 == style4
        True

        ```
        Use a marker style in a matplotlib plot:
        ```python
        >>> import matplotlib.pyplot as plt
        >>> import numpy as np
        >>> x = np.linspace(0, 10, 20)
        >>> y = np.sin(x)
        >>> plt.plot(x, y, Styles.get_marker_style(0))  # doctest: +SKIP

        ```
        """
        if style > len(Styles.marker_style_list) - 1:
            style = style % len(Styles.marker_style_list)
        return Styles.marker_style_list[style]


class Scale:
    """A class providing various scaling functions for data visualization.

    This class contains static methods for different types of scaling operations
    that can be used to transform data values for visualization purposes. These
    include logarithmic scaling, power scaling, identity scaling, and general
    value rescaling between different ranges.

    Methods:
        log_scale(val): Apply logarithmic (base 10) scaling to a value.
        power_scale(min_val): Create a power scaling function based on a minimum value.
        identity_scale(min_val, max_val): Create an identity scaling function that always returns 2.
        rescale(old_value, old_min, old_max, new_min, new_max): Rescale a value from one range to another.

    Notes:
        Scaling functions are useful for transforming data to improve visualization,
        especially when dealing with data that spans multiple orders of magnitude or
        needs to be normalized to a specific range.

    Examples:
        Apply logarithmic scaling:
    ```python
    >>> from cleopatra.styling.styles import Scale
    >>> Scale.log_scale(100)
    np.float64(2.0)
    >>> Scale.log_scale(1000)
    np.float64(3.0)

    ```
    Rescale a value from one range to another:
    ```python
    >>> Scale.rescale(5, 0, 10, 0, 100)  # 5 is 50% of [0,10], so 50% of [0,100] is 50
    50.0
    >>> Scale.rescale(75, 0, 100, -1, 1)  # 75 is 75% of [0,100], so 75% of [-1,1] is 0.5
    0.5

    ```
    """

    def __init__(self):
        """Initialize a Scale object.

        Note that this class is primarily intended to be used via its static methods,
        so initialization is not typically necessary.
        """
        pass

    @staticmethod
    def log_scale(val: float | np.ndarray) -> np.floating | np.ndarray:
        """Apply logarithmic (base 10) scaling to a value or array.

        This method computes the base-10 logarithm of the input value(s),
        which is useful for visualizing data that spans multiple orders of magnitude.

        Args:
            val: The value or array of values to be logarithmically scaled.
                Must be positive (greater than 0) to avoid math domain errors.

        Returns:
            The base-10 logarithm of the input value(s).
            If the input is an array, the output will be an array of the same shape.

        Notes:
            Logarithmic scaling is particularly useful for:
            - Data that spans multiple orders of magnitude
            - Compressing wide ranges of values into a more manageable range
            - Visualizing exponential growth or decay

        Examples:
        Scale a single value:
        ```python
        >>> from cleopatra.styling.styles import Scale
        >>> Scale.log_scale(100)
        np.float64(2.0)
        >>> Scale.log_scale(1000)
        np.float64(3.0)

        ```
        Scale an array of values:
        ```python
        >>> import numpy as np
        >>> values = np.array([1, 10, 100, 1000])
        >>> Scale.log_scale(values)
        array([0., 1., 2., 3.])

        ```
        """
        return np.log10(val)

    @staticmethod
    def power_scale(min_val: float) -> Callable:
        """Create a power scaling function based on a minimum value.

        This method returns a function that applies power scaling to its input.
        The scaling function first shifts the input value by adding the absolute
        value of the minimum value plus 1 (to ensure positive values), then
        divides by 1000 and squares the result.

        Args:
            min_val: The minimum value in the data range. Used to shift the data to ensure
                all values are positive before applying the power transformation.

        Returns:
            A function that takes a value or array and returns the power-scaled result.
            The returned function has the signature: f(val) -> float or numpy.ndarray

        Notes:
            Power scaling is useful for:
            - Emphasizing differences in smaller values
            - Compressing the range of larger values
            - Creating non-linear visualizations where small changes in small values
              are more important than small changes in large values

        Examples:
        Create a power scaling function and apply it to values:
        ```python
        >>> from cleopatra.styling.styles import Scale
        >>> # Create a scaling function with minimum value -10
        >>> scale_func = Scale.power_scale(-10)
        >>> # Apply to a single value
        >>> scale_func(5)  # (5 + |-10| + 1) / 1000)^2 = (5 + 10 + 1)^2 / 1000000 = 16^2 / 1000000 = 256 / 1000000 = 0.000256
        0.000256
        >>> # Apply to another value
        >>> scale_func(100)  # (100 + |-10| + 1) / 1000)^2 = (100 + 10 + 1)^2 / 1000000 = 111^2 / 1000000 = 12321 / 1000000 ≈ 0.012321
        0.012321

        ```
        Apply to an array of values:
        ```python
        >>> import numpy as np
        >>> values = np.array([0, 10, 100])
        >>> scale_func = Scale.power_scale(-5)
        >>> scale_func(values)  # doctest: +ELLIPSIS
        array([3.6000e-05, 2.5600e-04, 1.1236e-02])

        >>> # [(0+5+1)/1000]^2, [(10+5+1)/1000]^2, [(100+5+1)/1000]^2]
        ```
        """

        def scalar(val):
            val = val + abs(min_val) + 1
            return (val / 1000) ** 2

        return scalar

    @staticmethod
    def identity_scale(min_val: float, max_val: float) -> Callable:
        """Create a constant scaling function that always returns 2.

        This method returns a function that ignores its input and always returns
        the constant value 2. Despite its name, this is not a true identity function
        (which would return the input unchanged), but rather a constant function.

        Args:
            min_val: The minimum value in the data range. This parameter is not used in the
                implementation but is included for API consistency with other scaling methods.
            max_val: The maximum value in the data range. This parameter is not used in the
                implementation but is included for API consistency with other scaling methods.

        Returns:
            A function that takes any input and always returns 2.
            The returned function has the signature: f(val) -> int

        Notes:
            This function can be useful in situations where:
            - A constant size or value is needed regardless of the input data
            - A placeholder scaling function is required
            - Testing or debugging code that expects a scaling function

        Examples:
        Create and use the constant scaling function:
        ```python
        >>> from cleopatra.styling.styles import Scale
        >>> scale_func = Scale.identity_scale(0, 100)  # min_val and max_val are ignored
        >>> scale_func(5)  # Returns 2 regardless of input
        2
        >>> scale_func(100)  # Still returns 2
        2
        >>> scale_func(-10)  # Still returns 2
        2

        ```
        Works with arrays too, but returns a scalar, not an array:
        ```python
        >>> import numpy as np
        >>> values = np.array([1, 2, 3, 4, 5])
        >>> scale_func(values)  # Returns scalar 2, not an array of 2s
        2

        ```
        """

        def scalar(val):
            return 2

        return scalar

    @staticmethod
    def rescale(
        old_value: float | np.ndarray,
        old_min: float,
        old_max: float,
        new_min: float,
        new_max: float,
    ) -> float | np.ndarray:
        """Rescale a value from one range to another.

        This method performs linear rescaling of a value from an original range
        [old_min, old_max] to a new range [new_min, new_max]. The transformation
        preserves the relative position of the value within its range.

        Args:
            old_value: The value(s) to be rescaled. Can be a single value or an array.
            old_min: The minimum value of the original range.
            old_max: The maximum value of the original range.
            new_min: The minimum value of the target range.
            new_max: The maximum value of the target range.

        Returns:
            The rescaled value(s) in the new range. If the input is an array,
            the output will be an array of the same shape.

        Notes:
            The rescaling formula is:
            new_value = (((old_value - old_min) * (new_max - new_min)) / (old_max - old_min)) + new_min

            This function is useful for:
            - Normalizing data to a specific range (e.g., [0, 1])
            - Converting between different units or scales
            - Preparing data for visualization with specific bounds

        Examples:
        Rescale a value from [0, 10] to [0, 100]:
        ```python
        >>> from cleopatra.styling.styles import Scale
        >>> Scale.rescale(5, 0, 10, 0, 100)  # 5 is 50% of [0,10], so 50% of [0,100] is 50
        50.0

        ```
        Rescale a value from [0, 100] to [-1, 1]:
        ```python
        >>> Scale.rescale(75, 0, 100, -1, 1)  # 75 is 75% of [0,100], so 75% of [-1,1] is 0.5
        0.5

        ```
        Rescale an array of values:
        ```python
        >>> import numpy as np
        >>> values = np.array([0, 5, 10])
        >>> Scale.rescale(values, 0, 10, 0, 1)  # Normalize to [0,1]
        array([0. , 0.5, 1. ])

        ```
        Invert a range by swapping the new min and max:
        ```python
        >>> Scale.rescale(25, 0, 100, 1, 0)  # 25 is 25% from min, so 25% from max in new range is 0.75
        0.75

        ```
        """
        old_range = old_max - old_min
        new_range = new_max - new_min
        new_value = (((old_value - old_min) * new_range) / old_range) + new_min

        return new_value


#: Accepted values for the `size_scale` of `resolve_sizes` — the transform
#: applied to the magnitudes before they are linearly rescaled into the output
#: range. `"sqrt"` matches perceived marker *area*; `"log"` suits magnitudes
#: that span orders of magnitude.
SIZE_SCALES = ("linear", "log", "sqrt")


def resolve_sizes(
    values: np.ndarray | Sequence[float],
    out_min: float,
    out_max: float,
    scale: str = "linear",
) -> np.ndarray:
    """Map per-item magnitudes to a visual size range.

    The reusable value→size primitive shared by size-encoding glyphs: it
    turns a per-item magnitude array into an array of visual sizes spanning
    `[out_min, out_max]`, optionally pre-transforming the magnitudes
    (`"log"` / `"sqrt"`) before the linear rescale. `ScatterGlyph` uses it
    for marker area (`s`); a future `FlowGlyph` can reuse it for line width.
    The linear rescale itself is delegated to `Scale.rescale`, so this never
    re-implements the range mapping.

    The mapping is monotonic in the input, so larger magnitudes always map
    to larger sizes. When every (finite) magnitude is equal, there is no
    spread to encode and the midpoint of the output range is returned for
    each item.

    Args:
        values: The per-item magnitudes to map. Must be finite — a
            non-finite entry (`NaN`/`inf`) would map to a `NaN` size, so it
            is rejected rather than silently rendered as a broken marker.
        out_min: The smallest output size (maps to the minimum magnitude).
        out_max: The largest output size (maps to the maximum magnitude).
        scale: The pre-transform: `"linear"` (identity), `"log"`
            (`log10`, requires strictly positive magnitudes), or `"sqrt"`
            (requires non-negative magnitudes). Case-insensitive. Default
            is `"linear"`.

    Returns:
        np.ndarray: The mapped sizes, the same shape as `values`, spanning
            `[out_min, out_max]` for non-degenerate input.

    Raises:
        ValueError: If `values` is empty or contains non-finite entries, if
            `scale` is not one of `SIZE_SCALES`, if `scale="log"` and any
            magnitude is non-positive, or if `scale="sqrt"` and any
            magnitude is negative.

    Examples:
        - Linear mapping spans the output range, smallest→`out_min`:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import resolve_sizes
            >>> sizes = resolve_sizes(np.array([0.0, 5.0, 10.0]), 10.0, 200.0)
            >>> [float(s) for s in sizes]
            [10.0, 105.0, 200.0]

            ```
        - The mapping is monotonic, so ranking is preserved:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import resolve_sizes
            >>> sizes = resolve_sizes(np.array([3.0, 1.0, 2.0]), 0.0, 1.0)
            >>> bool(sizes[1] < sizes[2] < sizes[0])
            True

            ```
        - All-equal magnitudes map to the output midpoint:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import resolve_sizes
            >>> [float(s) for s in resolve_sizes(np.full(3, 4.0), 10.0, 50.0)]
            [30.0, 30.0, 30.0]

            ```
    """
    values = np.asarray(values, dtype=float)
    scale = str(scale).lower()
    if scale not in SIZE_SCALES:
        valid = ", ".join(repr(s) for s in SIZE_SCALES)
        raise ValueError(f"Invalid size_scale {scale!r}. Expected one of {valid}.")
    if values.size == 0:
        raise ValueError("Cannot resolve sizes: `values` is empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Cannot resolve sizes: `values` contains non-finite entries "
            "(NaN/inf). Filter them before mapping to sizes."
        )
    if scale == "log":
        if np.any(values <= 0):
            raise ValueError("size_scale='log' requires strictly positive magnitudes.")
        transformed = Scale.log_scale(values)
    elif scale == "sqrt":
        if np.any(values < 0):
            raise ValueError("size_scale='sqrt' requires non-negative magnitudes.")
        transformed = np.sqrt(values)
    else:  # linear
        transformed = values

    transformed = np.asarray(transformed, dtype=float)

    lo, hi = float(transformed.min()), float(transformed.max())
    if hi == lo:
        midpoint = (out_min + out_max) / 2.0
        return np.full(values.shape, midpoint, dtype=float)
    return np.asarray(Scale.rescale(transformed, lo, hi, out_min, out_max))


class MidpointNormalize(colors.Normalize):
    """A normalization class that scales data with a midpoint.

    This class extends matplotlib's Normalize class to create a colormap
    normalization that has a fixed midpoint. This is useful for data that
    has a natural midpoint (like zero) where the colormap should be centered,
    regardless of the actual data range.

    The normalization maps values to the range [0, 1] with the midpoint
    mapped to 0.5, which allows for symmetric colormaps to be properly centered.

    Args:
        vmin: The minimum data value that corresponds to 0 in the normalized data.
            If None, it is automatically calculated from the data.
        vmax: The maximum data value that corresponds to 1 in the normalized data.
            If None, it is automatically calculated from the data.
        midpoint: The data value that corresponds to 0.5 in the normalized data.
            If None, it defaults to the midpoint between vmin and vmax.
        clip: If True, values outside the [vmin, vmax] range are clipped to be
            within that range, by default False.

    Attributes:
        midpoint: The data value that will be mapped to 0.5 in the normalized data.

    Notes:
        This normalization is particularly useful for:
        - Diverging colormaps where a specific value should be at the center
        - Data with positive and negative values where zero should be the midpoint
        - Highlighting deviations from a reference value

    Examples:
    Create a plot with a midpoint normalization:
    ```python
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from cleopatra.styling.styles import MidpointNormalize
    >>> # Create some data with positive and negative values
    >>> data = np.linspace(-10, 10, 100)
    >>> # Create a normalization with midpoint at 0
    >>> norm = MidpointNormalize(vmin=-10, vmax=10, midpoint=0)
    >>> # Use in a plot
    >>> plt.figure(figsize=(8, 1)) # doctest: +SKIP
    >>> plt.imshow([data], cmap='coolwarm', norm=norm, aspect='auto')  # doctest: +SKIP
    >>> plt.colorbar()  # doctest: +SKIP
    >>> plt.title('Midpoint Normalization with midpoint=0')  # doctest: +SKIP
    >>> plt.tight_layout()  # doctest: +SKIP

    ```
    Create a normalization with a non-zero midpoint (5):
    ```python
    >>> norm = MidpointNormalize(vmin=0, vmax=10, midpoint=5)

    ```
    - Values below midpoint are mapped to [0, 0.5]
    ```python
    >>> norm(0)
    masked_array(data=0.,
                 mask=False,
           fill_value=1e+20)
    >>> norm(2.5)
    masked_array(data=0.25,
                 mask=False,
           fill_value=1e+20)

    ```
    - Midpoint is mapped to 0.5
    ```python
    >>> norm(5)
    masked_array(data=0.5,
                 mask=False,
           fill_value=1e+20)

    ```
    - Values above midpoint are mapped to [0.5, 1]
    ```python
    >>> norm(7.5)
    masked_array(data=0.75,
                 mask=False,
           fill_value=1e+20)
    >>> norm(10)
    masked_array(data=1.,
                 mask=False,
           fill_value=1e+20)

    ```
    """

    def __init__(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        midpoint: float | None = None,
        clip: bool = False,
    ) -> None:
        """Initialize a MidpointNormalize instance.

        Args:
            vmin: The minimum data value that corresponds to 0 in the normalized data.
                If None, it is automatically calculated from the data when the
                normalization is applied.
            vmax: The maximum data value that corresponds to 1 in the normalized data.
                If None, it is automatically calculated from the data when the
                normalization is applied.
            midpoint: The data value that corresponds to 0.5 in the normalized data.
                If None, it defaults to the midpoint between vmin and vmax.
            clip: If True, values outside the [vmin, vmax] range are clipped to be
                within that range, by default False.

        Notes:
            This initialization sets up the midpoint attribute and calls the parent
            class (matplotlib.colors.Normalize) constructor with the vmin, vmax, and
            clip parameters.

        Examples:
        Create a normalization with default parameters:
        ```python
        >>> from cleopatra.styling.styles import MidpointNormalize
        >>> norm = MidpointNormalize()  # vmin, vmax, midpoint will be determined from data

        ```
        Create a normalization with specific range and midpoint:
        ```python
        >>> norm = MidpointNormalize(vmin=-10, vmax=10, midpoint=0)
        >>> norm.midpoint
        0

        ```
        """
        self.midpoint = midpoint
        colors.Normalize.__init__(self, vmin, vmax, clip)

    def __call__(  # type: ignore[override]
        self, value: float | np.ndarray, clip: bool | None = None
    ) -> np.ma.MaskedArray:
        """Normalize data values to the [0, 1] range with a fixed midpoint.

        This method implements the normalization logic, mapping input values to
        the range [0, 1] with the midpoint mapped to 0.5. It uses linear interpolation
        to create two separate linear mappings: one for values below the midpoint
        and another for values above the midpoint.

        Args:
            value: The data value(s) to normalize. Can be a single value or an array.
            clip: Whether to clip the input values to the [vmin, vmax] range.
                If None, the clip attribute of the instance is used.

        Returns:
            The normalized value(s) in the range [0, 1], with the midpoint mapped to 0.5.
            If the input is an array, the output will be an array of the same shape.
            Masked values in the input remain masked in the output.

        Notes:
            The normalization is performed using numpy's interp function, which does
            linear interpolation between the points:
            - (vmin, 0): minimum value maps to 0
            - (midpoint, 0.5): midpoint value maps to 0.5
            - (vmax, 1): maximum value maps to 1

            This creates a piecewise linear mapping that ensures the midpoint is
            always at 0.5 in the normalized range.

        Examples:
        - Normalize values with a zero midpoint:
        ```python
        >>> from cleopatra.styling.styles import MidpointNormalize
        >>> norm = MidpointNormalize(vmin=-10, vmax=10, midpoint=0)
        >>> # Values below midpoint are mapped to [0, 0.5]
        >>> norm(-10)  # vmin maps to 0
        masked_array(data=0.,
                     mask=False,
               fill_value=1e+20)
        >>> norm(-5)   # halfway between vmin and midpoint maps to 0.25
        masked_array(data=0.25,
                     mask=False,
               fill_value=1e+20)

        ```
        - Midpoint maps to 0.5
        ```python
        >>> norm(0)
        masked_array(data=0.5,
                     mask=False,
               fill_value=1e+20)

        ```
        - Values above midpoint are mapped to [0.5, 1]
        ```python
        >>> norm(5)    # halfway between midpoint and vmax maps to 0.75
        masked_array(data=0.75,
                     mask=False,
               fill_value=1e+20)
        >>> norm(10)   # vmax maps to 1
        masked_array(data=1.,
                     mask=False,
               fill_value=1e+20)

        ```
        Normalize an array of values:
        ```python
        >>> import numpy as np
        >>> values = np.array([-10, -5, 0, 5, 10])
        >>> norm(values)
        masked_array(data=[0.  , 0.25, 0.5 , 0.75, 1.  ],
                     mask=False,
               fill_value=1e+20)

        ```
        """
        x = cast("list[float]", [self.vmin, self.midpoint, self.vmax])
        y = [0.0, 0.5, 1.0]

        return np.ma.masked_array(np.interp(value, x, y))


def disjoint_legend(
    ax: Axes,
    colors: Sequence,
    labels: Sequence[str],
    *,
    edgecolor: str = "none",
    **kwargs,
) -> Legend:
    """Attach a categorical (disjoint) swatch legend to an axes.

    Builds one filled rectangle (`matplotlib.patches.Patch`) per
    category and registers them as a legend on `ax`. This is the
    discrete counterpart to a colorbar: use it when categories are
    nominal/disjoint (land-cover classes, region names, ...) rather
    than samples of a continuous scale, where a colorbar would imply a
    false ordering.

    Args:
        ax: The axes the legend is attached to.
        colors: One color per category, in any matplotlib color form
            (name, hex, or RGB(A) tuple). Must be the same length as
            `labels`.
        labels: The category label drawn next to each swatch. Must be
            the same length as `colors`.
        edgecolor: Outline color for every swatch. Defaults to
            `"none"` (no border), matching cleopatra's flat look.
        **kwargs (Any): Forwarded verbatim to `Axes.legend` (e.g. `title`,
            `loc`, `ncol`, `bbox_to_anchor`, `fontsize`).

    Returns:
        Legend: The created legend artist, already added to `ax`.

    Raises:
        ValueError: If `colors` and `labels` have different lengths.

    Examples:
        - Build a three-class legend and read back its labels:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import disjoint_legend
            >>> fig, ax = plt.subplots()
            >>> legend = disjoint_legend(
            ...     ax,
            ...     ["#1b9e77", "#d95f02", "#7570b3"],
            ...     ["water", "urban", "forest"],
            ... )
            >>> [t.get_text() for t in legend.get_texts()]
            ['water', 'urban', 'forest']

            ```
        - Forward `Axes.legend` kwargs such as a title and column count:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import disjoint_legend
            >>> fig, ax = plt.subplots()
            >>> legend = disjoint_legend(
            ...     ax, ["red", "blue"], ["hot", "cold"], title="Class", ncol=2
            ... )
            >>> legend.get_title().get_text()
            'Class'

            ```
        - Mismatched lengths raise `ValueError`:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import disjoint_legend
            >>> fig, ax = plt.subplots()
            >>> disjoint_legend(ax, ["red", "blue"], ["only-one"])
            Traceback (most recent call last):
                ...
            ValueError: colors and labels must have the same length, got 2 and 1.

            ```
    """
    colors = list(colors)
    labels = list(labels)
    if len(colors) != len(labels):
        raise ValueError(
            "colors and labels must have the same length, got "
            f"{len(colors)} and {len(labels)}."
        )
    handles = [
        Patch(facecolor=color, edgecolor=edgecolor, label=label)
        for color, label in zip(colors, labels)
    ]
    return ax.legend(handles=handles, **kwargs)


def hatch_legend(
    ax: Axes,
    hatches: Sequence[str],
    labels: Sequence[str],
    *,
    facecolor: str = "none",
    edgecolor: str = "black",
    **kwargs,
) -> Legend:
    """Attach a legend whose swatch *pattern* encodes a mask or a class.

    The pattern counterpart to `disjoint_legend`: it draws a hatch per entry
    rather than a colour, so a hatched overlay (a significance or uncertainty
    mask drawn with `Contour(hatches=..., fill=False)`) gets a legend
    explaining the pattern -- without spending the colour channel the data
    already uses. Builds one `matplotlib.patches.Patch` proxy per entry.

    Args:
        ax: The axes the legend is attached to.
        hatches: One matplotlib hatch string per entry (e.g. `"///"`,
            `"..."`, `"xx"`). Must be the same length as `labels`.
        labels: The label drawn next to each hatched swatch. Must be the same
            length as `hatches`.
        facecolor: Swatch fill behind the hatching. Defaults to `"none"`
            (transparent), so only the pattern reads.
        edgecolor: Colour of the hatch strokes (and swatch border). Defaults
            to `"black"`.
        **kwargs (Any): Forwarded verbatim to `Axes.legend` (e.g. `title`, `loc`,
            `ncol`, `bbox_to_anchor`, `fontsize`).

    Returns:
        Legend: The created legend artist, already added to `ax`.

    Raises:
        ValueError: If `hatches` and `labels` have different lengths.

    Examples:
        - A one-entry significance legend carries its label and its hatch:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import hatch_legend
            >>> fig, ax = plt.subplots()
            >>> legend = hatch_legend(ax, ["///"], ["p < 0.05"])
            >>> [t.get_text() for t in legend.get_texts()]
            ['p < 0.05']
            >>> legend.legend_handles[0].get_hatch()
            '///'

            ```
        - Mismatched lengths raise `ValueError`:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import hatch_legend
            >>> fig, ax = plt.subplots()
            >>> hatch_legend(ax, ["///", "..."], ["only-one"])
            Traceback (most recent call last):
                ...
            ValueError: hatches and labels must have the same length, got 2 and 1.

            ```
    """
    hatches = list(hatches)
    labels = list(labels)
    if len(hatches) != len(labels):
        raise ValueError(
            "hatches and labels must have the same length, got "
            f"{len(hatches)} and {len(labels)}."
        )
    handles = [
        Patch(facecolor=facecolor, edgecolor=edgecolor, hatch=hatch, label=label)
        for hatch, label in zip(hatches, labels)
    ]
    return ax.legend(handles=handles, **kwargs)


def size_legend(
    ax: Axes,
    marker_sizes: Sequence[float],
    labels: Sequence[str],
    *,
    color: str = "0.4",
    marker: str = "o",
    **kwargs,
) -> Legend:
    """Attach a legend whose marker *sizes* encode magnitude.

    The size counterpart to `disjoint_legend`: where that varies the swatch
    *colour*, this varies the marker *size*, so it is the right legend for a
    bubble / size-scaled scatter (e.g. `ScatterGlyph(..., sizes=...)`). One
    proxy marker is drawn per entry, sized to match the points it
    represents.

    `marker_sizes` are scatter-style **areas** (points², the same unit as a
    glyph's resolved `s`); each is converted to the matplotlib `Line2D`
    `markersize` (a diameter in points) via `sqrt`, so the swatches match
    the plotted points visually.

    Args:
        ax: The axes the legend is attached to.
        marker_sizes: The representative marker areas (points²), one per
            legend entry. Must be the same length as `labels`.
        labels: The text drawn next to each marker. Must be the same length
            as `marker_sizes`.
        color: Fill colour for every proxy marker. Defaults to a neutral
            grey (`"0.4"`) because the legend encodes size, not colour.
        marker: The marker style for the proxies. Defaults to `"o"`.
        **kwargs (Any): Forwarded verbatim to `Axes.legend` (e.g. `title`, `loc`,
            `labelspacing`, `bbox_to_anchor`).

    Returns:
        Legend: The created legend artist, already added to `ax`.

    Raises:
        ValueError: If `marker_sizes` and `labels` have different lengths.

    Examples:
        - Build a three-entry size legend and read back its labels:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import size_legend
            >>> fig, ax = plt.subplots()
            >>> legend = size_legend(ax, [20.0, 100.0, 200.0], ["low", "mid", "high"])
            >>> [t.get_text() for t in legend.get_texts()]
            ['low', 'mid', 'high']

            ```
        - Larger areas produce larger proxy markers (diameters in points):
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import size_legend
            >>> fig, ax = plt.subplots()
            >>> legend = size_legend(ax, [16.0, 64.0], ["small", "big"])
            >>> handles = legend.legend_handles
            >>> round(handles[0].get_markersize(), 1), round(handles[1].get_markersize(), 1)
            (4.0, 8.0)

            ```
    """
    marker_sizes = list(marker_sizes)
    labels = list(labels)
    if len(marker_sizes) != len(labels):
        raise ValueError(
            "marker_sizes and labels must have the same length, got "
            f"{len(marker_sizes)} and {len(labels)}."
        )
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=np.sqrt(max(size, 0.0)),
            label=label,
        )
        for size, label in zip(marker_sizes, labels)
    ]
    return ax.legend(handles=handles, **kwargs)


def width_legend(
    ax: Axes,
    linewidths: Sequence[float],
    labels: Sequence[str],
    *,
    color: str = "0.4",
    **kwargs,
) -> Legend:
    """Attach a legend whose line *widths* encode magnitude.

    The line-width counterpart to `size_legend` (which varies marker size):
    each entry is a short line drawn at the given `linewidth`, so it is the
    right legend for a width-scaled flow / Sankey map
    (e.g. `FlowGlyph(..., widths=...)`).

    Args:
        ax: The axes the legend is attached to.
        linewidths: The representative line widths (points), one per legend
            entry. Must be the same length as `labels`.
        labels: The text drawn next to each line. Must be the same length as
            `linewidths`.
        color: Colour for every proxy line. Defaults to a neutral grey
            (`"0.4"`) because the legend encodes width, not colour.
        **kwargs (Any): Forwarded verbatim to `Axes.legend` (e.g. `title`, `loc`,
            `labelspacing`, `bbox_to_anchor`).

    Returns:
        Legend: The created legend artist, already added to `ax`.

    Raises:
        ValueError: If `linewidths` and `labels` have different lengths.

    Examples:
        - Build a width legend and read back its labels:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import width_legend
            >>> fig, ax = plt.subplots()
            >>> legend = width_legend(ax, [1.0, 3.0, 5.0], ["low", "mid", "high"])
            >>> [t.get_text() for t in legend.get_texts()]
            ['low', 'mid', 'high']

            ```
        - Larger magnitudes give thicker proxy lines:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import width_legend
            >>> fig, ax = plt.subplots()
            >>> legend = width_legend(ax, [1.0, 4.0], ["thin", "thick"])
            >>> handles = legend.legend_handles
            >>> handles[0].get_linewidth(), handles[1].get_linewidth()
            (1.0, 4.0)

            ```
    """
    linewidths = list(linewidths)
    labels = list(labels)
    if len(linewidths) != len(labels):
        raise ValueError(
            "linewidths and labels must have the same length, got "
            f"{len(linewidths)} and {len(labels)}."
        )
    handles = [
        Line2D([], [], color=color, linewidth=lw, label=label)
        for lw, label in zip(linewidths, labels)
    ]
    return ax.legend(handles=handles, **kwargs)


def colorbar_legend(
    mappable: ScalarMappable,
    ax: Axes | Sequence[Axes] | None = None,
    **kwargs,
) -> Colorbar:
    """Attach a continuous colorbar legend for a mappable.

    A thin, glyph-agnostic wrapper over `Figure.colorbar` for callers
    that already hold a mappable (the artist returned by
    `scatter` / `imshow` / `quiver` / a glyph's `plot`) and just want a
    matching colorbar. For full cleopatra colorbar styling (label size,
    location, shrink) use `Glyph.create_color_bar` instead; this helper
    is the minimal counterpart that sits alongside `disjoint_legend`
    and `histogram_legend`.

    Args:
        mappable: A `matplotlib.cm.ScalarMappable` (e.g. the result of
            `ax.scatter(..., c=values)`), carrying the cmap/norm to map.
        ax: Axes to steal space from for the colorbar. A single `Axes`, or a
            sequence of `Axes` for a bar that **spans** them all (e.g. a row
            of facet panels) -- `Figure.colorbar` steals space from each.
            Defaults to the mappable's own axes. The parent figure is inferred
            from the axes used (the first, for a sequence).
        **kwargs (Any): Forwarded to `Figure.colorbar` (e.g. `label`,
            `orientation`, `shrink`, `ticks`, `extend`).

    Returns:
        Colorbar: The created colorbar.

    Raises:
        ValueError: If no axes can be determined (the mappable is not
            attached to an axes and `ax` is None).

    Examples:
        - Build a colorbar for a coloured scatter and read its label:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import colorbar_legend
            >>> fig, ax = plt.subplots()
            >>> sc = ax.scatter([0, 1, 2], [0, 1, 0], c=[10, 20, 30])
            >>> cbar = colorbar_legend(sc, ax, label="depth")
            >>> cbar.ax.get_ylabel()
            'depth'

            ```
        - Span one bar across a row of panels by passing a sequence of axes:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import colorbar_legend
            >>> fig, axes = plt.subplots(1, 3)
            >>> sc = axes[0].scatter([0, 1], [0, 1], c=[1, 2])
            >>> cbar = colorbar_legend(sc, list(axes), label="t")
            >>> cbar.ax.get_ylabel()
            't'

            ```
    """
    parent_ax = ax if ax is not None else getattr(mappable, "axes", None)
    if parent_ax is None:
        raise ValueError(
            "Cannot determine an axes for the colorbar: pass `ax` or use a "
            "mappable already attached to an axes."
        )
    # A sequence of axes makes the bar span all of them -- `Figure.colorbar`
    # steals space from each and accepts the sequence directly (a list or a 1-D
    # or 2-D ndarray, e.g. from `plt.subplots(2, 2)`). The single-`Axes` path is
    # unchanged; for a sequence the figure is taken from the first axes,
    # flattening any ndarray shape.
    if isinstance(parent_ax, Axes):
        anchor = parent_ax
    else:
        flat = np.asarray(parent_ax, dtype=object).ravel()
        if flat.size == 0:
            raise ValueError(
                "Cannot determine an axes for the colorbar: `ax` is an empty sequence."
            )
        anchor = flat[0]
    fig = anchor.figure
    return fig.colorbar(mappable, ax=parent_ax, **kwargs)


def histogram_legend(
    ax: Axes,
    values: np.ndarray | None = None,
    *,
    mappable: ScalarMappable | None = None,
    cmap=None,
    norm: colors.Normalize | None = None,
    bins: int | np.ndarray = 20,
    orientation: str = "vertical",
    **bar_kwargs,
) -> BarContainer:
    """Draw a colour-mapped histogram as a distribution legend.

    Renders a histogram of `values` whose bars are coloured by the same
    colormap/norm used for the data, so the legend doubles as a
    distribution plot — the third legend style alongside the continuous
    colorbar and the categorical `disjoint_legend`. The colour mapping
    can be taken straight from a `mappable` (so it matches a glyph's
    plot exactly) or supplied explicitly via `cmap` / `norm`.

    Args:
        ax: Axes to draw the histogram on (typically a small companion
            axes beside the main plot).
        values: 1D data to histogram. Non-finite entries are dropped.
            Defaults to the mappable's array when `values` is None.
        mappable: Optional `ScalarMappable` to inherit `cmap`, `norm`,
            and (when `values` is None) the data array from.
        cmap (str or Colormap): Colormap name or object. Falls back to the mappable's
            cmap, then to matplotlib's default. Ignored when a
            `mappable` provides one and `cmap` is None.
        norm: Normalization for mapping bin centres to colours. Falls
            back to the mappable's norm, then to a linear norm spanning
            the data.
        bins: Number of histogram bins, or an array of bin edges. Default is
            20.
        orientation: `"vertical"` (bars rise with count) or
            `"horizontal"` (bars extend rightwards). Default is
            `"vertical"`.
        **bar_kwargs (Any): Forwarded to `Axes.bar` / `Axes.barh`
            (e.g. `edgecolor`, `alpha`).

    Returns:
        BarContainer: The bars drawn, one per bin.

    Raises:
        ValueError: If neither `values` nor a `mappable` with an array
            is provided, if there are no finite values, or if
            `orientation` is not `"vertical"` / `"horizontal"`.

    Examples:
        - Histogram legend from explicit values and a colormap:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import histogram_legend
            >>> fig, ax = plt.subplots()
            >>> bars = histogram_legend(
            ...     ax, [0.0, 1.0, 1.0, 2.0, 2.0, 2.0], cmap="viridis", bins=3
            ... )
            >>> len(bars)
            3

            ```
        - Inherit cmap/norm/data straight from a mappable:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import histogram_legend
            >>> fig, (ax, legend_ax) = plt.subplots(1, 2)
            >>> sc = ax.scatter([0, 1, 2, 3], [0, 1, 0, 1], c=[1, 2, 3, 4], cmap="plasma")
            >>> bars = histogram_legend(legend_ax, mappable=sc, bins=4)
            >>> len(bars)
            4

            ```
        - Pass bin edges to count the values per class:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> import numpy as np
            >>> from cleopatra.styling.styles import histogram_legend
            >>> fig, ax = plt.subplots()
            >>> bars = histogram_legend(
            ...     ax, [1.0, 2.0, 3.0, 40.0], bins=np.array([0.0, 10.0, 50.0])
            ... )
            >>> [int(bar.get_height()) for bar in bars]
            [3, 1]

            ```

    See Also:
        cleopatra.styling.colorbar.histogram_colorbar: Draws this histogram
            beside a colorbar, on the same axis.
    """
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f"orientation must be 'vertical' or 'horizontal', got {orientation!r}."
        )

    if values is None:
        if mappable is None or mappable.get_array() is None:
            raise ValueError("Provide `values` or a `mappable` carrying a data array.")
        values = np.asarray(mappable.get_array()).ravel()
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite values to histogram.")

    if cmap is None and mappable is not None:
        cmap = mappable.cmap
    cmap_obj = (
        mpl.colormaps[cmap]
        if isinstance(cmap, str)
        else (cmap if cmap is not None else mpl.colormaps[mpl.rcParams["image.cmap"]])
    )
    if norm is None and mappable is not None:
        norm = cast(colors.Normalize, copy.copy(mappable.norm))

    counts, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    if norm is None:
        norm = colors.Normalize(vmin=float(edges[0]), vmax=float(edges[-1]))
    bar_colors = cmap_obj(norm(centers))

    if orientation == "vertical":
        return ax.bar(centers, counts, width=widths, color=bar_colors, **bar_kwargs)
    return ax.barh(centers, counts, height=widths, color=bar_colors, **bar_kwargs)


def swatch_extend_prefixes(norm: colors.Normalize | None) -> tuple[str, str]:
    """Return `(vmin_prefix, vmax_prefix)` endpoint-cap markers for `swatch_legend`.

    A discrete `BoundaryNorm` caps whichever ends its `extend` reserves an
    out-of-range slot for -- `"≤"` on the low end for `extend` in `{"min",
    "both"}` and `"≥"` on the high end for `extend` in `{"max", "both"}` -- so the
    legend states the capping the map actually applies. Any other norm (a
    continuous `Normalize` or `None`, as the haze/flame presets use, whose fixed
    `vmax` clamps everything above it) keeps the open-ended `"≥"` upper default
    and a plain low endpoint.

    Deriving both prefixes from the resolved norm in one place keeps the `plot()`
    and `animate()` swatch legends consistent (they call this helper from both
    `apply_data_style` and `ArrayGlyph.animate`).

    Args:
        norm: The resolved colour normalization a swatch will be drawn for.

    Returns:
        tuple[str, str]: `(vmin_prefix, vmax_prefix)` to pass to `swatch_legend`.

    Examples:
        - A two-sided contour scale caps both ends; a continuous norm keeps `≥`:
            ```python
            >>> import matplotlib.colors as mc
            >>> from cleopatra.styling.styles import swatch_extend_prefixes
            >>> swatch_extend_prefixes(mc.BoundaryNorm([0, 1, 2], 256, extend="both"))
            ('≤', '≥')
            >>> swatch_extend_prefixes(mc.BoundaryNorm([0, 1, 2], 2))
            ('', '')
            >>> swatch_extend_prefixes(mc.Normalize(0, 1))
            ('', '≥')

            ```
    """
    if isinstance(norm, colors.BoundaryNorm):
        return (
            "≤" if norm.extend in ("min", "both") else "",
            "≥" if norm.extend in ("max", "both") else "",
        )
    return "", "≥"


def _legible_outline(text_color: str, linewidth: float = 1.8) -> list:
    """A path-effect halo that keeps `text_color` readable on any background.

    The swatch label is printed on the colour bar itself and the endpoint values
    over the map, so a plain white label vanishes wherever the colours underneath
    are light (the pale centre of a diverging map like `Spectral_r`, snow, etc.).
    A thin contrasting outline -- dark for a light `text_color`, light for a dark
    one -- keeps it legible everywhere, the standard cartographic label treatment.

    Args:
        text_color: The text's own colour.
        linewidth: Outline width in points. Defaults to `1.8`.

    Returns:
        list: A `path_effects` list to pass to `Axes.text`.
    """
    r, g, b = colors.to_rgb(text_color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    stroke = "black" if luminance > 0.4 else "white"
    return [mpe.withStroke(linewidth=linewidth, foreground=stroke)]


def swatch_legend(
    ax: Axes,
    cmap: str | colors.Colormap,
    label: str,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    vmax_prefix: str = "≥",
    vmin_prefix: str = "",
    bounds: tuple[float, float, float, float] = (0.02, 0.88, 0.32, 0.05),
    text_color: str = "white",
    value_color: str | None = None,
    fontsize: float = 9,
    norm: colors.Normalize | None = None,
    box: bool | str | dict | None = None,
) -> Axes:
    """Draw a compact two-stop gradient swatch with its label baked into the bar.

    Renders a small inset gradient bar spanning `vmin` to `vmax`, with `label`
    printed centred on top of the bar itself and the two endpoint values
    printed below its corners -- a much more compact alternative to a full
    `colorbar_legend` when several continuous layers need labelling at once
    (e.g. two alpha-blended overlays from `alpha_scaled_image`, as CAMS
    aerosol maps do for "Organic Matter" / "Dust"). Unlike a colorbar, there
    are no intermediate tick marks -- only the two endpoints are labelled.

    This is a generic legend primitive: any colormap and any label/range
    works, so it composes with any plot, not just the haze style.

    Args:
        ax: The axes to attach the swatch to (an inset axes is created on it).
        cmap: Colormap name or object for the gradient, e.g.
            `HAZE_COLORMAPS["dust"]` (`cleopatra.styling.colors`).
        label: Text drawn centred on the gradient bar.
        vmin: Value at the left end of the bar. Defaults to `0.0`.
        vmax: Value at the right end of the bar. Defaults to `1.0`.
        vmax_prefix: Prefix drawn before the formatted `vmax` label (e.g.
            `"≥"` for an open-ended upper bound, matching the haze style).
            Pass `""` for a plain value.
        vmin_prefix: Prefix drawn before the formatted `vmin` label (e.g.
            `"≤"` when the low end is capped, as for a two-sided
            `extend="both"` contour scale). Defaults to `""` (a plain value).
        bounds: `(x0, y0, width, height)` of the inset axes in `ax`'s
            fraction-of-axes coordinates (see `Axes.inset_axes`).
        text_color: Color for the title label (and the endpoint values unless
            `value_color` overrides them).
        value_color: Optional color for the two endpoint values, by default
            `None` (reuse `text_color`). Lets the numbers keep a readable
            colour while the title takes another.
        box: Optional opaque backing panel behind the swatch and its endpoint
            values, so an animated field cannot show through the labels.
            `None`/`False` (default) draws none; `True` a white panel; a colour
            string a panel of that colour; a dict of `Rectangle` kwargs. On a
            white panel, set `text_color`/`value_color` dark so they stay
            legible.
        fontsize: Font size (points) for the label; endpoint labels use
            `fontsize * 0.8`.
        norm: Optional `matplotlib.colors.Normalize` the layer is drawn with.
            When given, the bar's colour is sampled through it across the
            linear `vmin`..`vmax` range, so a nonlinear (log/symlog) mapping
            shows its true, compressed progression instead of a plain linear
            ramp. Defaults to `None` (a linear gradient).

    Returns:
        Axes: The inset axes holding the swatch (a child of `ax`).

    Examples:
        - Draw a swatch and read back its label and endpoint text:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import swatch_legend
            >>> fig, ax = plt.subplots()
            >>> swatch = swatch_legend(ax, "viridis", "Dust", vmax=1.0)
            >>> [t.get_text() for t in swatch.texts]
            ['Dust', '0', '≥1']

            ```
        - The swatch is a child of the axes it was attached to, so it moves
          and composes naturally with anything else drawn on `ax`:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import swatch_legend
            >>> fig, ax = plt.subplots()
            >>> swatch = swatch_legend(ax, "plasma", "Organic Matter")
            >>> swatch in ax.child_axes
            True

            ```

    See Also:
        alpha_scaled_image: `cleopatra.styling.colors` primitive this swatch is
            designed to label.
        colorbar_legend: A full colorbar with tick marks, for a single layer.
    """
    cmap_obj = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    swatch = ax.inset_axes(bounds)
    if isinstance(norm, colors.BoundaryNorm):
        edges = np.asarray(norm.boundaries, dtype=float)
        mids = (edges[:-1] + edges[1:]) / 2.0
        band_rgba = np.asarray(cmap_obj(norm(mids)))
        swatch.imshow(
            band_rgba.reshape(1, -1, 4),
            aspect="auto",
            interpolation="nearest",
            extent=(0, 1, 0, 1),
        )
    else:
        if norm is None:
            gradient = np.linspace(0.0, 1.0, 256).reshape(1, -1)
        else:
            gradient = np.asarray(
                norm(np.linspace(vmin, vmax, 256)), dtype=float
            ).reshape(1, -1)
        swatch.imshow(
            gradient,
            aspect="auto",
            cmap=cmap_obj,
            vmin=0.0,
            vmax=1.0,
            extent=(0, 1, 0, 1),
        )
    swatch.set_xticks([])
    swatch.set_yticks([])
    for spine in swatch.spines.values():
        spine.set_visible(False)
    swatch.text(
        0.5,
        0.5,
        label,
        ha="center",
        va="center",
        color=text_color,
        fontsize=fontsize,
        fontweight="bold",
        transform=swatch.transAxes,
        path_effects=_legible_outline(text_color),
    )
    endpoint_color = value_color if value_color is not None else text_color
    endpoint_outline = _legible_outline(endpoint_color, linewidth=1.4)
    swatch.text(
        0.0,
        -0.3,
        f"{vmin_prefix}{vmin:g}",
        ha="left",
        va="top",
        color=endpoint_color,
        fontsize=fontsize * 0.8,
        transform=swatch.transAxes,
        path_effects=endpoint_outline,
    )
    swatch.text(
        1.0,
        -0.3,
        f"{vmax_prefix}{vmax:g}",
        ha="right",
        va="top",
        color=endpoint_color,
        fontsize=fontsize * 0.8,
        transform=swatch.transAxes,
        path_effects=endpoint_outline,
    )
    if box:
        swatch.set_zorder(6)
        kw: dict = {"facecolor": "white", "edgecolor": "0.6", "linewidth": 0.6}
        if isinstance(box, str):
            kw["facecolor"] = box
        elif isinstance(box, dict):
            kw = {**kw, **box}
        bx0, by0, bw, bh = bounds
        x0, y0, x1, y1 = bx0, by0 - 0.06, bx0 + bw, by0 + bh
        fig = ax.figure
        try:
            fig.canvas.draw()
            bb = swatch.get_tightbbox(cast(Any, fig.canvas).get_renderer())
            inv = ax.transAxes.inverted()
            x0, y0 = inv.transform((bb.x0, bb.y0))
            x1, y1 = inv.transform((bb.x1, bb.y1))
        except Exception:  # pragma: no cover - renderer unavailable on some backends
            logging.debug("renderer unavailable; using default swatch bounds")
        pad = 0.012
        ax.add_patch(
            Rectangle(
                (x0 - pad, y0 - pad),
                (x1 - x0) + 2 * pad,
                (y1 - y0) + 2 * pad,
                transform=ax.transAxes,
                zorder=5,
                clip_on=False,
                **kw,
            )
        )
    return swatch


def apply_blank_canvas(ax: Axes, facecolor: str = "black") -> Axes:
    """Strip an axes down to a chrome-free canvas: no ticks, spines, or frame.

    Turns off every axis decoration (ticks, tick labels, spines) and sets
    both the axes' and its figure's background colour, leaving nothing but
    the data itself -- the minimal look CAMS-style globe animations
    use (no coordinate frame, just the plotted field on black). This is a
    generic chrome primitive: it doesn't know about any projection or
    colormap, so it composes with a plain flat axes, an orthographic globe
    (`apply_projection_frame`), or any other cleopatra styling.

    Args:
        ax: The axes to strip down.
        facecolor: Background colour for both `ax` and its parent `Figure`.
            Defaults to `"black"`, matching the haze style; pass e.g.
            `"white"` or `"none"` for a different look.

    Returns:
        Axes: The same `ax`, for chaining.

    Examples:
        - Ticks and spines are removed, and the background is set:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import apply_blank_canvas
            >>> fig, ax = plt.subplots()
            >>> _ = apply_blank_canvas(ax)
            >>> ax.get_xticks().size
            0
            >>> any(s.get_visible() for s in ax.spines.values())
            False
            >>> ax.get_facecolor()
            (0.0, 0.0, 0.0, 1.0)

            ```
        - A custom `facecolor` is applied to both the axes and the figure:
            ```python
            >>> import matplotlib.pyplot as plt
            >>> from cleopatra.styling.styles import apply_blank_canvas
            >>> fig, ax = plt.subplots()
            >>> _ = apply_blank_canvas(ax, facecolor="navy")
            >>> ax.get_facecolor()
            (0.0, 0.0, 0.5019607843137255, 1.0)

            ```

    See Also:
        cleopatra.basemap.geo.REFERENCE_MAP_STYLES: A less minimal chrome preset
            (visible coastlines, ticks, and a frame) for a flat map.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor(facecolor)
    ax.figure.set_facecolor(facecolor)
    return ax


#: Count/width/spread classification schemes (simple closed-form breaks).
NUMPY_SCHEMES = (
    "quantiles",
    "equal_interval",
    "percentiles",
    "std_mean",
    "boxplot",
    "headtail_breaks",
    "maximum_breaks",
    "pretty_breaks",
)

#: Schemes that search for the partition with the least within-class spread.
#: `"fisher_jenks"` (alias `"natural_breaks"`) is the exact optimum
#: (`_fisher_jenks_edges`); `"jenks_caspall"`, `"jenks_caspall_forced"` and
#: `"maxp"` are the iterative heuristics. No dependency beyond numpy — the
#: whole package stays numpy + matplotlib only.
JENKS_SCHEMES = (
    "fisher_jenks",
    "natural_breaks",
    "jenks_caspall",
    "jenks_caspall_forced",
    "maxp",
)

#: Schemes whose class count follows from the data, so `k` is ignored.
_K_FREE_SCHEMES = ("std_mean", "boxplot", "headtail_breaks")

#: Standard-deviation multiples used by the `"std_mean"` scheme (mean ± nσ);
#: `k` is ignored for this scheme.
_STD_MEAN_MULTIPLES = (-2.0, -1.0, 0.0, 1.0, 2.0)

#: Whisker length of the `"boxplot"` scheme, in interquartile ranges.
_BOXPLOT_HINGE = 1.5

#: Point-count above which the `"fisher_jenks"`, `"jenks_caspall_forced"` and
#: `"maxp"` schemes classify a representative quantile sample instead of the
#: full data. The exact Fisher-Jenks DP is O(k·n²) and the other two move one
#: observation at a time; beyond this size they would block for seconds, so a
#: sample of this many points is used (and a warning is emitted). The class
#: breaks it yields still apply to the full data.
MAX_JENKS_N = 5_000

#: Upper bound on the `"jenks_caspall"` reassignment passes. It settles in a
#: handful; the bound only guards against ties that would alternate forever.
_MAX_CASPALL_PASSES = 1_000

#: Random growth orders the `"maxp"` scheme compares before refining the best.
_MAXP_STARTS = 100


def classify(
    values: np.ndarray | Sequence[float],
    scheme: str | np.ndarray | Sequence[float],
    k: int = 5,
) -> tuple[np.ndarray, colors.BoundaryNorm]:
    """Bin a continuous array into discrete colour classes.

    The shared building block behind categorical (classified) colouring:
    it turns a continuous data column into an array of bin edges plus a
    matching `matplotlib.colors.BoundaryNorm`, so any colour-by-value glyph
    can render a stepped colorbar / class legend instead of a continuous
    ramp. It is the classification counterpart to `Scale` and
    `MidpointNormalize`.

    The numpy-only schemes (no dependency beyond numpy) are:

    * `"quantiles"` — `k` equal-count classes via
      `np.quantile(values, np.linspace(0, 1, k + 1))`.
    * `"equal_interval"` — `k` equal-width classes spanning the data range.
    * `"percentiles"` — `k` equal-count classes via `np.percentile` on the
      same evenly-spaced probabilities; numerically equivalent to
      `"quantiles"` (it differs only in the `[0, 100]` vs `[0, 1]`
      convention) and is kept as a familiar alias.
    * `"std_mean"` — fixed breaks at `mean + nσ` for `n` in
      `(-2, -1, 0, 1, 2)`, clipped to the data range. `k` is **ignored**
      for this scheme (the number of classes follows from the multiples).
    * `"boxplot"` — the quartiles plus the `Q1 - 1.5·IQR` / `Q3 + 1.5·IQR`
      fences, so outliers get their own end classes. A fence outside the data
      range is dropped: six classes with outliers on both sides, four with
      none. `k` is **ignored**.
    * `"headtail_breaks"` — for heavy-tailed data: split at the mean, then
      keep splitting the part above it. `k` is **ignored**.
    * `"maximum_breaks"` — break in the middle of the `k - 1` widest gaps
      between sorted values. Equally wide gaps are taken from the top down.
    * `"pretty_breaks"` — equal-width edges on round numbers (1, 2 or 5 times
      a power of ten) that enclose the data. `k` is a target: rounding the
      step takes precedence over the class count.

    The Jenks-family schemes look for the `k` classes with the least
    within-class spread, again with no dependency beyond numpy:

    * `"fisher_jenks"` / `"natural_breaks"` — two names for the native
      Fisher-Jenks optimisation, the exact dynamic program that minimises the
      within-class sum of squared deviations. Prefer it to the heuristics
      below unless you need to match a map made with one of them.
    * `"jenks_caspall"` — start from quantiles and move every value to the
      class with the nearest median until nothing moves.
    * `"jenks_caspall_forced"` — start from quantiles and move single values
      across class bounds while that lowers the sum of squared deviations.
    * `"maxp"` — grow classes from quantile seeds in several (fixed-seed)
      random orders, keep the best, then refine it as the forced variant does.

    Above `MAX_JENKS_N` points every Jenks-family scheme except
    `"jenks_caspall"` finds its breaks on a quantile sample of that size and
    emits a `UserWarning`; the breaks still span the full data range.

    A non-string `scheme` is treated as an explicit, already-chosen
    sequence of bin edges (sorted ascending); `k` is ignored.

    Args:
        values: The data to classify. Non-finite entries (`NaN` / `inf`)
            are ignored when computing the edges. Can be any array-like.
        scheme: A scheme name (see above, case-insensitive) **or** an
            explicit sequence of bin edges to use verbatim.
        k: The number of classes for the count/width schemes. Must be
            `>= 1`. Default is 5. Ignored for `"std_mean"`, `"boxplot"`,
            `"headtail_breaks"` and for an explicit edge sequence.

    Returns:
        tuple[np.ndarray, matplotlib.colors.BoundaryNorm]: The sorted,
            de-duplicated bin edges (length = classes + 1) and a
            `BoundaryNorm` built from them (with `ncolors=256`, matching
            the package's other boundary norms). The realised class count
            can be **fewer than `k`** when the data has too few distinct
            values to support `k` classes — coincident edges are collapsed,
            so the returned edges are always strictly increasing.

    Raises:
        ValueError: For a **named** scheme, if `values` has no finite entries
            or `k < 1` where `k` is used (an explicit edge sequence needs
            neither, so it accepts
            empty / all-non-finite `values`); if fewer than two distinct edges
            result (the data or the edges have no spread); or if `scheme` is an
            unrecognised name.

    Examples:
        - Equal-interval edges on a 0–10 ramp:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import classify
            >>> edges, norm = classify(np.arange(11.0), "equal_interval", k=5)
            >>> [float(e) for e in edges]
            [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
            >>> [float(b) for b in norm.boundaries]
            [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]

            ```
        - Quantile edges put equal counts in each class:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import classify
            >>> edges, _ = classify(np.arange(100.0), "quantiles", k=4)
            >>> [float(e) for e in edges]
            [0.0, 24.75, 49.5, 74.25, 99.0]

            ```
        - Box-plot classes isolate the outliers at both ends:
            ```python
            >>> from cleopatra.styling.styles import classify
            >>> values = [-100, 1, 2, 3, 4, 5, 6, 7, 8, 9, 200]
            >>> edges, _ = classify(values, "boxplot")
            >>> [float(e) for e in edges]
            [-100.0, -5.0, 2.5, 5.0, 7.5, 15.0, 200.0]

            ```
        - Pretty breaks round the edges outwards to readable numbers:
            ```python
            >>> from cleopatra.styling.styles import classify
            >>> edges, _ = classify([3.0, 41.0, 97.0], "pretty_breaks", k=5)
            >>> [float(e) for e in edges]
            [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]

            ```
        - An explicit edge sequence is used verbatim (sorted):
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import classify
            >>> edges, _ = classify(np.arange(11.0), [10.0, 0.0, 5.0])
            >>> [float(e) for e in edges]
            [0.0, 5.0, 10.0]

            ```
        - Head/tail breaks spend their classes on a heavy tail:
            ```python
            >>> from cleopatra.styling.styles import classify
            >>> edges, _ = classify([1, 1, 2, 2, 4, 50, 300], "headtail_breaks")
            >>> [round(float(e), 2) for e in edges]
            [1.0, 51.43, 300.0]

            ```
        - An unknown scheme name is rejected:
            ```python
            >>> from cleopatra.styling.styles import classify
            >>> classify([1.0, 2.0, 3.0], "rainbow")
            Traceback (most recent call last):
                ...
            ValueError: Unknown classification scheme 'rainbow'. ...

            ```

    See Also:
        categorize: The counterpart for distinct values rather than ranges.
        cleopatra.styling.params.Classify: Passes a scheme to a glyph's `plot`.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    if isinstance(scheme, str):
        # A named scheme derives the edges from the data, so it needs values.
        if finite.size == 0:
            raise ValueError("Cannot classify: `values` has no finite entries to bin.")
        edges = _scheme_edges(finite, scheme, k)
    else:
        # An explicit sequence of bin edges supplied by the caller: the edges are
        # given, so `values` are irrelevant and may be empty / all-non-finite
        # (e.g. a fully masked facet panel that shares stack-wide edges).
        edges = np.sort(np.asarray(scheme, dtype=float))

    edges = np.unique(edges)
    if edges.size < 2:
        raise ValueError(
            "Cannot classify: the data has no spread (fewer than two "
            "distinct bin edges). Pin explicit edges or widen the data."
        )
    norm = colors.BoundaryNorm(boundaries=edges, ncolors=256)
    return edges, norm


def _categorical_is_null(value: Any, pd_isna) -> bool:
    """Return whether a scalar `value` is a missing/null entry `categorize` drops.

    Recognises every null flavour a categorical column can carry -- ``None``,
    ``float('nan')`` / ``np.nan`` (via ``np.isnan``), ``np.datetime64('NaT')``
    (via ``np.isnan``, or ``pd.isna`` / ``np.isnat`` on numpy builds whose
    ``np.isnan`` rejects datetime dtypes -- ``pd.isna`` when pandas is present,
    ``np.isnat`` when it is absent), and pandas' own ``pd.NA`` / ``pd.NaT``
    sentinels (via `pd_isna`) -- so the category set never depends on the source
    dtype.

    Args:
        value: A single (already-flattened) scalar from `categorize`'s input.
        pd_isna (Callable or None): ``pandas.isna`` resolved once by the caller, or ``None`` when
            pandas is unavailable (its sentinels then cannot occur).

    Returns:
        bool: ``True`` if `value` is null and should be dropped; ``False``
        otherwise. A container argument (list/tuple/dict/set/ndarray) or a
        string/bytes label also returns ``False`` -- neither is treated as null
        -- though a container is not itself colourable and would fail later in
        deduplication.
    """
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    # A string/bytes label -- the most common categorical value -- is never
    # null, so short-circuit before the `np.isnan` TypeError + `pd.isna`
    # dispatch that every non-numeric scalar would otherwise pay per element.
    if isinstance(value, (str, bytes)):
        return False
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        # TypeError: not a float/datetime scalar (pd.NA, ...). ValueError: an
        # array-like element (e.g. `range`) made `np.isnan` return an array, so
        # `bool(...)` is ambiguous -- fall through to the guarded checks below.
        pass
    # pandas' own sentinels (`pd.NA` / `pd.NaT`) raise under `np.isnan`; catch
    # them with the once-resolved `pd_isna` when pandas is available. Guard the
    # call (as `np.isnat` below): an array-like element makes `pd.isna` return
    # an array and `bool(array)` raises `ValueError` -- such an element is
    # simply not null (carried through, as base does).
    if pd_isna is not None:
        try:
            return bool(pd_isna(value))
        except (TypeError, ValueError):
            return False
    # pandas absent: a `datetime64`/`timedelta64` NaT still reaches here on numpy
    # builds whose `np.isnan` rejects datetime dtypes; `np.isnat` drops it
    # robustly. Any other unrecognised scalar is a real, colourable value.
    try:
        return bool(np.isnat(value))
    except (TypeError, ValueError):
        return False


def categorize(
    values: np.ndarray | Sequence,
    cmap: str | colors.Colormap = "tab10",
) -> tuple[np.ndarray, list[str]]:
    """Map each distinct value in `values` to its own colour.

    The distinct-value (nominal) counterpart to `classify`: instead of
    binning a continuous range, it assigns one colour per unique value —
    the auto-derived equivalent of a hand-authored `colors.DATA_STYLES`
    categorical preset. Values are sorted when they support `<` (numbers,
    strings); otherwise first-encounter order is kept. Null entries
    (`None`, `NaN`, and pandas' own `pd.NA` / `pd.NaT` sentinels) never
    become a category, so categorisation is dtype-independent: the same
    data yields the same categories whether a missing value arrives as
    `None`, `float('nan')`, or a pandas nullable-dtype sentinel.
    Deduplication is by Python
    `hash`/`==`, so values that are *equal but differently typed* collapse
    into one category, same as any other Python `dict`/`set`: `1`, `1.0`,
    and `True` are indistinguishable class codes here (`1 == True` and
    `hash(1) == hash(True)`). This rarely matters for genuinely nominal
    attributes, but a caller mixing integer class codes with a boolean
    mask on the same field should not expect them to stay separate.

    Args:
        values: The data to categorize. Any array-like of hashable scalar
            values (numeric or string class codes), flattened first — so,
            like `classify`, a 2-D grid of scalar categories (e.g. a
            categorical raster) is accepted directly. Because flattening
            happens before the null/hashability checks, a *ragged* sequence
            of non-hashable entries (e.g. differently-sized nested lists,
            which numpy cannot coerce into a rectangular array) raises
            `TypeError`; a rectangular (equal-length) sequence of sequences
            is instead coerced to a 2-D array and flattened into its scalar
            elements, the same as any other 2-D input.
        cmap: A qualitative colormap name (or `Colormap` instance) to draw
            category colours from. A `ListedColormap` (e.g. the default
            `"tab10"`, or `"tab20"`/`"Set1"`/...) contributes its colours
            in order, cycling once there are more categories than colours.
            Any other colormap is sampled at `len(categories)` evenly
            spaced points instead (no cycling).

    Returns:
        tuple[np.ndarray, list[str]]: The distinct categories (an object
            array, so mixed numeric/string codes round-trip) and one hex
            colour string per category, aligned by position.

    Raises:
        ValueError: If `values` has no non-null entries.

    Examples:
        - Distinct integer codes get one colour each, sorted ascending:
            ```python
            >>> from cleopatra.styling.styles import categorize
            >>> categories, palette = categorize([3, 1, 2, 1])
            >>> list(categories)
            [1, 2, 3]
            >>> len(palette)
            3

            ```
        - String labels are sorted alphabetically; `None`/`NaN` are dropped:
            ```python
            >>> import numpy as np
            >>> from cleopatra.styling.styles import categorize
            >>> categories, palette = categorize(
            ...     ["urban", "water", None, "forest", np.nan]
            ... )
            >>> list(categories)
            ['forest', 'urban', 'water']

            ```
        - More categories than the cmap's colours cycles back to the start:
            ```python
            >>> from cleopatra.styling.styles import categorize
            >>> categories, palette = categorize(range(12), cmap="tab10")
            >>> palette[0] == palette[10]
            True

            ```
        - An all-null input has no category to assign, so it is rejected:
            ```python
            >>> from cleopatra.styling.styles import categorize
            >>> categorize([None, None])
            Traceback (most recent call last):
                ...
            ValueError: Cannot categorize: `values` has no non-null entries.

            ```
        - A ragged (non-rectangular) sequence of non-hashable entries raises
            `TypeError`, since numpy cannot flatten it into scalar elements:
            ```python
            >>> from cleopatra.styling.styles import categorize
            >>> categorize([[1, 2], [3, 4, 5], [1, 2]])
            Traceback (most recent call last):
                ...
            TypeError: unhashable type: 'list'

            ```

    See Also:
        classify: The continuous-range counterpart (bins a numeric range
            instead of mapping distinct values).
        cleopatra.glyphs.base.glyph.Glyph._prepare_categorical_mapping: Turns this
            function's categories/palette into per-element integer codes
            plus a matching `ListedColormap` + `BoundaryNorm`.
        disjoint_legend: The legend primitive that pairs with a categorical
            colouring (one swatch per category).
    """
    raw = np.asarray(values, dtype=object).ravel().tolist()

    # Resolve pandas' scalar null check once (not per element). pandas is an
    # undeclared soft dependency of cleopatra, so bind `pd.isna` when it is
    # importable and fall back to the numpy-only path otherwise -- `pd.NA` /
    # `pd.NaT` cannot exist unless pandas is installed. `except ImportError`
    # (broader than `ModuleNotFoundError`) also degrades gracefully on a
    # broken/partial pandas install rather than crashing categorisation.
    try:
        from pandas import isna as _pd_isna
    except ImportError:
        _pd_isna = None

    seen = list(dict.fromkeys(v for v in raw if not _categorical_is_null(v, _pd_isna)))
    if not seen:
        raise ValueError("Cannot categorize: `values` has no non-null entries.")
    try:
        categories = sorted(seen)
    except TypeError:
        categories = seen

    mpl_cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    base_colors = getattr(mpl_cmap, "colors", None)
    n = len(categories)
    if base_colors is None:
        base_colors = [mpl_cmap(i) for i in np.linspace(0.0, 1.0, n)]
    palette = [colors.to_hex(base_colors[i % len(base_colors)]) for i in range(n)]

    return np.array(categories, dtype=object), palette


def _scheme_edges(finite: np.ndarray, scheme: str, k: int) -> np.ndarray:
    """Compute bin edges for a named classification `scheme`.

    Helper for `classify`: `finite` is already the finite-only data and
    `scheme` is a (case-insensitive) scheme name. Returns the raw edges
    before de-duplication, which `classify` performs.

    Args:
        finite: The finite-only data to derive edges from.
        scheme: The scheme name (see `classify`).
        k: The number of classes for the count/width schemes.

    Returns:
        np.ndarray: The (possibly non-unique) bin edges.

    Raises:
        ValueError: If `k < 1` (for the `k`-driven schemes) or `scheme`
            is not a recognised name.
    """
    name = scheme.lower()
    builder = _SCHEME_BUILDERS.get(name)
    if builder is None:
        valid = ", ".join(repr(s) for s in (*NUMPY_SCHEMES, *JENKS_SCHEMES))
        raise ValueError(
            f"Unknown classification scheme {scheme!r}. Expected one of "
            f"{valid}, or an explicit sequence of bin edges."
        )
    if name not in _K_FREE_SCHEMES and k < 1:
        raise ValueError(f"`k` must be >= 1, got {k}.")
    return builder(finite, k)


def _quantile_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Return the `k + 1` edges of `k` equal-count classes."""
    return np.asarray(np.quantile(finite, np.linspace(0.0, 1.0, k + 1)))


def _percentile_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Return the equal-count edges, computed on the `[0, 100]` convention."""
    return np.asarray(np.percentile(finite, np.linspace(0.0, 100.0, k + 1)))


def _equal_interval_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Return the `k + 1` edges of `k` equal-width classes."""
    return np.linspace(float(finite.min()), float(finite.max()), k + 1)


def _clip_breaks(finite: np.ndarray, breaks: Sequence[float]) -> np.ndarray:
    """Bracket `breaks` with the data range, dropping any outside it.

    Args:
        finite: The finite-only data.
        breaks: Candidate interior breaks, ascending.

    Returns:
        np.ndarray: `[min, *breaks strictly inside the range, max]`.
    """
    lo, hi = float(finite.min()), float(finite.max())
    return np.array([lo, *(b for b in breaks if lo < b < hi), hi], dtype=float)


def _std_mean_edges(finite: np.ndarray, _k: int) -> np.ndarray:
    """Return the `mean + nσ` edges clipped to the data range."""
    mean, std = float(finite.mean()), float(finite.std())
    return _clip_breaks(finite, [mean + mult * std for mult in _STD_MEAN_MULTIPLES])


def _boxplot_edges(finite: np.ndarray, _k: int) -> np.ndarray:
    """Return the quartile and whisker-fence edges clipped to the data range."""
    q1, q2, q3 = (float(q) for q in np.quantile(finite, [0.25, 0.5, 0.75]))
    whisker = _BOXPLOT_HINGE * (q3 - q1)
    return _clip_breaks(finite, [q1 - whisker, q1, q2, q3, q3 + whisker])


def _headtail_edges(finite: np.ndarray, _k: int) -> np.ndarray:
    """Return the head/tail edges: successive means of an ever-smaller head.

    Args:
        finite: The finite-only data.
        _k: Unused; the class count follows from the data.

    Returns:
        np.ndarray: `[min, mean, mean of the values above it, ..., max]`.
    """
    breaks = []
    head = finite
    while head.size:
        mean = float(head.mean())
        above = head[head > mean]
        # Nothing above: all equal. Everything above: equal up to rounding.
        if above.size in (0, head.size):
            break
        breaks.append(mean)
        head = above
    return _clip_breaks(finite, breaks)


def _maximum_breaks_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Return edges at the midpoints of the `k - 1` widest gaps.

    Args:
        finite: The finite-only data.
        k: The number of classes (`>= 1`).

    Returns:
        np.ndarray: The ascending edges. There are fewer than `k + 1` when the
            data has fewer than `k` distinct values.
    """
    data = np.unique(finite)
    gaps = np.diff(data)
    # A stable sort resolves ties by position; dropping all but the last
    # `k - 1` therefore keeps the upper ones of equally wide gaps.
    widest = np.sort(np.argsort(gaps, kind="stable")[max(gaps.size - (k - 1), 0) :])
    middles = (data[widest] + data[widest + 1]) / 2.0
    return np.concatenate([data[:1], middles, data[-1:]])


def _pretty_number(x: float, bounds: tuple[float, float, float]) -> float:
    """Round positive `x` to 1, 2, 5 or 10 times a power of ten.

    Args:
        x: The number to round (`> 0`).
        bounds: The largest mantissas rounded to 1, 2 and 5 respectively.

    Returns:
        float: The rounded number.
    """
    power = 10.0 ** np.floor(np.log10(x))
    return float((1.0, 2.0, 5.0, 10.0)[np.searchsorted(bounds, x / power)] * power)


def _pretty_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Return equal-width edges on round numbers that enclose the data.

    Args:
        finite: The finite-only data.
        k: The target number of classes (`>= 1`); the rounded step decides the
            actual one.

    Returns:
        np.ndarray: The ascending edges, or the single value of constant data.
    """
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        return np.array([lo])
    span = _pretty_number(hi - lo, (1.0, 2.0, 5.0))
    step = _pretty_number(span / max(k - 1, 1), (1.5, 3.0, 7.0))
    # Rounding absorbs float noise (1.1 / 0.1 > 11) that would add an empty class.
    first = np.floor(np.round(lo / step, 9))
    last = np.ceil(np.round(hi / step, 9))
    return np.arange(first, last + 1.0) * step


def _cap_jenks_sample(data: np.ndarray, label: str, cost: str) -> np.ndarray:
    """Reduce sorted `data` to a quantile sample above `MAX_JENKS_N` points.

    Args:
        data: The sorted data.
        label: The algorithm name, for the warning.
        cost: Why the full data is too slow, for the warning.

    Returns:
        np.ndarray: `data` itself, or a `MAX_JENKS_N`-point sample that keeps
            the minimum and maximum (a `UserWarning` is emitted).
    """
    if data.size <= MAX_JENKS_N:
        return data
    warnings.warn(
        f"{label} on {data.size} points is {cost}; classifying a "
        f"{MAX_JENKS_N}-point quantile sample instead. Pass fewer points "
        "or use scheme='quantiles' for an exact result.",
        stacklevel=3,
    )
    return np.asarray(np.quantile(data, np.linspace(0.0, 1.0, MAX_JENKS_N)))


def _fisher_jenks_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Compute Fisher-Jenks (natural-breaks) bin edges in pure numpy.

    Implements the exact Fisher-Jenks optimisation: the contiguous
    partition of the sorted data into `k` classes that minimises the total
    within-class sum of squared deviations about each class mean (the
    objective that `"natural_breaks"` also targets). This is the classic
    O(k·n²) dynamic program; segment costs are evaluated in O(1) from
    prefix sums, and the inner search is vectorised over split points.

    Args:
        finite: The finite-only data to classify (any order; sorted here).
        k: The number of classes (`>= 1`, validated by the caller).

    Returns:
        np.ndarray: Bin edges `[min, *class_upper_bounds]` (length `k + 1`),
            i.e. the data minimum followed by the maximum value of each
            class — matching the `[min, *bins]` convention of the other
            schemes. When `k` meets or exceeds the number of distinct
            points, every point becomes its own break.

    Notes:
        Runtime is O(k·n²). Above `MAX_JENKS_N` points the optimisation runs
        on a representative quantile sample of that size (a `UserWarning` is
        emitted); the resulting breaks still apply to the full data.
    """
    data = np.sort(np.asarray(finite, dtype=float))
    n = data.size
    if k >= n:
        # More classes than points: each value is its own class bound.
        return np.concatenate([[data[0]], data])

    data = _cap_jenks_sample(data, "Fisher-Jenks", "O(k·n^2)")
    n = data.size

    centered = data - data.mean()
    s1 = np.concatenate([[0.0], np.cumsum(centered)])
    s2 = np.concatenate([[0.0], np.cumsum(centered * centered)])

    inf = np.inf
    # dp[m, j] = min total SSE splitting the first j points into m classes.
    dp = np.full((k + 1, n + 1), inf)
    back = np.zeros((k + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0
    for m in range(1, k + 1):
        for j in range(m, n + 1):
            # The m-th class spans points [i, j); i ranges over valid splits.
            i = np.arange(m - 1, j)
            count = j - i
            seg_sum = s1[j] - s1[i]
            seg_sse = (s2[j] - s2[i]) - seg_sum * seg_sum / count
            total = dp[m - 1, i] + seg_sse
            best = int(np.argmin(total))
            dp[m, j] = total[best]
            back[m, j] = i[best]

    # Reconstruct class upper bounds from the split pointers (original units).
    bounds = []
    j = n
    for m in range(k, 0, -1):
        bounds.append(data[j - 1])
        j = int(back[m, j])
    bounds.reverse()
    return np.concatenate([[data[0]], bounds])


class _Partition:
    """Sorted data cut into contiguous classes, scored by squared deviation.

    A partition is an integer array `splits` with class `i` spanning
    `data[splits[i]:splits[i + 1]]`; `splits[0]` is 0 and `splits[-1]` is the
    data size. Prefix sums make scoring one O(classes).

    Args:
        data: The sorted data.
    """

    def __init__(self, data: np.ndarray):
        self.data = data
        centered = data - data.mean()
        self._sum = np.concatenate([[0.0], np.cumsum(centered)])
        self._square_sum = np.concatenate([[0.0], np.cumsum(centered * centered)])

    def spread(self, splits: np.ndarray) -> float:
        """Score a partition; lower is better.

        Args:
            splits: The partition to score.

        Returns:
            float: The within-class sum of squared deviations.
        """
        lo, hi = splits[:-1], splits[1:]
        total = self._sum[hi] - self._sum[lo]
        squares = self._square_sum[hi] - self._square_sum[lo]
        return float((squares - total * total / (hi - lo)).sum())

    def _improving_move(self, splits: np.ndarray, step: int) -> np.ndarray | None:
        """Return `splits` after the first one-value move that lowers the spread.

        Args:
            splits: The current partition.
            step: `-1` hands a class maximum to the class above, `1` hands a
                class minimum to the class below.

        Returns:
            np.ndarray or None: The improved partition, or `None` when no
                single move in that direction helps.
        """
        # Equal-spread partitions differ only by rounding noise; demanding a real
        # gain keeps the breaks identical across platforms and data offsets.
        target = self.spread(splits) - 1e-12 * self._square_sum[-1]
        for bound in range(1, splits.size - 1):
            moved = splits.copy()
            moved[bound] += step
            keeps_classes = moved[bound - 1] < moved[bound] < moved[bound + 1]
            if keeps_classes and self.spread(moved) < target:
                return moved
        return None

    def refine(self, splits: np.ndarray) -> np.ndarray:
        """Move single values between neighbours until none lowers the spread.

        Every move strictly lowers the spread, so the search always ends, at a
        local optimum that need not be the global one.

        Args:
            splits: The partition to start from; it is not modified.

        Returns:
            np.ndarray: The refined partition, with the same number of classes.
        """
        settled = False
        while not settled:
            settled = True
            for step in (-1, 1):
                moved = self._improving_move(splits, step)
                while moved is not None:
                    settled = False
                    splits = moved
                    moved = self._improving_move(splits, step)
        return splits

    def edges(self, splits: np.ndarray) -> np.ndarray:
        """Convert a partition to bin edges.

        Args:
            splits: The partition to convert.

        Returns:
            np.ndarray: `[min, *class maxima]`.
        """
        return np.concatenate([self.data[:1], self.data[splits[1:] - 1]])


def _quantile_splits(data: np.ndarray, k: int) -> np.ndarray:
    """Partition sorted data into quantile classes.

    Args:
        data: The sorted data.
        k: The number of classes (`>= 1`).

    Returns:
        np.ndarray: The `_Partition` splits, with fewer than `k` classes when
            repeated values make quantiles coincide.
    """
    uppers = _quantile_edges(data, k)[1:]
    return np.unique([0, *np.searchsorted(data, uppers, side="right")])


def _jenks_caspall_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Reassign values to the nearest class median until nothing moves.

    A value midway between two medians stays in the lower class.

    Args:
        finite: The finite-only data.
        k: The number of classes (`>= 1`).

    Returns:
        np.ndarray: `[min, *class maxima]`.
    """
    data = np.sort(finite)
    splits = _quantile_splits(data, k)
    for _ in range(_MAX_CASPALL_PASSES):
        lo, hi = splits[:-1], splits[1:]
        medians = (data[(lo + hi - 1) // 2] + data[(lo + hi) // 2]) / 2.0
        middles = (medians[:-1] + medians[1:]) / 2.0
        bounds = np.searchsorted(data, middles, side="right")
        moved = np.unique([0, *bounds, data.size])
        if np.array_equal(moved, splits):
            break
        splits = moved
    return np.concatenate([data[:1], data[splits[1:] - 1]])


def _jenks_caspall_forced_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Refine quantile classes by moving one value at a time.

    Args:
        finite: The finite-only data.
        k: The number of classes (`>= 1`).

    Returns:
        np.ndarray: `[min, *class maxima]`.
    """
    data = _cap_jenks_sample(np.sort(finite), "Jenks-Caspall forced", "iterative")
    partition = _Partition(data)
    return partition.edges(partition.refine(_quantile_splits(data, k)))


def _maxp_edges(finite: np.ndarray, k: int) -> np.ndarray:
    """Grow classes from quantile seeds and refine the best growth.

    Each class starts from the value nearest a quantile and grows until it
    meets a neighbour, so between two seeds the one that grows first takes
    every value. The growth orders come from a private fixed-seed generator:
    the result is reproducible and numpy's global state is untouched.

    Args:
        finite: The finite-only data.
        k: The number of classes (`>= 1`).

    Returns:
        np.ndarray: `[min, *class maxima]`.
    """
    data = _cap_jenks_sample(np.sort(finite), "Max-p", "iterative")
    uppers = _quantile_edges(data, k)[1:]
    seeds = np.unique([int(np.abs(data - upper).argmin()) for upper in uppers])
    partition = _Partition(data)
    rng = np.random.default_rng(0)

    def grow() -> np.ndarray:
        turn = rng.permutation(seeds.size)
        lower_first = turn[:-1] < turn[1:]
        bounds = np.where(lower_first, seeds[1:], seeds[:-1] + 1)
        return np.array([0, *bounds, data.size])

    starts = [grow() for _ in range(_MAXP_STARTS)]
    return partition.edges(partition.refine(min(starts, key=partition.spread)))


#: Edge builder of every named scheme, called as `builder(finite, k)`.
_SCHEME_BUILDERS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "quantiles": _quantile_edges,
    "equal_interval": _equal_interval_edges,
    "percentiles": _percentile_edges,
    "std_mean": _std_mean_edges,
    "boxplot": _boxplot_edges,
    "headtail_breaks": _headtail_edges,
    "maximum_breaks": _maximum_breaks_edges,
    "pretty_breaks": _pretty_edges,
    "fisher_jenks": _fisher_jenks_edges,
    "natural_breaks": _fisher_jenks_edges,
    "jenks_caspall": _jenks_caspall_edges,
    "jenks_caspall_forced": _jenks_caspall_forced_edges,
    "maxp": _maxp_edges,
}
