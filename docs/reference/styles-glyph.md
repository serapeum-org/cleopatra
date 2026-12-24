# Styles Module

The `styles` module provides classes and functions for styling plots, including line styles, marker styles, scaling functions, and color normalization.

## Styles Class

::: cleopatra.styling.styles.Styles
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Scale Class

::: cleopatra.styling.styles.Scale
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## ColorScale Enum

`ColorScale` is the `StrEnum` of colour-scale names — `linear` / `power` / `sym-lognorm` / `lognorm` /
`boundary-norm` / `midpoint` / `equalize`. To choose a scale on a glyph, pass a
[`ColorScaling`](render-options.md#colorscaling) object as `color=`. Members are real strings (so
`ColorScale.LINEAR == "linear"`) and lookup is case-insensitive; an unrecognised name raises a clear
`ValueError`. It is also re-exported from `cleopatra.glyphs.gridded.array_glyph`.

::: cleopatra.styling.styles.ColorScale
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## MidpointNormalize Class

::: cleopatra.styling.styles.MidpointNormalize
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Classification — `classify`

`classify` bins a continuous array into discrete colour classes, returning the
bin edges and a matplotlib `BoundaryNorm`. It is the shared building block behind
classified (categorical) colouring. All schemes are NumPy-native (no extra
dependency). A non-string `scheme` is treated as explicit, already-chosen bin edges.

| Scheme | Breaks | Uses `k` |
| --- | --- | --- |
| `"quantiles"` / `"percentiles"` | equal-count classes | yes |
| `"equal_interval"` | equal-width classes | yes |
| `"std_mean"` | mean ± 0, 1, 2 standard deviations | no |
| `"boxplot"` | quartiles plus the 1.5·IQR outlier fences that fall inside the data | no |
| `"headtail_breaks"` | repeated mean split of the upper part, for heavy-tailed data | no |
| `"maximum_breaks"` | the `k - 1` widest gaps between sorted values | yes |
| `"pretty_breaks"` | round-number edges enclosing the data | as a target |
| `"fisher_jenks"` / `"natural_breaks"` | least within-class spread (exact) | yes |
| `"jenks_caspall"` | nearest-median reassignment from a quantile start | yes |
| `"jenks_caspall_forced"` | single-value moves from a quantile start | yes |
| `"maxp"` | classes grown from quantile seeds, then refined | yes |

The last three are heuristics for the spread `"fisher_jenks"` minimises exactly, so prefer
`"fisher_jenks"` unless you need to match a map made with one of them.

::: cleopatra.styling.styles.classify
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Categories — `categorize`

`categorize` maps repeated labels or codes to one colour per distinct value. It backs
`Classify(scheme="categorical")`.

::: cleopatra.styling.styles.categorize
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Value → size — `resolve_sizes`

`resolve_sizes` maps per-item magnitudes to a visual size range — the reusable
value→size primitive shared by the size-encoding glyphs (`ScatterGlyph` marker
areas, `FlowGlyph` line widths).

::: cleopatra.styling.styles.resolve_sizes
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Legend builders

Reusable, glyph-independent legend helpers that attach a legend to any `Axes`:

- `disjoint_legend` — a categorical (disjoint) swatch legend.
- `hatch_legend` — a legend whose swatch *pattern* (hatch) encodes a mask or class,
  the pattern counterpart to `disjoint_legend` (used for a `Contour(hatches=..., fill=False)` overlay).
- `swatch_legend` — a compact colour-swatch legend for named layers (used by the
  `colors.apply_data_style` "haze" presets).
- `size_legend` — a legend whose marker *sizes* encode magnitude.
- `width_legend` — a legend whose line *widths* encode magnitude.
- `colorbar_legend` — attach a colorbar for a `ScalarMappable`.
- `histogram_legend` — a colour-mapped histogram drawn as a compact legend.
- `histogram_colorbar` (in `cleopatra.styling.colorbar`) — a colorbar with the value distribution
  drawn beside it, on the same axis and in the same colours.

::: cleopatra.styling.styles.disjoint_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.hatch_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.swatch_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.size_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.width_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.colorbar_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.styles.histogram_legend
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

::: cleopatra.styling.colorbar.histogram_colorbar
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Chrome-free canvas — `apply_blank_canvas`

`apply_blank_canvas` strips an axes down to just the data — no ticks, spines, or
frame — and sets the axes' and figure's background colour. It is the minimal look
the CAMS-style globe animations use (plotted field on black), and composes
with a flat axes, an orthographic globe (`projection.apply_projection_frame`), or
any other cleopatra styling.

::: cleopatra.styling.styles.apply_blank_canvas
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Examples

### Log Scale

```python
import numpy as np
import matplotlib.pyplot as plt
from cleopatra.styling.styles import Scale

# Create some data with a wide range of values
data = np.array([0.1, 1, 10, 100, 1000])

# Apply log scale
scale = Scale()
log_data = scale.log_scale(data)

# Plot the original and log-scaled data
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(data)
ax1.set_title('Original Data')
ax2.plot(log_data)
ax2.set_title('Log-Scaled Data')
plt.tight_layout()
```

![Log Scale Example](../images/array_glyph/log-scale.png)

### Power Scale

```python
# Apply power scale with gamma=0.5 (square root)
power_data = scale.power_scale(data)(0.5)

# Plot the original and power-scaled data
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(data)
ax1.set_title('Original Data')
ax2.plot(power_data)
ax2.set_title('Power-Scaled Data (gamma=0.5)')
plt.tight_layout()
```

![Power Scale Example](../images/array_glyph/power-scale.png)

### Midpoint Normalize

```python
import numpy as np
import matplotlib.pyplot as plt
from cleopatra.styling.styles import MidpointNormalize
import matplotlib.colors as colors

# Create some data with positive and negative values
data = np.random.uniform(-10, 10, (10, 10))

# Create a figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# Plot with standard normalization
im1 = ax1.imshow(data, cmap='RdBu_r', norm=colors.Normalize(vmin=-10, vmax=10))
ax1.set_title('Standard Normalization')
plt.colorbar(im1, ax=ax1)

# Plot with midpoint normalization (midpoint at 0)
im2 = ax2.imshow(data, cmap='RdBu_r', norm=MidpointNormalize(vmin=-10, vmax=10, midpoint=0))
ax2.set_title('Midpoint Normalization')
plt.colorbar(im2, ax=ax2)

plt.tight_layout()
```

![Midpoint Scale Example](../images/array_glyph/midpoint-scale.png)
