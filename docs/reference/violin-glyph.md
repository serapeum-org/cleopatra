# ViolinGlyph Class

The `ViolinGlyph` class draws **violin plots**: one mirrored kernel-density silhouette per dataset, with optional
median, mean, and extrema markers. It wraps `Axes.violinplot` and takes its colour and opacity from the shared options
(`color_1`, `alpha`).

`datasets` can be a single 1-D array (one violin), a 2-D `(n_points, n_series)` array (one violin per column), or a
list of 1-D arrays, which may have different lengths. For quartiles and outliers instead of the full shape, use
[`HistogramGlyph.boxplot`](histogram-glyph.md).

## Class Documentation

::: cleopatra.glyphs.stats.violin_glyph.ViolinGlyph
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Examples

### Several distributions of different sizes

```python
import numpy as np
from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph

rng = np.random.default_rng(0)
datasets = [rng.normal(0, 1, 200), rng.normal(2, 0.5, 80), rng.normal(1, 1.5, 150)]

fig, ax, parts = ViolinGlyph(datasets).violin(title="Three samples")
ax.set_xticks([1, 2, 3], ["a", "b", "c"])
```

`parts` is the dictionary `Axes.violinplot` returns: `bodies` plus whichever marker lines were drawn.

### Explicit positions, with the mean shown

```python
data = rng.normal(0, 1, (200, 3))  # one violin per column
fig, ax, parts = ViolinGlyph(data, color_1="seagreen").violin(
    positions=[1, 3, 6], showmeans=True, showextrema=False, widths=0.8
)
```
