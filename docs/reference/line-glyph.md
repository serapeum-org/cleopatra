# LineGlyph Class

The `LineGlyph` class draws the basic x/y charts, one method per kind:

| Method | Wraps | `y` |
| --- | --- | --- |
| `line` | `Axes.plot` | 1-D, or 2-D with one series per column |
| `step` | `Axes.step` | 1-D, or 2-D with one series per column |
| `fill_between` | `Axes.fill_between` | 1-D, or 2-D with one series per column |
| `stackplot` | `Axes.stackplot` | the columns of `y`, or an explicit `ys=` list |
| `bar` | `Axes.bar` | 1-D only |
| `errorbar` | `Axes.errorbar` | 1-D only |
| `stairs` | `Axes.stairs` | 1-D only |

The 1-D-only methods raise `ValueError` for 2-D input. Styling comes from the shared options (`color_1`, `line_width`,
`marker`, `linestyle`, `alpha`), and `glow=True` adds a soft neon halo beneath the lines. For one bar per *category*,
use [`BarGlyph`](bar-glyph.md) instead.

## Class Documentation

::: cleopatra.glyphs.primitives.line_glyph.LineGlyph
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3

## Examples

### Line plot (single and multi-series)

```python
import numpy as np
from cleopatra.glyphs.primitives.line_glyph import LineGlyph

x = np.linspace(0, 2 * np.pi, 100)

# single series
fig, ax, lines = LineGlyph(x, np.sin(x)).line(title="sin(x)")

# multiple series — one column per line
y = np.column_stack([np.sin(x), np.cos(x)])
fig, ax, lines = LineGlyph(x, y).line(label=["sin", "cos"])
ax.legend()
```

### Bar chart

```python
import numpy as np
from cleopatra.glyphs.primitives.line_glyph import LineGlyph

x = np.arange(5)
fig, ax, bars = LineGlyph(x, np.array([3.0, 5.0, 2.0, 8.0, 4.0])).bar(title="Counts")
```

On a datetime axis, `width` is in days:

```python
import datetime

months = [datetime.datetime(2024, m, 1) for m in (1, 2, 3)]
fig, ax, bars = LineGlyph(months, np.array([3.0, 1.0, 2.0])).bar(width=20)
```

### Band / envelope (fill_between)

```python
import numpy as np
from cleopatra.glyphs.primitives.line_glyph import LineGlyph

x = np.linspace(0, 10, 50)
upper = np.sin(x) + 0.3
lower = np.sin(x) - 0.3
fig, ax, band = LineGlyph(x, upper).fill_between(y2=lower, alpha=0.3)
```

### Error bars

```python
x = np.arange(5)
y = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
fig, ax, container = LineGlyph(x, y).errorbar(yerr=0.5, capsize=4)
```

`yerr` / `xerr` take a scalar, one value per point, or a `(2, N)` array of lower and upper errors.

### Steps and stairs

`step` joins the points at each `x`; `stairs` treats `y` as bin values between `N + 1` edges:

```python
fig, ax, lines = LineGlyph(x, y).step(where="post")
fig, ax, patch = LineGlyph(x, y).stairs(edges=np.array([0, 1, 2, 4, 6, 8]), fill=True)
```

### Stacked areas

```python
y = np.column_stack([[1, 2, 3, 4], [2, 1, 2, 1], [1, 1, 1, 1]])  # one column per series
fig, ax, areas = LineGlyph(np.arange(4), y).stackplot(labels=["a", "b", "c"])
ax.legend()
```

### Neon glow

```python
x = np.linspace(0, 10, 50)
fig, ax, lines = LineGlyph(x, np.sin(x), glow=True, color_1="cyan").line()
```
