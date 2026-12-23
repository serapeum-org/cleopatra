# Graticule — Longitude / Latitude Tick Labels

`cleopatra.styling.graticule.LonLatFormatter` is a matplotlib tick formatter for axes measured in
degrees. It writes the hemisphere for you and offers two styles:

| `style` | `40.5` on a latitude axis | `-3.25` on a longitude axis |
| --- | --- | --- |
| `"decimal"` (default) | `40.5°N` | `3.25°W` |
| `"dms"` | `40°30'00"N` | `3°15'00"W` |

```python
import matplotlib.pyplot as plt
from cleopatra.styling.graticule import LonLatFormatter

fig, ax = plt.subplots()
ax.set(xlim=(-10, 10), ylim=(35, 45))
ax.xaxis.set_major_formatter(LonLatFormatter("lon", style="dms"))
ax.yaxis.set_major_formatter(LonLatFormatter("lat", style="dms"))
```

Tick positions must already be in degrees: the formatter only writes text and never reprojects.
`add_reference_map` uses the decimal style for its own tick labels.

::: cleopatra.styling.graticule.LonLatFormatter
