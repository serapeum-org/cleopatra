# Installation

## Dependencies

### Required dependencies

- Python (3.11 or later)
- [numpy](https://www.numpy.org/) (2.0.0 or later)
- [matplotlib](https://matplotlib.org/) (3.11 or later)
- [pillow](https://python-pillow.org/) (13.0.0 or later) — GIF / WebP export, image handling, and relief decoding
- [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (0.6.0 or later) — ships a static FFmpeg binary used for
  animation export to MP4 / MOV / AVI
- [hpc-utils](https://github.com/serapeum-org/hpc) (0.1.4 or later)

!!! note
    Writing animations to `mp4` / `mov` / `avi` needs an **FFmpeg** binary.
    `imageio-ffmpeg` bundles one, so export works out of the box; a system FFmpeg
    on your `PATH` is used in preference when present. GIF and WebP export use
    Pillow and need no FFmpeg.

### Optional dependencies — the `tiles` extra

Some geospatial features need two extra packages:

- web-tile basemaps: the `add_tiles` glyph method, including the OGC WMS/WMTS providers in
  `cleopatra.basemap.ogc`;
- reprojection: any `crs=` other than EPSG:4326 on `add_features`, `add_relief`, `add_reference_map` or
  `add_nightshade`, and on a glyph's own `crs`;
- the orthographic globe presets in `cleopatra.basemap.projection`.

Reference layers and relief drawn on a plain lon/lat axes work without them. The packages are bundled in
the `cleopatra[tiles]` extra (pip) / the `cleopatra-tiles` package (conda) and are otherwise not installed:

- [pyproj](https://pyproj4.github.io/pyproj/) (3.7.2 or later)
- [xyzservices](https://xyzservices.readthedocs.io/) (2026.3.0 or later)

### Optional dependencies — the `science-colors` extra

Namespaced scientific colormaps, such as `cmap="cmocean:thermal"` or `cmap="cmasher:ember"`, are looked up in the
[cmap](https://cmap-docs.readthedocs.io/) package (0.7.2 or later), installed by `cleopatra[science-colors]`. Plain
matplotlib names never need it.

It is recommended to install `cleopatra` into a virtual environment so its
requirements do not interfere with your system Python.

## conda

`cleopatra` is available in the [conda-forge](https://conda-forge.org/) channel:

```bash
conda install -c conda-forge cleopatra

# with the optional web-tile basemap support
conda install -c conda-forge cleopatra-tiles
```

The conda packages are built from the
[cleopatra-feedstock](https://github.com/conda-forge/cleopatra-feedstock); the
`cleopatra-tiles` output pulls in `cleopatra` plus the `[tiles]` dependencies.

## pip

```bash
pip install cleopatra

# with web-tile basemaps, reprojection, and globe projections
pip install "cleopatra[tiles]"

# with namespaced scientific colormaps
pip install "cleopatra[science-colors]"
```

## From sources

The sources for `cleopatra` are hosted on the
[GitHub repo](https://github.com/serapeum-org/cleopatra).

Install the latest development version directly from GitHub:

```bash
pip install git+https://github.com/serapeum-org/cleopatra.git
```

Or clone and do an editable install for development:

```bash
git clone https://github.com/serapeum-org/cleopatra.git
cd cleopatra
pip install -e .
```

## Check the installation

To confirm the install succeeded, import the package and print its version:

```bash
python -c "import cleopatra; print(cleopatra.__version__)"
```

This should print the installed version without errors.

## Documentation

- Latest (development) docs: <https://serapeum-org.github.io/cleopatra/latest/>
- Versioned docs are published with [mike](https://github.com/jimporter/mike);
  use the version selector in the top bar to switch releases.
