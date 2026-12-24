# Changelog

## 0.47.0 (2026-12-24)


- build(deps): refresh filelock and docutils, audit the optional extras (#435)
- Clear 32 of the 33 pip-audit findings. The one left is pillow
CVE-2026-137940, which has no fixed release yet.
- - Update filelock 4.2.4 -> 4.7.0 (30 advisories) and docutils
  0.23 -> 0.23.2 (CVE-2026-144963, CVE-2026-144966) in uv.lock; both
  are dev-only, so installers of cleopatra are unaffected
- Install the tiles and science-colors extras in the pip-audit setup
  step so pyproj, xyzservices and cmap are audited; --no-sync had
  stopped the --extra flags from installing them
- Correct the CVE cited for the pillow floor in pyproject.toml, since
  CVE-2025-27607 belongs to python-json-logger; the floor is unchanged
- Refs: #424
- feat(styling): add break schemes, bar units, lon/lat ticks, histogram bar (#433)
- Add four styling features that downstream map packages need. All are
numpy and matplotlib only, with no new dependencies.
- - classify: add the boxplot, headtail_breaks, maximum_breaks,
  pretty_breaks, jenks_caspall, jenks_caspall_forced and maxp schemes.
  Box-plot fences outside the data are dropped, as std_mean already
  does. maxp is deterministic and does not match mapclassify exactly.
- ScaleBar: add units ("metric", "imperial" or "astro") to round the bar
  to a readable length and caption it, and metres_per_unit for axes that
  are not in metres. pick_round_length exposes the rounding. Bars
  without units are unchanged.
- LonLatFormatter: label axes in degrees as 40.5°N or 40°30'00"N. It
  replaces the two private formatters used by add_reference_map.
- histogram_colorbar: draw a colorbar with the value distribution beside
  it, on the same axis and in the same colours. It returns the colorbar
  and the histogram axes.
- Closes #427, #428, #429, #430
- feat(basemap): add state, urban area and city layers, per-centre radii (#432)
- Reference layers:
- Add the `states`, `urban_areas` and `populated_places` Natural Earth
  layers to `natural_earth` and `add_features`. `urban_areas` also works
  with `natural_earth_polygons`.
- Draw `populated_places`, the first point layer, as scatter markers that
  accept the usual `Axes.scatter` keywords.
- Add `natural_earth_points`, which returns the coordinates together with
  the name, country, class, rank and population of each place.
- Reject `urban_areas` at 110m with a `ValueError` that lists the
  available resolutions, since Natural Earth does not publish it.
- Document that the `states` lines cover only the United States at 110m
  and nine countries at 50m.
- Tissot circles:
- Let `tissot_circles` take one `radius_m` per centre as well as a single
  radius for all of them, so each point can be drawn at its own real size
  on the ground.
- Raise a `ValueError` when the number of radii does not match the number
  of centres, or when any radius is out of range.
- The new layers download from the `basemap-data-v1` release, like the
existing ones.
- Closes #425, #426
- feat(glyphs): add errorbar, step, stairs, stackplot and violinplot chart primitives (#434)
- Add the five matplotlib chart primitives Digital-Earth needs to wire as
one-line chart functions without reaching around cleopatra to matplotlib.
All are pure numpy-in/matplotlib-artist-out, add no dependencies, and
mirror the existing glyph contract (optional ax/title/color/alpha,
**kwargs forwarded, returns (Figure, Axes, artist)).
- - LineGlyph.errorbar(yerr, xerr) -> ErrorbarContainer (1D y)
- LineGlyph.step(where) -> list[Line2D] (1D/2D y; honours the shared
  line_width/linestyle/marker/glow options like line)
- LineGlyph.stairs(edges) -> StepPatch (1D y; edges default to unit bins)
- LineGlyph.stackplot(ys, labels, colors) -> list[PolyCollection]
- ViolinGlyph(datasets).violin(...) -> dict, a new stats glyph beside
  HistogramGlyph/KDEGlyph wrapping Axes.violinplot; accepts 1D, 2D
  (one violin per column) or ragged-sequence input and rejects empty
  or >2-D input
- Closes #423
- ci(release): pin PyPI and docs to the version-bump commit via a release-ref handoff (#420)
- Rework the three release workflows so the tree that PyPI and the docs
site publish is exactly the commit that received the version bump and
lockfile sync, and so releases cannot race or half-publish.
- - github-release: serialize dispatches with a concurrency group; split
  into prepare -> pure-wheel-test -> release -> cleanup-on-failure;
  prepare resolves or auto-creates release/auto-<run_id>-<attempt> from
  main (rejecting release-branch=main, verifying a given branch exists on
  origin) so the wheel test and release run on one branch; record the
  released commit SHA as a release-ref artifact (7-day retention); open
  the release PR with continue-on-error; delete an orphaned auto-branch
  on failure
- pypi-release: trigger on workflow_run success behind a fork guard,
  download release-ref by run-id, resolve and check out the recorded SHA
  (empty-ref guard), so PyPI ships the bumped, locked tree rather than
  the dispatched head_branch
- github-pages-mkdocs: feed the same release-ref to build-strict and
  deploy-release so the --strict gate and versioned-docs deploy act on
  the released commit, not pre-bump main (prevents publishing old docs
  and regressing the latest alias); fork-guard and serialize
  deploy-release; assert release.tag_name matches the pyproject version
- harden: build-strict skips a failed upstream release; the docs-prune
  step runs under set -euo pipefail; a draft release withholds the
  artifact so it no longer publishes to PyPI or deploys docs
- Mirrors Digital-Earth's merged release-ref design.
- Closes #422

## 0.46.2 (2026-11-26)


- fix(array_glyph): recolour plot cell-value text by background threshold (#419)
- ArrayGlyph.plot drew every cell-value label white regardless of                                               
  background_color_threshold -- the threshold-based recolouring existed only                                    
  in animate's per-frame update, and _plot_text hardcoded color="w", so the                                     
  option silently did nothing in plot and dark values on bright cells were                                      
  unreadable.                                                                                                   
                                                                                                                
  - _plot_text takes the mappable's norm and switches each cell's text at                                       
    the normalised threshold (norm(background_color_threshold), or                                              
    norm(nanmax)/2 by default), the same split animate applies; the plot                                        
    call site passes norm=None for RGB renders, animate stays unchanged                                         
  - lift the threshold resolution into _resolve_cell_text_threshold to keep                                     
    _plot_text under the cognitive-complexity limit                                                             
  - correct the inverted CellValues.background_threshold docstring (above                                       
    the threshold the text goes dark for contrast, not light) and note that                                     
    plot uses a fixed white/black pair                                                                          
  - cover the recolouring across imshow, pcolormesh, classified BoundaryNorm,                                   
    the default-threshold split, and the empty-indices guard                                                    
                                                                                                                
  Closes #75
- fix(line_glyph): draw datetime bars with width in data units (#418)
- LineGlyph coerced x with np.asarray, flattening a pandas DatetimeIndex (or                                    
  any datetime64 array) to a high-resolution datetime64 array. Axes.bar then                                    
  read a numeric width (e.g. width=20) as that many nanoseconds, collapsing                                     
  the bars to zero width on an otherwise-correct date axis.                                                     
                                                                                                                
  - Normalise any datetime64-backed x to an object array of datetime.datetime                                   
    in _coerce_x, so width=20 means 20 days for every representation,                                           
    including the raw datetime64[ns] ndarray a NumPy-first caller passes;                                       
    matches native Axes.bar. A datetime.timedelta width is also accepted.                                       
    Detection is pandas-free (dtype.kind == "M"); pandas stays undeclared.                                      
  - Add an explicit alpha parameter to bar() and line(), fixing the duplicate                                   
    keyword TypeError raised when alpha was passed alongside the option-sourced                                 
    alpha (fill_between already had one).                                                                       
  - Bump virtualenv 21.14.12 -> 21.15.13 in uv.lock to clear pip-audit's                                        
    PYSEC-2026-4402 advisory on a transitive dev dependency.                                                    
                                                                                                                
  Closes #417

## 0.46.1 (2026-11-15)


- refactor(basemap.tiles)!: make add_tiles private; use the add_tiles glyph method (#414)
- The module-level cleopatra.basemap.tiles.add_tiles is now the private _add_tiles.                                
  Web-tile basemaps are added through the public add_tiles glyph method                                            
  (cleopatra.basemap.geo.GeoMixin, inherited by ArrayGlyph, MeshGlyph, VectorGlyph,                                
  FlowGlyph, PolygonGlyph, ...), which defaults crs= from the glyph and forwards to                                
  _add_tiles. This keeps one blessed entry point so callers and agents go through                                  
  the glyph rather than the bare module function.                                                                  
                                                                                                                   
  - Rename def add_tiles -> def _add_tiles; its docstring states it is the internal                                
    implementation and points to the GeoMixin.add_tiles glyph method.                                              
  - GeoMixin.add_tiles calls tiles._add_tiles; docstring and See Also updated.                                     
  - Update the ogc/reference/__init__ docstrings and the tiles module header so the                                
    public import examples use stitch_basemap (headless) or the glyph method, not                                  
    the private function.                                                                                          
  - Scrub the user-facing docs (README, index, installation, migration, and the                                    
    tiles/ogc/geo reference pages) to the glyph method; leave the auto-generated                                   
    change-log and the historical "before" import in migration untouched.                                          
  - Tests: import/call _add_tiles in test_tiles.py and test_ogc.py; patch                                          
    tiles._add_tiles in test_geo.py (the glyph .add_tiles() calls are unchanged).                                  
                                                                                                                   
  BREAKING CHANGE: cleopatra.basemap.tiles.add_tiles is renamed to the private                                     
  _add_tiles. Add web-tile basemaps through the add_tiles glyph method (e.g.                                       
  ArrayGlyph(...).add_tiles(...)); for the headless image+extent, use the public                                   
  stitch_basemap.                                                                                                  
                                                                                                                   
  Closes #415

## 0.46.0 (2026-11-14)


- chore(ci): stop publishing docs on every PR and prune gh-pages versions (#412)
- Unbounded gh-pages growth came from publishing a versioned docs build on                                           
  every PR and never retiring superseded releases. Replace per-PR                                                    
  publishing with a strict build gate and add a release-retention prune, so                                          
  gh-pages only ever carries the latest main + a bounded set of releases.                                            
                                                                                                                     
  - ci: convert the per-PR deploy job into a build-strict gate that runs                                             
    `mkdocs build --strict` without publishing; make deploy-main and                                                 
    deploy-release depend on it                                                                                      
  - ci: add a "Prune superseded documentation versions" step that keeps the                                          
    N most recent releases via mike and deletes the rest                                                             
  - ci: surface persistent prune failures instead of masking them, and                                               
    avoid a head SIGPIPE when listing versions                                                                       
  - docs: make the whole site build clean under --strict (griffe docstring                                           
    types, Other Parameters placement, return annotations, dead image                                                
    embeds removed)                                                                                                  
  - docs(kde-glyph): correct plot/apply_style return types and the                                                   
    hillshade/style parameter documentation                                                                          
  - docs: document the new BarGlyph and PieGlyph classes across reference                                            
    pages, README, and the docs home; add them to the mkdocs nav                                                     
  - docs(contributing): make the local gh-pages ref cleanup idempotent                                               
                                                                                                                     
  Closes #404
- feat(glyphs): allow a flat colour on ScatterGlyph, LineGlyph and PolygonGlyph (#411)
- BarGlyph already took a colors= sequence for explicit per-category                                                 
  colours, but the primitive glyphs had no equivalent -- a scatter, line                                             
  or polygon layer could only be drawn in the matplotlib default colour                                              
  cycle, since color= on plot() is reserved for the grouped ColorScaling                                             
  object used for value-driven mapping.                                                                              
                                                                                                                     
  - Add flat_color/alpha and a per-point colors sequence to ScatterGlyph                                             
  - Add facecolor/alpha to PolygonGlyph, preserving the outline-only                                                 
    default when no values is given                                                                                  
  - Document that LineGlyph already supports a flat colour via its plain                                             
    color= parameter, no code change needed there                                                                    
  - Guard every colour-source combination (values/colors/flat_color on                                               
    ScatterGlyph, values/facecolor on PolygonGlyph) with a ValueError                                                
    instead of silently dropping one option                                                                          
  - Add validate_single_color and validate_color_sequence helpers                                                    
    (cleopatra.styling.colors), built on matplotlib's is_color_like, and                                             
    reuse them from BarGlyph's existing colour validation                                                            
  - Add flat-colour examples to the scatter and polygon reference docs                                               
  - Bump tornado to 6.6.1 to close CVE-2026-126347 in a transitive                                                   
    dev dependency                                                                                                   
                                                                                                                     
  Closes #405
- feat(bar_glyph): add width/alpha options and stacked/grouped multi-series bars (#410)
- Extend BarGlyph beyond the single-series, fixed-width categorical chart                                          
  to cover the two shapes that previously had no cleopatra equivalent and                                          
  raised a hard ValueError.                                                                                        
                                                                                                                   
  - add `width` and `alpha` options: `width` sets bar thickness (maps to                                           
    Axes.bar width when vertical, Axes.barh height when horizontal), with                                          
    matplotlib's 0.8 kept as the default so existing charts are unchanged;                                         
    `alpha` forwards to the drawn bars                                                                             
  - accept a 2-D `(n_categories, n_series)` values block with                                                      
    `mode="stacked"` or `mode="grouped"`: stacked segments accumulate on                                           
    separate positive/negative baselines so mixed-sign series never                                                
    overlap, grouped sub-bars split `width` and centre on each category,                                           
    and both compose with `horizontal=True`                                                                        
  - colour series one-per-series, set via `colors` or sampled from a                                               
    sequential `cmap` (default `viridis`, so an odd count's middle series                                          
    is not washed out); `add_legend` and `series_labels` label the series                                          
  - validate strictly: a 2-D block requires a multi-series `mode`, a                                               
    multi-series `mode` requires 2-D, and `series_labels` is rejected on a                                         
    1-D chart rather than silently dropped                                                                         
  - keep the 1-D single-series path and PieGlyph's shared helpers unchanged                                        
                                                                                                                   
  Closes #408, #407
- fix(histogram_glyph): accept a single colour across the stats glyph renderers (#409)
- A single colour is itself a sequence — a name/hex string is a sequence of
characters, an RGB/RGBA tuple a sequence of channels — so the per-series
colour indexing (`color[i]`, `palette[i % len(palette)]`) read it element
by element, pairing series 0 with its first character/channel. A bare
`color="slategray"` raised `ValueError: 's' is not a valid color value`.
- - Normalise a single colour to a one-element sequence (detected with
  `matplotlib.colors.is_color_like`) in a shared `_color_sequence()` helper
  used by `histogram`, `boxplot` and `multiboxplot`, so a bare string, hex
  string, or RGB/RGBA tuple fills a single-series render in every renderer
- Leave colour sequences untouched: a multi-series list still maps one
  colour per series/box, and a single colour for multi-series 2D data now
  raises the clear "number of colors" mismatch instead of mis-indexing
- Document the accepted `color` shapes, noting that for an RGBA tuple the
  separate `alpha` option overrides the tuple's 4th channel
- Add tests covering the string, hex, RGB/RGBA tuple, one-element list,
  multi-series sequence, the 2D rejection, and the box renderers
- Bump tornado 6.6 -> 6.6.1 to clear CVE-2026-126347 (transitive dev dep)
- Closes #406

## 0.45.0 (2026-10-25)


- feat(basemap.tiles): add headless stitch_basemap(bbox) -> (image, extent) (#402)
- Tile fetching was only available bound to a matplotlib axes (add_tiles), and the
bbox->tiles enumerator (_tiles_for_bbox) was private, so a non-matplotlib
renderer wanting the stitched image headlessly had to compose the publics and
reach a private helper that can break on any refactor.
- - Add stitch_basemap(bbox, provider=None, *, zoom="auto", max_tiles=...,
  min_tiles_across=..., timeout=, retries=, user_agent=) -> (image, extent): the
  axes-free core that enumerates tiles for an EPSG:4326 bbox at the chosen zoom,
  fetches and stitches them, and returns the (H, W, 4) uint8 RGBA mosaic plus its
  (west, south, east, north) EPSG:3857 extent.
- Refactor add_tiles into a thin wrapper: reproject the axes extent to 4326,
  delegate to stitch_basemap, reproject the returned extent to the axes CRS, then
  imshow. Provider/zoom validation is shared via a _require_positive_int helper so
  the max_tiles/min_tiles_across message lives once; add_tiles keeps the guard up
  front to preserve its historical error precedence.
- No behaviour change to add_tiles (full tiles suite green) and no new dependency --
it is the existing add_tiles internals exposed before the imshow step. Covered to
100% line and branch on tiles.py: image/extent passthrough, auto vs explicit zoom,
min_tiles_across forwarding, max_tiles zoom-reduction, no-tiles error, string and
object provider resolution, invalid-parameter guards, and the add_tiles delegation
contract.
- Closes #401

## 0.44.0 (2026-10-25)


- fix(ci): exclude other-extra markers in pure-wheel extras job (#399)
- fix(ci): exclude other-extra markers in pure-wheel extras job
- Each extras job installs only one optional extra but ran the full
test suite, so tiles-marked tests failed in the science-colors
job (no pyproj) and vice versa. Add an exclude_marker field to
the matrix so each job skips tests needing the other extra.
- feat(mesh_glyph): add plot_vector_field quiver/barbs on the mesh (#398)
- Render a 2-component vector field on an unstructured mesh as quiver
(default) or barbs, coloured by vector magnitude, delegating to the
existing VectorGlyph so thin= decimation, the magnitude-colorbar
contract, and the replace-don't-orphan artist bookkeeping are shared
rather than reimplemented.
- - anchor face-located components at the new MeshGlyph.face_centroids
  property (mean of each face's valid non-fill nodes; NaN for a fully
  padded face) and node-located components at the nodes
- expose the grouped colour parameters (color/contour/classify) and
  compose= overlay semantics; a repeated composed call replaces the
  previous arrows instead of stacking a second field
- refuse kind="streamplot" and the dead density= option with an
  actionable error, and validate every rejection before any glyph,
  figure, or artist state is touched
- keep the pipeline safe across re-renders: restore host bounds on a
  later composed call, reset the flat view when a render replaces a
  globe, and preserve prior arrows when a composed re-render fails
- decompose the method into validate/resolve/clear/finish pipeline
  helpers and fold add_colorbar into the colorbar parameter
- Closes #397

## 0.43.0 (2026-10-21)


- fix(ci): repair lint and pure-wheel-test workflows after (#394)
- - Quote `--only-binary :all:` in lint.yml so the colons
  do not break YAML parsing
- Exclude `tiles` and `science_colors` marked tests from
  the pure-wheel core job (no extras installed)
- Register `tiles` and `science_colors` pytest markers in
  pyproject.toml
- Mark four tests that need pyproj with @pytest.mark.tiles
- Remove no-op `-o pythonpath=` from pure-wheel-test jobs
- Delete six redundant in-file doctest runners superseded
  by the lint.yml static job's --doctest-modules pass
- Closes #395
- ci: adopt lint, pip-audit, and pure-wheel-test workflows (#393)
- Port the three missing CI workflows from pyramids-mesh and fix every
issue they surfaced on the existing codebase:
- - Add lint.yml (pre-commit + doctests + gitleaks secret scan),
  pip-audit.yml (weekly + PR dependency audit), and
  pure-wheel-test.yml (build wheel, install, test on 3x3 matrix)
- Relocate gitleaks.toml from ci/ to .github/
- Fix ~65 mypy errors across 20 source files (cast guards,
  assert-not-None narrowing, missing type annotations)
- Fix bandit B110 (bare except:pass in renderer-unavailable fallback)
- Resolve all 14 SonarCloud findings (S1192 duplicated strings,
  S5779 assert inside try/except, S3776 cognitive complexity,
  S8541/S8544 CI security)
- Bump pillow floor 12.1.1 -> 13.0.0 (CVE-2025-27607), certifi,
  urllib3, tornado, virtualenv for pip-audit CVEs
- Add __all__ to colors.py for clean palette re-exports
- Add dev dependencies (pip, build, twine, pytest-mock, coverage)
- Pre-commit formatting pass (ruff-format + ruff-check)
- Closes #393
- feat(colorbar): let colorbar helpers span a sequence of axes (#392)
- cleopatra's colorbar wrappers only attached a bar to a single axes, so a
multi-panel figure could not carry one bar spanning a subset of panels --
though Figure.colorbar already accepts a sequence. Widen the wrappers,
keeping the single-Axes path byte-for-byte unchanged:
- - colorbar_legend(mappable, ax=...) accepts ax: Axes | Sequence[Axes];
  for a sequence it infers the figure (flattening any ndarray shape) and
  passes the list to Figure.colorbar, which steals space from each. An
  empty sequence raises the same clear ValueError.
- Glyph._outside_colorbar / create_color_bar accept a sequence the same
  way, via an internal cbar_span_axes option.
- ArrayGlyph.facet draws ONE shared bar across the whole panel grid for a
  continuous scale (like xarray's FacetGrid) instead of one per panel; the
  bar sits in a gutter and the figure stays re-layoutable. A data_style
  preset keeps its own per-panel legend.
- Unblocks serapeum-org/Digital-Earth#219, whose spanning primitive must
live in cleopatra.
- Closes #389
- feat(glyphs): add an opt-in progress-bar overlay to animate() (#391)
- Add a per-frame progress bar to `ArrayGlyph.animate` that fills across the
sequence, so a viewer of a long timelapse can see how far through each frame
sits. Opt-in via the existing `playback=Animation(...)` spec and off by
default, so current output is unchanged.
- - New `ProgressBar` spec (location / length / height / color / track_color /
  alpha / border) with `draw(ax) -> (track, fill)` and
  `advance(fill, fraction)`, mirroring the FrameLabel / ColorBar style and
  documented in the API reference.
- `Animation.progress_bar: bool | ProgressBar = False`; `True` or a numpy
  bool uses the defaults, an instance customises placement / size / colour,
  and any other value raises a clear TypeError.
- animate advances the fill each frame to `frame_index / (n_frames - 1)` (a
  single-frame animation shows a full bar; with `sub_frames > 1` the fill
  tracks the data-frame index and holds across its sub-frames), drawn in
  axes-fraction coordinates via `add_artist` so the overlay never perturbs
  the data limits, and blitted + registered like the time label so a
  re-animate clears it.
- Baked into each rendered frame, so it survives both the Pillow (GIF / WebP)
  and FFmpeg (MP4) writers.
- Closes #388
- feat(glyphs): add categorical BarGlyph and PieGlyph (#390)
- Add two thin categorical glyphs over matplotlib bar/pie, each taking a
(categories, values) pair and colouring one artist per category from the
shared palette system. Both subclass Glyph and reuse its pipeline:
construction/ax handling, title/axis-label/tick styling, the disjoint
swatch legend, and the clear-prior-artists + compose= contract the other
glyphs expose.
- - BarGlyph(categories, values).plot(...) -> (fig, ax, BarContainer);
  vertical or horizontal (horizontal=True -> barh); optional
  category->colour legend; plot-time title/xlabel/ylabel honoured without
  leaking across calls.
- PieGlyph(categories, values).plot(...) -> (fig, ax, [Wedge]); equal
  aspect, autopct percentages (on by default, autopct=None hides them),
  and an optional legend that replaces the inline wedge labels.
- Colours come from a named qualitative palette (default category12,
  cycled) or an explicit colors= list; shared resolve_categories /
  resolve_category_colors validate the inputs (rejecting length
  mismatches, empties and non-finite values) and map them (an unknown
  palette raises ValueError). PieGlyph also rejects negative or zero-sum
  values.
- compose=False (default) clears prior render artists so a re-plot or a
  second glyph on a shared axes replaces rather than stacks; compose=True
  overlays.
- Imported from the submodule per the stats-package convention
(from cleopatra.glyphs.stats.bar_glyph import BarGlyph); nothing is
re-exported from the package __init__.
- Closes #387

## 0.42.0 (2026-10-08)


- feat(basemap.reference): add natural_earth_polygons for hole-aware fills (#385)
- natural_earth returns Natural Earth polygon layers as exterior rings only, so a
non-matplotlib consumer (a web/MapLibre tier, a 3-D tier, a GeoJSON builder)
could not build a correct land/ocean fill: ocean polygons carry
continent-shaped holes and land polygons carry lake-shaped holes, which an
exterior-only fill paints over. The hole-aware geometry already existed
internally (_polygons -> [exterior, *holes]) but was private.
- - Add natural_earth_polygons(layer, resolution="110m") -> list[list[np.ndarray]],
  the engine-neutral data analogue of add_features: one [exterior_ring,
  *hole_rings] group per polygon part, EPSG:4326 lon/lat, source winding.
- Accept only the polygon layers (land, ocean, lakes); line layers raise a
  ValueError that points at natural_earth and lists the valid polygon layers.
- Cross-reference the new function from natural_earth's docstring and the
  reference-data narrative docs.
- Publishes what _polygons already computes: no new logic, no new dependency, no
GDAL/geopandas, reusing the same cached Natural Earth asset. Covered offline to
100% line and branch (holes kept vs natural_earth's exterior-only, hole-free
single ring, MultiPolygon one group per part, multi-feature aggregation, line
layers rejected, unknown layer, unknown resolution).
- Closes #384

## 0.41.0 (2026-10-04)


- fix(array): place cell-value labels in the drawn coordinate system (#381)
- ArrayGlyph._plot_text positioned each cell-value label at the raw  
  (col, row) array index and ignored the glyph's coordinate system, so  
  whenever the data was drawn in a real coordinate system the labels fell  
  outside the frame (invisible, and savefig(bbox_inches="tight") expanded  
  the saved canvas).  

  - imshow + extent: map each (row, col) to its cell centre (origin upper)  
  - pcolormesh + coords: centre at (x[col], y[row]); each axis is resolved  
    independently, so 1-D, 2-D curvilinear and mixed-rank coord pairs work  
  - pcolormesh without coords, no extent, or under a projection: keep raw  
    index space (a projected render draws at reprojected coords, so the  
    existing "omit labels under a projection" warning stays accurate)  
  - route the extent/coords through both the plot and animate call sites;  
    the RGB + cell-value path no longer raises  

  Covered by new tests: exact cell centres (extent and 1-D/2-D coords),  
  non-square, 1x1, descending and mixed-rank coords, pcolormesh index  
  space, projection raw indices, and the RGB render.  

  Closes #378, #382
- feat(basemap.solar): add solar_altitude and night_mask (#380)
- Expose solar altitude as a reusable CRS-free primitive and a boolean night
field built on it, so a consumer no longer has to re-derive the terminator
formula to shade a night side it cannot take as a polygon (a clipped or
orthographic globe, where half the night polygon is on the far side).
- - solar_altitude(lon, lat, when): the sun's altitude in degrees (+90 at the
  subsolar point, 0 on the geometric horizon, negative at night). Broadcasts
  over numpy arrays, returns a 0-D ndarray for scalar inputs, and carries
  non-finite inputs through to nan with no warning, so an off-globe pixel from
  an inverse projection stays nan.
- night_mask(lon, lat, when, *, refraction=...): the field form of
  night_polygon, True where the altitude is strictly below the terminator
  threshold, False off-globe, with the same (-90, 0] validation as terminator.
- Both sit beside subsolar_point/terminator, which already carry the precision
model and the refraction threshold they share, and stay inside the module's
CRS-free scope: no projection, no matplotlib, no new dependency.
- Covered to 100% line and branch with independent oracles (a haversine
great-circle altitude and known-altitude terminator rings), a sweep that
exercises the arcsin clip guard across a year of subsolar instants, and a
warning-free non-finite assertion. Tolerances near +/-90 deg are set to 1e-4
to clear the arcsin-amplified floating-point noise floor.
- Closes #379

## 0.40.0 (2026-09-26)


- feat(glyphs): per-frame overlay hook and a tropical-cyclone overlay for animate() (#376)
- Implements #372 in two layers on ArrayGlyph.animate.
- Part 1 - a generic per-frame overlay hook:
- Animation(overlays=[...]): each overlay declares its artists via
  init(ax) and refreshes them via update(frame_index, phase); animate
  owns the blitting and registers the artists so a re-render clears them.
  A runtime-checkable FrameOverlay protocol.
- Animation(sub_frames=N): hold each data frame for N animation frames
  (raster re-fetched only when the data index changes; a lazy
  data_getter fires once per data frame), giving overlays a phase in
  [0, 1).
- FrameLabel gains text= (format string or callable) and
  stroke=/stroke_width=.
- Part 2 - a CycloneOverlay built on that hook (cleopatra.glyphs.gridded.cyclone):
- Draws, from a per-storm track table, a Saffir-Simpson category-coloured
  track on a dark halo (persisting after the last fix), a hollow eye glow
  scaled by wind and pulsed by phase, per-quadrant 34/50/64-kt wind-radii,
  a ripple ring that expands faster (and stays visible) for a rapidly-
  intensifying storm, and a name/category/mph tag with a leader line.
- Adds the SAFFIR_SIMPSON palette + category_of, a
  rapid_intensification_mask detector (>= 30 kt in 24 h), and an
  add_intensity_key line-swatch legend.
- Track read duck-typed (a pandas DataFrame or a dict of arrays); pandas
  is not a dependency, column shapes are validated, and fetching the data
  stays out of scope (earthlens).
- Backward compatible: sub_frames=1 with no overlays renders exactly as
before. Name tags use a fixed offset; adaptive collision-avoidance
placement is a follow-up.
- Closes #372
- feat(watermark): add stamp_mark_on for a figure no single glyph owns (#375)
- stamp_mark moved to a glyph method in 0.39.0, which left a composite
figure no single glyph owns -- several glyphs' panels in one plt.figure,
or a figure built outside cleopatra -- with no supported way to carry a
mark: the only route was importing the private _stamp_mark.
- Add a module-level stamp_mark_on(fig, path, ...), exported in __all__,
as the supported escape hatch for that composite case. It delegates to
_stamp_mark with an explicit keyword-only signature mirroring it, so it
draws the same corner mark with the same options; the glyph method
stays the primary API. The hatch is scoped to the mark image -- brand
text on such a figure stays glyph-only.
- - document it in the module docstring and the watermark reference, with
  a mkdocstrings autodoc block, distinct from the glyph method
- tests: public-ness, delegation equivalence, kwarg forwarding and
  validation pass-through, and a signature-default parity guard
- Closes #371
- feat(glyphs): add a compose= opt-in to MeshGlyph and HistogramGlyph (#374)
- MeshGlyph and HistogramGlyph always cleared every other glyph's artists
on render, so whether two layers survived depended on draw order. Add a
compose= parameter that threads into each _clear_prior_render_artists
call, matching the opt-in ArrayGlyph and VectorGlyph already expose.
- - add compose: bool = False to MeshGlyph.plot / animate / plot_outline
  and HistogramGlyph.histogram / boxplot / multiboxplot / stripes
- compose=False (default) replaces prior artists; compose=True clears
  only the glyph's own, layering it onto a shared axes
- a composed mesh overlay suppresses its own colorbar unless one is
  requested (colorbar=True or a ColorBar spec) and leaves the host's
  title, ticks, labels and layout intact, while still applying framing
  passed explicitly to the call
- make HistogramGlyph.histogram's compose positional-or-keyword, in line
  with the other render methods
- cover the compose branches for every render method and document the
  compose framing contract on plot / animate
- Closes #370
- fix(glyphs): tolerate an already-detached artist in render cleanup (#373)
- _clear_prior_render_artists caught KeyError/NotImplementedError/
AttributeError around artist.remove() but not ValueError. When a
layer-managing consumer has already detached a tracked artist itself
(a rebuild, restyle, or rollback), matplotlib answers the second
Artist.remove() with "ValueError: list.remove(x): x not in list", so
the next render on that axes raised instead of clearing.
- - add ValueError to the caught set, matching the sibling
  _clear_projection_frame guard -- an artist already gone is the
  cleared state this wants, not an error
- catching it also lets the loop finish removing the rest of a
  partially-detached entry instead of bailing on the first
- tests: parametrize the tolerated-exception case with ValueError and
  add an end-to-end regression that detaches tracked artists then
  re-renders, asserting exactly one live image remains
- Closes #369

## 0.39.0 (2026-09-14)


- feat(watermark)!: add a text watermark and make the glyph the way to stamp (#366)
- `styling.watermark` could stamp a logo image but had nothing for text, so a
social-media animation wanting the usual pair -- a corner logo plus diagonal
brand text and a credit line -- had to roll its own. Two earthlens showcase
notebooks each carry a byte-identical copy of the same helper.
- - add `_stamp_watermark`: translucent brand text across the middle of a
  figure, plus an optional credit line along the bottom
- size the text by a figure fraction measured on what is rendered, not by a
  point size scaled off the figure width. That rule made the share of the
  frame depend on how many characters the text had: on an 8x4.5in figure it
  drew "eo" at 23% and "a-much-longer-brand-name" at 128%, off the canvas
- replace the credit line's hardcoded 0.014 offset and 7.5 point size with
  `margin` and `credit_frac`, the shapes the mark already uses, and validate
  every input on its terms
- keep the outline asymmetry the notebook helper chose: the credit line is
  stroked and the diagonal text is not, because an outline on the large text
  reads as a solid caption rather than a watermark
- add `WatermarkMixin`, so both stamps are glyph methods --
  `glyph.stamp_mark(logo)` -- on all twelve glyph classes
- record the rendered figure as `_rendered_fig` on `HistogramGlyph` and
  `TexturedGlobeGlyph`, which do not inherit `Glyph` and use `_fig` for the
  figure bound at construction. Without it they would have inherited a method
  that existed and always raised
- Only the GoogleMapsCompatible-style guarantee the mark gives does not carry
over: a mark on an inset axes keeps its share of a proportionally resized
figure, whereas text is measured in points and keeps its absolute size. Stamp
after the final `set_size_inches` and the two behave alike.
- Closes #365
- BREAKING CHANGE: `cleopatra.styling.watermark.stamp_mark` was public API from
0.37.0 and is now private, alongside the new `_stamp_watermark`; `__all__` is
`["WatermarkMixin"]`. Replace `stamp_mark(glyph.fig, logo, ...)` with
`glyph.stamp_mark(logo, ...)`. A figure that no glyph owns is deliberately no
longer a supported target. earthlens imports the old name in seven notebooks.

## 0.38.0 (2026-09-13)


- feat!: add classified rasters and scale-bar / north-arrow furniture (#363)
- - ArrayGlyph.plot / facet / animate accept classify=Classify(scheme=...,
  k=...), binning the 2-D field into discrete colour classes with a
  stepped colorbar (numpy-only, reusing the existing classification
  engine); facet and animate resolve the classes once over the whole
  stack so panels and frames share them.
- New cleopatra.styling.furniture module adds add_scale_bar and
  add_north_arrow -- frameless-inset artists modelled on stamp_mark,
  with GeoMixin sugar. They own no geodesy: length is in axis data units
  and rotation is caller-supplied.
- Group the parameter-heavy signatures into typed specs: add_scale_bar
  takes ScaleBar, add_north_arrow takes NorthArrow, and
  ArrayGlyph.animate takes playback=Animation for its playback options.
- Warn on conflicting combinations (a scheme with color_scale / levels,
  a data_style preset, or an unfilled contour overlay) and roll a failed
  classified render back so no half-applied option sticks.
- Update the reference docs, migration guide, and the animation notebooks
  for the new signatures.
- BREAKING CHANGE: add_scale_bar and add_north_arrow now take a ScaleBar /
NorthArrow spec instead of loose presentation keywords, and
ArrayGlyph.animate takes playback=Animation(...) instead of the loose
interval / frame_label / cell_value_text_colors / data_getter keywords.
- Closes #351, #352
- feat(styling): add a hatch encoding to Contour and a hatch legend (#362)
- Contour gains hatches / fill / hatch_color, applied on the contourf  
  render path. fill=False draws the bands unfilled so only the hatch  
  marks show -- the significance/uncertainty overlay form -- and  
  hatch_color recolours just the hatch strokes via  
  QuadContourSet.set_hatchcolor (matplotlib >= 3.11), leaving band  
  edges untouched.  

  - add hatch_legend(): a Patch-proxy legend keyed by pattern rather  
    than colour, the counterpart to disjoint_legend  
  - hatch fields are contourf-only: they warn and are ignored on other  
    kinds and in animate; loose hatches=/fill=/hatch_color= are rejected  
    with a contour=Contour(...) hint  
  - warn on degenerate combinations: fill=False or hatch_color with no  
    hatches, and a colorbar explicitly requested on an unfilled overlay  
  - raise the matplotlib floor to >=3.11 (required by set_hatchcolor)  

  Closes #354
- feat(glyphs): add HexbinGlyph for hexagonally-binned point density (#361)
- Add `cleopatra.glyphs.stats.hexbin_glyph.HexbinGlyph`, the discrete
counterpart of `KDEGlyph`: it bins an (x, y) point cloud onto a hexagonal
lattice via `Axes.hexbin` and colours each cell by a per-bin aggregate --
a count by default, or the `reduce` (mean/sum/min/max/std or a callable)
of a per-point `values` array. The aggregate routes through the shared
`Glyph._prepare_scalar_mapping` pipeline, so vmin/vmax, color_scale,
levels, the ColorBar spec and `classify=Classify(...)` behave as for the
other colour-mapped glyphs; a categorical scheme is rejected since a
per-bin aggregate is continuous.
- - Constructor `x, y, values=None` with keyword-only `ax`/`fig`/`**kwargs`
  and shape validation, mirroring ScatterGlyph/KDEGlyph.
- `evaluate()` returns bin centres and the aggregate without rendering
  (on a throwaway figure, leaking no global state) and matches the drawn
  PolyCollection.
- Options: `gridsize` (int or pair), `reduce`, `min_count`, `extent`,
  `edge_color`, `line_width`; geometry- and CRS-agnostic.
- Raise a clear error when the binning leaves no cells to draw (an
  `extent` excluding the data or a `min_count` above the densest cell).
- Document the counts-vs-`reduce` empty-bin behaviour and the log-scale
  footgun.
- Tests in tests/test_hexbin_glyph.py (100% line + branch coverage);
  HexbinGlyph folded into the shared scheme-scope and colorbar cross-glyph
  suites; reference page, mkdocs nav, README/index catalog, architecture
  diagram, and GeoMixin list updated.
- Closes #353
- feat(basemap): serve WMS and WMTS basemaps through the tile fetch-and-stitch path (#360)
- `basemap.tiles` could only talk to an XYZ slippy-tile template, so a service
published as OGC WMS or WMTS -- which is how most national and institutional
imagery is served -- could not be drawn at all.
- Almost nothing in the pipeline needed changing. `tiles` reaches a provider
through exactly one call, `build_url(x=, y=, z=)` returning an http(s) URL;
everything after it is service-agnostic, since the fetch returns opaque bytes
and the mosaic is stitched from `dict[Tile, bytes]`. The gap was entirely in
URL construction.
- - add `WMTSProvider` and `WMSProvider` in `basemap/ogc.py`: frozen dataclasses
  satisfying that one method, so `add_tiles(ax, WMSProvider(...))` works
  through the unchanged public entry point
- map WMTS directly, since its `(TileMatrix, TileRow, TileCol)` triple is
  `(z, y, x)` on the GoogleMapsCompatible grid; support both the KVP and the
  RESTful-template encodings, the latter substituted in one pass with
  percent-encoded values and case-insensitive placeholder names
- fit WMS by requesting one `GetMap` per tile, converting the tile to its Web
  Mercator bounds with `_tile_xy_bounds`. Pinning every request to EPSG:3857
  sidesteps the 1.3.0 axis-order trap: it is EPSG:4326 that flips to
  latitude-first, and that is never asked for
- render BBOX coordinates through `Decimal`, which is exponent-free and
  lossless; tiles adjacent to the projection origin have bounds around 1e-10,
  and plain formatting sent those in scientific notation
- validate the service description at construction rather than per tile, so a
  bad endpoint, an unknown version or a template that cannot address a tile
  names the field it came from instead of arriving as an unreadable tile
- carry credentials in `extra_params`, which also closes the keyed-provider gap
  that existed for XYZ, and keep them out of the provider's `repr()` and out of
  the tile fetcher's debug log
-  `fetch_single_tile` now logs a redacted URL on a failed attempt, masking  
  credential-shaped query values and userinfo while keeping the OGC and XYZ  
  parameter names that say which tile failed. This changes the DEBUG log line for  
  existing XYZ callers; nothing else in the render path moved.  

  No new runtime dependency -- `urllib.parse.urlencode` and `decimal.Decimal` are  
  stdlib -- and importing the module touches neither `xyzservices` nor `pyproj`.  
  Only the GoogleMapsCompatible tile-matrix set is supported, and `world_texture`  
  stays XYZ-only; both limits are stated in the docstrings and on the new  
  `docs/reference/ogc.md` page.  

  Closes #355
- feat(basemap): add day/night terminator and Tissot artists for 2-D axes (#358)
- Add cleopatra.basemap.solar: a CRS-free, matplotlib-only layer that  
  draws a day/night terminator and a Tissot indicatrix on a plain lon/lat  
  axes, the flat-map counterpart to TexturedGlobeGlyph's 3-D lighting.  

  - subsolar_point / terminator / night_polygon: NOAA/Meeus solar position,  
    the terminator small circle, and the filled night region as lon/lat  
    rings — split at the antimeridian (or closed along the dark pole) so a  
    flat map is never smeared with a whole-world band  
  - tissot_circles: geodesic circles of a fixed ground radius, in lon/lat  
  - add_nightshade / add_tissot: draw the geometry as a PolyCollection in  
    data coordinates, preserving axis limits; map via a transform callable  
    or the optional pyproj crs= shortcut (mutually exclusive), dropping  
    non-finite vertices a non-global projection produces  
  - share the small-circle geometry between terminator and tissot_circles  
  - docs/reference/solar.md with a runnable example and autodoc, wired  
    into the nav and index and cross-linked from the globe glyph page  
  - tests/test_solar.py: 100% line and branch coverage, plus doctests  

  No new required dependency; pyproj stays behind the [tiles] extra.  

  Closes #356
- feat(glyphs)!: let ArrayGlyph.facet draw into caller-supplied axes via FacetLayout (#359)
- Add an `axes=` target on `FacetLayout` so `facet` can render its panels
into a caller's existing `Figure`/`SubFigure`, a `GridSpec`/`SubplotSpec`
region, or a 2-D/flat/nested block of `Axes`, instead of always building
its own figure via `plt.subplots`. This makes the shared stack-wide
colour scale reachable for callers assembling their own layout.
- - Group the layout parameters (col, row, col_wrap, labels, figure_size,
  axes, extents) into a new frozen `FacetLayout` passed as facet's first
  argument, leaving facet's signature focused on per-panel render options
  (kind, colorbar, color, contour, cells, data_style, compose).
- Preserve the shared vmin/vmax on every path, return the root `Figure`,
  and keep `FacetGrid.axes` shaped `(nrows, ncols)` (a supplied block must
  reproduce the grid, so col_wrap is honoured).
- When axes are supplied, do not own the figure: skip tight_layout/close,
  hide only the empty slots inside the block, and on a mid-render failure
  remove only the subplots created on a host while leaving pre-existing
  caller axes untouched.
- Forward compose= to each panel's plot; reject a malformed axes= block
  with a clear error instead of recursing.
- BREAKING CHANGE: ArrayGlyph.facet no longer accepts col/row/col_wrap/labels/figure_size/axes/extents as loose keywords; pass a FacetLayout as the first argument, e.g. facet(FacetLayout(col="time", col_wrap=3), color=...).
Closes #357
- feat(styling): add an equalising colour scale + caller norm passthrough (#349)
- Add ColorScaling.equalize(), a continuous rank-equalising scale backed  
  by a matplotlib FuncNorm over the data's empirical CDF, so every  
  quantile of a skewed field gets an equal share of the colour ramp while  
  the surface stays continuous (unlike the discrete boundary scale).  
  Callers can also pass a pre-built matplotlib norm directly, so any norm  
  is reachable without a dedicated scale variant.  

  - new ColorScale.EQUALIZE and equalize(samples=512) factory; build_norm  
    gains a values= argument (a CDF needs the data itself, not just the  
    tick range), supplied lazily by a _scale_values() hook that ArrayGlyph  
    overrides to expose its finite cells  
  - equalize ranks within the resolved display window, so vmin/vmax and  
    robust clip the field before ranking; the bar gets quantile-placed,  
    plainly formatted ticks; and plateau / constant / all-non-finite  
    fields are handled or raise a clear, actionable error  
  - plot(color=my_norm) and plot(norm=my_norm) accept a matplotlib  
    Normalize; applying a ColorScaling clears a sticky caller norm, a  
    caller norm's ticks sit in its own space, and passing both a scale and  
    a raw norm in one call warns (the norm wins)  
  - honoured by the colormap glyphs (ArrayGlyph, MeshGlyph) that build  
    a norm  

  Closes #343
- fix(glyphs): default mp4 export to full colour range (#348)
- save_animation's FFmpeg export (mp4/mov/avi) inherited ffmpeg's  
  limited/broadcast colour range (16-235), which visibly washed out the  
  full-range (0-255) figures matplotlib produces. Encode full colour  
  range by default instead so exported video keeps the figure's contrast.  

  - Use the full-range yuvj* pixel format (yuv420p -> yuvj420p); the range  
    is carried by the format, so the RGB->YUV conversion maps to 0-255 on  
    every ffmpeg build, including the static binary imageio-ffmpeg bundles  
    (which honours a bare -color_range tag only as a label, not a remap)  
  - Keep the escape hatch: a caller-supplied -color_range in extra_args  
    leaves the pixel format as-is, so extra_args=["-color_range", "tv"]  
    restores the old limited/broadcast-range output  
  - Extract extra_args parsing into a helper to keep cognitive complexity  
    within bounds  
  - Add a real-encode regression that decodes the Y-plane with an identity  
    range map to read the stored luma faithfully across ffmpeg builds  
  - Document the new default and the opt-out in the animation reference  

  This changes the encoded bytes/metadata of the default FFmpeg export  
  (no Python API change); callers relying on limited range can opt out as  
  above.  

  Closes #344
- feat(glyphs): apply the advertised axis options and allow composition (#350)
- xlabel, ylabel, their font sizes, the tick label sizes and grid_alpha  
  were advertised by the option validator on every glyph and applied by  
  none of them. A shared helper now applies them, and only the ones the  
  caller actually passed -- applying the declared defaults would have  
  restyled every figure in the package.  
-   - add compose= to ArrayGlyph.plot/animate and VectorGlyph.plot, so a  
    glyph can draw over an existing axes instead of replacing it. Off by  
    default, where a render still replaces every glyph's artists on the  
    axes (issue #210); a composed render leaves the host's layers,  
    colorbar, title, ticks, canvas colour and projection frame alone and  
    draws no colorbar of its own unless asked  
  - track render-artist ownership per glyph, keyed by identity, with a  
    finalizer that drops a collected glyph's entry so a later glyph  
    handed the same address is not mistaken for it  
  - pad a multi-line title clear of top-spine tick labels: matplotlib  
    raises the title but anchors its first line, so every later line  
    hangs down into the labels  
  - add thin=n to VectorGlyph for quiver/barbs, which draw one arrow per  
    grid point -- unreadable and slow on a real grid  
  - document compose= and thin= in docs/reference/render-options.md  

  Closes #347, #346, #345

## 0.37.0 (2026-09-07)


- feat(glyphs): floor a log colour scale's vmin past near-zero outliers (#340)
- A LogNorm has no linear band, so a single near-zero pixel dragged the  
  whole log scale down: the colour bar spanned decades far below the  
  data's bulk and the map's real values collapsed into the top colours  
  (issue #339). The norm code only sees vmin/vmax, so the fix runs at  
  ArrayGlyph render time, where the data is in hand.

  - When vmin is unset on a log scale, floor it at the smallest positive  
    value that is not an extreme low outlier -- more than  
    LOG_OUTLIER_DECADES decades below the 2nd percentile of the positives.  
    A stray near-zero pixel is dropped; clean and genuinely-low data keep  
    their true minimum, and the true vmax is untouched.
  - Apply it per-render on both plot() and animate() without mutating the  
    glyph's persistent vmin, so reusing the glyph for a later linear or  
    sym_log render still auto-ranges from the true minimum.
  - Genuine negative data yields no floor, so the strictly-positive  
    guardrail still raises and steers to sym_log(); a lone zero is rescued.
  - An explicit vmin (constructor or call, remembered across sticky calls)  
    and an explicit ticks_spacing still win.
  - Scope: ArrayGlyph + ColorScaling.log() only; the floor targets a small  
    fraction of stray low pixels (documented on _log_safe_vmin).

  Closes #339
- feat(styling): auto-derive sym_log linthresh and linscale from the data range (#338)
- ColorScaling.sym_log() defaulted linthresh to a fixed 0.0001, so on
  wide-ranging data almost everything fell in the log region and the
  colour bar filled with near-zero sub-scale decade ticks (a [-24, 744]
  terrain bar came back with 14 ticks, 8 below the data's magnitude).
- - Derive linthresh from the range (1% of the peak magnitude) when the
    caller passes no threshold, so the log decades track the data's own
    scale; the same value drives the norm and the bar ticks.
- Pair a sensible linscale (matplotlib's 1.0) with the widened linear
  band when no scale is given, so the near-zero band stays legible and
  the in-band -1/0/1 labels no longer overprint.
- Flip the threshold/scale defaults 0.0001/0.001 -> None across the
  dataclass field, _SCALE_DEFAULTS, and the flat DEFAULT_OPTIONS, so
  the glyph path benefits too; an explicit threshold/scale still wins.
- Extract build_norm's SYM_LOGNORM and LOGNORM branches into the
  _sym_log_norm and _log_norm helpers to keep the dispatcher simple.
- Add norm-level tests (auto-derivation, explicit override, flat path,
  negative-only, O(1) straddle, in-band tick legibility).
- The default rendered image for sym_log without explicit knobs changes
  (the norm, not just the labels); callers passing threshold/scale are
  unaffected. The data-style norm='symlog' path and the plain-log scale
  are unchanged.
- Closes #337
- fix(styling): give sym_log and log colour bars scale-aware, labelled ticks (#336)
- Glyph.get_ticks() builds a linear tick ladder that never consults the
  colour scale, and the sym_log/log bars used matplotlib's LogFormatter,
  which blanks non-decade positions and drops the sign of negatives -- so
  a non-linear colour bar came back ~1 of 11 ticks labelled (#335).
- get_ticks() must stay linear (it supplies vmin/vmax via ticks[0]/[-1]),
  so fix it in ColorScaling.build_norm():
- - the sym_log/log branches place decade ticks with SymmetricalLogLocator
    / LogLocator over [vmin, vmax] (shared via _decades_in_range, falling
    back to the linear ladder when fewer than two decades land in range).
- they format with a plain, sign-correct FuncFormatter (f"{v + 0.0:g}",
  -0.0 -> "0") instead of LogFormatter, so a later cbar.set_ticks([...])
  is labelled without a paired set_ticklabels().
- linear, power, midpoint and boundary bars are unchanged.
- Also add a stripped demo notebook (examples/colorbar_ticks_335.ipynb).
  A follow-up (#337) tracks auto-deriving the sym_log linear threshold.
- Closes #335

## 0.36.1 (2026-09-07)


- fix(styling): give sym_log and log colour bars scale-aware, labelled ticks (#336)
- Glyph.get_ticks() builds a linear tick ladder that never consults the
colour scale, and the sym_log/log bars used matplotlib's LogFormatter,
which blanks non-decade positions and drops the sign of negatives -- so
a non-linear colour bar came back ~1 of 11 ticks labelled (#335).
- get_ticks() must stay linear (it supplies vmin/vmax via ticks[0]/[-1]),
so fix it in ColorScaling.build_norm():
- - the sym_log/log branches place decade ticks with SymmetricalLogLocator
  / LogLocator over [vmin, vmax] (shared via _decades_in_range, falling
  back to the linear ladder when fewer than two decades land in range).
- they format with a plain, sign-correct FuncFormatter (f"{v + 0.0:g}",
  -0.0 -> "0") instead of LogFormatter, so a later cbar.set_ticks([...])
  is labelled without a paired set_ticklabels().
- linear, power, midpoint and boundary bars are unchanged.
- Also add a stripped demo notebook (examples/colorbar_ticks_335.ipynb).
A follow-up (#337) tracks auto-deriving the sym_log linear threshold.
- Closes #335

## 0.36.0 (2026-09-06)


- feat(compositing): add reusable alpha "over" array primitive (#333)
- Add `cleopatra.glyphs.base.compositing.alpha_over`, a NumPy-only  
  Porter-Duff "over" operator, so the leaf render package owns the  
  alpha-compositing formula that higher layers otherwise re-derive  
  privately -- with the two fiddly edge cases handled in one place:  
  un-premultiplying the RGBA blend, and guarding the divide-by-zero  
  where the output alpha is zero.  

  - channel-last (H, W, C): an RGB background gives a 3-band result and  
    an RGBA background a 4-band one; this matches cleopatra's  
    matplotlib/PIL image layout rather than the issue's band-first  
    (C, H, W) sketch, and lets the watermark halo delegate directly  
    (band-first callers transpose at their own boundary)  
  - floating-point inputs keep their own width (a float32 pair yields a  
    float32 result, never upcast to float64); integer and boolean inputs  
    are promoted to float64  
  - replace the private watermark _alpha_over copy with the shared  
    primitive -- verified bit-for-bit identical, so the halo renders  
    unchanged -- and drop its forward-referencing TODO  
  - validate array shapes, naming the offending array in the error  

  Closes #306
- feat(globe): add area sampling and a face_colors accessor (#332)
- TexturedGlobeGlyph point-sampled one texture cell per mesh-face centre,  
  so a feature narrower than one face fell between the sample points and  
  vanished. Add an opt-in reduction and a way to inspect the result,  
  keeping the sample-once/rotate-per-frame contract (the reduction runs  
  once in _prepare).  

  - sampling="point"|"area": "point" (default) is unchanged, the cheap  
    per-centre lookup; "area" reduces the whole texture block each face  
    covers, alpha-aware -- a face's colour is the mean of the  
    non-transparent (alpha > 0) cells it spans (transparent if none), so  
    a small feature stays visible. RGB is an un-premultiplied mean, and  
    faces finer than one texture cell fall back to point sampling so a  
    coarse texture never gains gaps.  
  - face_colors: a read-only property returning the base per-face RGBA  
    the mesh is filled with (before per-frame lighting), so a caller can  
    check whether its data survived the sampling without a draw().  
  - expose the modes as SAMPLING_POINT / SAMPLING_AREA / SAMPLING_MODES.  

  Closes #325
- fix(glyphs): draw into a figure supplied without an axes (#331)
- Constructing a glyph with a figure but no axes left self.ax = None,
so the first plot()/animate() render crashed in
_clear_projection_frame ('NoneType' has no attribute
'_cleo_projection_frame'). ax-alone and fig+ax already worked.
- - ArrayGlyph.plot()/animate() now resolve the axes from a bound
  figure (its first axes, or a fresh add_subplot(111) if it has
  none) instead of leaving self.ax None; a later plot(ax=) override
  still wins and leaves no stray axes.
- Extend the same fig-only resolution to MeshGlyph.plot()/animate().
- Guard _clear_projection_frame(None) to a no-op backstop.
- Reset the figure-ownership flags in animate()'s branch so teardown
  never tightens or repaints a caller-owned figure, matching plot().
- ax-alone / fig+ax / neither behaviour is unchanged; no new
  dependencies.
- Closes #326
- feat(styling): add ColorScaling.log for a plain-logarithmic colour scale (#330)
- ColorScaling could express linear/power/sym-lognorm/boundary-norm/
midpoint but not a plain matplotlib LogNorm, even though the string-keyed
data-style path already built one. So a caller using the typed grouped
colour object could not ask for a log scale, and sym_log is not a
substitute (it is linear within +/-linthresh, so it renders
strictly-positive data's low end differently).
- - Add a LOGNORM member to ColorScale and a ColorScaling.log() variant
  constructor plus its build_norm branch, producing a LogNorm over the
  positive tick range.
- Extract a shared build_log_norm(vmin, vmax, *, context, remedy) helper
  and route both the data-style norm='log' path and ColorScaling.log()
  through it, so the two agree on the requirement -- a strictly-positive,
  ascending range -- and each error names its own remedy (norm='symlog'
  or ColorScaling.sym_log()).
- Widen a degenerate constant-positive range to [v, v+1] (matching the
  data-style path) so a uniform field renders; a non-positive range
  raises with its real bound.
- List the new scale in the in-source docstrings, the mesh/index/
  array-glyph docs, and the norm-dispatch diagram; add unit, end-to-end
  render, and round-trip tests.
- Closes #329
- fix(glyph): accept data_style at construction so the grouped options are reachable (#328)
- A loose `style=` / `hillshade=` keyword is rejected with "pass
data_style=DataStyle(...) instead", but no constructor accepted
`data_style`, so the message named a remedy that did not exist. This also
left MeshGlyph._construct_hillshade permanently False and its restore in
plot() inert.
- - accept `data_style` on Glyph.__init__, merged after the loose kwargs so
  the group wins on a collision, as in plot()
- refuse a group whose every key is unmodelled, naming the glyph and the
  options it lacks; an empty DataStyle() stays a no-op
- annotate the parameter DataStyle and raise TypeError for anything else
- document it on ArrayGlyph, MeshGlyph and KDEGlyph
- Also raise statement coverage from 98.9% to 99.96% and cut partial branches
from 42 to 4. Every new test is mutation-checked: the code it covers was
broken deliberately and the test confirmed to fail.
- Closes #327

## 0.35.0 (2026-08-29)


- feat(glyphs): expose TexturedGlobeGlyph's tilt transform for callers (#323)
- Expose the transform the glyph applies to place its sphere, so a caller can
align their own scene geometry with the rendered globe instead of
reimplementing the tilt.
- - Add rotation_matrix(spin=0.0) returning the (3, 3) body-to-world matrix
  R_tilt(x) @ R_z(spin) -- spin about the polar axis, then the fixed axial
  tilt about world x -- computable without a texture or a draw.
- Add transform(points, spin=0.0) applying that matrix to a (3,) point or an
  (N, 3) array of body-frame points (unit sphere, +z pole, equatorial plane
  z=0); non-1-D or scalar input raises ValueError.
- Route _spun_mesh through rotation_matrix and drop the redundant cached
  _tilt_matrix, so the exposed transform provably lands where the glyph's own
  mesh does.
- Keep the X-axis tilt default unchanged for every existing caller (the mesh
  still equals R_x(tilt) @ R_z(spin) @ base within floating-point rounding).
- Add tests (transform-equals-mesh, matrix orthogonality/freshness, shape and
  validation, output independence, pre-draw use) and a docs example.
- Closes #322

## 0.34.0 (2026-08-25)


- feat(glyphs): add directional lighting to TexturedGlobeGlyph (#320)
- Add a sun unit vector and an ambient floor so the globe can be lit from a
direction, shading a lambertian day/night terminator instead of reading as
evenly illuminated. sun=None (the default) renders byte-identical to 0.33.0.
- - Accept sun/ambient on __init__ and override per call on draw/animate
  (mirroring spin, via an inherit sentinel so sun=None can disable lighting
  for one call); sun is world-space (+z up/north, +x toward the viewer at
  spin=0), auto-normalized to unit length; ambient must be in [0, 1].
- Apply lighting per frame from the already-rotated vertices (one dot product
  over the mesh, whose unit-sphere positions are the surface normals), scaling
  a copy of the cached facecolors by
  ambient + (1 - ambient) * clip(dot(normal, sun), 0, 1). The facecolors cache
  is never mutated and the texture is never re-sampled, so the
  sample-once/rotate-per-frame contract holds and a fixed sun sweeps the
  terminator as the globe spins; alpha is preserved.
- Validate sun/ambient eagerly on both draw and animate; reject non-1-D or
  zero sun vectors and out-of-range ambient.
- Add lighting tests (byte-identical sun=None, terminator + ambient floor,
  lit fraction tracks spin, cache untouched, world-space sun under tilt,
  validation) and a reference-doc example.
- Closes #319

## 0.33.0 (2026-08-25)


- feat(animation): derive a GIF from an existing video and fix the clip palette (#317)
- The shared GIF palette was chosen by pixel population, so on a clip with a  
  large textured area the background claimed nearly the whole table and small  
  saturated marks collapsed to the nearest muddy neighbour. It is now chosen  
  for colour coverage over the set of colours the clip contains, collected at  
  full 8-bit precision, so a mark survives however few pixels it covers.  

  - Add gif_from_video, deriving a GIF from a video already on disk so the  
    frames are rendered once and every other format read back off that file  
  - Build the palette from a colour census rather than a spatial downsample,  
    which blended one-pixel marks away before the quantiser could see them  
  - Share build_clip_palette and quantize_to_palette between the rendered and  
    derived paths so both quantise identically  
  - Stream the video in two passes instead of buffering it, keeping the  
    decoded RGB frames from ever being resident together  
  - Warn when the source is chroma-subsampled, since that loss precedes the  
    palette and no quantiser can undo it  
  - Add quantize_method for clips better served by a population-weighted split  
  - Validate writer inputs, close the decoder, resolve ffmpeg the same way for  
    reading as for writing, and classify pixel formats by family  
  - Document the real memory cost: Pillow accumulates the quantised frames, so  
    peak stays proportional to the clip's length  
  - Record in SCOPE.md why re-encoding cleopatra's own animation output is in  
    scope, and what still is not  

  Closes #315, #308
- feat(styling): add stamp_mark figure watermark / brand-mark helper (#314)
- Stamp a logo/watermark image onto a matplotlib Figure with one call,
sized as a fraction of the figure so it stays proportional across the
dpis a figure is exported at (MP4 master, web copy, GIF).
- - Draw on a frameless inset axes in figure-fraction coordinates (the
  dpi-independent counterpart of Figure.figimage). `frac` sizes the
  mark's longer side, so it is never distorted and always fits, in any
  of the four corners; `margin` is a scalar or an (x, y) pair.
- Optionally composite a centred, gaussian-blurred halo behind the mark
  (alpha-over into a single axes) so it separates from a busy or dark
  canvas; `blur` is a fraction of the mark's unpadded width, and the
  axes is grown so the mark's own painted extent still equals `frac`.
- Accept a file path (via Pillow) or an in-memory RGB/RGBA array (uint8
  0-255 or float 0-1); reject out-of-contract inputs -- bad shape, a
  non-uint8 non-float dtype, a float outside [0, 1] or with NaN/inf, a
  zero-size image, or a margin that pushes the mark off-canvas -- with
  clear ValueErrors.
- No new dependency (Pillow is already a base dependency; no SciPy).
- Add a docs reference page and a SCOPE.md note that reading a
  presentation asset (a logo, not user data) is an allowed exception.
- Closes #312
- feat(glyphs): add TexturedGlobeGlyph for 3-D textured globes (#316)
- Add cleopatra's first 3-D glyph: wrap an equirectangular (lon/lat)  
  RGB(A) texture onto a tilted, spinnable sphere on a matplotlib Axes3D.  

  - Take an (H, W, 3)/(H, W, 4) equirectangular array (the north-up  
    layout of basemap.reference.relief()) and return (fig, Axes3D); a  
    standalone class like HistogramGlyph, not a Glyph subclass.  
  - draw(spin=...) rotates the globe about its fixed tilted polar axis by  
    rotating only the once-sampled mesh; animate() returns a FuncAnimation  
    of a full rotation.  
  - Normalize textures by dtype: integer by dtype max, float by their own  
    peak only when a channel exceeds 1 (RGB only, so alpha is preserved);  
    NaN and negative cells render black; unknown render options raise  
    ValueError.  
  - Add no dependency (mpl_toolkits.mplot3d ships with matplotlib);  
    default mesh 180x90, with the quadratic render cost documented.  
  - Add a full test suite (100% line + branch) and a reference doc page.  

  Closes #311
- feat(basemap): add world_texture() and mercator_to_equirectangular (#313)
- Port the two generic basemap helpers from the earthlens satellite
showcase notebook's inline basemap_texture into cleopatra.basemap.tiles.
- - mercator_to_equirectangular(mosaic, bounds, n_lon, n_lat): a
  pure-NumPy area-averaging resample of a Web Mercator (EPSG:3857) tile
  mosaic onto an equirectangular lon/lat grid via np.add.reduceat. It
  reads the mosaic's own 3857 bounds and sizes each cell's divisor from
  the actual reduceat block widths so the poles do not seam. Returns
  float32 in the input value scale; the output always spans the globe,
  clamping out-of-coverage edges. No network, Pillow, or pyproj needed.
- world_texture(provider, *, zoom, n_lon, n_lat, cache, ...): the XYZ
  analogue of reference.relief -- fetches the whole 2**zoom world tile
  grid (zoom capped at 6), stitches, reprojects, and returns an
  (n_lat, n_lon, 3) float32 texture in [0, 1]. Accepts a provider name
  or a resolved TileProvider. Caches the texture under
  Config.get_cache_dir() with a guarded read that rebuilds a corrupt
  file and an atomic mkstemp write. Requires the [tiles] extra.
- The earthlens-specific two-tone / ocean-land recolour stays in the
notebook.
- Closes #309, #310

## 0.32.0 (2026-08-17)


- perf(array_glyph): count domain cells without materialising a per-cell index list (#305)
- Replace `len(get_indices2(frame, [np.nan]))`, which built one Python tuple
per cell, with a pure-numpy, mask-aware reduction extracted into
`ArrayGlyph._count_domain_cells`.
- - fixes the MemoryError when building a 4-D `(n, h, w, 3)` RGB animation
  stack: the old `len(shape) == 3` frame pick passed the whole stack to
  `get_indices2` (~15 GB tuple list); the reduction is O(1) in Python
  objects and ~3000x faster on large frames
- count a stack on frame 0 and a single frame (2-D, or an `(h, w, 3)` RGB
  image from `rgb_bands`) whole, using `self.rgb` to disambiguate the two
  3-D shapes and fix a lone RGB image counting only its first row
- keep the mask term so `exclude_value`-masked cells stay excluded,
  byte-equivalent to the old `get_indices2` (a plain `~np.isnan` would
  over-count masked cells)
- add regression tests (4-D, 3-D multi-frame, zero-domain, masked 2-D and
  masked stack, single RGB image, integer dtype) and clarify the
  `num_domain_cells` docstring
- Closes #304
- fix(styling): drop pandas & numpy null sentinels in categorize (#303)
- categorize's null filter recognised only None and np.nan, so pandas'  
  pd.NA / pd.NaT (and, on some numpy builds, datetime64('NaT')) survived  
  and became their own colour category -- making categorisation depend on  
  the column dtype. Treat every null flavour uniformly so the category set  
  depends only on the distinct real values (the in-glyph categorical path  
  delegates to categorize and inherits the fix).  

  - Drop pd.NA / pd.NaT via pandas' scalar pd.isna, and datetime64('NaT')  
    via np.isnan or np.isnat.  
  - Keep pandas an undeclared soft dependency: import pd.isna lazily and  
    once (not per element), degrading to the numpy-only path (np.isnat for  
    datetime NaT) when pandas is absent -- no new runtime dependency.  
  - Short-circuit str/bytes and guard np.isnan / pd.isna against array-like  
    object-array elements (e.g. range) so odd contents are carried through  
    as non-null rather than crashing, matching base behaviour.  
  - Extract the check to a module-level _categorical_is_null helper to keep  
    categorize's cognitive complexity within bounds.  
  - Add tests (pd.NA/pd.NaT, no-pandas fallback, all-null error, mixed null  
    kinds, numpy datetime NaT incl. the forced np.isnat path, genuine  
    pandas nullable dtypes, array-like element) and refresh the categorize  
    / _is_null docstrings.  

  Closes #302

## 0.31.0 (2026-08-12)


- chore: repo housekeeping and docs refresh for the grouped-parameter API (#298)
- - untrack the maintainer-only tools/build_*.py scripts (kept on disk)
  and broaden the ignore rule to tools/*.py
- remove nbqa's leaked *_nbqa_ipynb.py temp files and ignore the pattern
- refresh the docs and README for the grouped render-parameter API: fix
  examples that used removed loose keywords, add a Render-options
  reference page, complete the migration guide, and fix a broken link
- rephrase historical change-log entries to drop vendored-source and
  library names
- Closes #299, #300
- refactor(glyphs)!: move render/prep logic onto the grouped parameter objects (#291)
- Cohere the grouped rendering/prep objects with the logic that consumes
their fields (the ColorScaling.build_norm / to_options model): the object
owns the transform, the glyph just calls it. Also groups ArrayGlyph's
loose RGB band-prep keywords into a new RgbBands object.
- - ColorBar owns to_options(), resolve(), reset_options(), and
  specifies_placement(); _resolve_colorbar just delegates
- PointOverlay.draw(), FrameLabel.resolve_location()/draw(), and
  PanelLabels.label_for()/panel_title()/validate() replace the inline
  plot/animate/facet logic; base Glyph._plot_point_values is removed
- add DataStyle.for_apply_style() and unify the hillshade "unset"
  sentinel, deleting three per-glyph duplicates
- add Glyph._snapshot_group_options() for the shared pre-merge
  option-snapshot (ArrayGlyph.plot and KDEGlyph.plot)
- group ArrayGlyph's rgb / surface_reflectance / cutoff / percentile
  constructor keywords into an RgbBands object owning validate() /
  prepare(); __init__ drops from 10 to 7 explicit params
- fix the RGB surface-reflectance cutoff to clip each band's data, not
  the integer band index
- add unit tests + doctest examples for the new methods; migrate the
  examples, the array_glyph notebook, and add a migration-guide entry
- BREAKING CHANGE: ArrayGlyph no longer accepts the loose rgb /
surface_reflectance / cutoff / percentile constructor keywords; pass
rgb_bands=RgbBands([r, g, b], surface_reflectance=..., cutoff=...,
percentile=...) instead. prepare_array() and scale_percentile() keep
their loose keyword signatures.
- Closes #292, #293, #294, #295, #296, #297

## 0.30.0 (2026-08-11)


- feat(styling)!: grouped render parameters and a large vendored preset-library expansion (#275)
- Complete the migration of ArrayGlyph/MeshGlyph plot/animate/facet from  
  flat keyword arguments to typed group objects, and substantially expand  
  the vendored preset library.  

  - Finish the grouped-parameter render API: data_style=DataStyle(...),  
    color=ColorScaling(...), contour=Contour(...), cells=CellValues(...),  
    classify=Classify(...); remove the legacy-keyword shims so a moved  
    keyword now raises with a pointer to its group object.  
  - Widen per-call styled-preset overrides (bands/alpha/alpha_range) onto  
    DataStyle: sticky across calls on a reused glyph, with correct opacity  
    mode-switch and clearing.  
  - Vendor ~200 presets across seven libraries: 39 perceptually-uniform  
    scientific colour maps, 11 radar/satellite tables, 3 hypsometric  
    terrain ramps, and the weather library grown to 112 (+28 CAMS  
    atmospheric-composition and operational fields).  
  - Add an optional [science-colors] extra for namespaced colour maps  
    (cmocean:thermal, ...) via the numpy-only cmap aggregator; no new  
    runtime dependency.  
  - Add gallery notebooks for the new preset sets, committed output-free.  
  - Treat vendored colour data as derived under neutral-source naming; keep  
    the maintainer download scripts local-only.  

  BREAKING CHANGE: the legacy flat render keywords on ArrayGlyph/MeshGlyph  
  plot/animate/facet are removed. Pass them through the group objects  
  (DataStyle, ColorScaling, Contour, CellValues, Classify) instead; a  
  removed keyword now raises with a pointer to its group.  
-   Closes #288, #289
- refactor(glyphs)!: group plot/animate parameters into typed objects (#287)
- Replace the loose **kwargs surface on every glyph's plot() / animate()  
  with a small set of discoverable, typed parameter objects, and remove the  
  backward-compatibility shims that kept the old loose keywords working.  

  - bundle the loose plot() / animate() keywords into grouped objects:  
    color=ColorScaling, contour=Contour, cells=CellValues,  
    classify=Classify, data_style=DataStyle, points=PointOverlay,  
    frame_label=FrameLabel, colorbar=ColorBar  
  - group facet's per-panel coordinate labels into PanelLabels and rename  
    facet's figsize to figure_size  
  - remove the legacy loose-kwarg shims; a removed keyword now raises with a  
    pointer to its group object  
  - rename text_colors to cell_value_text_colors and no_elem to  
    num_domain_cells  

  BREAKING CHANGE: the loose plot / animate styling keywords (point_color /  
  point_size / point_label_color / point_label_size / pid_color / pid_size,  
  label_location / label_color / text_loc, text_colors, col_coords /  
  row_coords, and facet's figsize) are removed and now raise; pass the  
  matching group object instead (PointOverlay, FrameLabel,  
  cell_value_text_colors, labels=PanelLabels, figure_size). ArrayGlyph.no_elem  
  is renamed to num_domain_cells, and a bare array for points must be wrapped  
  in a PointOverlay.  
-   Closes #281, #283, #285
- refactor(glyphs)!: group plot/animate parameters into typed objects (#274)
- Replace the flat ~30 keyword surface on every glyph's plot()/animate()
with a small set of discoverable, typed parameter objects, and remove
the backward-compatible shims that kept the old keywords working.
- - add ColorScaling owning norm/colorbar construction, with variants
  linear/power/sym_log/boundary/midpoint
- add Contour, CellValues, DataStyle, and Classify group objects in
  styling/params.py, each emitting only set fields via to_options()
- add PointOverlay and FrameLabel for point overlays and animation
  frame labels
- group facet parameters into PanelLabels; rename facet figsize to
  figure_size
- add base group-merge infrastructure (_merge_group_params,
  _reject_grouped_kwargs, _rollback_options_on_error): loose grouped
  kwargs raise with a pointer, failed styled plots roll back
- remove all deprecation shims; rename text_colors to
  cell_value_text_colors and no_elem to num_domain_cells
- reject conflicting style and data_style in templates.publication_map
- add a migration guide and wire it into the mkdocs nav
- BREAKING CHANGE: the flat styling keywords (color_scale, gamma, bounds,
midpoint, line_threshold, line_scale, levels, labels, display_cell_value,
num_size, background_color_threshold, style, hillshade, scheme, k,
point_color, point_size, point_label_color, point_label_size,
label_location, label_color, text_loc) are removed; pass the matching
group object instead. text_colors is renamed to cell_value_text_colors,
no_elem to num_domain_cells, and facet's figsize to figure_size. Passing
a bare array as points no longer works; wrap it in a PointOverlay.
- Closes #277, #278, #279, #280, #281, #282, #283, #284, #285
- feat(geo): add a relief backdrop to the dark reference map (#273)
- add_reference_map now draws a dimmed hypsometric relief backdrop beneath
the data when the resolved preset carries a "relief" entry -- present on
the dark map, absent on the chrome-only light map. The relief config accepts a
resolution string, an add_relief kwargs dict, or True (mirroring the
sibling _draw_basemap), and defaults crs to self.crs via _basemap_kwargs
so it warps to match non-EPSG:4326 data.
- The backdrop is skipped when the axes are not georeferenced, and an
environmental relief failure -- missing Pillow (the [tiles] extra), an
offline/uncached fetch, or a corrupt cache -- degrades with a warning
while the coastline/border chrome still draws, so the chrome never
hard-depends on the relief. A bad relief resolution in a custom preset
still raises loudly. The per-call resolution= knob affects only the
features, not the relief.
- Closes #216
- feat(config): add Config.get_cache_dir for the basemap cache directory (#272)
- Surface CLEOPATRA_CACHE_DIR — previously a bare os.environ read buried in
basemap/reference._cache_dir — as a single, discoverable Config method,
so it lives alongside set_matplotlib_backend where users look for
configuration.
- - resolve in order: a non-empty explicit path argument, then the
  CLEOPATRA_CACHE_DIR environment variable, then the default
  ~/.cleopatra/naturalearth; a leading ~ is expanded
- treat any value that is None, empty, or whitespace-only (for both the
  argument and the env var) as not provided, so get_cache_dir("") and
  get_cache_dir("   ") behave like get_cache_dir(); Path("") is Path(".")
  under pathlib and resolves to the current directory, as documented
- keep it a pure getter that only resolves the path; reference._cache_dir
  delegates to it and retains the create-on-use mkdir, so config stays the
  leaf owner of the setting and reference remains its sole consumer
- expand ~ in the env var, fixing a latent bug where CLEOPATRA_CACHE_DIR=
  ~/foo created a literal ./~/foo directory
- add unit tests (14 get_cache_dir scenarios, including the Path("") and
  whitespace edges), a reference delegation/creation test, and a hermetic
  doctest runner; document get_cache_dir on the config reference page
- Closes #253
- feat(array_glyph): accept colorbar=ColorBar on ArrayGlyph.facet (#271)
- Give ArrayGlyph.facet a colorbar: bool | ColorBar | None parameter
mirroring plot / animate, so the typed spec no longer falls into
**kwargs and raises a ValueError. The colorbar is resolved per panel
through sub.plot(colorbar=...), so the shared _apply_kwargs_and_colorbar
logic runs: the resolved spec wins over any loose cbar_* kwargs and sets
_style_wants_colorbar, letting a placement-bearing colour bar override a
preset swatch on the faceted path just as on plot / animate. facet also
calls _warn_deprecated_cbar_kwargs so loose cbar_* deprecate uniformly.
colorbar=None (default) preserves the prior per-panel behaviour.
- - feat: facet(colorbar=bool | ColorBar | None), routed via sub.plot
- fix: warn on loose cbar_* only after the col/row and structural
  validation, so a malformed call raises without a spurious warning
- refactor: collapse redundant multiple returns in is_notebook and the
  Colors hex/rgb validators into single boolean expressions
- docs: document the facet colorbar param, True's sticky-cbar reset, and
  that None keeps each panel's default colour legend (bar or swatch)
- test: TestFacetColorbar matrix (None/True/False/ColorBar/invalid,
  per-panel application, orientation, precedence, vmin/vmax sharing,
  preset-swatch override, single-emission deprecation, 4-D facets) plus
  is_notebook branch coverage
- Closes #256
- refactor!: reorganize the package into glyphs/styling/basemap subpackages (#254)
- Split the flat src/cleopatra/ module layout into three concern-based  
  subpackages so the ~25 modules are navigable, and rename the histogram  
  glyph for accuracy. Behavior is unchanged throughout -- only import  
  paths (and one class name) move; every function, method, argument, and  
  return value keeps its name and semantics. Verified behavior-preserving  
  via byte-identical ASTs and the full test suite (2157 passed).  

  - glyphs/ -- chart-type building blocks, grouped by data model:  
    base/ (Glyph, animation, hillshade), gridded/ (array, mesh, vector),  
    primitives/ (scatter, line, polygon, flow), stats/ (histogram, kde)  
  - styling/ -- colour/legend/presentation layer (styles, colors,  
    colorbar, palettes, perceptual) plus the data/ preset assets  
  - basemap/ -- networked basemap/CRS helpers (geo, tiles, reference,  
    projection)  
  - config and templates stay at the top level  
  - rename statistical_glyph -> glyphs/stats/histogram_glyph and the class  
    StatisticalGlyph -> HistogramGlyph (it only draws histogram-family  
    plots)  
  - rewrite every internal import and all docs, notebooks, and tools to  
    the new paths; the package root still re-exports nothing  
  - strip ~1300 redundant/rationale comment lines and simplify glyphs/base  
    (single-return helpers, hoisted Pillow import); promote pillow to a  
    core dependency  
  - add docs/migration.md with the full old->new import map and an  
    automated-migration script for downstream packages  

  BREAKING CHANGE: all submodule import paths change, e.g.  
  `from cleopatra.array_glyph import ArrayGlyph` is now  
  `from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph`, and  
  `cleopatra.statistical_glyph.StatisticalGlyph` is now  
  `cleopatra.glyphs.stats.histogram_glyph.HistogramGlyph`. See  
  docs/migration.md for the complete mapping and a migration script.  

  Closes #268, #269, #270
- feat(styles): unified preset schema, science colormaps, glow, projection, rendering polish (#246)
- Land the outstanding style & preset workstreams, the preset schema  
  restructure, and the rendering polish surfaced in review.  

  - Unify all 111 presets onto one canonical on-disk schema with a single  
    loader; the in-memory DATA_STYLES is byte-for-byte unchanged.  
  - Add a namespaced scientific-colormap resolver (cmocean: and other collections)  
    behind the optional [science-colors] extra.  
  - Add a native line-glow primitive and glow= on LineGlyph/FlowGlyph.  
  - Add projection= (globe/flat) on ArrayGlyph and MeshGlyph, styled-globe  
    composition, scientific terrain and NCL/MeteoSwiss colour tables, and fix  
    the topography hinge mis-registration.  
  - Add a units layer (convert_units), a shortName->style lookup, a NEXRAD  
    radar preset, THIRD_PARTY_NOTICES, and the publication_map composer.  
  - Tighten auto-sized figures to their content, add a preset background  
    canvas with value-linked opacity, and create+seed the axes on demand  
    so basemap layers work before plot/animate.  
  - Rewrite the preset example notebooks to the glyph builder flow.  

  Closes #247, #248, #249, #250, #251, #252, #257, #258, #259, #260, #261, #262, #263, #264, #265, #266, #267

## 0.29.0 (2026-08-03)


- feat(glyphs): accept colorbar=ColorBar on every glyph, plus label_location validation and colorbar=True reset (#244)
- Follow-ups to the ColorBar spec (#234/#235) that make it work package-wide  
  and harden two edges.  

  - Move ColorBar, _resolve_colorbar, _swatch_text_default,  
    _warn_deprecated_cbar_kwargs, and _DEPRECATED_CBAR_KWARGS into a lean,  
    glyph-independent cleopatra.colorbar module, re-exported from array_glyph  
    for back-compat.  
  - Wire a colorbar: bool | ColorBar | None parameter into MeshGlyph (plot and  
    animate), FlowGlyph, KDEGlyph, ScatterGlyph, PolygonGlyph, and VectorGlyph;  
    each merges the resolved spec into its options and deprecates the loose  
    cbar_* kwargs. Non-breaking: existing add_colorbar params and MeshGlyph's  
    colorbar bool toggle keep working, and the merged spec is sticky like  
    ArrayGlyph (colorbar=True resets, False suppresses).  
  - Reject an orientation-incompatible label_location up front (and at render,  
    against the resolved orientation, for the unpinned case) instead of crashing  
    in matplotlib; drop the invalid baseline/center_baseline label positions.  
  - Make colorbar=True reset the whole caption/sizing cbar_* family to defaults  
    on a reused glyph, and honour a ColorBar(ticks_spacing=...) spec on  
    MeshGlyph rather than auto-overwriting it.  

  Closes #239, #241, #242

## 0.28.0 (2026-08-02)


- feat(array_glyph): add ColorBar.orientation and deprecate the loose cbar_orientation kwarg (#240)
- Give ColorBar a typed orientation field so the colorbar orientation can be
set through colorbar=ColorBar(...) instead of the loose cbar_orientation
kwarg, and resolve the silent-override footgun behind #235.
- - Map ColorBar.orientation onto cbar_orientation only when set; deprecate
  the loose cbar_orientation kwarg (it still works but warns).
- Warn at construction when an explicit orientation disagrees with a set
  location (location wins at render); validate orientation up front and at
  render so a typo raises an actionable error, not an opaque matplotlib one.
- Fix a crash: a horizontal inset colorbar with no location now derives its
  inset edge from the resolved orientation instead of the vertical layout.
- Reset a sticky orientation on colorbar=True, and draw a real colorbar for
  an orientation-only spec over a style preset instead of dropping it.
- Migrate the docstrings, numpydoc blocks, a plot example, and the tutorial
  notebook to the typed form, and extract the shared plot/animate
  kwargs+colorbar setup to remove duplication.
- Closes #235
- feat(array_glyph): complete the ColorBar spec with caption and sizing fields (#237)
- Add six caption/sizing fields to ColorBar (label, length, label_size,
label_rotation, label_location, ticks_spacing) and map them through
_resolve_colorbar onto the internal cbar_* keys, but only when set, so a
loose cbar_* value survives during the transition.
- - Wire cbar_label_rotation into the colorbar label and honour
  ColorBar.length for inside (inset) colorbars; both were silent no-ops.
- Stop the auto-computed tick spacing from clobbering a
  ColorBar(ticks_spacing=...) value in plot() and animate().
- Deprecate the loose cbar_* and ticks_spacing kwargs in favour of
  colorbar=ColorBar(...) via a DeprecationWarning; they still take
  effect during the deprecation window.
- Migrate the plot/animate docstrings, the ArrayGlyph tutorial
  notebooks, and the tests to the typed spec; add render-level tests.
- Use numpy.random.Generator in the migrated notebook example
  (SonarCloud S6711).
- Closes #234
- refactor(tiles): replace the mercantile dependency with built-in tile math (#236)
- - Add a Tile NamedTuple plus _tiles_for_bbox()/_tile_xy_bounds()/  
    _lonlat_to_tile_xy(), a direct port of mercantile's tile(),  
    tiles(), and xy_bounds() (the only three things cleopatra.tiles  
    used from it), verified formula-for-formula against mercantile's  
    own installed source.  
  - Drop mercantile from the [tiles] extra, uv.lock, and docs/README;  
    update tests/test_tiles.py to mock the new internal function  
    instead of patching the mercantile module.  
  - Clamp both latitude bounds symmetrically (north was capped but  
    south only floored, and vice versa) and nudge sin(lat) away from  
    the exact +/-90 singularity, closing a crash on any bbox whose  
    north or south sits within ~1e-7 degrees of a pole.  
  - Split an antimeridian-crossing bbox (west > east) into its two  
    dateline-side sub-boxes instead of raising, matching  
    mercantile.tiles()'s own behavior -- needed because reprojecting a  
    near-global Web Mercator extent to EPSG:4326 wraps longitude at  
    the +/-180 seam, so this is a real, reachable input through  
    add_tiles(), not just a hand-crafted edge case.  
  - Add 30+ direct unit tests for the tile-math functions and Tile's  
    NamedTuple behavior, with expected values cross-checked against  
    the real mercantile package, plus an end-to-end add_tiles() test  
    exercising the reprojection-driven antimeridian wraparound.  
  - Fix a tautological-looking test assertion (same expression on  
    both sides of ==) flagged by SonarCloud.  

  No public API changes; add_tiles/fetch_tiles/stitch_tiles/get_provider  
  keep their existing signatures and behavior.  
  Closes #238
- ci(docs): resolve release tag for workflow_run-triggered mkdocs deploys (#233)
- deploy-release hardcoded trigger: 'release' but never supplied a
release-tag, so mkdocs-deploy could only resolve the version from
github.event.release.tag_name -- populated only on a real release
event. This job normally runs via workflow_run instead, so that
payload is absent and the deploy fails outright, as it did for the
0.27.0 release.
- - Check out the branch the release actually ran on
  (workflow_run.head_branch) instead of the default trigger ref
- Extract the version from the just-bumped pyproject.toml as a
  fallback source for the release tag
- Pass release-tag with a fallback: release event payload first,
  extracted version otherwise
- Guard the workflow_run branch of the job condition against forks
- Mirrors the existing working implementation in pyramids.
- ci(docs): resolve the release tag for workflow_run-triggered deploys
- deploy-release hardcoded trigger: 'release' but never supplied a
release-tag, so mkdocs-deploy could only resolve the version from
github.event.release.tag_name -- which is only populated on a real
release event. Since this job is normally reached via workflow_run
(github-release completing), that payload is absent and the job
fails outright, as it did for the 0.27.0 release.
- Mirror the fix already used in pyramids: check out the branch the
release actually ran on instead of defaulting to the trigger ref,
extract the version straight from the just-bumped pyproject.toml,
and fall back to it whenever the release event payload isn't
available. Also guard the workflow_run branch of the job condition
against forks, matching pyramids.

## 0.27.0 (2026-08-01)


- ci: pin workflow action versions and tighten CI concurrency (#231)
- Harden the GitHub Actions workflows by resolving every action
reference to an explicit, verified version instead of a moving
target, and stop wasted CI time on superseded pull request pushes.
- - Bump actions/checkout (v5 -> v7.0.1) and codecov/codecov-action
  (v5 -> v7.0.0), both two majors behind
- Pin every serapeum-org/github-actions composite action to a
  specific released version instead of the floating v1 major tag
- Replace every tag reference with the full commit SHA it resolves
  to, keeping the version as a trailing comment
- Fix mkdocs-deploy using an unpinned @main ref in two of its three
  jobs while the third used a pinned tag
- Pin the uv version installed in tests.yml and github-release.yml
  to 0.12.1 to match the local dev environment
- Group tests.yml by PR number with cancel-in-progress so a new
  push cancels its own stale run, while push events to main are
  grouped by commit SHA so they always run to completion
- feat!: add a perceptual palette system and richer plotting controls (#220)
- - perceptual: a numpy-only sRGB<->CIELAB toolkit -- interp_perceptual /
  perceptual_colormap (exact endpoints preserved), make_diverging
  (two lightness-balanced Lab arms), make_categorical (the glasbey
  max-min method) and a perceptual_uniformity diagnostic
- palettes: one Palette record + PaletteKind registry with a
  kind-driven default_norm and preview_palettes(); the haze / CAMS-AOD
  / flame families now build in CIELAB and register at import
- colors: cmocean ocean & weather data-style presets, continuous
  ramps re-interpolated in CIELAB, and a defaults < preset < explicit
  style precedence
- array_glyph/glyph: a ColorBar spec (location / inside / box /
  label_color / tick_color) replacing the separate cbar_* kwargs, a
  FrameLabel with its own size, and a full_bleed chrome-free layout
- geo: a basemap= parameter with typed Basemap / Feature specs,
  CRS-aware relief warping, and an opt-in mis-georeference check
- animation: one shared GIF palette across frames with pure black and
  white reserved, so date labels and colorbar ticks stay crisp
- tooling: a ruff / mypy / bandit lint stack, http(s)-only urlopen and
  a path-traversal guard in the asset builders, and NumPy-only example
  notebooks
- Closes #218, #219, #225, #226, #227, #228, #229, #230
Refs #216
BREAKING CHANGE: the weather/ocean data-style preset keys were renamed
from GRIB shortNames to descriptive names; update any code that looks
up presets by the old keys.
- refactor(data)!: restructure the weather/ocean preset system and rename its keys (#217)
- - Merge the Magics and reference preset libraries into one
  weather_presets.json with a single loader, and rename every weather
  preset key from a raw GRIB shortName to a descriptive slug (e.g.
  2t -> temperature_2m).
- Drop dead per-vendor metadata (_meta, source_style,
  continuous_colormap) never read by any loader, and fix a silent bug
  where colors.py pointed at the pre-rename ocean presets file.
- Migrate lint/type tooling to Ruff, add a mypy hook, and fix the 194
  pre-existing type errors it surfaced.
- Close bandit and SonarCloud security findings (restrict urlopen to
  http(s), guard build-script output paths against path traversal,
  parse URL schemes properly) without suppressing any of them.
- Serialize the mkdocs deploy-pr/deploy-main jobs to stop them racing
  gh-pages pushes.
- BREAKING CHANGE: DATA_STYLES weather presets are keyed by descriptive
names now, not GRIB shortNames (e.g. "temperature_2m" instead of "2t").
Closes #221, #222, #223, #224
- feat(reference): make add_relief honor the axis CRS (#214)
- add_relief now respects the CRS of the data on the axis, so the relief
lines up under the plot instead of being stretched or misprojected.
- - Crop a lon/lat extent that lies within the global bounds out of the
  relief array and draw it at that box, instead of stretching the whole
  globe into it (the issue #177 footgun). extent=None and out-of-bounds
  extents keep the previous whole-image placement.
- Add a keyword-only crs= parameter. A None or EPSG:4326 axis runs the
  lon/lat path unchanged, with no pyproj import; any other CRS warps the
  global relief into the axis CRS -- an output grid over the axis view is
  inverse-transformed to lon/lat via pyproj, sampled per pixel, and cells
  outside the CRS domain are left transparent.
- GeoMixin.add_relief defaults crs to self.crs (via _basemap_kwargs),
  matching add_features and add_tiles; an explicit crs= still wins and an
  unset self.crs preserves the prior behaviour.
- No new dependencies (pyproj already ships in the [tiles] extra) and no
  GDAL.
- Closes #177

## 0.26.1 (2026-07-18)


- fix(glyphs): remove orphaned render artists on repeated plot()/animate() calls (#211)
- - Track each Axes' prior render artists via a shared marker so a second  
    plot()/animate() call — same glyph instance, or a different glyph  
    sharing the Axes via `ax=`/`fig=` — removes them instead of leaving  
    them attached and undriven.  
  - Extend cleanup to ArrayGlyph, MeshGlyph, StatisticalGlyph, and  
    VectorGlyph: colorbars, frame-label text, point/cell-value overlays,  
    and streamplot arrowheads (never actually attached via the returned  
    collection, so removed by diffing ax.patches instead).  
  - Defer cleanup until after each call's own input validation succeeds,  
    so a failed call (e.g. an invalid color_scale, or a mismatched color  
    list) no longer destroys a valid prior render before propagating its  
    exception.  
  - Tolerate an artist already partially removed by ax.clear() or a  
    prior apply_style() call instead of crashing on the second removal  
    attempt.  
  - Add direct unit tests for the shared cleanup helpers and regression  
    tests covering same-instance repeats, cross-glyph shared axes, and  
    validation-failure paths across all four glyph classes.  

  Closes #210

## 0.26.0 (2026-07-16)


- refactor(array_glyph)!: clean up plot()/animate()'s kwarg API (#207)
- - Rename pid_color/pid_size to point_label_color/point_label_size,  
    animate()'s text_colors to cell_value_text_colors, and text_loc to  
    label_location  
  - Bundle the five point-overlay parameters into a new PointOverlay  
    class and animate()'s two frame-label parameters into a new  
    FrameLabel class  
  - Type the remaining **kwargs on both methods via TypedDict + Unpack  
    (PEP 692), inert at runtime  
  - Keep every removed name/shape working via **kwargs behind a  
    DeprecationWarning, resolved before the strict kwargs validation  
  - Fix bugs found during two rounds of adversarial review: a silent  
    positional-arg drop, wrong warning stacklevels, a both-given  
    conflict false-negative, a missing precision field, and a crash on  
    deprecated point kwargs passed without points  
  - Update the example notebooks to the new PointOverlay/FrameLabel API  

  BREAKING CHANGE: point_color, point_size, pid_color, pid_size, and  
  animate()'s label_color are no longer explicit parameters. Keyword  
  calls still work via a deprecated alias with a warning; positional  
  calls to these slots now bind to the wrong parameter or raise  
  TypeError.  
  Closes #208
- feat(styles,glyphs): distinct-value categorical colouring for PolygonGlyph/ScatterGlyph (#206)
- Add styles.categorize(values, cmap="tab10") -> (categories, colors), the  
  distinct-value counterpart to classify(): one colour per unique value,  
  sorted when sortable, cycling past the cmap's size, nulls dropped.  

  Wire a "categorical" scheme into the shared Glyph scalar-mapping  
  pipeline: _prepare_categorical_mapping builds a ListedColormap +  
  BoundaryNorm over per-element integer class codes, and  
  create_categorical_legend draws a disjoint_legend in place of a  
  colorbar. PolygonGlyph and ScatterGlyph opt in via  
  _SUPPORTS_CATEGORICAL_SCHEME; VectorGlyph/FlowGlyph still accept scheme  
  for continuous classification but reject "categorical" with a clear  
  error.  

  - Validate the full values shape (not just its first dimension) in  
    PolygonGlyph, closing a silent colour-array mis-sizing bug  
  - Reset cbar/category_legend unconditionally on every plot() call so a  
    scheme-switching re-plot never leaves a stale reference  
  - Fall back to a qualitative cmap when the caller left cmap at the  
    glyph's own continuous default, matched by resolved name so a  
    Colormap object is caught the same as the equivalent string  
  - Re-attach the categorical legend via ax.add_artist() before drawing  
    ScatterGlyph's size legend, since Axes.legend() is single-slot per  
    axes and would otherwise silently evict it  
  - Add category_legend_kwargs (mirroring size_legend_kwargs) to  
    reposition/restyle the disjoint legend  
  - categorize() raises the documented TypeError for non-hashable  
    entries and documents the int/bool/float dedup collision  

  Closes #204

## 0.25.0 (2026-07-12)


- feat(glyphs): public apply_style() to (re)apply a data-style preset on an existing glyph (#203)
- Add a discoverable way to (re)apply a DATA_STYLES preset on a glyph  
  instance that already exists, so a caller holding a rendered glyph can  
  restyle it by name without rebuilding it.  

  - Add apply_style(name, **kwargs) and a style read-back property to  
    ArrayGlyph, MeshGlyph, and KDEGlyph. apply_style re-renders the glyph  
    in place on its own axes (or a fresh figure if never plotted or the  
    figure was closed) and forwards extra kwargs (hillshade, ...) to plot.  
  - Unify style persistence across the three glyphs: an applied style is  
    sticky (survives a plain plot()) and clearable (plot(style=None)).  
    MeshGlyph tracks the current style and restores it after its options  
    reset; KDEGlyph uses a typed _Unset sentinel so style=None can clear.  
  - Validate a preset name before persisting or clearing, and roll back on  
    a bad/categorical name, so a typo can't wipe the render or brick the  
    glyph for later plain plots.  
  - Add a shared Glyph._reset_axes_for_restyle helper (root-figure aware,  
    reuses an existing axes) and copy MeshGlyph's cached data (preserving a  
    masked array's mask). Honour a construction-time MeshGlyph style too.  
  - Document the option and add an apply_style example to the ArrayGlyph,  
    MeshGlyph, and KDEGlyph notebooks.  

  Closes #202

## 0.24.0 (2026-07-12)


- feat(glyphs): add a data-style preset option across the surface glyphs (#200)
- Add a `style` option that renders a named cleopatra DATA_STYLES preset  
  (colormap, norm, transparent nodata, value-linked opacity, and a  
  categorical legend) so a field can be visualised by name rather than by  
  hand-built colour settings.  

  - ArrayGlyph: plot() delegates to apply_data_style; animate() reproduces  
    the preset per frame for both continuous and categorical presets. It  
    supports curvilinear coords, composes with hillshade (via the new  
    hillshade.shade_rgb), and presents a swatch / discrete legend  
    consistently across plot and animate. Unknown or multi-layer names,  
    RGB arrays, and overlay kwargs are guarded with clear errors or  
    warnings; integer-masked rasters are handled.  
  - MeshGlyph: continuous presets override the tripcolor/tricontour  
    cmap+norm (composing with node-elevation hillshade); categorical  
    presets draw a discrete legend and mask out-of-range codes.  
  - KDEGlyph: continuous presets colour the density; a categorical preset  
    raises a clear error.  
  - Add hillshade.shade_rgb (light an already-coloured image) and promote  
    colors.resolve_style_norm, alpha_rgba, category_boundaries, and  
    resolve_single_layer_style to public API (private aliases kept).  
  - Document the option in the glyph docstrings and add a style section to  
    the ArrayGlyph example notebook.  

  Closes #199
- feat(colors,glyphs): add reusable hillshade, style-preset libraries, and flow-raster palettes (#195)
- - Add a reusable cleopatra.hillshade module (shade_grid, shade_faces,  
    resolve_hillshade) and wire relief shading into ArrayGlyph, MeshGlyph,  
    and KDEGlyph via a hillshade option at construction and plot() time.  
  - Extend the DATA_STYLES preset system with vendored Magics (69)  
    and cmocean (15) libraries, CAMS AOD colormaps, and log, symlog,  
    diverging, and categorical norm handling in apply_data_style.  
  - Add flow_direction_d8 and flow_accumulation presets and a  
    draw_order="width" stream-order mode for FlowGlyph.  
  - Bundle the vendored preset JSON assets with upstream NOTICE/LICENSE  
    text, regenerated by tools/build_magics_presets.py and  
    tools/build_ocean_presets.py.  
  - Give swatch_legend a norm parameter so log/symlog legends sample the  
    gradient honestly.  
  - Cover the new behaviour with tests (incl. tests/test_hillshade.py) and  
    document it in the example notebooks and the mkdocs nav.  

  Closes #198
- fix(polygon_glyph): render visible outlines in outline_only mode (#196)
- PolygonGlyph.plot(outline_only=True) drew nothing under default  
  options: the "none" borderless-fill edgecolor was passed straight to  
  the outline PolyCollection, leaving an unfilled polygon with a  
  transparent edge. Substitute a new OUTLINE_EDGECOLOR ("black") when  
  edgecolor is left at its "none" default; an explicit edgecolor is  
  still honoured and the filled choropleth branch keeps its borderless  
  default. Add regression tests for the fallback, the no-values path, an  
  explicit colour, and the still-borderless filled branch.  

  Also refresh the documentation to the 0.23.0 API and fix stale or  
  incorrect content found in a full docs audit:  

  - document the geo/GeoMixin basemap methods, the reference module, the  
    haze data-styles in colors, and the orthographic globe presets in  
    projection across the README, docs/index.md, and reference pages  
  - add swatch_legend and apply_blank_canvas (styles), and WebP / to_mp4  
    / quality kwargs / bundled ffmpeg (animation), correcting the  
    projection "single stateless helper" and "no PROJ dependency" claims  
  - correct the bar() docs (bar takes a single 1D series, not one series  
    per column) in the reference page and the LineGlyph docstring  
  - note the [tiles] extra also powers reference and the projection  
    presets; fix the ArrayGlyph render kinds and netCDF4 note in the mesh  
    guide; add per-glyph example figures to the README  
  - clean up mkdocs.yml (duplicate features/extensions, stray theme keys,  
    unused table-reader/tags plugins) and un-orphan the glyph-architecture  
    diagram, wiring it into the nav  
  - fix the CODE_OF_CONDUCT project name and empty contact fields, and  
    align CONTRIBUTING with the commitizen workflow  

  Closes #197

## 0.23.0 (2026-07-09)


- feat(colors,projection): add composable haze-style data and globe projection presets (#192)
- - Add HAZE_COLORMAPS, DATA_STYLES["haze"], and apply_data_style() for  
    value-modulated-alpha colour layers with decoupled alpha/colour  
    ranges (a glowing "flame" rim effect) plus swatch legends.  
  - Add alpha_scaled_image()/alpha_scaled_mesh() low-level rendering  
    primitives that apply_data_style is built on.  
  - Add PROJECTION_STYLES and apply_projection_style() to reproject  
    gridded data onto an orthographic globe or leave it flat behind one  
    call, backed by orthographic_grid(), orthographic_grid_edges(),  
    orthographic_points(), orthographic_boundary(), and  
    orthographic_graticule().  
  - Add apply_blank_canvas() and swatch_legend() to cleopatra.styles.  
  - Add add_point_labels() to cleopatra.geo for plain dot-and-text  
    point/city labels, reprojectable onto a globe via  
    orthographic_points().  
  - Add a tutorial notebook demonstrating every primitive independently  
    and composed, including an animated multi-day globe view.  
  - Cover every new primitive with tests, guarding the pyproj-backed  
    globe helpers with pytest.importorskip so the suite still passes  
    without the [tiles] extra installed.  

  Closes #193
- fix: stop animate() label clipping and execute docs notebooks in CI (#190)
- - Wire notebook execution into all three mkdocs-deploy jobs
  (deploy-pr/main/release) so docs/notebooks/** render fresh, real
  output during the build instead of whatever was last committed by
  hand.
- Add an nbstripout pre-commit hook so notebooks never carry baked-in
  outputs in git history again.
- Fix ArrayGlyph.animate()'s default text_loc: it clipped the frame
  label under the array's inverted Y-axis for any shape. The default
  now anchors via axes-fraction coordinates with top alignment; an
  explicit text_loc keeps the prior data-coordinate behavior
  unchanged.
- Add a keyword-only label_color parameter to animate() for the frame
  label's color.
- Retry transient network failures in reference._download with
  exponential backoff, so the two live-data example notebooks no
  longer hard-fail the docs build on a flaky fetch.
- Reformat most of src/cleopatra/*.py and tests/*.py (line-wrap and
  isort); no behavior change.
- Closes #191

## 0.22.0 (2026-07-07)


- feat(animation): add save_animation quality controls, WebP, and bundled ffmpeg (#188)
- Rework save_animation (and the Glyph.save_animation wrapper) from a  
  minimal two-line writer into a configurable, robust exporter, resolving  
  the rough edges surfaced in issue #185.  

  - Replace the declared-but-unused ffmpeg-python dependency with  
    imageio-ffmpeg, and fall back to its bundled static binary when no  
    system ffmpeg is on PATH, so MP4/MOV/AVI export works out of the box.  
  - Auto-pad odd frame dimensions (-vf pad) so libx264 no longer crashes  
    on odd-sized figures, and set pix_fmt=yuv420p for universal playback.  
  - Add keyword-only crf, bitrate, codec, preset, pix_fmt, dpi, optimize,  
    loop, and extra_args controls, with crf and bitrate mutually  
    exclusive and a caller -vf/-pix_fmt merged into the built arguments.  
  - Drop the hardcoded bitrate=1800 default in favour of libx264's  
    constant-quality default; existing 3-arg calls stay valid but encode  
    smaller, better files.  
  - Add animated WebP output and optimise/loop-configurable GIF output  
    via an _OptimizedPillowWriter subclass.  
  - Add to_bytes and to_mp4 in-memory render helpers alongside the  
    existing to_gif/embed_gif; to_gif now delegates to to_bytes.  
  - Forward the new controls through Glyph.save_animation so ArrayGlyph  
    and MeshGlyph inherit them.  

  Closes #185
- feat(geo): add a reference-map style preset for georeferenced glyphs (#187)
- Add GeoMixin.add_reference_map(style=...) so the ~15-line weather-centre  
  map recipe (grey Natural Earth coastline + borders, a dashed lon/lat  
  graticule, degree labels, a subtle frame) is a single call on top of a  
  plotted, georeferenced glyph.  

  - Light-background and dark-field reference-map presets (lighter greys so  
    coastlines stay visible over a dark field), plus style="auto" that  
    picks between them from the displayed luminance (im.to_rgba through the  
    colormap/norm; only opaque cells count, so light no-data fields are not  
    misread as dark; the target axes' image is preferred over self.im).  
  - extent=[xmin, ymin, xmax, ymax] (the ArrayGlyph order) georeferences  
    the image and axis limits, handling the pixel-coordinate RGB/animate  
    case; a warning fires when the glyph has no geographic extent.  
  - Degree formatters label the +/-180 antimeridian as "180"; _nice_step  
    covers sub-degree to 90-degree spacing; graticule_step is validated as  
    positive and finite; extent length is validated with a clear message.  
  - available_map_styles() and the REFERENCE_MAP_STYLES table expose and  
    allow copying the presets; the geographic knowledge (deriving extent  
    from a dataset geotransform) stays upstream.  

  Add a runnable docs notebook (docs/notebooks/array_glyph/reference_map)  
  wired into the mkdocs nav, and TestAddReferenceMap plus a non-mocked  
  integration test (geo.py coverage 98%).  

  Closes #184
- fix(tiles): align web-tile basemap for non-EPSG:3857 data (#186)
- For a non-EPSG:3857 axis, add_tiles stretched the stitched Mercator
mosaic onto the data bounds, discarding the mosaic's tile-snapped (larger)
coverage and offsetting the basemap by up to hundreds of km at coarse
zoom (e.g. a curvilinear ROMS field over the Gulf of Mexico).
- - Place the mosaic at its own geographic footprint: reproject its
  Web-Mercator bounds (extent_3857) into the target CRS with edge
  densification and use that as the imshow extent, keeping set_xlim/ylim
  at the data bounds. If a coarse mosaic overflows a limited-domain CRS
  (e.g. a whole-world mosaic into a UTM zone or a singular projection),
  the reprojection is caught and the basemap falls back to the data
  bounds with a warning, so a figure is still produced.
- Add an auto_zoom floor via a new min_tiles_across parameter (default 2,
  also exposed and validated on add_tiles): pick the smallest zoom at
  which the larger extent spans at least that many tiles, so a mid-range
  region is no longer rendered from one or two coarse tiles (global
  z0->z1, Berlin z10->z11, Gulf z6->z7). min_tiles_across=1 restores the
  old heuristic and MAX_TILES still caps the tile count.
- Update the module and reference-doc notes; add tests for the
  reprojected/enveloping extent, the overflow fallback, and the
  auto_zoom floor and its validation.
- The auto_zoom floor applies to every zoom="auto" call (all CRS, including
EPSG:3857), so the default basemap fetches a slightly higher zoom and a
few more tiles (bounded by MAX_TILES); a residual Mercator-vs-linear-axis
nonlinearity remains for very large extents.
- Closes #176

## 0.21.0 (2026-07-06)


- fix(animation): accept os.PathLike in save_animation and create_from_image (#181)
- save_animation derived the output format with str.rsplit, so passing a  
  pathlib.Path (idiomatic from pyramids' Path-everywhere Dataset API)  
  raised AttributeError: 'WindowsPath' object has no attribute 'rsplit'.  

  - Normalise paths with os.fspath and derive the extension via  
    os.path.splitext, so both str and os.PathLike work.  
  - Widen the type hints to str | os.PathLike on animation.save_animation,  
    ArrayGlyph.save_animation, and Colors.create_from_image (the only two  
    public path-taking APIs; reference/tiles handle internal paths only).  
  - Give a clear error when the path has no file extension, and lock the  
    tightened dotfile / extension-less rejection (.gif, dir/.gif, bare  
    gif) with a regression test.  
  - Cover PathLike on the happy and error branches of every widened API.  

  Closes #180

## 0.20.0 (2026-06-26)


- feat(geo)!: glyph axis CRS with defaulting and assignment-time validation (#178)
- Let the geographic glyphs carry the CRS of their plotted data so reference  
  layers default to it, and make bad values fail fast.  

  - `GeoMixin` gains a `crs` property (default `None`). `add_features` and  
    `add_tiles` default their `crs=` to `self.crs` when omitted, so a caller  
    that records the axis CRS once (`glyph.crs = 4326`) gets correctly placed  
    layers without restating it; an explicit `crs=` still wins and  
    `self.crs is None` is a pure pass-through.  
  - `crs` lives on `GeoMixin`, not the base `Glyph`, so non-geographic glyphs  
    are unaffected. `add_relief` is excluded -- it has no `crs` parameter  
    (relief is a fixed EPSG:4326 raster placed by `extent`).  
  - The `crs` setter validates on assignment: `TypeError` for non  
    int/str/None (bool rejected), `ValueError` for a non-positive EPSG code,  
    an empty string, or -- when `pyproj` is installed -- an unresolvable CRS.  
    Strings are stripped and a bare numeric string (`"4326"`) is normalised  
    to the int `4326`. Setting `crs` never requires the `[tiles]` extra; the  
    deep check is skipped (deferred to draw time) without `pyproj`.  
  - Make `add_tiles` options keyword-only after `source` (matching  
    `add_features`), so `crs` can no longer be passed positionally and the  
    default injection is unconditionally safe.  
  - Hoist the `cleopatra.tiles` / `cleopatra.reference` imports to module top  
    and call via the module, removing the inline imports.  

  BREAKING CHANGE: `cleopatra.tiles.add_tiles` now accepts `crs`, `zoom`,  
  `alpha`, `attribution`, `zorder`, `interpolation`, `timeout`, `retries`,  
  `user_agent` and `max_tiles` as keyword-only arguments (everything after  
  `source`). Callers that passed any of these positionally must switch to  
  keyword arguments; `ax` and `source` remain positional.  

  Closes #177

## 0.19.0 (2026-06-22)


- feat(geo): glyph convenience methods for basemaps (GeoMixin) (#172)
- Add cleopatra.geo.GeoMixin so the glyphs that plot geographic data can
  drop a basemap straight from the glyph, plus the supporting reference
  docs.
-   - GeoMixin exposes add_tiles / add_features / add_relief; each draws on
    the glyph's own axes (or an explicit ax=) and forwards all arguments
    to the standalone cleopatra.tiles / cleopatra.reference functions,
    which stay the single source of truth.
  - Basemap modules are imported lazily, so importing a glyph never pulls
    in the optional [tiles] extra.
  - ArrayGlyph, MeshGlyph, VectorGlyph, FlowGlyph, PolygonGlyph and
    ScatterGlyph inherit the mixin; the chart/statistical glyphs
    (LineGlyph, StatisticalGlyph, KDEGlyph) deliberately do not.
  - docs: add a reference example notebook (network/[tiles] cells tagged
    nbval-skip), a geo.md page, embedded equal-aspect screenshots, and a
    discovery-helper note; correct the polygon note to PathCollection.
  - Add tests covering inheritance gating, delegation, the ax= override,
    and the no-axes error.
-   - Closes #173
  - Closes #174

## 0.18.0 (2026-06-14)


- fix(changelog): generate on bump and backfill 0.8.0-0.17.0
- The release flow runs cz bump, which only writes the changelog when
update_changelog_on_bump is set. That key was missing from the
[tool.commitizen] config, so docs/change-log.md froze at 0.7.1 while
0.8.0-0.17.0 shipped (their notes only reached the GitHub Releases page).
- - Add update_changelog_on_bump = true so cz bump regenerates and commits
  the changelog on every future release.
- Backfill the missing 0.8.0-0.17.0 sections (regenerated with commitizen
  from the release commits on main; the 0.1.0-0.7.1 history is unchanged).
- feat(array_glyph): animate RGB / true-colour stacks (#169)
- ArrayGlyph.animate previously handled only 2-D single-band frames, so
  producing an RGB time-lapse meant abandoning cleopatra and hand-rolling
  matplotlib's FuncAnimation. It now also accepts a 4-D
  (time, rows, cols, 3|4) RGB/RGBA stack:
-   - 4-D stacks render each frame through imshow as true colour, with no
    norm/colormap/colorbar (self.cbar stays None), mirroring plot()'s RGB
    branch.
  - The lazy data_getter path accepts RGB frames whose spatial dims (first
    two axes) match the template's last two axes.
  - display_cell_value and background_color_threshold are skipped for RGB
    frames (per-cell annotation needs a scalar field).
  - The 3-D single-band path is unchanged; the no-time-axis error now
    names both the 3-D and 4-D accepted shapes.
-   Add TestAnimateRGB covering 4-D RGB/RGBA stacks, GIF rendering, lazy RGB
  frames, bad-shape errors, display_cell_value being ignored, and the
  unchanged single-band path. Update the animate docstring/doctest and add
  a docs/notebooks/array_glyph/rgb_animation.ipynb example wired into the
  mkdocs nav.
-   Closes #168

## 0.17.0 (2026-06-07)


- feat(reference): add Natural Earth and relief basemap helpers (#166)
- Add `cleopatra.reference`, a matplotlib map-decoration layer that draws
  fixed public reference data under a plot — the cartopy
  `ax.coastlines()` / `GeoAxes.stock_img()` niche and the vector/raster
  sibling of `cleopatra.tiles`.
-   - `add_features` (Natural Earth coastline/borders/land/ocean/rivers/
    lakes across 110m/50m/10m) and `add_relief` (global hypsometric
    backdrop, low/medium) axes helpers, plus raw `natural_earth` /
    `relief` accessors and discovery helpers.
  - Assets are fixed public datasets re-hosted on a cleopatra-owned
    `basemap-data-v1` release (gzipped GeoJSON + PNG); no GDAL/geopandas
    and no dependency on pyramids. Features in EPSG:4326 need only
    numpy+matplotlib; relief decode and `crs=` reprojection use the
    existing `[tiles]` extra.
  - Downloads are http(s)-only, streamed atomically, cached under
    `~/.cleopatra/naturalearth` (override `CLEOPATRA_CACHE_DIR`), and
    self-heal a corrupt/poisoned cache.
  - Polygon layers render hole-aware via compound paths (nonzero fill), so
    `ocean` continent cut-outs are correct; reprojection drops non-finite
    vertices at projection singularities; invalid `crs` raises a clear
    `ValueError`.
  - Add `tools/build_basemap_assets.py`, the offline maintainer script that
    builds the artifacts from upstream Natural Earth shapefiles and relief
    GeoTIFFs.
  - Document usage and migration from `pyramids.basemap.natural_earth` /
    `relief`; amend `SCOPE.md` to record the `tiles`/`reference` basemap
    helpers as the deliberate networked exception.
  - Tests reach 100% line and branch coverage of `cleopatra.reference`
    (50 tests) with 47 passing doctests.
-   ref: #165

## 0.16.0 (2026-06-06)


- feat(glyphs ): add classification scheme, value-to-size, KDEGlyph, FlowGlyph (#162)
- Consolidates the geoplot/Digital-Earth upstream tasks (#154–#157) into the
  shared glyph subsystem, all pure numpy + matplotlib with no new dependency.
-   - Categorical colour `scheme` (quantiles, equal_interval, percentiles,
    std_mean, explicit edges, and a native Fisher-Jenks natural-breaks
    optimisation) via `styles.classify` wired into the shared
    `Glyph._prepare_scalar_mapping`, so every norm-driven glyph
    (Scatter/Polygon/Vector/Flow) gains discrete classes and a stepped
    colorbar. Array/Mesh/KDE reject `scheme` rather than ignore it.
  - `ScatterGlyph` value-to-size scaling with an optional size legend,
    factored into the reusable `styles.resolve_sizes` helper.
  - `FlowGlyph`: magnitude-coloured, width-scaled `LineCollection` for
    flow/Sankey maps, reusing `resolve_sizes` for line width.
  - `KDEGlyph`: numpy-only 2-D Gaussian KDE drawn as filled/line contours
    with an optional clip path and memory-chunked evaluation.
  - Fisher-Jenks runs natively (exact O(k·n^2) DP, mean-centred for numeric
    stability) and falls back to a quantile sample above `MAX_JENKS_N`.
-   ref: #154, #155, #156, #157

## 0.15.0 (2026-06-02)


- feat(mesh_glyph): inline labels for line tricontours via labels argument (#152)
- Add `labels` (bool) and `label_kw` (dict) options to `MeshGlyph.plot`
  so node line tricontours can carry inline numeric labels through
  `ax.clabel`, the unstructured mirror of `ArrayGlyph`'s contour labels
  (#148/#149). The `TriContourSet` mappable was already returned, but
  every caller had to re-roll the same `ax.clabel` glue.
-   - labels=True (location="node", filled=False) draws inline labels
    (defaults inline=True, fontsize=8, fmt="%g") and stores the Text
    artists on self.contour_labels
  - label_kw is merged over those defaults and forwarded to ax.clabel,
    so user keys win on collision
  - documented no-op for tripcolor (face data) and tricontourf
    (filled=True); a labelled line set with no isolines yields an empty
    list
  - contour_labels resets to None on every plot() and animate() render,
    so re-plotting without labels (or switching to filled/animation)
    clears stale label artists
  - complete the node_x/node_y/n_faces/n_nodes/n_edges property
    docstrings and add TestContourLabels plus coverage for the
    render/animate option branches (mesh_glyph coverage 96% -> 98%)
-   Closes #151

## 0.14.0 (2026-06-02)


- feat(array_glyph): inline contour labels via plot(kind="contour", labels=True) (#149)
- feat(array_glyph): inline contour labels via plot(kind="contour", labels=True)

  Add `labels` (bool) and `label_kw` (dict) options to ArrayGlyph.plot so
  line contours can carry inline numeric labels through ax.clabel, the way
  Magics / cartopy and similar tools label isolines. Previously the
  QuadContourSet was returned as the mappable but every caller had to
  re-roll the same ax.clabel glue.
-   - labels=True draws inline labels (defaults inline=True, fontsize=8,
    fmt="%g") and keeps the Text artists on self.contour_labels.
  - label_kw is merged over those defaults and forwarded to ax.clabel,
    so user keys win on collision.
  - labels is a documented no-op for contourf and every non-contour kind;
    a labelled contour with no isolines yields an empty list.
  - self.contour_labels resets to None on each render, so re-plotting
    without labels (or switching kind) clears stale label artists.
-   Docstring section + two doctests on plot(); TestContourLabels adds 8
  cases covering draw/expose, default no-op, contourf no-op, both reset
  paths, the degenerate empty-list case, and label_kw forwarding and
  precedence.
-  ref: #148.

## 0.13.0 (2026-06-01)


- feat(animation): glyph-independent save/embed helpers for any FuncAnimation (#145)
- Expose cleopatra's animation save/embed machinery as glyph-independent
  free functions in a new `cleopatra.animation` module, so downstream
  packages and notebooks can reuse the writer/format handling on any
  matplotlib `FuncAnimation` instead of re-rolling temp-file + writer +
  `IPython.display` glue.
-   - add `save_animation(anim, path, fps=2)`, `to_gif(anim, fps=2)`, and
    `embed_gif(anim, fps=2)`; the writer is chosen from the file extension
    (gif via PillowWriter, mov/avi/mp4 via FFMpegWriter)
  - `Glyph.save_animation` now delegates to the free function, removing the
    duplicated writer logic; `SUPPORTED_VIDEO_FORMAT` moves to the new
    module and is re-exported from `cleopatra.glyph` for back-compat
  - match the file extension case-insensitively (`out.GIF` works)
  - raise actionable errors: a missing FFmpeg points at ffmpeg.org, and a
    missing IPython points at `pip install ipython` (and `to_gif`), while a
    missing IPython sub-dependency is surfaced unchanged
  - import IPython lazily so importing cleopatra never requires it
  - add an API reference page and register the `animation` submodule in the
    package surface
  - cover the module with unit tests (100% line + branch) and executable
    doctests
-   ref: #144

## 0.12.0 (2026-05-29)


- feat(projection): add apply_projection_frame for static projected map frames (#142)
- Add a stateless, PROJ-free helper that turns a plain matplotlib Axes into
  a static projected ("globe") frame: it sets equal aspect and projected
  limits, draws the projection boundary as a PathPatch, draws graticule
  polylines, and optionally clips existing data layers to the boundary.
-   All geometry (boundary vertices, graticule polylines, limits) is supplied
  as plain (N, 2) arrays, so the module has no PROJ/CRS dependency -- the
  upstream engine owns reprojection, cleopatra owns matplotlib.
-   - add cleopatra/projection.py with apply_projection_frame and the _as_xy
    input-coercion helper, validating axes, limits, and array shapes
  - register the projection submodule in the package docstring and the
    package-surface allowlist test
  - add a full test suite (100% line + branch coverage) plus an in-band
    doctest runner so the module examples are exercised by the default run
  - add the projection reference page and wire it into the mkdocs nav
-   Closes #141

## 0.11.0 (2026-05-28)


- feat(glyph): colorbar toggles, mesh mappable, per-band RGB stretch, flat-data guard (#136)
- Close the remaining cleopatra composition gaps used by the Digital-Earth port.
-   - Add an `add_colorbar` option (default True) to ScatterGlyph/PolygonGlyph/
    VectorGlyph and a plot-time override, so a shared-axes host can own one
    aggregated colorbar instead of one per layer. (MeshGlyph already exposes a
    `colorbar=` toggle; LineGlyph draws no colorbar.)
  - Expose the tripcolor/tricontour(f) artist as `MeshGlyph.im` (cleared by
    `plot_outline`), mirroring `ArrayGlyph.im` and the other glyphs.
  - Add a per-band percentile stretch to `ArrayGlyph.scale_to_rgb`
    (`per_band=True`, default cut `(2, 98)`); the default global-max path is
    unchanged, guards an all-zero array, and maps NaN/flat bands to a flat zero
    band without warning.
  - Fix constant-value arrays raising `ZeroDivisionError`: `Glyph.get_ticks`
    returns a single tick for a degenerate range, `ArrayGlyph` falls back to a
    unit `ticks_spacing`, and a constant-field line `contour` skips its empty
    colorbar with a warning.
-   ref: #61, #137, #138, #139

## 0.10.1 (2026-05-27)


- perf(mesh): vectorize fan triangulation and edge derivation (#134)
- Replace the Python loops in MeshGlyph._fan_triangles and
  MeshGlyph._build_edge_segments with vectorized numpy index
  manipulation, removing the performance bottleneck on large
  mixed-element meshes (>100k faces).
-   - _fan_triangles: compact valid nodes in face order and build fan
    triangles with np.repeat plus fancy indexing, via a new
    _grouped_arange helper (handles zero-size groups); no per-face
    Python loop.
  - _build_edge_segments: derive polygon edges with wrap-around
    indexing and deduplicate undirected edges via an int64 key encoding
    plus sort/diff instead of a Python set.
  - Fix a latent bug where a pure-triangle mesh stored in a wider padded
    connectivity array leaked fill values into the triangulation; the
    fast path now only applies to a clean (n, 3) array.
  - Add Google-style docstring examples for the vectorized helpers and
    expand the test suite (randomized equivalence vs the original loops,
    pentagon/pure-quad fans, shared-edge dedup, grouped-arange edge
    cases, and a non-flaky performance guard).
-   A 100k mixed-element mesh now triangulates and derives edges in well
  under 100ms; focus methods reach 100% line and branch coverage.
- ref: #102

## 0.10.0 (2026-05-27)


- feat(glyph)!: standardize axes/figure API and expand glyph controls (#132)
- Unify how the cleopatra glyphs bind to matplotlib axes/figures and round
  out ArrayGlyph's rendering surface, with a small pre-construction
  introspection API shared across all glyphs.

  - ArrayGlyph: store the colour-mapped artist on `self.im` for every kind
    (imshow/pcolormesh/contour/contourf/RGB) and add an `add_colorbar`
    option (default True) honoured by both `plot` and `animate`.
  - ArrayGlyph.plot: accept `ax` and `title`; resolve axes as
    `plot(ax=)` > constructor ax > fresh figure. `fig` stays a
    construction-time binding (derived from the axes, never a plot arg).
  - Glyph: keep a constructor `ax` given without `fig` (derive the figure
    from it) and warn on a mismatched `fig`/`ax` pair; resolve the
    top-level figure across matplotlib versions (SubFigure-safe).
  - Glyph: add `option_keys()` / `filter_kwargs()` classmethods plus a
    per-glyph `DEFAULT_OPTIONS` class attribute so accepted option keys can
    be inspected and filtered before construction; StatisticalGlyph gains
    matching helpers.
  - Rename the array/statistical option dicts to `ARRAY_DEFAULT_OPTIONS` /
    `STATISTICAL_DEFAULT_OPTIONS` (aligned with the other glyphs) with a
    backwards-compatible `DEFAULT_OPTIONS` alias.
-   BREAKING CHANGE: StatisticalGlyph.boxplot/multiboxplot/stripes no longer
  accept a `fig` argument; bind the figure at construction instead, e.g.
  `StatisticalGlyph(values, fig=fig).boxplot(ax=ax)`.
-   Closes #128, #129, #130, #131

## 0.9.0 (2026-05-26)


- feat: add matplotlib glyph primitives for new plot types (#117)
- Add generic matplotlib building blocks for point, vector, polygon, line,
  and statistical plots, each with tests and Google-style docstrings.
-   - glyph: add shared Glyph._prepare_scalar_mapping (+ _resolve_limits) so
    every colour-by-value glyph reuses one resolve-limits -> ticks_spacing
    -> norm/colorbar pipeline instead of re-deriving it; ArrayGlyph output
    is unchanged
  - scatter_glyph: new ScatterGlyph for coloured/uncoloured point clouds
  - vector_glyph: new VectorGlyph for quiver/barbs/streamplot coloured by
    magnitude, plus add_key (quiverkey)
  - polygon_glyph: new PolygonGlyph for filled choropleths / outlines,
    geometry-agnostic (plain vertex arrays, no geopandas)
  - line_glyph: new LineGlyph for line/bar/fill_between, and extend
    StatisticalGlyph with boxplot, multiboxplot, and stripes
  - mesh_glyph: add filled=False to render node data as line tricontour
  - styles: add disjoint_legend, colorbar_legend, and histogram_legend to
    complete the three reusable legend styles
  - build: raise the matplotlib floor to >=3.9 to match the APIs used
- ref: #118, #119, #120, #121, #122, #123, #124, #125
- feat(statistical_glyph)!: compose histograms into caller fig/ax; drop implicit plt.show() (#111)
- - add optional `fig`/`ax` parameters to `StatisticalGlyph`; `histogram()` resolves three
    composition modes: draw into a supplied `ax` (inferring its figure), add an axes onto an
    empty supplied `fig` (raising `ValueError` if that figure already has axes), or create a
    new figure/axes when neither is given
  - switch histogram styling from pyplot (`plt.grid/xlabel/ylabel/xticks/yticks`) to axes-level
    (`ax.grid/set_xlabel/set_ylabel/tick_params`) so labels land on the intended axes
  - remove internal `plt.show()` from `StatisticalGlyph.histogram()`, `ArrayGlyph.plot()`, and
    `ArrayGlyph.animate()`; these now return their `Figure`/`Axes`/`FuncAnimation` for the caller
    to display or save
  - document the composition modes and no-show behavior in docstrings; fix stale `Statistic`
    naming and the module usage example
  - add tests for fig/ax injection, the populated-figure `ValueError`, the no-show contract, a
    self-checking doctest runner, and validation guards (statistical_glyph at 100% coverage)
-   BREAKING CHANGE: `StatisticalGlyph.histogram()`, `ArrayGlyph.plot()`, and `ArrayGlyph.animate()`
  no longer call `plt.show()`. Code relying on the implicit display must call `plt.show()` itself
  (or save the returned figure/animation).
-   Closes #116

## 0.8.0 (2026-05-11)


- feat!: Expand `ArrayGlyph` plotting and add the `cleopatra.tiles` module (#112)
- xarray-aligned plotting features, a new web-tile basemap module, plus
  bug fixes and packaging cleanups from PR review.
-   - ArrayGlyph: plot(kind=imshow/pcolormesh/contour/contourf), colour
    kwargs (robust/center/levels/extend/cbar_kwargs), coords=(x, y)
    curvilinear grids, facet(col=, row=, col_wrap=, extents=) ->
    FacetGrid, animate(data_getter=) lazy frames.
  - New cleopatra.tiles module (add_tiles + helpers) behind the
    cleopatra[tiles] extra (mercantile, pillow, pyproj, xyzservices);
    cleopatra.styles.ColorScale enum.
  - Fixes: facet mask preservation, animate(display_cell_value=True)
    IndexError, import-time matplotlib backend no longer touched,
    all-NaN colour-limit guard, broader tile image-signature acceptance,
    color_scale validation.
  - Internal: single-backtick docstrings, CLAUDE.md untracked/gitignored,
    tests expanded.
-   Refs: #113, #114
-   BREAKING CHANGE: ArrayGlyph.no_elem -> num_domain_cells (deprecated
  alias kept); cleopatra.add_tiles / cleopatra.Config top-level re-exports
  removed (use the submodules); import cleopatra no longer sets the
  matplotlib backend; ArrayGlyph(all_nan_arr) and bad color_scale now
  raise ValueError.

## 0.7.1 (2026-04-09)

### fix

- **glyph**: set `use_gridspec=False` for colorbar on subplot figures
  so colorbars allocate space locally instead of stealing from sibling
  axes (#109)

### chore

- remove dead boilerplate from `__init__.py` (unused author metadata,
  empty hard-dependency checker, redundant module docstring)
- replace deprecated `typing.List` with builtin `list` in
  `array_glyph.py` parameter annotations and docstrings

### test

- add subplot colorbar tests for single-axes, 1x2, 1x3, and 2x2
  grid layouts in `test_glyph.py`
- add MeshGlyph subplot rendering tests in `test_mesh_glyph.py`

### docs

- update README

## 0.7.0 (2026-04-08)

### feat

- **mesh**: add MeshGlyph class for UGRID unstructured mesh
  visualization with tripcolor/tricontourf rendering, wireframe
  outlines via LineCollection, and mixed-element fan triangulation
  (#99, #100)
- **mesh**: add face-centered and node-centered data plotting with
  all 5 color scale types (linear, power, sym-lognorm, boundary-norm,
  midpoint) and full colorbar customization
- **mesh**: add `animate()` for time-varying mesh data with
  frame-by-frame rendering and gif/mp4/mov/avi export
- **mesh**: add `plot_outline()` for wireframe rendering with
  optional explicit edge connectivity
- extract `Glyph` base class from `ArrayGlyph` with shared
  infrastructure: fig/ax lifecycle, color scale normalization,
  colorbar creation, tick management, point overlays, and animation
  saving (#101)
- add input validation for constructor arrays, data length, all-NaN
  data, constant data, and animation frame consistency

### fix

- **ci**: correct PyPI release workflow (#94)
- fix ticks_spacing not propagated to `default_options`, causing
  wrong colorbar ticks for non-default data ranges
- fix colorbar accumulation on repeated `plot()` calls
- fix `default_options` mutation leaking across `plot()` calls on
  the same instance
- fix `save_animation` silently swallowing `FileNotFoundError` when
  FFmpeg is missing
- fix `anim` property returning `None` instead of raising when
  `_anim` is not set
- remove `plt.show()` from `adjust_ticks()` and `animate()` to
  prevent blocking in interactive backends
- fix broken image paths in reference documentation

### build

- **packaging**: migrate from setuptools/pip to uv and hatchling
  (#96, #97)
- replace setuptools build backend with hatchling
- convert `[project.optional-dependencies]` to PEP 735
  `[dependency-groups]` for dev and docs groups
- migrate all GitHub Actions workflows to composite actions with uv
- generate `uv.lock` for reproducible dependency resolution
- update classifiers to Python 3.11/3.12/3.13, drop 3.10

### docs

- convert all package docstrings from NumPy to Google style (#103)
- add API reference pages for `Glyph` and `MeshGlyph`
- add unstructured mesh visualization guide
- add MeshGlyph example Jupyter notebook
- update `mkdocs.yml` to `docstring_style: google`
- add missing type annotations to fix griffe/mkdocstrings warnings

### test

- add 105 new tests (45 Glyph, 60 MeshGlyph) with 100% line and
  branch coverage (#104)
- vectorize `_build_edge_segments` and `_map_face_to_triangle_values`
  with numpy; add fast path for pure-triangle meshes
- skip FFmpeg-dependent tests when FFmpeg is unavailable
- replace deprecated `typing.List`/`Tuple`/`Union`/`Dict` with
  Python 3.11+ builtins

### chore

- rename organisation from Serapieum-of-alex to serapeum-org (#98)

## 0.6.0 (2025-06-25)

### Dev

- replace the setup.py with pyproject.toml
- convert the documentation to use mkdocs instead of sphinx.
- remove the CI test workflow based on conda.
- test the jupyter notebook in ci.

### config

- add a config file to the package to handle the configuration of the matplotlib backend.
- in the __init__.py file, load the config file and set the matplotlib backend to `Agg`.

### ArrayGlyph

- rename the statistics module to statistical_glyph.
- move creating the ax, and fig from the constructor to the `plot`/`animate` methods .
- create `arr` property to access the array data.
- create `apply_colormap` method to apply a colormap to the array.
- create `to_image` method to convert the array to an RGB image.
- create `scale_to_rgb` method to scale the array to RGB values.
- create `adjust_ticks` method to adjust the plot ticks.

### colors

- add `get_color_map` function to create a color map from a list of colors.
- make the `_is_valid_rgb_norm`, and `_is_valid_rgb_255` protected and the public method is only `is_valid_rgb`.
- make the `_is_valid_hex_i` protected and the public method is only `is_valid_hex` to process single value and lists.
- create a `create_from_image` function to create a color map from an image.

## 0.5.1 (2024-07-24)

### ArrayGlyph

- the ArrayGlyph constructor uses a masked array instead of a numpy array.

## 0.5.0 (2024-07-22)

### ArrayGlyph

- rename the `Array` class to `ArrayGlyph`.
- add `scale_percentile` method to the `Array` class to scale the array using the percentile values.
- the `statistic.histogram` can plot multiple column array.
- change the `color_scale` values to be string (`linear`, "power", ...)
- the `kwargs` can be provided to the constructor or the `plot` method to plot the array.

### Colors

- rename the `get_rgb` to `to_rgb`
- add `get_type` to get the type of the color.
- add `to_hex` to convert the color to hex.
- add `to_rgb` to convert the color to rgb.

## 0.4.3 (2024-07-13)

- Add extent to the array plot when plotting an rgb array.
- Add `ax`, and `fig` parameters to the `Array` constructor method to take an Axes and plot the array on it.
- Add `__str__` to the `Array` class.

## 0.4.2 (2024-06-30)

- Update dependencies

## 0.4.1 (2024-1-11)

- add extent to the array plot.

## 0.4.0 (2023-9-24)

- Add a colors module to handle issues related to
- Converting colors from one format to another
- Creating colormaps

## 0.3.5 (2023-8-31)

- Update dependencies

## 0.3.4 (2023-04-26)

- pass the plot kwargs to the init of the array to scale the color bar using the vmin and vmax.

## 0.3.3 (2023-04-25)

- change the default value for the color bar label.

## 0.3.2 (2023-04-23)

- bump up hpc version

## 0.3.1 (2023-04-17)

- plot RGB plots

## 0.3.0 (2023-04-11)

- change API to work completly with numpy array inputs
- chenge to conda config
- add hpc-utils to filter and access arrays
- restructure the whole modules to array, statistics, and styles modules.
- all modules has classes.
- save animation function using ffmpeg.

## 0.2.7 (2023-01-31)

- bump up numpy to version 1.24.1

## 0.2.6 (2023-01-31)

- bump up versions
- add serapeum_utils as a dependency

## 0.2.5 (2022-12-26)

- plot array with discrete bounds takes the bounds as a parameter

## 0.2.4 (2022-12-26)

- bump up numpy versions to 1.23.5, add pandas

## 0.1.0 (2022-05-24)

- First release on PyPI.
