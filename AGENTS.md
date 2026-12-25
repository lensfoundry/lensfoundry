# lensfoundry — the shared core (AGENTS.md)

The core package of the lensfoundry strong-lens reduction repos, extracted 2026-11-30
from the two satellites: `lensfoundry-hst` and `lensfoundry-jwst`. **Published
2026-12-01 on GitHub as [`lensfoundry/lensfoundry`](https://github.com/lensfoundry/lensfoundry)**
(public; releases only for now — 2026-11-30: the Zenodo software DOI waits until
the RNAAS draft exists, to limit excess early versions; no PyPI regardless). The full
design/decision record (the split plan and the divergence inventory with the per-file
merge verdicts) lives in the HST satellite's internal docs, not published here.
**`main` is protected (2026-12-02)** — changes land via a pull request from a fork, for
admins too; user-facing how-to docs live in
[lensfoundry/guide](https://github.com/lensfoundry/guide).

## State (2026-11-30)

Done and committed: the skeleton (`pyproject.toml` src-layout, hatchling; MIT LICENSE;
CITATION.cff with the known Zenodo traps avoided — unquoted `date-released`, single
`license`), `profile.py` (the seam), and these extractions/merges, each smoke-tested or
verified from both satellite checkouts (installed into both
satellite venvs):

- The 2026-11-28 byte-identical GUI stack: `positions_io`, `display_look`, `info_json`
  (verbatim), `isophote_model`, `make_band_overview`, `make_masks`, `make_positions`,
  `choose_best_band`, `choose_primary_band`, `make_arc_masks` (seam lines only).
- Small merges: `mmap_fits_write` (verbatim), `mosaic_groups` (JWST mechanism + the HST
  tables, which moved to the HST profile's `MOSAIC_GROUPS` at the 2026-12-01 re-point —
  the transitional `_HST_GROUPS` here is gone),
  `detect_arcs` (HST's detector; band tables via the profile hook `ARC_BANDS` =
  (ref, src) — the NIRCam "sign flip" is a band assignment: the source band is the LW
  one, the colour math is unchanged; JWST with no declared hook fails loudly, parity
  with its old placeholder).
- `make_dataset_subplots` (union; discovery is a layout-agnostic os.walk so neither
  satellite needs the other's glob helper; the gitignore guard checks the DIRECTORY —
  where bulk products are untracked, every sci file is ignored while the band dir is
  not; provenance records both `bcfill` and `variant`; `drizzle_pass` falls back to
  `'single'`; `--include-ignored` is now a real flag).
- `make_stamps` (union): the drizzle source (HST default: passes, variants, weight-map
  noise with the units calibration, shared-band recentring, instrument corr schema) and
  the i2d source (JWST: SCI/ERR/WHT read, grid-snapped nested centring, channel corr
  schema) behind the profile attributes `STAMP_SOURCE` / `CENTER_POLICY` /
  `CORR_SCHEMA` / `GRID_STEP_ARCSEC` / `NATIVE_SCALE` plus the new `catalogue_coord`
  profile hook (added to both satellites' profile modules). CLI union: `--lens`/`--filt`
  now required (both repos had defaults), `--sample` resolves through the merged
  `resolve_sample`, `--center {auto,catalogue,deflector,peak}` joins
  `--center-band/--center-self/--center-from` (`--center peak` ≡ `--center-self`;
  `catalogue` is new for the drizzle source — no peak search; `deflector` is
  grid_nested-only). Verified: JWST products byte-identical to the repo version on three
  bands (B1938+666 F115W deflector-snap, COSJ095921+020638 F444W, SPT2147-50 F200W);
  HST unit parity on every shared function (corr-factor resolution incl. the J0217-0513
  override, weight_to_sigma_scale incl. its two raise paths, casertano_r incl. the new
  None tolerance, peak-finding, PSF-error folding). HST end-to-end parity verified
  2026-11-30 (disk reattached): four bands, arrays AND headers identical —
  J1432+6317 f814W/f606W at 20″ vs the repo products (ACS + WFPC2), and J0008-0004
  f814W/f606W at 12″ vs a same-input repo scratch run (against J0008's OLD archive
  stamps the same check shows the expected pre-DRZPASS/old-mosaic differences, not a
  regression). Core scratch runs under `--output` leave `lens_stamp_qc.json` untouched;
  the HST repo script still has the old trap (updates the QC JSON even with `--output`
  — restore by hand after a scratch run). `plot_stamps` took the JWST
  S/N form (NaN at sentinel pixels) — HST stamp PNGs change only there on their next
  re-cut.
- `make_psf` (union, 2026-11-30): the HST skeleton with the JWST pieces behind the seam —
  the i2d field source (reuses `STAMP_SOURCE`), `PSF_MODEL_ROUTE` ('hst' default: analytic
  model tier + injection chain + the pooled wing of `psf_wing`; 'jwst': inject-STPSF first, analytic-drop-box
  fallback, model_vs_stars+phase error quadrature), star pooling (`pooled_field`, `--pool`),
  the model-referenced pedestal beside the HST sky-residual one, and the instrument/gate
  tables as profile data (`PSF_INSTR`/`PSF_BASE`/`PSF_SATLEVEL`/`PSF_GATE_FWHM_ARCSEC`/
  `PSF_FWHM_ARCSEC`/`PSF_TRIM_THRESHOLD`, declared in the JWST profile; HST values are the
  defaults). `--output` is now the full scratch redirect (the JWST fix): trimmed psf.fits +
  record into the scratch dir (`lens_psf_record_<lens>.json`), injection chain suppressed
  (the HST repo's `--output` promoted into the real tree and updated lens_psf.json —
  observed live 2026-11-30 on dinos J0849-0412 f475X, recovered from the release zips;
  **backported to the HST repo 2026-12-01**, incl. the no-data record path and
  `_record_update` creating the scratch dir).
  The flux-floor rule is HST's 2026-11-18 one (median of the top 5) for BOTH satellites,
  superseding the JWST brightest-only rule — the one intended product change (B1938+666
  F115W keeps 12 stars vs 9; with the old rule patched back the JWST products are
  byte-identical, verified). `remove_detached_components` and the trim backstop run ONLY
  on the HST route (NIRCam kernels carry real ring nodes — the 2026-11-28 adjudication in
  psf_models); `trim_kernel_to_amplitude` takes `backstop=`. `instrument_key` is a union
  (CHANNEL, then INSTRUME/DETECTOR, FILTER fallback); `select_stars` tolerates both
  photutils centroid column namings; `compare_kernels` returns the superset dict with the
  call sites picking their repo's keys. Verified: unit parity vs both repos (25 + 21
  checks); HST end-to-end byte parity on dinos J0849-0412 f475X (kernel/err maps
  byte-identical, psf.fits to float32 last bits, record identical); JWST end-to-end byte
  parity on B1938+666 F115W modulo the floor rule above; pyflakes clean.
- `make_psf_inject` (union, 2026-11-30): the injection framework shared — the GRID x GRID
  sub-pixel-phase grid + `MIN_PHASE_STARS` passes, the crop machinery, the kernel
  post-processing and the records. Frame staging + model renderer per
  `profile.PSF_MODEL_ROUTE`: 'hst' (data/drizzle_files staging, the focus-diverse/
  MAST-DB/STDPSF renderers, AstroDrizzle re-drizzle, promotion into the canonical
  psf_kernel.fits / psf.fits with the analytic model moved aside to *_analytic, and the
  analytic drop-box fallback) | 'jwst' (cal-frame staging through Image3Pipeline with
  tweakreg re-run or the recorded LW offsets, the STPSF renderer, the resample step;
  `injected_kernel` returns the kernel to make_psf, no promotion). The heavy imports are
  lazy (drizzlepac, jwst.pipeline, reduce_nircam) so importing works under both
  satellites; `effective_psf`/`render_epsf` resolve `STPSF_OVERSAMPLE` at call time, not
  definition time (an HST-side import would fail otherwise). The union `injected_mosaic`
  dispatches per route (HST's untied-lattice twins vs JWST's size-required one) for
  psf_star_check. Paths go through `make_psf._lens_rel`; the HST instrument tables are
  read via `make_psf._tables()` (profile overrides apply). Verified: unit parity vs both
  repos (9 HST + 5 JWST checks — stage_inputs flc+wf3, inject_frame, grid_positions,
  _is_model_tier, analytic_broadened_fallback / effective_psf, render_epsf,
  science_grid, dispatch errors); end-to-end byte parity: HST dinos J0849-0412 f475X
  validation injection (kernel + trimmed + record byte-identical); JWST templates
  SPT2147-50 F444W injected_kernel (kernel + phase_std + info identical).
- `psf_star_check` (union, 2026-11-30): the genuine union of the design state — the HST
  band() is the superset (the split gates CAL_MIN_SNR=100 / ERR_MIN_SNR=50, the untied-
  lattice twin placement, the centroid guards, the error-map pool outliers,
  --calibrate-scale); the calibration JSON schema is telescope policy, dispatched by the
  new profile attribute `PSF_CAL_SCHEMA` (default derived from `PSF_MODEL_ROUTE`):
  'blur_sigma' (HST: blur_sigma_det_px + width_scale in detector px per camera+filter) |
  'charge_diffusion' (JWST: charge_diffusion_sigma in arcsec per channel). err_key, the
  crop parameters and the sigma grid follow the schema. Verified: unit parity vs both
  repos (7+7 checks — core_fit, load_checks pools, err_key, the shared FFT blur kernel);
  HST band e2e on dinos J0849-0412 f475X (records + npz identical modulo the volatile
  seconds); JWST band e2e on templates SPT2147-50 F444W (identical modulo make_psf's
  floor rule); --calibrate byte parity (HST: outputs + JSON identical; JWST: F115W
  identical, other filters shifted only by the pool changes below); --calibrate-scale
  identical (HST); --error-maps byte parity certified on both satellites (with the two
  superset adjustments neutralised, the core reproduces the repos' fits and model_error
  JSON byte-identically). Intended superset changes vs the JWST repo: the star pool
  drops ~7 miscut stars to the centroid guard (the JWST load_checks had no guard); the
  error pool widens to ERR_MIN_SNR=50 (the JWST repo used CAL_MIN_SNR=100 for both);
  band() inherits make_psf's top-5-median flux floor (SPT2147-50 F444W checks 13 stars
  vs 8). pyflakes clean.

Done 2026-12-01: **published on GitHub as `lensfoundry/lensfoundry`** (public; tag +
release `v1.0.0`; releases only for now — 2026-11-30: the Zenodo software DOI waits
until the RNAAS draft exists, to limit excess early versions). Both satellites pin the
dependency as `lensfoundry @ git+https://github.com/lensfoundry/lensfoundry@v1.0.0` in
their pyprojects (replaces the provisional editable install; `uv sync` alone fetches it).
Remaining, in order: satellite releases (JWST software v1.0.0 minted as the split
architecture; HST a post-split feature release). **Satellite import rewrites DONE 2026-12-01**
(decision: FULL rewrite, no shims): both satellites' 19 extracted files left `scripts/`
and are imported as `lensfoundry.*`; `psf_models` slimmed to each satellite's model tier
(HST keeps the model-tier renderers, JWST the STPSF renderer); the runners invoke
`python -m lensfoundry.*` and `cd` to their checkout so the cwd profile autodetect
resolves; `MOSAIC_GROUPS` moved to the HST profile (the transitional `_HST_GROUPS` here
is gone); verified from both checkouts (imports, profile resolution, `--help` on every
entry point and remaining script). HST `abee42d`, JWST `928d3d2`. Done 2026-11-30
additionally: `make_stamps` and `measure_corr_factor` (union merges; the i2d/drizzle
source, grid-nested/shared-band centring and instrument/channel corr schemas are profile
attributes; verification notes in the commit messages — JWST end-to-end byte parity, HST
unit parity, HST end-to-end parity 2026-11-30), and `psf_models` (the
shared geometry/blur utilities single-homed; the model tier stays per-satellite and is
reached as `profile.psf_models` — profile.use() binds it next to stamp_paths).

PSF-stack scope note: the HST-only PSF scripts (`make_psf_err_injected`, `psf_model_error`, `psf_model_error_injected`) are NOT in the
core scope (the 2026-11-30 list) — they stay in the HST repo and import the core's
modules.

**v1.1.0 (2026-12-07): the colour-index map becomes a product.** New entry point
`make_colour_index` writes `<lens>/stamp<S>_colour_index.fits` (+ a quick-look `.png`) for
every lens with two filters: the GUIs' own `make_masks.colour_index_map` (log10 of
bluest/reddest, PSF-matched, over the deflector's ratio; POSITIVE = bluer; show on `RdBu`,
±0.3 dex), float32 on the finest band's grid with its WCS, parameters in the header
(`CIBLUE`/`CIRED`/`CIBASE`/`CIDEFRAD`/`CISNRMIN`/`CISMOOTH`/`CIREFCEN`). Regenerable, so
the satellites ship it in their release archives, not in git. Two fixes found by running it
over both satellites: `colour_index_map(centre_radec=)` takes the deflector reference at
the profile's `deflector_radec` (a group-centred multi_galaxy stamp's centre is not the
deflector; there the reference had been sampled off-galaxy), and `FILTER_UM` gained
WFC3/UVIS `f438W` (0.4325 µm) — its absence raised `KeyError` in the GUIs' colour panel on
every gallery lens with F438W. When the bluest band's deflector is undetected (gallery
J0755+3445 F438W) the map steps to the next-bluest band.

**v1.2.0 (2026-12-22): grid provenance on the hand-made products.** Contaminant and
arc masks are now written with the science stamp's celestial WCS in their own header
(`MASKGRID='SCI'`; `make_masks.stamp_grid_cards`, `make_masks.write_mask_fits`,
`make_arc_masks.write_arc_mask`), and positions records gain a `grid` record (shape,
pixel scale, CRPIX, CRVAL, stamp-centre RA/Dec; `make_masks.grid_record`) in
`lens_positions.json` — both at record level (the marked band) and per `broadcast_to`
entry, so a band that only ever received the broadcast has a verifiable grid of its own. Closes the blind spot behind the HST 2026-12-08 re-tie grid shift:
a re-cut can keep the stamp centre while moving the grid under pixel-pinned masks, and a
consumer checking only array shapes could not see it. The HST satellite backfilled all
existing masks/records (`scripts/backfill_grid_provenance.py` there).

**v1.2.0 (2026-12-22): the single-band formality primary-band record.**
`choose_primary_band.record` fell through for a single-band lens with no θ_E (no measurable
arc S/N) and no by-eye choice: no record at all, so consumers of `lens_primary_band.json`
found nothing (HST J2302-0840). `record()` now writes `primary_band` = the lens's one band
with `primary_band_source: "single_band"` (scores empty, measurable false). Lenses with no
stamp directory are still skipped; multi-band resolution and measurable single-band records
are unchanged (J1436-0000 verified byte-identical).

**v1.2.0 (2026-12-22): noise-ACF usage headers, and ACFWSG on the noise map.**
`make_noise_acf` kernels now carry a COMMENT block spelling out the double-counting
trap (the kernel together with the NOISECOR-carrying noise map as shipped counts the
correlation twice; sigma comes out 10–18% too high), and ACFWSG is also copied onto
the stamp noise map's own header with its COMMENT: the map is the effective sigma for
extended residuals in a white likelihood, the per-pixel sigma for a correlated
likelihood with the kernel is map × ACFWSG (a fit to the noise level then gives
~ACFWSG² χ² per pixel, not 1). `add_comment_block` is idempotent (marker-substring
guard) so re-runs and backfills never duplicate the block. The HST satellite's
`scripts/rescale_noise_factor.py` recomputes ACFWSG from the sibling kernel's ACFC0 on
every in-place NOISECOR rescale, in both headers, so the two files cannot drift apart;
its `scripts/backfill_acfwsg.py` extended to the comments + noise-map cards and re-run
over all 303 kernels/maps (header-only).

**v1.2.0 (2026-12-22): the noise-ACF kernel becomes a product.** New entry point
`make_noise_acf` writes `stamp<S>_noise_acf.fits` per stamp: the sigma-normalised
blank-sky 2D ACF, floor-subtracted (Chebyshev annulus 0.35–0.60″), normalised
K(0) = 1, half-size ceil(0.30″/scale) so it covers the resampling lattice — the shape
companion to the scalar NOISECOR, for fitting-side noise covariance. Two sources:
`--source mosaic` (default; the measure_corr_factor region on the stamp's own mosaic,
±30″ minus 6″ around the lens — needs the drizzled mosaics) and `--source stamp`
(fallback; isophote-subtracted, detection on the high-passed u, adaptive-radius scan
that excludes annuli with structure or unsubtracted light). The stamp source is
contaminated on 12″ stamps of bright deflectors — the lens light reaches the stamp
edge and an asymmetric outer halo defeats every stamp-local subtraction (HST pilot:
J0044+0113 worst, kernels inflated 2–3× at lags 1–4 vs the mosaic R ladders) — so the
mosaic source is the default and the stamp source fails loudly when no clean annulus
survives. ACF recipe identical to `measure_corr_factor.acf_ratio`; validated on
synthetic correlated noise (max deviation 0.011, lattice spikes recovered). The header also carries ACFWSG = sqrt(ACFC0) / NOISECOR
(2026-12-17): the per-pixel sigma of the whitened map is noise_map x ACFWSG — the ACF
is measured against the pre-NOISECOR noise, so the map's NOISECOR inflation is divided
back out before the C(0) gain applies. Older kernels were backfilled header-only
(satellite script `backfill_acfwsg.py`).

**v1.2.0 (2026-12-22): WFPC2 injected re-drizzles go native.** `make_psf_inject._DRIZ['WFPC2']`
now matches the HST production decision (0.0996″/px, square, pixfrac 1.0): the matched-model
fits rejected every oversampled WFPC2 grid because the non-integer-period resampling
checkerboard can steer a pixelized source fit on a steep core; on the native grid the
undersampling is ordinary input-pixel sampling. ACS/WFC and WFC3/UVIS are
unchanged (native scale).

**v1.2.0 (2026-12-22): WFC3/IR injected re-drizzles go native too.**
`make_psf_inject._DRIZ['WFC3/IR']` follows the HST production decision of the same day
(F160W canonical at 0.1283″/px, square, pixfrac 1.0): the F160W scale-variant fits found
no oversampled grid beating native, same verdict as WFPC2. `make_psf._INSTR_SCALE['WFC3/IR']`
stays 0.06 — the star-selection gates were tuned on the 0.06″ grid and the
reference-to-actual rescale (2026-12-18, `resolve_params`) is what adapts them to the
native products.

**v1.2.0 (2026-12-22): the band overview gains own-stretch rows.**
`make_band_overview` is now 4 rows: the full stamp and zoom on each band's OWN stretch
(`display_look.norm` over the panel's pixels, per-band min-med-max colourbars — on a deep
lens a shared stretch pins a faint band's zoom core near the floor, and these rows are where
that band's morphology can be read), a second zoom on the ONE stretch shared by every band
(the direct comparison the best-band choice is made from), and the isophote-residual row.
`choose_best_band`'s paint/click loops cover all four rows, its window is screen-capped
(CoreGraphics, as `make_positions` — the 4-row figure is ~13″ tall), and the header text sits
on an invisible near-zero-height gridspec title row whose title `tight_layout` measures
exactly — a suptitle plus a hand-estimated rect always drifted between the 12.6″ PNG and the
screen-capped GUI window.

**v1.2.0 (2026-12-22): the GUI stack is de-pyauto'd — `lensfoundry.gui`.**
The Scribbler, its display helpers and the dataset-subplot renderer are vendored into the
core as the `lensfoundry.gui` subpackage, and `autolens` is dropped from the dependencies
(it also leaves both satellites' pyprojects). Motivation: the mask GUI is a hand-work tool
of these repos, and every improvement (the contour outlines, the erase-wins overlap rule
below) had to wait on an upstream release cycle; the vendored Scribbler carries both from
day one. What moved: `gui/scribbler.py` (from PyAutoGalaxy, adapted to plain numpy arrays
with explicit `pixel_scales`/`origin`, erase strokes always painting above add strokes and
a once-only close warning naming any add/erase overlap), `gui/display_util.py`
(radial_median_subtract / mask_boundary / arcsinh_stretch / composite+fold_panels /
mask_regridded_from), `gui/plot_utils.py` (norm_from / _resolve_colormap / imshow_origin,
reading `display_look` instead of a PyAuto config), `gui/dataset_subplot.py` (the 3×3
dataset QC figure reimplemented in matplotlib, reproducing the autolens look — verified
panel-by-panel against the old renderer, S/N colorbar included; S/N clips negatives to
zero, and the panels are zoomed around the unmasked bbox with a 1-px zero-padded buffer as
the old config's zoom_around_mask did), and `positions_io.py` (the autoconf JSON schema
serialised locally, byte-identical to `al.output_to_json` — verified on single-set,
multi-set and empty cases; all 303 tracked positions files parse). make_masks /
make_arc_masks / make_positions now read and write FITS with astropy directly (the mask
FITS keeps its float64 + PIXSCAY/PIXSCAX/ORIGINY/ORIGINX/EXTNAME format). The make_masks
cyan-recolour loop is dropped (the vendored Scribbler's overlay is already a cyan contour),
and make_arc_masks' contaminant overlay is no longer inverted (the contour outlines the
True region, where the old scatter drew the unmasked edge). `--check-noise-map` is gone
from make_dataset_subplots (the autolens Imaging check it gated no longer exists).

**v1.2.0 (2026-12-22): mask outlines are thin vector contours, not pixel burns.**
The contaminant-mask outline in `make_band_overview` was a burned-in black pixel ring on the
mask's inner boundary plus a white halo ring on the KEPT pixels outside it — at the native
WFPC2 (0.0996″) and WFC3/IR (0.1283″) scales that covered ~0.2″ of signal per mask and read
as a chunky band. The outline is now a two-stroke contour at the pixel boundary (white 2.0 pt
at alpha 0.7 under black 0.9 pt), point-width at every plate scale — the Scribbler proposal
outline's own convention. Same change in `make_positions`' as-observed panel (was a burn of
the inner boundary to the stretch top; its isophote panel already used a contour). The
Scribbler's own proposal contour and `make_arc_masks`' dashed contour were already vector.

**v1.2.1 (2026-12-23): PSF kernels centred to their sub-pixel phase.** Two fixes:
`make_psf.oversampled_to_kernel` samples the ePSF at the exact sub-pixel core position
by cubic interpolation (was rounded to the nearest oversampled sample — the one
broadened-fallback product, HST J1213+6708 f814W, sat 0.39 px off), and
`make_psf_inject.inject_frame` renders injected stars at the raw pixel position instead
of the frame-aware `world_to_pixel` (the FK5→ICRS transform, ~25 mas ≈ 0.5 ACS px on
ICRS-tagged frames, offset every injected star on the three mixed-RADESYS HST bands —
J1143-0144 f814W, J0217-0513 f606W/f814W; the science mosaics were clean). The HST
satellite rebuilt the four kernels (PR lensfoundry-hst#20); all 303 HST kernels now
centred ≤0.16 px.

**v1.3.0 (2026-12-25): one PSF wing per camera and filter, sky-only weights, CRDS pinned.** `psf_wing` replaces the
star-stack hybrids (HST route). `make_stamps` adds the source noise to mosaics marked `WHTMODEL='SKY'`.
`make_psf_inject.use_science_crds` pins CRDS to the context of the band's science mosaic (`lens_products.json`), so the
injected frames are aligned as the science was; a `CRDS_CONTEXT` set by the user wins, with a warning when it differs.
Checked on 14 JWST bands covering all six filters: `psf.fits` is bit-identical to the shipped kernels. JWST star-built kernels
(checks only) keep signed noise in their wings: the wing clean-up runs on the HST route only.

## Conventions (settled — do not reopen)

- **2026-11-30 decisions**: core v1.0.0 gets EVERYTHING (all the union merges, not
  just the GUI stack); satellites do a FULL import rewrite (`lensfoundry.*`), no shim
  files; `make_dataset_subplots` merges into v1.
- **HST supersedes** wherever the repos conflict; JWST-only ideas worth keeping are
  union-merged in (see the inventory's list).
- **Orientation: North DOWN, East LEFT everywhere** (`display_look.ORIGIN = 'upper'`).
- **`stamp_paths` stays per-repo** (2026-11-29), reached through the profile seam.
- The seam: core modules write `from lensfoundry import profile as mast_target_names`
  and `from lensfoundry.profile import stamp_paths`; `ws_path =
  mast_target_names.ws_path`. Telescope policy lives behind optional profile attributes
  (e.g. `ARC_BANDS`, `MOSAIC_GROUPS`) with HST defaults or loud failure — never silent
  cross-repo fallbacks.
- Merge style: keep the extracted files diff-minimal against the satellites' copies
  (imports/ws_path only), and record every behavior change in the commit message.
- Verification bar: imports + profile resolution from BOTH checkouts, and parity checks
  against the repo versions (discovery lists, pixel-identical renders) before each
  commit.
- **`software_changelog.md` is the software-side history (2026-12-22).** Tracked at the
  repo root, newest first, at the level of the philosophical changes — the design
  decisions and what they mean for the satellites, not every line. On every release:
  add its entry at the top. (The core has no Zenodo record; the satellites mirror the
  cumulative changelog into their software records' descriptions — see their
  AGENTS.md.)
