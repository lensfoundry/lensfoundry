# lensfoundry — the shared core (AGENTS.md)

The core package of the lensfoundry strong-lens reduction repos, extracted 2026-11-30
from the two satellites: `lensfoundry-hst` (`lensfoundry-hst`)
and the JWST repo (`JWST_lenses_data_reduction`, to become
`lensfoundry-jwst`). **Local and unpublished** (no GitHub remote yet); publication —
GitHub `lensfoundry/lensfoundry` + Zenodo software DOI, no PyPI — is campaign step 3 in
the internal release plan (unpublished) (*The 2026-11-29 publication campaign*), and the
full design/decision record is `internal docs/
core_split_plan.md` (read it first) and `divergence_inventory.md`
(the per-file merge verdicts).

## State (2026-11-30)

Done and committed: the skeleton (`pyproject.toml` src-layout, hatchling; MIT LICENSE;
CITATION.cff with the known Zenodo traps avoided — unquoted `date-released`, single
`license`), `profile.py` (the seam), and these extractions/merges, each smoke-tested or
verified from both satellite checkouts (the core is `uv pip install -e`'d into both
venvs):

- The 2026-11-28 byte-identical GUI stack: `positions_io`, `display_look`, `info_json`
  (verbatim), `isophote_model`, `make_band_overview`, `make_masks`, `make_positions`,
  `choose_best_band`, `choose_primary_band`, `make_arc_masks` (seam lines only).
- Small merges: `mmap_fits_write` (verbatim), `mosaic_groups` (JWST mechanism + the HST
  tables transitional as `_HST_GROUPS` — they move to the HST profile at the re-point),
  `detect_arcs` (HST's detector; band tables via the profile hook `ARC_BANDS` =
  (ref, src) — the NIRCam "sign flip" is a band assignment: the source band is the LW
  one, the colour math is unchanged; JWST with no declared hook fails loudly, parity
  with its old placeholder).
- `make_dataset_subplots` (union; discovery is a layout-agnostic os.walk so neither
  satellite needs the other's glob helper; the gitignore guard checks the DIRECTORY —
  where bulk products are untracked, every sci file is ignored while the band dir is
  not; provenance records both `bcfill` and `variant`; `drizzle_pass` falls back to
  `'single'`; `--include-ignored` is now a real flag).

Still to do, in order: `make_stamps` (+ `measure_corr_factor`, which imports its
`find_products`) → the PSF stack (`make_psf`, `psf_models`, `make_psf_inject`,
`psf_star_check`) → satellite import rewrites (Sam's call: FULL rewrite, no shims) →
publish → satellite releases (JWST software v1.0.0 minted as the split architecture;
HST a post-split feature release).

## Conventions (settled — do not reopen)

- **Sam's 2026-11-30 decisions**: core v1.0.0 gets EVERYTHING (all the union merges, not
  just the GUI stack); satellites do a FULL import rewrite (`lensfoundry.*`), no shim
  files; `make_dataset_subplots` merges into v1.
- **HST supersedes** wherever the repos conflict; JWST-only ideas worth keeping are
  union-merged in (see the inventory's list).
- **Orientation: North DOWN, East LEFT everywhere** (`display_look.ORIGIN = 'upper'`).
- **`stamp_paths` stays per-repo** (Sam, 2026-11-29), reached through the profile seam.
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
