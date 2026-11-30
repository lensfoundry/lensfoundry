"""Per-sample (group_name -> filter-precedence-list) mosaic groups for make_mosaics.py,
make_psf_mosaics.py and the QC grids, so a lens contributes exactly one panel per group.

Union merge, 2026-11-30 (divergence inventory: "HST's group tables are profile data;
JWST's disk-glob fallback with channel ordering is the better mechanism"):

- The group TABLES are telescope data. A satellite declares them as `MOSAIC_GROUPS` on
  its profile module; until the HST satellite is re-pointed, its table lives here as
  `_HST_GROUPS` (transitional). `f606W` (a split lens's primary, longer-exptime visit
  for J0728+3835/J0822+2652, or the only visit for every other WFPC2 lens) always wins
  over `f606W_visit2` (its shorter second visit). WFPC2 F606W and ACS F555W were merged
  into one group (`f606W_f555W`) until 2026-11-26, when Sam split them; gallery's
  WFC3/UVIS filters never merge. NIRCam needs no groups.
- The FALLBACK (a sample with no declared table, e.g. HST's dinos/sl2s, or a new filter
  added later) is the JWST mechanism: one singleton group per filter directory found on
  disk. The core orders it by pivot wavelength (FILTER_UM), where the HST repo's own
  fallback sorted alphabetically -- the panel order of ungrouped samples changes
  accordingly.
"""
import os

from lensfoundry import profile
from lensfoundry.make_band_overview import FILTER_UM

_SLACS_GROUPS = {
    'f814W':       ['f814W'],
    'f606W':       ['f606W', 'f606W_visit2'],
    'f555W':       ['f555W'],
    'f160W':       ['f160W'],
    'f450W':       ['f450W'],     # WFPC2, swells J1103+5322 only
}
# swells adds the 2026-11-09 SWELLS-only lenses: GO-11978 WFPC2 F450W (J1203+2535's split
# visit included) and GO-12292 ACS F435W.
_SWELLS_GROUPS = dict(_SLACS_GROUPS)
_SWELLS_GROUPS['f450W'] = ['f450W', 'f450W_visit2']
_SWELLS_GROUPS['f435W'] = ['f435W']
_GALLERY_FILTERS = ['f438W', 'f606W', 'f814W']   # F225W/F275W products deleted 2026-09-29

# Transitional: moves to the HST satellite's profile module (as MOSAIC_GROUPS) at the
# re-point. dinos and sl2s were never listed -- they use the disk fallback, as now.
_HST_GROUPS = {
    'slacs':       _SLACS_GROUPS,
    'swells':      _SWELLS_GROUPS,
    'gallery':     {f: [f] for f in _GALLERY_FILTERS},
    'bells':       {'f814W': ['f814W']},
}


def _filter_sort_key(filt):
    return (FILTER_UM.get(filt, 99.0), filt)


def groups_for_sample(sample, stamps_dir):
    """(group_name -> precedence list) for `sample`. A satellite-declared MOSAIC_GROUPS
    table wins, then the transitional HST table, else one singleton group per filter
    directory found on disk (a directory holding a stamp<S>_sci.fits), in
    pivot-wavelength order."""
    tables = getattr(profile, 'MOSAIC_GROUPS', None) or _HST_GROUPS
    if sample in tables:
        return tables[sample]
    filts = set()
    for root, _dirs, files in os.walk(stamps_dir):
        if any(f.startswith('stamp') and f.endswith('_sci.fits') for f in files):
            filts.add(os.path.basename(root))
    return {f: [f] for f in sorted(filts, key=_filter_sort_key)}
