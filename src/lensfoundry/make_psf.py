#!/usr/bin/env python
"""
Build a per-lens, per-filter PSF from the drizzled/resampled mosaics for strong-lens
modelling.

    uv run python -m lensfoundry.make_psf --lens J0252+0039 --filt f814W        # from lensfoundry-hst
    uv run python -m lensfoundry.make_psf --lens SPT2147-50 --filt F444W        # from lensfoundry-jwst

The canonical PSF (--method auto, the default, and model) is the model PSF injected into
every science frame at the lens and drizzled/resampled exactly as the science was
(make_psf_inject), wherever a model exists: ACS/WFC the focus-diverse ePSF (else STDPSF),
WFC3/IR and the gallery UVIS bands STDPSF, WFPC2 the MAST PSF-database ePSF (HST); STPSF
with its charge diffusion calibrated against the real stars (JWST; psf_star_check). It is
canonical because a kernel built from bright field stars is not the PSF a faint extended
source sees in a drizzled image (their cores' ERR/ivm weights vary frame to frame with
sub-pixel phase): against the model injected at the lens on the lens's own frames and
weights, a point-sampled ePSF's core is 11-21% too peaked (ACS, UVIS, IR closure tests),
and a Sersic lens galaxy drizzled through the real frames is recovered by the injected
kernel with its true size and index where every star-built kernel biases R_e by 10-35%
(AGENTS.md *PSF generation*; the JWST repo's finding 4).

The empirical ePSF from the field stars is built beside it as the CHECK
(psf_kernel_empirical.fits, `empirical_check` in the record), and SHIPS only with
--method empirical, or if the
injection fails: isolated field stars in the full science mosaic, postage stamps, an
oversampled effective PSF (ePSF) with photutils (DAOStarFinder -> extract_stars ->
EPSFBuilder), point-sampled to the image scale (its samples are already pixel-integrated),
with the measured sky residual removed (HST) or only the wing pedestal in excess of the
model's own wing removed (JWST). --pool builds one ePSF from every lens of a survey
sample as a check (lens_psf_pooled.json); it writes no stamp dir.

Model route (fallback): when a field has too few usable stars (< --min-stars), a
diverged ePSF or wings failing the pedestal/scatter gate, or with --method model, build
a model PSF at the deflector position via the profile's psf_models (ACS: focus-diverse
ePSF, else STDPSF; WFPC2 F606W: the MAST PSF-database ePSF, else STDPSF; WFC3/IR and
WFC3/UVIS: STDPSF, UVIS at each exposure's own focus -- HST route) and auto-chain
make_psf_inject so the canonical kernel is drizzle-broadened. The library grids fade out ~6 px
from the core, so lensfoundry.psf_wing then adds the wing measured on the stars of every field
of that camera and filter (HST route). The JWST route
injects STPSF first (make_psf_inject
.injected_kernel) and falls back to the analytic STPSF + drop box (PSFMETH='model_stpsf')
if the injection fails.

Outputs (data/psf/<sample>/.../<lens>/<filt>/):
  * psf_kernel.fits  -- image-scale, odd, unit-sum: a drop-in al.Kernel2D at the band
                        pixel scale (an ePSF is point-sampled from the in-memory oversampled
                        build, which is not itself written to disk -- nothing reads it back).
  * psf_kernel_empirical.fits -- on a model-tier product, the field-star ePSF (the check).
  * psf_kernel_phase_std.fits -- on an injected product, the sub-pixel-phase scatter.
  * psf.png          -- QA panel: selected-star montage, the kernel, and a radial profile.

The trimmed, modelling-ready kernel (psf.fits, plus its _err/_analytic
siblings) goes to stamp_paths.psf_stamp_dir(): the band's stamp dir, beside the
sci/noise/mask a fit consumes. One kernel per band, and NOT keyed on stamp size -- it is
trimmed by amplitude, a property of the band, so a --size variant stamp pairs with this
same kernel in the default-size tree.

Records the build in info/provenance/lens_psf.json (method, n_stars, fwhm_pix, oversample,
kernel_size); no data for a filter records null and exits 0, matching the other scripts.

── This is the lensfoundry-core union of the two satellites' make_psf.py (2026-11-30) ──
Telescope policy comes through the profile seam (see profile.py):
  profile.STAMP_SOURCE       'drizzle' (default; HST: the data/drizzled tree's per-pass
                             mosaics) | 'i2d' (JWST: the resampled i2d, one pass)
  profile.PSF_MODEL_ROUTE    'hst' (default; analytic model tier, then the injection
                             chain and the hybrid kernel) | 'jwst' (inject-STPSF first,
                             analytic-drop-box fallback, model_vs_stars+phase error map)
  profile.PSF_INSTR          per-instrument default tables (default: the HST cameras)
  profile.PSF_BASE           dict merged over the shared _BASE defaults
  profile.PSF_SATLEVEL       saturation full-well table (default: the HST cameras)
  profile.PSF_GATE_FWHM_ARCSEC / profile.PSF_FWHM_ARCSEC
                             per-filter gate-FWHM tables (JWST; empty default: the
                             instrument row's psf_fwhm is used)
  profile.PSF_TRIM_THRESHOLD amplitude trim threshold (default 1e-3; JWST 3e-4 -- 1e-3
                             kept only 95% of the F115W flux)
The model tier itself stays per-satellite (STDPSF/focus-diverse/MAST-DB vs STPSF) and is
reached as lensfoundry.profile.psf_models; the shared geometry/blur utilities
(remove_detached_components, analytic_drop_broaden, ...) are lensfoundry.psf_models.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.modeling import fitting, models
from astropy.nddata import NDData, block_reduce
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astropy.visualization import (AsinhStretch, ImageNormalize, LinearStretch,
                                   LogStretch, PercentileInterval)
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.background import Background2D, MedianBackground
from photutils.centroids import centroid_com
from photutils.detection import DAOStarFinder
from photutils.psf import EPSFBuilder, extract_stars
from scipy.ndimage import map_coordinates

from lensfoundry import info_json
from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths
from lensfoundry.profile import psf_models             # the satellite's model tier
from lensfoundry.psf_models import remove_detached_components, analytic_drop_broaden
# Reuse the canonical product locator and the coordinate resolver (the drizzle source)
# and the profile's catalogue position hook. Importing make_stamps is safe: its work is
# under __main__.
from lensfoundry.make_stamps import find_products, _has_products, catalogue_coord

ws_path = mast_target_names.ws_path   # the satellite checkout's root, through the profile seam
# HST_INFO_DIR: per-shard private info dir for parallel kernel rebuilds
# (concurrent info_json.update calls tear shared JSONs); unset = the checkout's info/.
_INFO_ROOT = os.environ.get('HST_INFO_DIR') or os.path.join(ws_path, 'info')


def _policy(name, default):
    """An optional telescope-policy attribute of the satellite's profile module; the
    default is the HST behaviour (a profile that never heard of the attribute runs as
    the HST repo always has)."""
    return getattr(mast_target_names, name, default)


# ── Per-instrument defaults ─────────────────────────────────────────────────────
# Keyed on a normalised instrument label (see instrument_key). WFPC2's drizzled primary
# header records DETECTOR=PC (the aperture, not the chip -- the lens is on WF3), so WFPC2
# is keyed on INSTRUME alone. Every value here is overridable by info/overrides/psf_stars.json and
# then by an explicit CLI flag; the drizzled pixel scale is read from the WCS, not stored.
# The tables are the HST defaults; a profile replaces/extends them via PSF_INSTR /
# PSF_BASE / PSF_SATLEVEL / PSF_GATE_FWHM_ARCSEC / PSF_FWHM_ARCSEC (JWST declares its
# NIRCAM/SW + NIRCAM/LW rows and per-filter gate FWHMs there).
_BASE = dict(
    threshold_scale=5.0,     # detection threshold = this x sigma-clipped background std
    min_stars=3,             # fewer usable stars than this -> model fallback
    kernel_size=31,          # odd size of the delivered image-scale kernel (pixels)
    lens_mask_radius=5.0,    # arcsec circle around the deflector, masked out of detection
    maxiters=15,             # EPSFBuilder iterations
    fwhm_tol_lo=0.75,        # per-candidate fitted FWHM must exceed this x psf_fwhm
    fwhm_tol_hi=1.2,         # ...and stay below this x psf_fwhm (rejects galaxies / CRs). With
                             # psf_fwhm the RESAMPLED MODEL's _fit_stamp_shape FWHM (2026-11-03;
                             # was a looser guess x1.4): genuine stars fit 0.99-1.07x their
                             # injected twins, compact galaxies 1.24-1.35x, and the old bounds
                             # (ACS 2.8 px, UVIS 3.36 px against models of 1.92 and 2.11 px) let
                             # 4 of 25 and 6 of 25 selected "stars" in at 1.15-1.35x
    max_ellip=0.15,          # reject elongated objects (edge-on galaxies, streaks)
    min_snr=30.0,            # absolute peak-S/N floor for a PSF-grade star. A 5-sigma
                             # DAO detection is not a PSF star: on star-poor fields the
                             # only round detections are ~5-sigma noise blobs (measured
                             # peak-S/N 4-6 on J0252 F606W) that build a pure-noise ePSF.
                             # This absolute gate drops them so the field goes to the
                             # model, while real stars (peak-S/N hundreds) are kept.
    flux_floor_frac=0.05,    # drop stars fainter than this x the brightest kept star:
                             # EPSFBuilder normalises each star by its flux, so a faint
                             # star's background noise is amplified into the ePSF wings.
    pedestal_bad=3.0e-3,     # empirical wing pedestal (median of the outer annulus / peak)
                             # above this -> poor build, fall back to the model. Chosen to
                             # pass every ACS/F555W empirical build (worst ~2.6e-4) and the
                             # good F160W builds (<=1.2e-3) while dropping bad ones (J0936
                             # 6.6e-3). See wing_stats / the hybrid gate in main().
    scatter_bad=3.0e-3,      # empirical wing scatter (std of the outer annulus / peak)
                             # above this -> poor build. Worst clean ACS ~2.0e-3; catches
                             # the noisy F160W builds (J0936 7.8e-3, J0946 6.6e-3).
    crowd_sep_frac=1.0,      # candidate-pair rejection radius, as a fraction of star_size
                             # (the extract_stars() stamp width). DAOStarFinder's own
                             # min_separation (below, ~0.5x star_size) only keeps it from
                             # double-detecting one blended peak; it does not know the
                             # downstream stamp size, so two accepted detections can still
                             # sit close enough for their star_size stamps to overlap and
                             # contaminate each other's wings. 1.0 = stamps never overlap.
)
# `fwhm` is the DAOStarFinder detection kernel; `psf_fwhm` is the true stellar PSF FWHM
# (pixels, at the drizzled scale) that the per-candidate shape cut selects around --
# distinct because detection tolerates a coarser kernel than the star/galaxy separation.
# oversample=2: SLACS fields yield only ~10-20 usable stars, so a 4x-oversampled ePSF
# has too many pixels per constraining star and comes out noisy. 2x is well-matched to
# these (near-)critically-sampled drizzled grids and much more robust; raise per lens via
# --oversample or info/overrides/psf_stars.json where a field is unusually star-rich.
# wing_radius (output px): where the HYBRID kernel switches from the injected model (core)
# to the field-star ePSF (wing) -- see hybrid_kernel. Set from the closure tests of
# 2026-11-03: the ERR-weight artefact that deforms a star-built ePSF's core has deposited all
# its displaced flux inside 13 px on ACS/UVIS (closure EE reaches 1.000 by r = 14) and ~13 px
# on F160W, and the model ePSFs hold < 0.1% of their flux beyond 12 px (ACS/UVIS), so beyond
# these radii the ePSF carries only real light and the model none. None: no hybrid (WFPC2
# fields have no usable stars; NIRCam -- the JWST route injects the full model, no hybrid).
_INSTR = {
    'ACS/WFC': dict(fwhm=2.5, psf_fwhm=1.95, oversample=2, star_size=51, max_stars=25, wing_radius=12,
                    min_sep=25.0, sharplo=0.3, sharphi=1.0, roundlo=-0.7, roundhi=0.7),
    'WFC3/IR': dict(fwhm=2.8, psf_fwhm=3.55, oversample=2, star_size=41, max_stars=25, wing_radius=13,
                    # 3.55 px is the real F160W stars' gate FWHM (3.46 for the uncalibrated
                    # STDPSF twins); the x1.2 window then spans 2.7-4.3 px
                    min_sep=20.0, sharplo=0.2, sharphi=1.0, roundlo=-0.7, roundhi=0.7),
    # star_size=35 (smaller than ACS): WFPC2 fields are star-poor and EPSFBuilder diverges
    # on a 51px stamp with only ~3 stars but converges on 35px (verified J0252+0039 F606W).
    'WFPC2':   dict(fwhm=2.5, psf_fwhm=4.5, oversample=2, star_size=35, max_stars=25, wing_radius=None,
                    min_sep=25.0, sharplo=0.3, sharphi=1.0, roundlo=-0.7, roundhi=0.7),
    # WFC3/UVIS (BELLS GALLERY): a two-CCD optical detector like ACS/WFC, drizzled at the
    # native 0.0396"/px. psf_fwhm is the resampled STDPSF's gate FWHM (2.11 px on the F475X
    # twins, 2026-11-03; the [0.75,1.2]x shape window brackets the 2.0-2.3px star locus) and
    # the DAO detection kernel 2.8. The wide UVIS field (~162") is star-rich, so
    # the empirical build is the norm. flux_floor_frac is lowered to 0.02 (from the 0.05
    # base): these fields routinely contain one very bright (near-saturated) star whose flux
    # sets the 5%-floor high enough to discard a dozen genuinely good, high-S/N mid-range
    # stars -- the "brightest star collapses the flux floor" trap. 0.02 keeps them.
    'WFC3/UVIS': dict(fwhm=2.8, psf_fwhm=2.1, oversample=2, star_size=51, max_stars=25, wing_radius=12,
                      min_sep=25.0, sharplo=0.3, sharphi=1.0, roundlo=-0.7, roundhi=0.7,
                      flux_floor_frac=0.02),
}
# The drizzle scale (arcsec/px) each _INSTR row's pixel-dimensioned values (fwhm,
# psf_fwhm) were tuned at. resolve_params rescales them when a band's mosaic is on a
# different grid (scale/kernel test variants, native-scale products): without this a
# 2x coarser mosaic's shape gate expects 2x-broader "stars" and selects compact galaxies
# (J0819+4534 f160W_native selected 25 of them, 2026-12-18).
_INSTR_SCALE = {'ACS/WFC': 0.05, 'WFC3/IR': 0.06, 'WFPC2': 0.05, 'WFC3/UVIS': 0.0396}


def _tables():
    """The resolved parameter tables: the HST defaults above, with the profile's optional
    overrides applied (PSF_BASE is merged over _BASE; PSF_INSTR / PSF_SATLEVEL /
    PSF_GATE_FWHM_ARCSEC / PSF_FWHM_ARCSEC replace the defaults outright)."""
    base = dict(_BASE)
    base.update(_policy('PSF_BASE', {}) or {})
    instr = _policy('PSF_INSTR', None) or _INSTR
    satlevel = _policy('PSF_SATLEVEL', None) or _SATLEVEL
    gate = _policy('PSF_GATE_FWHM_ARCSEC', None) or {}
    jdox = _policy('PSF_FWHM_ARCSEC', None) or {}
    return base, instr, satlevel, gate, jdox


# Detector full well in the mosaic's native per-frame units (ACS/UVIS FLC: electrons; WFPC2
# c0m: DN, 12-bit ADC). A candidate whose drizzled peak exceeds SAT_PEAK_FRAC x full well /
# the LONGEST frame exposure is saturated in at least one frame (DQ 256 is drizzled in as
# "good", so nothing upstream removes it) and must not enter the ePSF. 0.5 allows for the
# drizzle-lowered peak and the flat top: a star just at full well in the longest frame lands
# at ~0.7-0.9 of sat/dexp in the mosaic. Losing an unsaturated star in the top half of the
# dynamic range is harmless (the ePSF is flux-normalised); admitting a saturated one is not.
# WFC3/IR: up-the-ramp fitting handles saturation, no gate. Found 2026-09-29 on the pixfrac
# 1.0 gallery rebuild: J0742+3341 f814W's 195 e-/s saturated star had failed the shape gate
# by accident at pixfrac 0.7, passed it at 1.0, set the 2% flux floor (8 -> 4 stars) and
# went into the ePSF. Overridable via info/overrides/psf_stars.json `satlevel` / `max_peak`.
# NIRCam (JWST): saturated pixels are flagged in the ramp and come out of resample as NaN
# holes, which the shape gate rejects; no mosaic-peak gate is possible in MJy/sr without
# the per-frame exposure, so None.
_SATLEVEL = {'ACS/WFC': 84700.0, 'WFC3/UVIS': 70000.0, 'WFPC2': 4095.0, 'WFC3/IR': None}
SAT_PEAK_FRAC = 0.5


def saturation_peak(inst_key, sci_hdr, overrides):
    """Mosaic peak (per-second units) above which a candidate is saturated, or None."""
    if 'max_peak' in overrides:
        return overrides['max_peak']
    sat = overrides.get('satlevel', _tables()[2].get(inst_key))
    dexp = [v for k, v in sci_hdr.items() if k.startswith('D') and k.endswith('DEXP')]
    if not sat or not dexp:
        return None
    return SAT_PEAK_FRAC * float(sat) / max(float(v) for v in dexp)


def instrument_key(hdr):
    """Normalised instrument label for the defaults table.

    NIRCam (JWST i2d mosaics) keys on CHANNEL (SHORT -> NIRCAM/SW, LONG -> NIRCAM/LW).
    WFPC2's drizzled primary header carries DETECTOR=PC (the full-field aperture centres
    the target on WF3; DETECTOR names the aperture, not the chip), so key WFPC2 on
    INSTRUME alone. ACS/WFC3 use INSTRUME/DETECTOR. With neither header (a stripped JWST
    SCI extension), fall back to the filter's channel via the profile.
    """
    ch = str(hdr.get('CHANNEL', '')).strip().upper()
    if ch in ('SHORT', 'LONG'):
        return 'NIRCAM/SW' if ch == 'SHORT' else 'NIRCAM/LW'
    inst = hdr.get('INSTRUME', '').strip()
    det = hdr.get('DETECTOR', '').strip()
    if inst == 'WFPC2':
        return 'WFPC2'
    if inst:
        return f'{inst}/{det}'
    filt = str(hdr.get('FILTER', '')).strip().upper()
    return f'NIRCAM/{mast_target_names.channel(filt)}'


def resolve_params(inst_key, json_entry, cli):
    """Merge parameter sources: instrument defaults < JSON override < explicit CLI flag.

    With per-filter gate tables declared (the JWST profile's PSF_GATE_FWHM_ARCSEC /
    PSF_FWHM_ARCSEC) and the pixel scale stashed on the cli (both prepare_field routes
    stash it), the selection gate's psf_fwhm is the filter's resampled-model FWHM in
    output pixels; a filter known only to the JDox table keeps the looser 1.4 tolerance.
    With no gate tables (the HST profile), a scale stashed on the cli instead rescales the
    instrument row's pixel-dimensioned values (fwhm, psf_fwhm) from the reference drizzle
    scale they were tuned at (_INSTR_SCALE) — a no-op on the canonical grids, and what
    keeps a scale/kernel variant or a native-scale product's shape gate on real stars
    rather than on compact galaxies.
    """
    base, instr, _, gate, jdox = _tables()
    if inst_key not in instr:
        raise KeyError(f'no PSF defaults for instrument {inst_key!r}; add it to the '
                       f'profile PSF_INSTR table')
    params = {**base, **instr[inst_key]}
    filt = str(getattr(cli, 'filt', '')).upper()
    scale = getattr(cli, '_scale', None)
    if scale and filt in gate:
        params['psf_fwhm'] = max(1.2, gate[filt] / scale)
    elif scale and filt in jdox:
        params['psf_fwhm'] = max(1.2, jdox[filt] / scale)
        params['fwhm_tol_hi'] = 1.4
    elif scale and inst_key in _INSTR_SCALE:
        # No per-filter gate table: rescale the instrument row's pixel-dimensioned
        # values from the drizzle scale they were tuned at (no-op at that scale).
        ratio = _INSTR_SCALE[inst_key] / scale
        params['fwhm'] = params['fwhm'] * ratio
        params['psf_fwhm'] = max(1.2, params['psf_fwhm'] * ratio)
    # JSON override: any key in params that the per-lens entry sets.
    for k in list(params):
        if k in json_entry:
            params[k] = json_entry[k]
    # CLI override: argparse leaves tunables as None unless the user passed them.
    for k in list(params):
        v = getattr(cli, k, None)
        if v is not None:
            params[k] = v
    return params


# ── Masking and star selection ──────────────────────────────────────────────────
def build_mask(shape, wht_data, wcs, coord, scale_arcsec, lens_mask_radius,
               edge_margin):
    """Boolean mask of pixels excluded from star detection.

    Masks (a) a circle of `lens_mask_radius` arcsec around the deflector so the lens
    galaxy is never mistaken for a star, (b) zero-weight pixels (chip gaps / no coverage)
    from the drizzle WHT map, and (c) a frame-edge margin so extracted stamps stay in
    bounds. Replaces the notebook's hand-typed NaN rectangles.
    """
    ny, nx = shape
    mask = np.zeros(shape, dtype=bool)

    # (a) deflector circle
    px, py = wcs.world_to_pixel(coord)
    r = lens_mask_radius / scale_arcsec
    yy, xx = np.ogrid[:ny, :nx]
    mask |= (xx - px) ** 2 + (yy - py) ** 2 <= r ** 2

    # (b) no-coverage pixels
    if wht_data is not None:
        mask |= ~np.isfinite(wht_data) | (wht_data <= 0)

    # (c) edge margin
    m = int(edge_margin)
    if m > 0:
        mask[:m, :] = True
        mask[-m:, :] = True
        mask[:, :m] = True
        mask[:, -m:] = True

    return mask


def reject_crowded(rows, min_separation):
    """Greedy-by-flux crowding cut: drop any candidate whose extract_stars() stamp would
    overlap an already-kept (brighter) one's stamp.

    `rows` must already be flux-sorted, brightest first (as select_stars sorts them), so
    the brightest of any close pair is always the one kept -- a fainter neighbour is
    dropped in favour of it rather than either being silently mixed into the ePSF. Distance
    is Euclidean, `min_separation` is normally `star_size` (see crowd_sep_frac): a Euclidean
    cut at the full stamp width is a conservative (not exact-square) non-overlap test, which
    is the right side to err on for a "don't contaminate the wings" gate.
    """
    kept = []
    for x, y, flux in rows:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_separation ** 2 for kx, ky, _ in kept):
            kept.append((x, y, flux))
    return kept


def _in_any_box(x, y, boxes):
    for b in boxes:
        x0, x1, y0, y1 = b
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _fit_stamp_shape(data, x, y, psf_fwhm):
    """Fit a 2D Gaussian to a small window around (x, y); return (fwhm, ellip, centered).

    Measured on a window ~6 PSF-widths across: wide enough that a resolved galaxy's
    extended light inflates its fitted FWHM (and so fails the upper bound), which an
    11-pixel window around a compact nucleus does not. `centered` guards against the fit
    locking onto an off-centre companion. Returns None if the fit fails or the window
    falls off the frame.
    """
    win = max(15, int(round(6 * psf_fwhm)) | 1)   # odd
    half = win // 2
    ix, iy = int(round(x)), int(round(y))
    ny, nx = data.shape
    if not (half <= ix < nx - half and half <= iy < ny - half):
        return None
    stamp = data[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(float)
    stamp = stamp - np.median(stamp)          # local background
    yy, xx = np.mgrid[:win, :win]
    g0 = models.Gaussian2D(amplitude=max(stamp[half, half], 1e-6),
                           x_mean=half, y_mean=half,
                           x_stddev=psf_fwhm / 2.355, y_stddev=psf_fwhm / 2.355)
    try:
        fit = fitting.TRFLSQFitter()(g0, xx, yy, stamp, maxiter=200)
    except Exception:
        return None
    sx, sy = abs(fit.x_stddev.value), abs(fit.y_stddev.value)
    if not (np.isfinite(sx) and np.isfinite(sy)) or (sx + sy) <= 0:
        return None
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(sx * sy)
    ellip = abs(sx - sy) / (sx + sy)
    centered = (abs(fit.x_mean.value - half) < 2.0 and abs(fit.y_mean.value - half) < 2.0)
    return fwhm, ellip, centered


def select_stars(data, mask, params, overrides, star_size):
    """Detect and filter isolated field stars; return an (x, y) table plus a QA dict.

    Detection uses DAOStarFinder with a background-sigma threshold and per-instrument
    sharpness/roundness/min_separation cuts. Because SLACS fields are galaxy-rich and the
    brightest objects are usually galaxies (flux-ranking alone picks them), each candidate
    that clears the bounds/mask/exclusion filters is then Gaussian-fit and kept only if its
    FWHM sits near the true stellar PSF FWHM (`psf_fwhm`) with low ellipticity and a
    centred fit -- this is what actually separates stars from galaxies, diffraction
    streaks and cosmic rays. Survivors are ranked by flux and the brightest `max_stars`
    kept.

    `overrides` (from info/overrides/psf_stars.json) is applied last: `exclude` points/boxes remove
    detected stars, `include` points force extra positions in.
    """
    hsize = (star_size - 1) // 2
    mean, median, std = sigma_clipped_stats(data, mask=mask, sigma=3.0)
    threshold = params['threshold_scale'] * std
    psf_fwhm = params['psf_fwhm']

    finder = DAOStarFinder(
        threshold=threshold, fwhm=params['fwhm'],
        sharplo=params['sharplo'], sharphi=params['sharphi'],
        roundlo=params['roundlo'], roundhi=params['roundhi'],
        min_separation=params['min_sep'], exclude_border=True)
    sources = finder(data - median, mask=mask)

    qa = {'n_detected': 0 if sources is None else len(sources), 'n_crowded_rejected': 0,
          'n_saturated_rejected': 0}
    max_peak = params.get('max_peak')
    if sources is None or len(sources) == 0:
        rows = []
    else:
        # photutils renamed the DAOStarFinder columns (xcentroid -> x_centroid) between
        # the two satellites' pinned versions; take whichever the table carries.
        xcol = 'xcentroid' if 'xcentroid' in sources.colnames else 'x_centroid'
        ycol = 'ycentroid' if 'ycentroid' in sources.colnames else 'y_centroid'
        ny, nx = data.shape
        exclude_pts = overrides.get('exclude', [])
        exclude_boxes = [b for b in exclude_pts if len(b) == 4]
        exclude_points = [b for b in exclude_pts if len(b) == 2]
        tol = params['fwhm'] * 2.0
        lo, hi = params['fwhm_tol_lo'] * psf_fwhm, params['fwhm_tol_hi'] * psf_fwhm
        min_peak = params['min_snr'] * std

        rows = []
        for s in sources:
            x, y = float(s[xcol]), float(s[ycol])
            ix, iy = int(round(x)), int(round(y))
            # bounds: full stamp must be inside the frame
            if not (hsize < x < nx - 1 - hsize and hsize < y < ny - 1 - hsize):
                continue
            # stamp must not overlap the mask (lens galaxy / chip gap / edge)
            sub = mask[iy - hsize:iy + hsize + 1, ix - hsize:ix + hsize + 1]
            if sub.any():
                continue
            # per-lens exclusions
            if _in_any_box(x, y, exclude_boxes):
                continue
            if any((x - ex) ** 2 + (y - ey) ** 2 <= tol ** 2 for ex, ey in exclude_points):
                continue
            # absolute peak-S/N: reject faint noise blobs before the shape fit
            peak = float(data[iy - 2:iy + 3, ix - 2:ix + 3].max())
            if peak < min_peak:
                continue
            # saturated in at least one frame (see the SATLEVEL table): never a PSF star
            if max_peak is not None and peak > max_peak:
                qa['n_saturated_rejected'] += 1
                continue
            # star/galaxy separation by fitted shape
            shape = _fit_stamp_shape(data, x, y, psf_fwhm)
            if shape is None:
                continue
            fwhm_i, ellip_i, centered = shape
            if not (lo <= fwhm_i <= hi and ellip_i <= params['max_ellip'] and centered):
                continue
            rows.append((x, y, float(s['flux'])))

        rows.sort(key=lambda r: r[2], reverse=True)
        if rows:
            # The flux floor is set by the median of the top 5 when there are >=5
            # candidates, else the brightest (2026-11-18): one super-giant otherwise sets a
            # floor that rejects every other real star -- J1411+5651 kept just 1 of 111
            # gate-passing stars because its brightest is ~20x the second.
            ref = (float(np.median([r[2] for r in rows[:5]])) if len(rows) >= 5
                   else rows[0][2])
            floor = params['flux_floor_frac'] * ref
            rows = [r for r in rows if r[2] >= floor]
        n_before_crowd = len(rows)
        crowd_sep = params['crowd_sep_frac'] * star_size
        rows = reject_crowded(rows, crowd_sep)
        qa['n_crowded_rejected'] = n_before_crowd - len(rows)
        rows = rows[:int(params['max_stars'])]

    qa['n_auto'] = len(rows)

    # Forced include positions (bypass detection, still bounds-checked).
    ny, nx = data.shape
    n_incl = 0
    for pt in overrides.get('include', []):
        x, y = float(pt[0]), float(pt[1])
        if hsize < x < nx - 1 - hsize and hsize < y < ny - 1 - hsize:
            rows.append((x, y, np.nan))
            n_incl += 1
    qa['n_included'] = n_incl

    tbl = Table()
    tbl['x'] = [r[0] for r in rows]
    tbl['y'] = [r[1] for r in rows]
    return tbl, qa


# ── ePSF build and kernel extraction ────────────────────────────────────────────
def build_epsf(data, stars_tbl, star_size, oversample, maxiters):
    """Extract star stamps and build an oversampled ePSF. Returns (epsf, fitted_stars)."""
    nddata = NDData(data=data)
    stars = extract_stars(nddata, stars_tbl, size=star_size)
    builder = EPSFBuilder(oversampling=oversample, maxiters=maxiters,
                          progress_bar=False)
    epsf, fitted_stars = builder(stars)
    return epsf, stars, fitted_stars


def _crop_centered(arr, out, cx, cy):
    """Crop `arr` to (out, out) centred on integer (cx, cy), zero-padding if needed."""
    half = out // 2
    ny, nx = arr.shape
    y0, x0 = int(round(cy)) - half, int(round(cx)) - half
    result = np.zeros((out, out), dtype=float)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(ny, y0 + out), min(nx, x0 + out)
    result[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return result


def validate_epsf(epsf_data, oversample):
    """True if the ePSF looks like a real PSF (finite, positive core peaked near centre).

    With too few or faint stars EPSFBuilder can diverge and drift the peak to a corner
    (seen on a 3-star WFPC2 field). Catching that here lets the caller fall back to the
    model rather than crop an empty region into a garbage kernel.
    """
    arr = np.asarray(epsf_data, dtype=float)
    if not np.all(np.isfinite(arr)) or arr.max() <= 0:
        return False
    ny, nx = arr.shape
    py, px = np.unravel_index(np.argmax(arr), arr.shape)
    # the peak must land within a few image pixels of the centre
    tol = max(4 * oversample, oversample + 2)
    if not (abs(px - nx // 2) <= tol and abs(py - ny // 2) <= tol):
        return False
    # the core must stand well above the ePSF's own outskirt noise (a pure-noise ePSF
    # from junk detections has peak/std of only a few); measure std on the outer frame.
    r = max(ny, nx) // 4
    edge = np.concatenate([arr[:r].ravel(), arr[-r:].ravel(),
                           arr[:, :r].ravel(), arr[:, -r:].ravel()])
    std = np.std(edge)
    return std <= 0 or arr.max() / std >= 15.0


def oversampled_to_kernel(epsf_data, oversample, kernel_size, integrated=True):
    """Reduce an oversampled PSF to an image-scale, unit-sum, odd kernel centred on its core.

    `integrated=True` (the default; a photutils ePSF, or a model ePSF resampled by
    psf_models resample_centered): the samples are ALREADY pixel-integrated -- an ePSF's
    value at an offset is the flux a pixel centred there collects (Anderson & King 2000) --
    so the image-scale kernel is the ePSF POINT-SAMPLED at integer-pixel offsets, every
    `oversample`-th sample through the core sample. Block-summing it (this function until
    2026-11-03, and the JWST repo's until 2026-10-31) integrates over the pixel a second
    time: on a noiseless synthetic closure test with the HST repo's own build it lowered the
    ACS/WFC peak by 12.5%, broadened the radial FWHM by 15% and, because a block of an even
    number of samples has no centre sample, shifted every kernel by +0.25 px in both axes
    (the "0.26 px median kernel offset" once recorded as a measurement floor). Point
    sampling reproduces the truth to < 1% in peak, width and encircled energy, and to
    < 0.01 px (AGENTS.md *PSF generation*; the JWST repo found the same, its AGENTS.md
    *PSF*, finding 1).

    `integrated=False` (a raw optical PSF that has not been integrated over a pixel, e.g.
    STPSF's oversampled model): sum each oversample x oversample block.

    The core is the centroid of a window around the peak, falling back to the peak, then
    to the geometric centre, if a step is degenerate. The point sampling is placed at the
    core's sub-pixel position (cubic interpolation over the oversampled samples), not the
    nearest sample: rounding to the nearest sample leaves the residual phase in the kernel
    (up to 0.25 image px per axis at oversample 2), so every kernel shipped off-centre by
    the ePSF core's own sub-pixel phase -- measured up to 0.32 px core offset on the
    analytic-broadened fallback kernel of J1213+6708 f814W (2026-12-22).
    """
    arr = np.asarray(epsf_data, dtype=float)
    ny, nx = arr.shape
    # locate the core: centroid of a window around the peak, guarding non-finite results
    py, px = np.unravel_index(np.argmax(arr), arr.shape)
    win = max(oversample * 5, 9)
    y0, x0 = max(0, py - win // 2), max(0, px - win // 2)
    # photutils centroid_com returns (x, y) -- COLUMN first. Unpacking it as (y, x) transposes
    # the sub-pixel offset, so the crop below recentres by (dx, dy) instead of (dy, dx) and
    # leaves the kernel off its own array centre by an antisymmetric residual (dy = -dx).
    # That was the bug behind kernels sitting up to 1.7px off centre; measured repo-wide the
    # residual offsets were anticorrelated at -0.76, which is that transposition's signature.
    cx0, cy0 = centroid_com(arr[y0:y0 + win, x0:x0 + win])
    cx, cy = x0 + cx0, y0 + cy0
    if not (np.isfinite(cx) and np.isfinite(cy)):
        cx, cy = float(px), float(py)

    for centre in ((cx, cy), (float(px), float(py)), (nx / 2.0, ny / 2.0)):
        if integrated:
            half = kernel_size // 2
            idx = np.arange(-half, half + 1) * oversample
            ys = centre[1] + idx
            xs = centre[0] + idx
            kernel = map_coordinates(arr, np.meshgrid(ys, xs, indexing='ij'),
                                     order=3, mode='constant', cval=0.0)
            # Only the cubic overshoot of a non-negative (model) PSF may be clipped. A star
            # ePSF's wing is signed noise about a small positive mean: clipping it keeps the
            # positive half and builds a false halo (up to 15% of the flux, 2026-12-23).
            if arr.min() >= -1e-6 * arr.max():
                kernel = np.clip(kernel, 0.0, None)
        else:
            sub = _crop_centered(arr, kernel_size * oversample, *centre)
            kernel = block_reduce(sub, oversample, func=np.sum)
        if kernel.sum() > 0:
            return kernel / kernel.sum()
    raise ValueError('ePSF integrates to <= 0 at every candidate centre; '
                     'cannot normalise a kernel from it')


def trim_kernel_to_amplitude(kernel, threshold=1e-3, min_half=3, backstop=True):
    """Crop a full image-scale kernel to the radius where the azimuthally-averaged PSF
    drops below `threshold` x peak, then renormalise to unit sum.

    With `backstop` (the HST route), every shipped trimmed kernel also passes
    remove_detached_components at the same threshold first (detached blobs are
    contaminants, not PSF; see its docstring). The JWST route runs WITHOUT it:
    the NIRCam kernels carry REAL ring nodes (the hexagonal pupil) that the backstop
    would zero as "detached blobs" (2026-11-28 adjudication in lensfoundry.psf_models).

    This is the amplitude-based extent that matters for a *convolution* kernel: it keeps
    the PSF out to where it still spreads flux above ~this fraction of the peak. It is
    deliberately NOT an enclosed-energy cut -- EE is area-weighted and, being an integral
    of the noisy empirical wing, under-sizes (a 95% EE cut truncates while the PSF is still
    ~1% of peak; see the info/ PSF handbooks and the psf.png log panel). Band-adaptive by
    construction: broad PSFs (F160W, F606W) keep more pixels than the sharp ACS core.
    Returns (odd, centred, unit-sum kernel, its size).
    """
    if backstop:
        arr, n_dropped = remove_detached_components(kernel, threshold)
        if n_dropped:
            print(f'  connectivity backstop: zeroed {n_dropped}px in detached blobs '
                  f'(>= {threshold:g} x peak, not connected to the core)')
    else:
        arr = np.asarray(kernel, float)
    ny, nx = arr.shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[:ny, :nx]
    rint = np.round(np.hypot(xx - cx, yy - cy)).astype(int)
    peak = arr[cy, cx] if arr[cy, cx] > 0 else float(arr.max())
    prof = np.array([arr[rint == k].mean() if (rint == k).any() else 0.0
                     for k in range(rint.max() + 1)])          # azimuthal mean per radius
    below = np.where(prof < threshold * peak)[0]
    half = int(below[0]) if len(below) else int(rint.max())
    half = min(max(min_half, half), cy, cx)                    # never exceed the full kernel
    sub = arr[cy - half:cy + half + 1, cx - half:cx + half + 1]
    if backstop:
        # Re-run the backstop on the CROP (2026-11-18): a blob tethered to the core by a
        # >=threshold bridge that leaves the crop window comes out detached inside it -- the
        # 11 post-campaign kernels with residual edge blobs were exactly this.
        sub, n_dropped_crop = remove_detached_components(sub, threshold)
        if n_dropped_crop:
            print(f'  connectivity backstop (trimmed crop): zeroed {n_dropped_crop}px')
    s = sub.sum()
    return (sub / s if s > 0 else sub), 2 * half + 1


def wing_stats(kernel, inner_frac=0.75):
    """(pedestal_frac, scatter_frac): median and std of the kernel's outer annulus over the
    central peak. The annulus is radius in [inner_frac*half, half] of the full kernel; a
    healthy ePSF wing sits near zero there. Gates poor empirical builds and quantifies the
    residual background the pedestal subtraction removes.
    """
    arr = np.asarray(kernel, float)
    ny, nx = arr.shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[:ny, :nx]
    rint = np.round(np.hypot(xx - cx, yy - cy)).astype(int)
    peak = arr[cy, cx] if arr[cy, cx] > 0 else float(arr.max())
    half = min(cy, cx)
    ann = (rint >= int(inner_frac * half)) & (rint <= half)
    if not ann.any() or peak <= 0:
        return 0.0, 0.0
    return float(np.median(arr[ann]) / peak), float(arr[ann].std() / peak)


def _annulus(shape, inner_frac=0.75):
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[:ny, :nx]
    rint = np.round(np.hypot(xx - cx, yy - cy)).astype(int)
    half = min(cy, cx)
    return (rint >= int(inner_frac * half)) & (rint <= half)


SKY_ANNULUS = (1.5, 2.5)   # x the kernel half-width: where sky_residual_level reads the sky


def sky_residual_level(data, stars_tbl, star_size, annulus=SKY_ANNULUS):
    """The flat background the ePSF inherits from its stars, per pixel, in units of the
    kernel's unit sum: the median over the PSF stars of (sky level in an annulus OUTSIDE the
    star cutout) / (the cutout's sum, which is the flux EPSFBuilder normalises each star by).
    Measured on the background-subtracted mosaic, so it is Background2D's residual under the
    stars, not the sky itself. The annulus is 1.5-2.5 x the kernel half-width (ACS: 1.9-3.1"),
    where the stellar wing is ~1e-5 of the peak (ACS/WFC encircled-energy curve) against the
    1e-4 the ePSF's own outer annulus reads. Returns 0.0 with no usable star.
    """
    half = star_size // 2
    r_in, r_out = annulus[0] * half, annulus[1] * half
    w = int(np.ceil(r_out)) + 1
    ny, nx = data.shape
    yy, xx = np.mgrid[-w:w + 1, -w:w + 1]
    ann = (np.hypot(xx, yy) >= r_in) & (np.hypot(xx, yy) <= r_out)
    levels = []
    for x, y in zip(stars_tbl['x'], stars_tbl['y']):
        ix, iy = int(round(float(x))), int(round(float(y)))
        if not (w <= ix < nx - w and w <= iy < ny - w):
            continue
        big = data[iy - w:iy + w + 1, ix - w:ix + w + 1]
        cut = data[iy - half:iy + half + 1, ix - half:ix + half + 1]
        flux = float(np.nansum(cut))
        if flux <= 0 or not np.isfinite(big[ann]).any():
            continue
        levels.append(float(np.nanmedian(big[ann])) / flux)
    return float(np.median(levels)) if levels else 0.0


def subtract_pedestal(kernel, level=None, reference=None):
    """Remove a flat background from the kernel and renormalise to unit sum. Returns
    (kernel, pedestal_frac), the pedestal as a fraction of the peak.

    EPSFBuilder leaves a flat floor in the ePSF: the residual background under its stars.
    Left in, a ~1e-4-of-peak floor across a 51 px kernel is several percent of the
    (renormalised) flux as a spurious uniform background, and it stops
    trim_kernel_to_amplitude from ever crossing the amplitude threshold.

    Two measured policies, picked by the caller (telescope policy, not a default):

    `level` (per pixel, in units of the unit-sum kernel; HST: from sky_residual_level) is
    the floor to remove -- the residual background OUTSIDE the star cutouts. The kernel's
    own outer annulus is not empty sky: on ACS/WFC it reads 8-13e-5 of the peak where the
    sky residual outside the cutout is 2-3e-5 and the published encircled-energy curve
    puts the real wing at ~4e-5, so the old whole-median rule removed a median 4% of the
    flux on ACS F814W (6% UVIS, 9% F160W), most of it real wing, and renormalised the core
    up by as much (AGENTS.md *PSF generation*; the JWST repo found the same, its finding 5).

    `reference` (a noiseless model kernel, unit sum, at least this size; JWST): only the
    EXCESS of the kernel's annulus median over the model's is removed -- the p that leaves
    the renormalised kernel's annulus at the model's level, p = (m_k - m_r) / (1 - m_r N),
    N the kernel's pixel count (2026-10-30: the whole-median rule removed ~4% of the flux
    on F444W, EE within 10 px 0.943 -> 0.98).

    With neither, the whole median of the outer annulus is removed (the old behaviour).
    A model kernel itself is noiseless and is not passed through this at all.
    """
    arr = np.asarray(kernel, float)
    ny, nx = arr.shape
    cy, cx = ny // 2, nx // 2
    s0 = arr.sum()
    arr = arr / s0 if s0 > 0 else arr
    peak = arr[cy, cx] if arr[cy, cx] > 0 else float(arr.max())
    if level is not None:
        ped = float(level)
    else:
        ann = _annulus(arr.shape)
        m_k = float(np.median(arr[ann])) if ann.any() else 0.0
        if reference is not None:
            ref = _crop_centered(np.asarray(reference, float), ny,
                                 reference.shape[1] // 2, reference.shape[0] // 2)
            ref = ref / ref.sum()
            m_r = float(np.median(ref[ann]))
        else:
            m_r = 0.0
        ped = (m_k - m_r) / (1.0 - m_r * arr.size)
    out = arr - ped
    s = out.sum()
    if s > 0:
        out = out / s
    return out, (float(ped / peak) if peak > 0 else 0.0)


# ── Wing regularisation: no negative flux, no false halo ─────────────────────────
WING_R0 = 5.0        # px: the star-built kernel is untouched inside this radius
WING_SPLITS = 4      # random half-splits of the stars behind the noise estimate


def _nonincreasing(values, weights):
    """Weighted non-increasing isotonic fit (pool adjacent violators)."""
    blocks = []
    for v, w in zip(values, weights):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            w2 = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / w2, w2, a[2] + b[2]])
    return np.concatenate([[v] * n for v, _, n in blocks])


def wing_noise_variance(data, stars_tbl, star_size, oversample, maxiters, level=None,
                        n_splits=WING_SPLITS):
    """Per-pixel noise variance of the star-built kernel, from ePSFs of independent halves of
    the star sample: Var(full) = <(A - B)^2> / 4. None with fewer than 6 stars."""
    n = len(stars_tbl)
    if n < 6:
        return None
    rng, sq = np.random.default_rng(1), []
    for _ in range(n_splits):
        order, halves = rng.permutation(n), []
        for idx in (order[::2], order[1::2]):
            try:
                epsf = build_epsf(data, stars_tbl[np.sort(idx)], star_size, oversample, maxiters)[0]
                halves.append(_kernel_from_epsf(np.asarray(epsf.data, float), oversample,
                                                star_size, level=level))
            except Exception:
                break
        if len(halves) == 2:
            sq.append((halves[0] - halves[1]) ** 2 / 4)
    return np.mean(sq, axis=0) if sq else None


def regularise_wing(kernel, noise_var=None, r0=WING_R0):
    """Remove star-stack noise from a kernel's wing. Returns a unit-sum, non-negative kernel.

    A star-built wing is a small positive profile under larger per-pixel noise. Beyond `r0` the
    kernel becomes profile + s(r) x (kernel - profile): the profile is the azimuthal mean made
    non-increasing and >= 0, and s(r) = 1 - noise / measured variance about it, so real
    structure (diffraction spikes) is kept where the stars measure it and noise is removed where
    they do not. Annular sums are preserved. With no `noise_var` the profile alone is used.

    Validated 2026-12-23 on ePSFs of independent star halves (14 fields): the squared difference
    from the other half falls to 0.50-0.73 of the raw wing's beyond 12 px (0.50 is the limit).
    Clipping the negatives instead leaves 0.56-0.88, and a false halo.
    """
    k = np.asarray(kernel, float)
    n = k.shape[0]
    yy, xx = np.indices(k.shape) - n // 2
    r = np.hypot(xx, yy)
    b = np.floor(r + 0.5).astype(int)
    nb = b.max() + 1
    npix = np.bincount(b.ravel(), minlength=nb)

    def mean(a):
        return np.bincount(b.ravel(), a.ravel(), nb) / npix

    def to_level(a):
        m = mean(a)
        return a * np.where(m > 0, level / np.where(m > 0, m, 1), 0)[b]

    def smooth(a):
        return np.convolve(np.pad(np.asarray(a, float), 2, mode='edge'), np.ones(5) / 5, 'valid')

    level = np.maximum(_nonincreasing(mean(k), npix), 0)
    profile = to_level(np.interp(r, np.arange(nb), level))
    dev = k - profile
    keep = np.zeros(nb)
    if noise_var is not None:
        keep = np.clip(1 - smooth(mean(noise_var) * npix)
                       / np.maximum(smooth(mean(dev ** 2) * npix), 1e-300), 0, 1)
    wing = to_level(np.maximum(profile + keep[b] * dev, 0))
    t = np.clip((r - r0) / 2, 0, 1)
    out = np.maximum(k * (1 - t) + wing * t, 0)
    return out / out.sum()


# ── Empirical PSF uncertainty (bootstrap / jackknife over the star sample) ────────
# The empirical ePSF is built from a handful of field stars (often 3-20, sometimes as few as
# 3), which makes the kernel a point estimate with real, un-propagated uncertainty. We
# estimate a per-pixel PSF error map by resampling the star sample and rebuilding the ePSF:
# bootstrap-with-replacement where there are enough stars, leave-one-out jackknife where there
# are too few for bootstrap to be non-degenerate. Empirical tier only -- the model/injected
# tiers have their own error budgets. See the PSF uncertainty note in AGENTS.md.
JACKKNIFE_MAX_STARS = 6   # < this, bootstrap draws collapse onto 1-2 stars; use jackknife


def _kernel_from_epsf(epsf_data, oversample, star_size, level=None, reference=None,
                      pedestal=True):
    """One ensemble member: oversampled ePSF -> the same full image-scale, unit-sum kernel
    the primary build produces (oversampled_to_kernel, then subtract_pedestal with the
    caller's pedestal policy for an empirical member; `pedestal=False` for a noiseless
    model member), so members are directly comparable to psf_kernel.fits."""
    kernel = oversampled_to_kernel(epsf_data, oversample, star_size)
    if pedestal:
        kernel, _ = subtract_pedestal(kernel, level=level, reference=reference)
    return kernel


def build_epsf_ensemble(data, stars_tbl, star_size, oversample, maxiters, n_boot, rng=None,
                        level=None, reference=None, wing=None):
    """Resample the star sample and rebuild the ePSF per draw for a PSF-uncertainty estimate.

    len(stars_tbl) >= JACKKNIFE_MAX_STARS: bootstrap-with-replacement, `n_boot` draws.
    Fewer: leave-one-out jackknife (n draws), since bootstrap draws degenerate at tiny N.
    Each draw runs the exact primary build (build_epsf) and is validate_epsf-gated; a
    diverged/failed draw is discarded. Returns (kernels, method, n_valid) where `kernels` is a
    list of full image-scale unit-sum kernels (the same post-processing the primary gets).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(stars_tbl)
    if n < JACKKNIFE_MAX_STARS:
        method = 'jackknife'
        index_sets = [[j for j in range(n) if j != i] for i in range(n)]
    else:
        method = 'bootstrap'
        index_sets = [rng.integers(0, n, size=n).tolist() for _ in range(n_boot)]

    kernels = []
    for idx in index_sets:
        if not idx:
            continue
        try:
            epsf, _, _ = build_epsf(data, stars_tbl[idx], star_size, oversample, maxiters)
            cand = np.asarray(epsf.data, dtype=float)
            if validate_epsf(cand, oversample):
                member = _kernel_from_epsf(cand, oversample, star_size,
                                           level=level, reference=reference)
                # the same wing treatment as the shipped kernel (`wing` = (noise_var,))
                kernels.append(member if wing is None else regularise_wing(member, wing[0]))
        except Exception:
            continue                       # a degenerate resample is dropped, not fatal
    return kernels, method, len(kernels)


def _fwhm_spread(kernels, method):
    """Standard error of the per-member kernel FWHM, matching the ensemble estimator
    (jackknife leave-one-out vs bootstrap replicate std). None if < 2 finite FWHMs."""
    fw = np.array([f for f in (measure_fwhm(k) for k in kernels) if f is not None],
                  dtype=float)
    if len(fw) < 2:
        return None
    if method == 'jackknife':
        return float(np.sqrt((len(fw) - 1) / len(fw) * np.sum((fw - fw.mean()) ** 2)))
    return float(fw.std(ddof=1))


def psf_error_map(kernels, method, trim_half):
    """Per-pixel PSF uncertainty from an ensemble of unit-sum kernels.

    Members are co-registered (each re-centred by oversampled_to_kernel) and unit-sum, so the
    spread is already in the kernel's own amplitude units -- NOT renormalised. Bootstrap: the
    standard error is the replicate std, sqrt(SS/(B-1)). Jackknife: the leave-one-out standard
    error sqrt((n-1)/n . SS). Returns (err_full, err_trim, err_frac, fwhm_err): err_trim is
    err_full cropped to the primary kernel's trim window (same `trim_half`, not a fresh
    amplitude cut) so it matches psf.fits pixel-for-pixel; err_frac =
    sqrt(sum(err_full**2)) (integrated relative PSF uncertainty; the kernels sum to 1).
    """
    stack = np.stack(kernels, axis=0)
    m = stack.shape[0]
    ss = np.sum((stack - stack.mean(axis=0)) ** 2, axis=0)
    if method == 'jackknife':
        err_full = np.sqrt((m - 1) / m * ss)
    else:
        err_full = np.sqrt(ss / (m - 1))
    ny, nx = err_full.shape
    cy, cx = ny // 2, nx // 2
    err_trim = err_full[cy - trim_half:cy + trim_half + 1, cx - trim_half:cx + trim_half + 1]
    err_frac = float(np.sqrt(np.sum(err_full ** 2)))
    return err_full, err_trim, err_frac, _fwhm_spread(kernels, method)


def representative_input_cd(inst_key, lens, filt, sample):
    """2x2 CD (deg/detector-pixel) of a contributing exposure, in the detector frame a model
    ePSF lives in -- so a detector-frame model PSF can be rotated into the North-up drizzle
    frame (psf_models._northup_M). Empirical ePSFs need no CD (built from the North-up mosaic).

    WFPC2: the extracted WF3 file under data/drizzle_files (single WF3 chip; carries the
    correct per-visit roll for split-visit products, keyed by the suffixed `filt`). WFC3/IR:
    the calibrated FLT SCI. ACS/WFC: the calibrated FLC first SCI (fallback only -- the
    focus-diverse path reads per-exposure CDs itself). None if none is found.
    """
    def cd_of(hdr):
        if 'CD1_1' not in hdr:
            return None
        return np.array([[hdr['CD1_1'], hdr['CD1_2']],
                         [hdr['CD2_1'], hdr['CD2_2']]], float)

    def first_sci_cd(path):
        with fits.open(path) as h:
            for hd in h:
                if hd.header.get('EXTNAME') == 'SCI':
                    cd = cd_of(hd.header)
                    if cd is not None:
                        return cd
        return None

    if inst_key == 'WFPC2':
        dd = os.path.join(ws_path, 'data', 'drizzle_files', stamp_paths.lens_rel(sample, lens), filt)
        cands = [f for f in sorted(glob.glob(os.path.join(dd, 'wf3_*flt.fits')))
                 if all(t not in os.path.basename(f) for t in ('ivm', 'd2im', 'hlet'))]
        for f in cands:
            cd = first_sci_cd(f)
            if cd is not None:
                return cd
        return None

    pat = {'WFC3/IR': '*flt.fits', 'ACS/WFC': '*flc.fits',
           'WFC3/UVIS': '*flc.fits'}.get(inst_key)
    if pat is None:
        return None
    cd_dir = os.path.join(ws_path, 'data', 'calibrated', stamp_paths.lens_rel(sample, lens), filt)
    for f in sorted(glob.glob(os.path.join(cd_dir, pat))):
        cd = first_sci_cd(f)
        if cd is not None:
            return cd
    return None


def measure_fwhm(kernel):
    """Approximate FWHM (pixels) of a kernel via a 2D Gaussian fit; None on failure."""
    try:
        ny, nx = kernel.shape
        yy, xx = np.mgrid[:ny, :nx]
        g0 = models.Gaussian2D(amplitude=kernel.max(), x_mean=nx // 2, y_mean=ny // 2,
                               x_stddev=1.5, y_stddev=1.5)
        fit = fitting.TRFLSQFitter()(g0, xx, yy, kernel)
        s = 0.5 * (abs(fit.x_stddev.value) + abs(fit.y_stddev.value))
        return float(2.0 * np.sqrt(2.0 * np.log(2.0)) * s)
    except Exception as exc:
        print(f'  WARNING: FWHM fit failed ({exc}); recording null')
        return None


# ── Outputs ─────────────────────────────────────────────────────────────────────
def write_fits(data, header, path):
    fits.PrimaryHDU(data=data.astype(np.float32), header=header).writeto(path,
                                                                         overwrite=True)
    print(f'  wrote {path}  shape={data.shape}')


def plot_psf(kernel, epsf_data, star_stamps, scale_arcsec, fwhm_pix, output_path, title):
    """QA panel: selected-star montage, the image-scale kernel on linear *and* log
    stretch (core vs faint wings), and its radial profile."""
    fig = plt.figure(figsize=(20, 5.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1, 1, 1])

    # (1) montage of the extracted star stamps
    ax0 = fig.add_subplot(gs[0])
    n = len(star_stamps)
    if n:
        ncol = int(np.ceil(np.sqrt(n)))
        nrow = int(np.ceil(n / ncol))
        h, w = star_stamps[0].shape
        montage = np.full((nrow * h, ncol * w), np.nan)
        for i, st in enumerate(star_stamps):
            r, c = divmod(i, ncol)
            montage[r * h:(r + 1) * h, c * w:(c + 1) * w] = st
        finite = montage[np.isfinite(montage)]
        vmin, vmax = PercentileInterval(99.0).get_limits(finite)
        norm = ImageNormalize(vmin=vmin, vmax=vmax, stretch=AsinhStretch(0.1))
        ax0.imshow(montage, norm=norm, origin='upper', cmap='inferno')
    ax0.set_title(f'selected stars (n={n})')
    ax0.set_xticks([]); ax0.set_yticks([])

    # (2) the delivered image-scale kernel -- linear stretch (shows the core)
    ax1 = fig.add_subplot(gs[1])
    peak = float(kernel.max())
    norm_lin = ImageNormalize(vmin=0.0, vmax=peak, stretch=LinearStretch())
    im1 = ax1.imshow(kernel, norm=norm_lin, origin='upper', cmap='inferno')
    ttl = 'psf_kernel (linear)'
    if fwhm_pix is not None:
        ttl += f'  FWHM {fwhm_pix:.2f}px={fwhm_pix * scale_arcsec:.3f}"'
    ax1.set_title(ttl)
    ax1.set_xlabel('pixels')
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # (3) same kernel -- log stretch (shows the faint wings)
    ax_log = fig.add_subplot(gs[2])
    norm_log = ImageNormalize(vmin=peak * 1e-4, vmax=peak, stretch=LogStretch())
    im_log = ax_log.imshow(kernel, norm=norm_log, origin='upper', cmap='inferno')
    ax_log.set_title('psf_kernel (log, 1e-4..1)')
    ax_log.set_xlabel('pixels')
    fig.colorbar(im_log, ax=ax_log, fraction=0.046, pad=0.04)

    # (4) radial profile of the kernel
    ax2 = fig.add_subplot(gs[3])
    ny, nx = kernel.shape
    yy, xx = np.mgrid[:ny, :nx]
    rr = np.sqrt((xx - nx // 2) ** 2 + (yy - ny // 2) ** 2).ravel()
    order = np.argsort(rr)
    ax2.plot(rr[order] * scale_arcsec, kernel.ravel()[order], '.', ms=3, color='C1')
    ax2.set_yscale('symlog', linthresh=kernel.max() * 1e-3)
    ax2.set_xlabel('radius (arcsec)')
    ax2.set_ylabel('kernel value')
    ax2.set_title('radial profile')
    ax2.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {output_path}')


def lens_products_rootnames(sample, lens, filt_key):
    """Exposure rootnames that reached the drizzle for (lens, filt), from lens_products.json.

    Used by the ACS focus-diverse ePSF model to retrieve a focus-matched ePSF per exposure.
    Returns [] if the file or entry is absent.
    """
    data = info_json.load(os.path.join(_INFO_ROOT, 'provenance', 'lens_products.json'))
    val = data.get(sample, {}).get(lens, {}).get(filt_key)
    return list(val) if val else []


# ── Main ────────────────────────────────────────────────────────────────────────
HYBRID_TAPER = 2.0   # px: the model->ePSF switch is a linear ramp over wing_radius +- this


def hybrid_kernel(model, emp, wing_radius, taper=HYBRID_TAPER):
    """Model core, empirical wing (decided 2026-11-03). Inside `wing_radius` the injected
    model (the faint-source PSF at the lens: unbiased core, but no wing beyond ~0.6" and a
    6-48% wing deficit); outside it the field-star ePSF (real wing, but a core deformed by the
    stars' ERR weights, which the closure tests show is confined inside wing_radius). The
    weight w(r) ramps linearly from 1 to 0 over wing_radius +- taper. The model is unit-
    normalised over its own weighted footprint and scaled by (1 - f_wing), f_wing being the
    ePSF's flux in the wing, so the kernel sums to 1 with the ePSF's own wing fraction.
    Returns (kernel, w, f_wing) on the larger of the two grids (the smaller zero-padded)."""
    n = max(model.shape[0], emp.shape[0])
    m = _crop_centered(np.asarray(model, float), n, model.shape[1] // 2, model.shape[0] // 2)
    e = _crop_centered(np.asarray(emp, float), n, emp.shape[1] // 2, emp.shape[0] // 2)
    m, e = m / m.sum(), e / e.sum()
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - n // 2, yy - n // 2)
    w = np.clip((wing_radius + taper - r) / (2 * taper), 0.0, 1.0)
    f_wing = float(((1 - w) * e).sum())
    core = w * m
    k = core / core.sum() * (1 - f_wing) + (1 - w) * e
    return k / k.sum(), w, f_wing


EE_RADII = (1, 2, 3, 5)


def compare_kernels(kernel, ref, scale=None):
    """The empirical check on a model kernel: FWHM (measure_fwhm, px; also arcsec when
    `scale` is given), encircled energy within EE_RADII px of both, and the core L1 sum
    |k - ref| within 5 px, on unit-sum kernels cropped to the smaller one (first ported
    from the JWST repo, 2026-11-03; the superset of both repos' dicts)."""
    n = min(kernel.shape[0], ref.shape[0])
    k = _crop_centered(kernel, n, kernel.shape[1] // 2, kernel.shape[0] // 2)
    r = _crop_centered(ref, n, ref.shape[1] // 2, ref.shape[0] // 2)
    k, r = k / k.sum(), r / r.sum()
    yy, xx = np.mgrid[:n, :n]
    rad = np.hypot(xx - n // 2, yy - n // 2)
    fw, fr = measure_fwhm(k), measure_fwhm(r)
    out = dict(fwhm_pix=round(fw, 4) if fw else None, fwhm_pix_model=round(fr, 4) if fr else None,
               ee=[round(float(k[rad <= R].sum()), 4) for R in EE_RADII],
               ee_model=[round(float(r[rad <= R].sum()), 4) for R in EE_RADII],
               ee_radii_px=list(EE_RADII), l1_core=round(float(np.abs(k - r)[rad <= 5].sum()), 4),
               peak_ratio=round(float(k.max() / r.max()), 4))
    if scale is not None:
        out['fwhm_arcsec'] = round(fw * scale, 4) if fw else None
    return out


# ── prepare_field: the band as the empirical build sees it ──────────────────────
def prepare_field(sample, lens, filt, cli=None, drizzle_pass='auto', quiet=False):
    """One lens's mosaic, background-subtracted, with its PSF stars selected -- everything
    main() needs before a kernel is built, and what psf_star_check needs to put a twin at
    every star. Returns a dict, or None when the band has no mosaic.

    The source is telescope policy via the profile's STAMP_SOURCE: 'drizzle' (default;
    HST: the data/drizzled tree's per-pass sci/wht pair) or 'i2d' (JWST: the resampled
    i2d's SCI/WHT extensions, one pass).
    """
    source = _policy('STAMP_SOURCE', 'drizzle')
    if source == 'drizzle':
        return _prepare_field_drizzle(sample, lens, filt, cli=cli,
                                      drizzle_pass=drizzle_pass, quiet=quiet)
    if source == 'i2d':
        return _prepare_field_i2d(sample, lens, filt, cli)
    raise SystemExit(f"profile STAMP_SOURCE {source!r} is not 'drizzle' or 'i2d'")


class _NoCli:
    def __getattr__(self, k):
        return None


def _lens_rel(sample, lens):
    """A lens's path below any data layer: stamp_paths.lens_rel under the drizzle source
    (HST's <band_mode>/<category> levels), the flat <sample>/<lens> under i2d (JWST's
    stamp_paths has no lens_rel; its layers are sample/lens)."""
    if _policy('STAMP_SOURCE', 'drizzle') == 'i2d':
        return os.path.join(sample, lens)
    return stamp_paths.lens_rel(sample, lens)


def _prepare_field_drizzle(sample, lens, filt, cli=None, drizzle_pass='auto', quiet=False):
    """The drizzle-source field (HST): the mosaic of the star pass, background-subtracted,
    masked, with the PSF stars selected. Returns the dict described in prepare_field, or
    None when the band has no drizzled products."""
    a = cli if cli is not None else _NoCli()
    drizzled_dir = os.path.join(ws_path, 'data', 'drizzled', stamp_paths.lens_rel(sample, lens), filt)
    if not os.path.isdir(drizzled_dir) or not _has_products(drizzled_dir):
        return None
    _print = (lambda *x, **k: None) if quiet else print
    # Per-lens overrides (loaded before the pass resolution: an override can redirect
    # which drizzle pass the empirical build reads).
    overrides_all = info_json.load(os.path.join(_INFO_ROOT, 'overrides', 'psf_stars.json'))
    overrides = overrides_all.get(sample, {}).get(lens, {}).get(filt, {})

    # Output pass -- the science stamp's pass, recorded in the kernel header (PSFPASS).
    # auto -> cr where a CR pass exists. The kernel file is psf.fits either way.
    if drizzle_pass == 'auto':
        has_cr = bool(glob.glob(os.path.join(drizzled_dir, '*_cr_*_sci.fits')))
        drizzle_pass = 'cr' if has_cr else 'nocrrej'

    # Star-detection pass -- the mosaic the *empirical* ePSF is actually built from.
    # The LACosmic CR pass flags sharp field-star cores as cosmic rays and masks them,
    # punching a hole in the ePSF core and dropping stars below the SNR/shape gates
    # (stark on star-poor fields, e.g. J0008-0004: 3 usable stars + a core hole from the
    # CR pass vs 11 clean stars from no-CR). So build the empirical ePSF from the
    # least-CR-rejected mosaic available: prefer a no-CR ('*_nocrrej_*') pass when it is
    # on disk (all ACS once drizzled with --nocrrej; WFC3/IR is nocrrej-named already),
    # else the output pass (WFPC2 keeps its cr pass -- no no-CR exists). The point-source
    # PSF shape is pass-independent, so a no-CR-built PSF stays correct for the CR science
    # stamp, whose name still follows the output pass above. A per-lens "psf_star_pass"
    # override forces a specific pass (e.g. "cr" to opt back out).
    if 'psf_star_pass' in overrides:
        star_pass = overrides['psf_star_pass']
    else:
        has_nocr = bool(glob.glob(os.path.join(drizzled_dir, '*_nocrrej_*_sci.fits')))
        star_pass = 'nocrrej' if has_nocr else drizzle_pass
    sci_file, wht_file = find_products(drizzled_dir, star_pass)
    if star_pass == drizzle_pass:
        _print(f'{lens} {filt}  [{drizzle_pass} pass]')
    else:
        _print(f'{lens} {filt}  [build from {star_pass} pass, name as {drizzle_pass}]')
    _print(f'  sci: {os.path.basename(sci_file)}')

    with fits.open(sci_file) as hdul:
        sci_hdr = hdul[0].header
        sci_data = np.array(hdul[0].data, dtype=float)
    with fits.open(wht_file) as hdul:
        wht_data = np.array(hdul[0].data, dtype=float)
    wcs = WCS(sci_hdr)

    inst_key = instrument_key(sci_hdr)
    scale = proj_plane_pixel_scales(wcs.celestial)[0] * 3600.0
    _print(f'  instrument: {inst_key}   pixel scale: {scale:.4f}"/pix')

    # Resolved parameters. The mosaic's own scale goes on the cli so resolve_params can
    # rescale the pixel-dimensioned gates when the band is not on the instrument's
    # reference grid (scale/kernel test variants, native-scale products).
    a._scale = scale
    method = overrides.get('method', 'auto') if (getattr(a, 'method', None) in (None, 'auto')) else a.method
    params = resolve_params(inst_key, overrides, a)
    params['max_peak'] = saturation_peak(inst_key, sci_hdr, overrides)
    if params['max_peak'] is not None:
        _print(f'  saturation gate: mosaic peak > {params["max_peak"]:.1f} rejected')
    star_size = int(params['star_size'])
    oversample = int(params['oversample'])
    kernel_size = int(params['kernel_size'])
    if kernel_size % 2 == 0:
        kernel_size += 1

    coord = catalogue_coord(lens, sample)   # any sample, through the profile

    # ── Background subtraction and star selection ──────────────────────────────
    mask = build_mask(sci_data.shape, wht_data, wcs, coord, scale,
                      params['lens_mask_radius'], edge_margin=(star_size - 1) // 2)
    box = max(32, min(sci_data.shape) // 40)
    try:
        bkg = Background2D(sci_data, box, coverage_mask=mask, exclude_percentile=90.0,
                          bkg_estimator=MedianBackground()).background
        data = sci_data - bkg
    except Exception as exc:
        _print(f'  WARNING: Background2D failed ({exc}); using median subtraction')
        _, med, _ = sigma_clipped_stats(sci_data, mask=mask, sigma=3.0)
        data = sci_data - med

    stars_tbl, qa = select_stars(data, mask, params, overrides, star_size)
    return dict(sci_hdr=sci_hdr, data=data, wht=wht_data, wcs=wcs, inst_key=inst_key, scale=scale,
                params=params, star_size=star_size, oversample=oversample,
                catalogue_coord=coord, stars_tbl=stars_tbl, qa=qa, star_pass=star_pass,
                drizzle_pass=drizzle_pass, sci_file=sci_file, overrides=overrides, method=method,
                drizzled_dir=drizzled_dir, mask=mask)


def _prepare_field_i2d(sample, lens, filt, cli):
    """The i2d-source field (JWST): the resampled i2d's SCI/WHT, NaN-safe, background-
    subtracted, with the PSF stars selected. Returns the dict described in prepare_field,
    or None when the band has no mosaic."""
    a = cli if cli is not None else _NoCli()
    variant = getattr(a, 'variant', None) or ''
    mdir = stamp_paths.mosaic_dir(ws_path, sample, lens, filt, variant)
    i2d = stamp_paths.find_i2d(mdir)
    if i2d is None:
        return None
    overrides = info_json.load(os.path.join(_INFO_ROOT, 'overrides', 'psf_stars.json')).get(sample, {}).get(lens, {}).get(filt, {})

    print(f'{lens} {filt}  [{os.path.basename(i2d)}]')
    with fits.open(i2d) as hdul:
        phdr = hdul[0].header
        sci_hdr = hdul['SCI'].header
        sci_data = np.array(hdul['SCI'].data, dtype=float)
        wht_data = np.array(hdul['WHT'].data, dtype=float)
    hdr = sci_hdr.copy()
    for k in ('CHANNEL', 'FILTER', 'INSTRUME', 'DETECTOR', 'PIXFRAC'):
        if k in phdr and k not in hdr:
            hdr[k] = phdr[k]
    hdr['FILTER'] = filt
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wcs = WCS(sci_hdr)
    inst_key = instrument_key(hdr)
    scale = proj_plane_pixel_scales(wcs.celestial)[0] * 3600.0
    a._scale = scale     # resolve_params' per-filter gate FWHM needs the output scale
    print(f'  instrument: {inst_key}   pixel scale: {scale:.4f}"/pix')

    method = overrides['method'] if (getattr(a, 'method', None) in (None, 'auto')
                                     and 'method' in overrides) else getattr(a, 'method', 'auto')
    params = resolve_params(inst_key, overrides, a)
    params['max_peak'] = saturation_peak(inst_key, hdr, overrides)
    star_size = int(params['star_size']) | 1
    coord = catalogue_coord(lens, sample)

    # NaN (no coverage) pixels break DAOStarFinder / Background2D: zero them and mask them.
    nan_mask = ~np.isfinite(sci_data)
    sci_data = np.where(nan_mask, 0.0, sci_data)
    mask = build_mask(sci_data.shape, wht_data, wcs, coord, scale,
                      params['lens_mask_radius'], edge_margin=(star_size - 1) // 2) | nan_mask
    box = max(32, min(sci_data.shape) // 40)
    try:
        bkg = Background2D(sci_data, box, coverage_mask=mask, exclude_percentile=90.0,
                          bkg_estimator=MedianBackground()).background
        data = sci_data - bkg
    except Exception as exc:
        print(f'  WARNING: Background2D failed ({exc}); using median subtraction')
        _, med, _ = sigma_clipped_stats(sci_data, mask=mask, sigma=3.0)
        data = sci_data - med

    stars_tbl, qa = select_stars(data, mask, params, overrides, star_size)
    print(f'  stars: {qa["n_detected"]} detected -> {qa["n_auto"]} auto-kept'
          f' + {qa["n_included"]} forced = {len(stars_tbl)}'
          f' ({qa["n_crowded_rejected"]} dropped as crowded, {qa["n_saturated_rejected"]} saturated)')
    return dict(i2d=i2d, phdr=phdr, hdr=hdr, sci_hdr=hdr, wcs=wcs, inst_key=inst_key, scale=scale,
                method=method, params=params, overrides=overrides, data=data, wht=wht_data,
                stars_tbl=stars_tbl, qa=qa, star_size=star_size,
                oversample=int(params['oversample']), catalogue_coord=coord,
                star_pass='single', drizzle_pass='single', variant=variant)


POOL_DEDUP_ARCSEC = 0.3      # one star seen in two neighbouring lenses' mosaics


def pooled_field(sample, filt, a):
    """Every lens's PSF stars in `filt`, pooled into one synthetic field.

    For a survey sample whose lenses each see too few stars (COWLS: 0-11 per 90" field, 35
    of 68 bands under 3, 2026-10-30) but share one PSF: the same filter, readout, output grid
    and, for COSMOS-Web, two rolls 186 deg apart, under which the diffraction pattern nearly
    maps onto itself. Each lens's mosaic is prepared exactly as a single-lens build; a star
    selected in two neighbouring mosaics is kept once (POOL_DEDUP_ARCSEC, the first lens in
    roster order); each kept star's background-subtracted cutout is tiled onto a zero
    image at its sub-pixel offset, so build_epsf and the bootstrap run on it unchanged."""
    first, tiles, seen, per_lens, n_dup, lenses_with = None, [], [], {}, 0, []
    for lens in mast_target_names.lenses(sample):
        fld = prepare_field(sample, lens, filt, cli=a)
        if fld is None:
            continue
        lenses_with.append(lens)
        first = first or fld
        T = (int(fld['params']['star_size']) | 1) + 4          # odd tile, 2 px margin
        half = T // 2
        tbl = fld['stars_tbl']
        if len(tbl) == 0:
            per_lens[lens] = 0
            continue
        sky = fld['wcs'].pixel_to_world(np.asarray(tbl['x']), np.asarray(tbl['y']))
        kept = 0
        for x, y, c in zip(tbl['x'], tbl['y'], sky):
            if seen and np.min(c.separation(SkyCoord(seen)).arcsec) < POOL_DEDUP_ARCSEC:
                n_dup += 1
                continue
            ix, iy = int(round(x)), int(round(y))
            tiles.append((_crop_centered(fld['data'], T, ix, iy), x - ix + half, y - iy + half))
            seen.append(c)
            kept += 1
        per_lens[lens] = kept
    if first is None:
        return None
    n = len(tiles)
    T = tiles[0][0].shape[0] if tiles else 1
    ncol = max(1, int(np.ceil(np.sqrt(n))))
    nrow = max(1, int(np.ceil(n / ncol)))
    img = np.zeros((nrow * T, ncol * T))
    xs, ys = [], []
    for k, (tile, dx, dy) in enumerate(tiles):
        r, cidx = divmod(k, ncol)
        img[r * T:(r + 1) * T, cidx * T:(cidx + 1) * T] = tile
        xs.append(cidx * T + dx)
        ys.append(r * T + dy)
    tbl = Table()
    tbl['x'], tbl['y'] = xs, ys
    print(f'=== pooled {filt}: {n} stars from {sum(v > 0 for v in per_lens.values())} of '
          f'{len(lenses_with)} lenses ({n_dup} duplicates dropped)')
    pool = {'n_lenses': len(lenses_with), 'stars_per_lens': per_lens, 'n_duplicates': n_dup,
            'dedup_arcsec': POOL_DEDUP_ARCSEC}
    return dict(first, data=img, stars_tbl=tbl, method='empirical', overrides={},
                qa=dict(first['qa'], n_crowded_rejected=None), pool=pool, pool_lenses=lenses_with)


MODEL_ERROR_DIR_NAME = os.path.join('data', 'psf', '_model_error')


def model_reference(sample, lens, filt, pool=False):
    """A noiseless model kernel for the pedestal reference when this run injected none: the
    band's injected kernel on disk (psf_kernel.fits if it is the injected product, else
    psf_kernel_injected.fits), or for a pool the mean over the sample's lenses. None if none."""
    def one(l):
        d = os.path.join(ws_path, 'data', 'psf', _lens_rel(sample, l), filt)
        for name in ('psf_kernel.fits', 'psf_kernel_injected.fits'):
            f = os.path.join(d, name)
            if os.path.exists(f) and (name != 'psf_kernel.fits' or fits.getheader(f).get('PSFINJ')):
                k = fits.getdata(f).astype(float)
                return k / k.sum()
        return None
    ks = [k for k in (one(l) for l in (mast_target_names.lenses(sample) if pool else [lens])) if k is not None]
    if not ks:
        return None
    n = min(k.shape[0] for k in ks)
    k = np.mean([_crop_centered(k, n, k.shape[1] // 2, k.shape[0] // 2) for k in ks], axis=0)
    return k / k.sum()


def model_error_map(filt, size):
    """The per-pixel error of the injected model for `filt` (psf_star_check --error-maps:
    the rms residual of real stars about their injected twins, beyond their noise), cropped or
    zero-padded to `size`. None if it has not been measured."""
    f = os.path.join(ws_path, MODEL_ERROR_DIR_NAME, f'{filt}.fits')
    if not os.path.exists(f):
        return None
    em = fits.getdata(f).astype(float)
    return _crop_centered(em, size, em.shape[1] // 2, em.shape[0] // 2)


def _record_update(a, psf_json, sample, lens, filt, record):
    """info_json.update, or under --output a lens_psf_record_<lens>.json in the scratch dir
    (the JWST repo's fix, now shared: a scratch run must not touch the real provenance)."""
    if a.output:
        os.makedirs(a.output, exist_ok=True)
        dest = os.path.join(a.output, f'lens_psf_record_{lens}.json')
        with open(dest, 'w') as f:
            json.dump(record, f, indent=1)
    else:
        info_json.update(psf_json, sample, lens, filt, record)


def write_band(a, sample, lens, filt, kernel, khdr, trimmed, trim_size, err_full, err_trim,
               err_frac, err_method, err_source, n_boot_valid, output_dir, psf_json, record,
               drizzle_pass=None, star_pass=None, remove_stale_err=False):
    """The band's modelling kernel (+ error map) in its stamp dir and its lens_psf.json
    record; once per lens, so a pooled kernel could land in every lens it was pooled over.

    --output is a scratch run (e.g. a model PSF to compare against the empirical one): it
    must not replace the band's psf.fits or its provenance record (until 2026-10-30 the
    JWST repo redirected only psf_kernel.fits and psf.png, and a comparison run overwrote a
    real PSF; the HST repo redirected only output_dir and still updated lens_psf.json).
    """
    stamps_dir = a.output or stamp_paths.psf_stamp_dir(ws_path, sample, lens, filt)
    os.makedirs(stamps_dir, exist_ok=True)
    thdr = khdr.copy()
    thdr['PSFKIND'] = ('trimmed', 'amplitude-trimmed modelling kernel')
    thdr['PSFTRIM'] = (a.trim_threshold, 'azimuthal PSF < this x peak sets the radius')
    if drizzle_pass is not None:
        thdr['PSFPASS'] = (drizzle_pass, 'drizzle pass the PSF matches')
        if star_pass is not None and star_pass != drizzle_pass:
            thdr['PSFSTARP'] = (star_pass, 'drizzle pass the empirical ePSF was built from')
    write_fits(trimmed, thdr, os.path.join(stamps_dir, stamp_paths.psf_name('psf')))
    if err_full is not None:
        for base, kind, arr, dest in (
                (khdr, 'full_err', err_full, os.path.join(output_dir, 'psf_kernel_err.fits')),
                (thdr, 'trimmed_err', err_trim,
                 os.path.join(stamps_dir, stamp_paths.psf_name('psf_err')))):
            ehdr = base.copy()
            ehdr['PSFKIND'] = (kind, 'per-pixel PSF std (ensemble)')
            ehdr['PSFERR'] = (err_method, 'bootstrap/jackknife, or model_vs_stars+phase')
            ehdr['PSFESRC'] = (err_source, 'error source: stars/exposures/db_stars/injection')
            ehdr['PSFNVALD'] = (n_boot_valid, 'valid ensemble members')
            ehdr['PSFEFRAC'] = (round(err_frac, 8), 'integrated PSF error fraction')
            write_fits(arr, ehdr, dest)
    elif remove_stale_err:
        stale = os.path.join(stamps_dir, stamp_paths.psf_name('psf_err'))
        if os.path.exists(stale):              # an earlier build's error map, not this kernel's
            os.remove(stale)
    _record_update(a, psf_json, sample, lens, filt, record)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lens', default=None, help='the lens (not with --pool)')
    p.add_argument('--filt', required=True)
    p.add_argument('--sample', type=mast_target_names.sample_arg, default=None)
    p.add_argument('--pass', dest='drizzle_pass',
                   choices=['auto', 'cr', 'nocrrej'], default='auto',
                   help="drizzle pass the kernel is NAMED for (drizzle source only). 'auto' "
                        "(default) matches the science stamp. Stars are detected in the no-CR "
                        "mosaic whenever one exists (LACosmic eats star cores), else in this "
                        "pass; override with psf_star_pass in info/overrides/psf_stars.json.")
    p.add_argument('--variant', default='',
                   help="which reduction variant's mosaic to build from (i2d source only; "
                        "default standard)")
    p.add_argument('--method', choices=['auto', 'empirical', 'model'], default='auto',
                   help="'auto' (default) and 'model' ship the model tier injected at the "
                        "lens, with the field-star ePSF built beside it as a check (auto falls "
                        "back to the ePSF when there is no model); 'empirical' ships the ePSF "
                        "(fails if too few stars).")
    p.add_argument('--trim-threshold', dest='trim_threshold', type=float, default=None,
                   help="amplitude fraction of peak at which the trimmed modelling kernel "
                        "(psf.fits) is cut -- an amplitude criterion, not enclosed-energy "
                        "(which under-sizes). Default: the profile's PSF_TRIM_THRESHOLD "
                        "(1e-3; the JWST profile declares 3e-4 -- 1e-3 kept only 95%% of the "
                        "F115W flux, 2026-10-04).")
    p.add_argument('--n-boot', dest='n_boot', type=int, default=None,
                   help='bootstrap resamples for the empirical PSF error map (default 100; '
                        'leave-one-out jackknife is used instead when < %d stars). Empirical '
                        'tier only.' % JACKKNIFE_MAX_STARS)
    p.add_argument('--no-psf-err', dest='no_psf_err', action='store_true', default=False,
                   help='skip the PSF error map (psf_kernel_err.fits and psf_err.fits) for '
                        'any tier. The point-estimate kernel is unchanged either way.')
    # Tunables: None here means 'unset' so instrument defaults / JSON overrides win; a
    # value on the command line takes precedence over both. See resolve_params().
    for name in ('threshold_scale', 'fwhm', 'psf_fwhm', 'min_sep', 'crowd_sep_frac',
                 'lens_mask_radius'):
        p.add_argument('--' + name.replace('_', '-'), dest=name, type=float, default=None)
    for name in ('max_stars', 'min_stars', 'star_size', 'oversample', 'kernel_size'):
        p.add_argument('--' + name.replace('_', '-'), dest=name, type=int, default=None)
    p.add_argument('--pool', action='store_true',
                   help='one empirical ePSF from the stars of EVERY lens of --sample in --filt (see '
                        'pooled_field), a check on the per-lens models for star-poor survey fields. '
                        'Kernel + png in data/psf/<sample>/_pooled/<FILT>, record in lens_psf_pooled.json; '
                        'no stamp dir is written')
    p.add_argument('--output', default=None,
                   help='scratch dir: write every product here (the trimmed psf.fits and the '
                        'lens_psf record too, as lens_psf_record_<lens>.json) and leave the '
                        'stamp tree and info/provenance/lens_psf.json alone. Also suppresses '
                        'the injection chain, so a scratch model run never promotes into the '
                        'real tree.')
    a = p.parse_args()

    if a.pool == (a.lens is not None):
        p.error('give --lens, or --pool with --sample')
    if a.pool and not a.sample:
        p.error('--pool needs --sample')
    sample = mast_target_names.resolve_sample(p, a)
    canon = getattr(mast_target_names, 'canonical_filter', None)
    filt = canon(a.filt) if canon else a.filt   # JWST uppercases; HST names are canonical
    a.filt = filt
    a.trim_threshold = (a.trim_threshold if a.trim_threshold is not None
                        else float(_policy('PSF_TRIM_THRESHOLD', 1e-3)))
    route = _policy('PSF_MODEL_ROUTE', 'hst')
    if route not in ('hst', 'jwst'):
        raise SystemExit(f"profile PSF_MODEL_ROUTE {route!r} is not 'hst' or 'jwst'")

    psf_json = os.path.join(_INFO_ROOT, 'provenance', 'lens_psf.json')
    if a.pool:
        fld = pooled_field(sample, filt, a)
        label = 'pooled'
        output_dir = a.output or os.path.join(ws_path, 'data', 'psf', sample, '_pooled', filt)
    else:
        fld = prepare_field(sample, a.lens, filt, cli=a, drizzle_pass=a.drizzle_pass)
        label = a.lens
        output_dir = a.output or os.path.join(ws_path, 'data', 'psf', _lens_rel(sample, a.lens), filt)
    if fld is None:
        print(f'=== NO DATA: {label} {filt} (no mosaic)')
        if not a.pool:
            _record_update(a, psf_json, sample, a.lens, filt, None)
        sys.exit(0)
    os.makedirs(output_dir, exist_ok=True)

    sci_hdr = fld['sci_hdr']          # drizzle mosaic primary / i2d merged SCI+primary hdr
    phdr = fld.get('phdr')            # i2d primary header (NDRIZIM), if any
    data = fld['data']
    inst_key, scale, params = fld['inst_key'], fld['scale'], fld['params']
    star_size, oversample = fld['star_size'], fld['oversample']
    coord, stars_tbl, qa = fld['catalogue_coord'], fld['stars_tbl'], fld['qa']
    star_pass = fld.get('star_pass', 'single')
    drizzle_pass = fld.get('drizzle_pass', 'single')
    overrides, method = fld['overrides'], fld['method']
    variant = fld.get('variant', '') or ''
    n_stars = len(stars_tbl)
    if route == 'hst':
        print(f'  stars: {qa["n_detected"]} detected -> {qa["n_auto"]} auto-kept'
              f' + {qa["n_included"]} forced = {n_stars}'
              f' ({qa["n_crowded_rejected"]} dropped as crowded, '
              f'{qa["n_saturated_rejected"]} saturated)')

    too_few = n_stars < params['min_stars']
    if method == 'empirical' and too_few:
        raise SystemExit(
            f'ERROR: only {n_stars} usable stars for {label} {filt} '
            f'(need >= {params["min_stars"]}). Loosen cuts, add include stars to '
            f'info/overrides/psf_stars.json, or use --method model.')

    # ── Model acquisition, JWST route: inject STPSF at the lens FIRST ─────────────
    # (the canonical PSF; the analytic drop box is the fallback). The HST route builds its
    # analytic model tier below and chains the injection afterwards.
    model_kernel, model_info, phase_std = None, {}, None
    if route == 'jwst' and not a.pool and method != 'empirical':
        try:
            import lensfoundry.make_psf_inject as make_psf_inject
            model_kernel, inject_info, phase_std = make_psf_inject.injected_kernel(
                sample, a.lens, filt, star_size, variant)
            model_info = dict(injection=inject_info)
        except Exception as exc:
            model_info = dict(injection_error=f'{exc.__class__.__name__}: {exc}')
            print(f'  WARNING: injection failed ({model_info["injection_error"]})')
    reference = None
    if route == 'jwst':
        reference = model_kernel if model_kernel is not None else model_reference(sample, a.lens, filt, a.pool)

    # ── The empirical ePSF from the field stars ──────────────────────────────────────
    # Shipped with --method empirical or --pool, where the band has no model, or if the
    # injection fails; otherwise built beside the model as its CHECK. The pedestal policy
    # is per route: the sky residual outside the star cutouts (HST), or only the excess
    # over the model's own wing (JWST; reference from the injected kernel just built, else
    # the on-disk one).
    emp = None
    if not too_few and (method != 'model' or route == 'jwst'):
        print(f'  empirical ePSF: {n_stars} stars, oversample={oversample} star_size={star_size}')
        epsf, stars, fitted = build_epsf(data, stars_tbl, star_size, oversample,
                                         params['maxiters'])
        cand = np.asarray(epsf.data, dtype=float)
        if validate_epsf(cand, oversample):
            k_emp = oversampled_to_kernel(cand, oversample, star_size)
            ped_frac, scat_frac = wing_stats(k_emp)
            poor = ped_frac > params['pedestal_bad'] or scat_frac > params['scatter_bad']
            if poor:
                print(f'  WARNING: empirical ePSF wings poor (pedestal={ped_frac:.1e}, '
                      f'scatter={scat_frac:.1e} > {params["pedestal_bad"]:.0e})')
            if route == 'hst':
                sky_level = sky_residual_level(data, stars_tbl, star_size)
                k_emp, ped_emp = subtract_pedestal(k_emp, level=sky_level)
                wing_var = wing_noise_variance(data, stars_tbl, star_size, oversample,
                                               params['maxiters'], level=sky_level)
                k_emp = regularise_wing(k_emp, wing_var)
            else:
                wing_var = None
                sky_level = 0.0
                k_emp, ped_emp = subtract_pedestal(k_emp, reference=reference)
            emp = dict(kernel=k_emp, epsf=cand, wing=(wing_var,) if route == 'hst' else None, pedestal_frac=ped_emp, poor=poor,
                       sky_level=sky_level, annulus_frac=ped_frac,
                       star_stamps=[np.asarray(s.data, dtype=float) for s in stars])
        else:
            print(f'  WARNING: the empirical ePSF diverged ({n_stars} stars)')
    if method == 'empirical' and (emp is None or emp['poor']):
        if emp is None:
            raise SystemExit(
                f'ERROR: the empirical ePSF for {label} {filt} diverged ({n_stars} '
                f'stars). Add cleaner include stars to info/overrides/psf_stars.json or use '
                f'--method model.')
        print('  WARNING: keeping the forced-empirical ePSF despite poor wings')

    # ── Model acquisition, HST route: the analytic model tier ─────────────────────
    # ACS/WFC the focus-diverse ePSF, WFPC2 F606W/F814W the MAST PSF-DB ePSF, else STDPSF.
    # Model-tier PSF error ensemble (ACS focus-diverse: per-exposure; WFPC2 DB: bootstrap
    # over the shared archival stars). None for STDPSF, which has no natural per-lens
    # ensemble. Populated below, consumed by the psf-err block after the kernel is built.
    model_ensemble = model_err_method = err_source = None
    epsf_data, star_stamps, method_used = None, [], None
    pedestal_frac, sky_level = 0.0, 0.0
    if route == 'hst' and method != 'empirical':
        tag = 'forced' if method == 'model' else \
              (f'{n_stars} stars < {params["min_stars"]}' if too_few else 'canonical; ePSF is the check')
        # Detector CD for rotating the (detector-frame) model PSF into the North-up drizzle
        # frame. ACS focus-diverse reads per-exposure CDs itself, so this is only used by the
        # WFPC2 DB and STDPSF paths below.
        cd_det = representative_input_cd(inst_key, a.lens, a.filt, sample)
        if cd_det is None and inst_key != 'ACS/WFC':
            print('  WARNING: no input CD found; model PSF will not be rotated to North-up')
        if inst_key == 'ACS/WFC':
            try:
                rootnames = lens_products_rootnames(sample, a.lens, a.filt)
                calibrated_dir = os.path.join(ws_path, 'data', 'calibrated', stamp_paths.lens_rel(sample, a.lens), a.filt)
                print(f'  method: MODEL (ACS focus-diverse ePSF)  [{tag}]')
                epsf_data, model_ensemble, model_err_method = psf_models.acs_focus_diverse_psf(
                    a.lens, a.filt, rootnames, calibrated_dir, coord,
                    oversample=oversample, size=star_size, out_scale=scale,
                    return_ensemble=True)
                method_used = 'model_acs_fdpsf'
                err_source = 'exposures'
            except Exception as exc:
                print(f'  WARNING: focus-diverse ePSF unavailable ({exc}); '
                      f'falling back to STDPSF')
        elif (inst_key == 'WFPC2'
              and a.filt.split('_')[0].upper() in psf_models.WFPC2_DB_FILTERS):
            db_filt = a.filt.split('_')[0].upper()
            try:
                print(f'  method: MODEL (WFPC2 {db_filt} MAST PSF DB)  [{tag}]')
                epsf_data, model_ensemble, model_err_method = psf_models.wfpc2_f606w_db_epsf(
                    oversample=oversample, size=star_size, out_scale=scale,
                    cd_detector=cd_det, return_ensemble=True, filt=db_filt)
                method_used = 'model_wfpc2_psfdb'
                err_source = 'db_stars'
            except Exception as exc:
                print(f'  WARNING: WFPC2 {db_filt} PSF-DB unavailable ({exc}); '
                      f'falling back to STDPSF')
        if method_used is None:
            try:
                epsf_data = psf_models.model_psf(inst_key, a.filt, oversample=oversample,
                                                 size=star_size, out_scale=scale,
                                                 cd_detector=cd_det)
                method_used = 'model'
                print(f'  method: MODEL (STDPSF)  [{tag}]')
            except Exception as exc:
                print(f'  no model PSF for {inst_key} {a.filt} ({exc}); '
                      f'the empirical ePSF ships')

    # ── Method selection and kernel extraction ────────────────────────────────────
    broadened_box = None
    if route == 'hst':
        if method_used is None:
            # no model for this band (or --method empirical): the ePSF ships
            if emp is None:
                raise SystemExit(f'ERROR: {a.lens} {a.filt} has no model PSF and no usable '
                                 f'empirical ePSF ({n_stars} stars).')
            epsf_data, star_stamps, method_used = emp['epsf'], emp['star_stamps'], 'empirical'
            print(f'  method: EMPIRICAL{"" if method == "empirical" else " (no model for this band)"}')
        # Pedestal: only the EMPIRICAL kernel carries one (the residual background under its
        # stars, measured outside their cutouts by sky_residual_level); a model kernel is
        # noiseless and is left alone.
        if method_used == 'empirical':
            kernel, pedestal_frac, sky_level = emp['kernel'], emp['pedestal_frac'], emp['sky_level']
            print(f'  pedestal removed: {pedestal_frac:.2e} of peak (sky residual outside the '
                  f'star cutouts; the ePSF annulus itself reads {emp["annulus_frac"]:.2e}, mostly wing)')
        else:
            kernel = oversampled_to_kernel(epsf_data, oversample, star_size)
    else:
        if method == 'empirical' or a.pool or (model_kernel is None and emp is not None and not emp['poor']):
            if emp is None:
                raise SystemExit(f'ERROR: the {label} {filt} build has no empirical PSF ({n_stars} stars), and '
                                 + ('a pool has no model tier.' if a.pool else 'the injection failed.'))
            kernel, pedestal_frac = emp['kernel'], emp['pedestal_frac']
            epsf_data, star_stamps = emp['epsf'], emp['star_stamps']
            method_used = 'empirical_pooled' if a.pool else 'empirical'
            print(f'  method: EMPIRICAL{"" if method == "empirical" or a.pool else " (injection failed)"}')
        elif model_kernel is not None:
            kernel, method_used = model_kernel, 'inject_stpsf'        # noiseless: no pedestal
            print('  method: MODEL, STPSF injected')
        else:
            print('  method: MODEL, STPSF + analytic drop box (the injection failed)')
            try:
                epsf_data, info = psf_models.model_psf(sample, a.lens, filt, oversample=oversample,
                                                       size=star_size, out_scale=scale)
            except ImportError as exc:
                raise SystemExit(f'ERROR: STPSF unavailable ({exc}). Set STPSF_PATH to the stpsf-data '
                                 f'directory (data/reference_files/stpsf-data) -- see psf_models.py.')
            model_info.update(info)
            kernel = oversampled_to_kernel(epsf_data, oversample, star_size, integrated=False)
            native = mast_target_names.NATIVE_SCALE[inst_key.split('/')[1]]
            n_frames = int((phdr or sci_hdr).get('NDRIZIM', sci_hdr.get('NDRIZIM', 1)) or 1)
            kernel, broadened_box = analytic_drop_broaden(kernel, float(sci_hdr.get('PIXFRAC', 1.0)),
                                                          native, scale, n_frames=n_frames)
            method_used = 'model_stpsf'
            print(f'  analytic drop broadening: box {broadened_box:.2f} px ({n_frames} frames)')
        if abs(pedestal_frac) >= 1e-4:
            print(f'  pedestal removed: {pedestal_frac:.2e} of peak (in excess of the model wing)')

    kernel, n_detached = (remove_detached_components(kernel, a.trim_threshold)
                          if route == 'hst' else (np.asarray(kernel, float), 0))
    if n_detached:
        kernel = kernel / kernel.sum()
        print(f'  connectivity backstop (full kernel): zeroed {n_detached}px in detached '
              f'blobs (>= {a.trim_threshold:g} x peak, not connected to the core)')
    trimmed, trim_size = trim_kernel_to_amplitude(kernel, a.trim_threshold,
                                                  backstop=(route == 'hst'))
    fwhm_pix = measure_fwhm(kernel)
    if fwhm_pix is not None:
        print(f'  kernel FWHM: {fwhm_pix:.2f} px = {fwhm_pix * scale:.3f}"')
    print(f'  full kernel {kernel.shape[0]}px -> trimmed {trim_size}px '
          f'(amplitude<{a.trim_threshold:g} of peak)')

    # ── The empirical check on a model-tier product (JWST route; HST's runs after
    # the injection chain, against the promoted canonical) ─────────────────────────
    validation = None
    if route == 'jwst' and method_used == 'inject_stpsf' and emp is not None:
        full = compare_kernels(emp['kernel'], kernel, scale)
        validation = {k: full[k] for k in ('fwhm_arcsec', 'ee', 'ee_model', 'ee_radii_px', 'l1_core')}
        validation.update(n_stars=n_stars, pedestal_frac=round(emp['pedestal_frac'], 6),
                          poor_wings=emp['poor'])
        vhdr = fits.Header()
        vhdr['PSFMETH'] = ('empirical', 'field-star ePSF, the check on the shipped model')
        vhdr['PSFNSTAR'] = (n_stars, 'stars used')
        write_fits(emp['kernel'], vhdr, os.path.join(output_dir, 'psf_kernel_empirical.fits'))
        print(f'  check: empirical ({n_stars} stars) FWHM {validation["fwhm_arcsec"]:.4f}" vs model '
              f'{fwhm_pix * scale:.4f}", core L1 {validation["l1_core"]:.3f}')

    # ── PSF uncertainty: per-pixel error map from a tier-appropriate ensemble ───────
    # Empirical: resample the lens's own field stars and rebuild the ePSF (bootstrap, or
    # jackknife when star-poor). Model tier (HST: ACS focus-diverse / WFPC2 MAST-DB): the
    # ensemble psf_models already built (per-exposure or bootstrap-over-DB-stars), through
    # the SAME psf_error_map() statistics. Injected STPSF (JWST): the model-vs-star
    # residual for the filter (psf_star_check --error-maps) plus the sub-pixel-phase
    # scatter, added in quadrature. STDPSF has no natural per-lens ensemble and is skipped.
    err_full = err_trim = err_frac = fwhm_err = err_method = n_boot_valid = err_terms = None
    do_psf_err = not a.no_psf_err and overrides.get('psf_err', True)
    trim_half = (trim_size - 1) // 2
    kernels = None
    if do_psf_err and method_used.startswith('empirical') and n_stars >= 2:
        n_boot = a.n_boot if a.n_boot is not None else int(overrides.get('n_boot', 100))
        mode = 'jackknife' if n_stars < JACKKNIFE_MAX_STARS else f'bootstrap x{n_boot}'
        print(f'  PSF uncertainty: resampling {n_stars} stars ({mode}) ...')
        kernels, err_method, n_boot_valid = build_epsf_ensemble(
            data, stars_tbl, star_size, oversample, params['maxiters'], n_boot,
            level=sky_level if route == 'hst' else None,
            reference=reference if route == 'jwst' else None,
            wing=emp['wing'] if route == 'hst' and emp else None)
        err_source = 'stars'
    elif (route == 'hst' and do_psf_err and method_used in ('model_acs_fdpsf', 'model_wfpc2_psfdb')
          and model_ensemble):
        print(f'  PSF uncertainty: {len(model_ensemble)} {err_source} ensemble members '
              f'({model_err_method}) ...')
        kernels = [_kernel_from_epsf(m, oversample, star_size, pedestal=False)
                   for m in model_ensemble]
        err_method, n_boot_valid = model_err_method, len(kernels)

    if route == 'jwst' and do_psf_err and method_used == 'inject_stpsf':
        # Two terms, added in quadrature. The model-vs-star residual for the filter (how far
        # real stars sit from the model at their own positions), and the sub-pixel-phase
        # scatter of the injected stars about the kernel (how far a COMPACT source's PSF sits
        # from it: a bright lens core sees one phase, while the kernel is the mean over 6-25;
        # extended arcs average it away, so for them this term is an over-estimate).
        em = model_error_map(filt, kernel.shape[0])
        terms = {}
        if em is not None:
            terms['model_vs_stars'] = em
        if phase_std is not None:
            terms['phase'] = phase_std
        if terms:
            err_full = np.sqrt(sum(t ** 2 for t in terms.values()))
            c = err_full.shape[0] // 2
            err_trim = err_full[c - trim_half:c + trim_half + 1, c - trim_half:c + trim_half + 1]
            err_frac = float(np.sqrt(np.sum(err_full ** 2)))
            err_method, err_source = '+'.join(terms), 'stars' if 'model_vs_stars' in terms else 'injection'
            err_terms = {k: round(float(np.sqrt(np.sum(t ** 2))), 5) for k, t in terms.items()}
            print(f'  PSF uncertainty: {err_method}, error fraction {err_frac:.2e} '
                  + ', '.join(f'{k} {v:.2e}' for k, v in err_terms.items()))
        if em is None:
            print(f'  WARNING: no model error map for {filt} (psf_star_check --error-maps); '
                  f'phase scatter only')
    elif kernels is not None:
        if n_boot_valid >= 2:
            err_full, err_trim, err_frac, fwhm_err = psf_error_map(
                kernels, err_method, trim_half)
            print(f'    {err_method}: {n_boot_valid} valid members, PSF error fraction '
                  f'{err_frac:.2e}'
                  + (f', FWHM err {fwhm_err:.3f}px' if fwhm_err is not None else ''))
        else:
            print(f'    WARNING: only {n_boot_valid} valid ensemble member(s); '
                  f'no PSF error map written')
            err_method = err_source = None

    # ── Write the full kernel + ePSF + QA plot to data/psf/ ─────────────────────
    khdr = fits.Header()
    khdr['PSFMETH'] = (method_used, 'empirical ePSF, model tier, or injected')
    khdr['PSFNSTAR'] = (n_stars if method_used.startswith('empirical') or route == 'hst'
                        else 0, 'stars used (0 for model)')
    khdr['PSFOVSMP'] = (oversample, 'ePSF build oversampling factor')
    khdr['PSFPXSCL'] = (round(scale, 5), 'kernel pixel scale (arcsec)')
    khdr['PSFFWHM'] = (round(fwhm_pix, 4) if fwhm_pix is not None else 0.0,
                       'fitted kernel FWHM (pixels)')
    khdr['PSFLENS'] = (label, 'lens, or pooled over the sample')
    if a.pool:
        khdr['PSFPOOL'] = (fld['pool']['n_lenses'], 'lenses whose mosaics were pooled')
    khdr['PSFFILT'] = (a.filt, 'filter')
    khdr['PSFKIND'] = ('full', 'full ePSF footprint (trimmed copy in the psf stamp dir)')
    khdr['PSFPED'] = (round(pedestal_frac, 6), 'pedestal removed (fraction of peak)')
    if route == 'jwst':
        khdr['PSFVAR'] = (variant or 'standard', 'reduction variant the PSF was built from')
    if method_used == 'model_stpsf':
        khdr['PSFBROAD'] = ('analytic', 'drop broadening: analytic box (injection failed)')
        khdr['PSFBOX'] = (round(broadened_box, 4), 'drop box width, output px')
        khdr['PSFOPD'] = (str(model_info.get('opd')), 'STPSF OPD used')
        khdr['PSFDET'] = (str(model_info.get('detector')), 'STPSF detector')
    elif method_used == 'inject_stpsf':
        inj = model_info['injection']
        khdr['PSFBROAD'] = ('injection', 'injected into the cal frames + resampled')
        khdr['PSFINJ'] = (True, 'built by artificial-star injection + resample')
        khdr['PSFNINJ'] = (inj['n_injected'], 'frames holding the lens star')
        khdr['PSFNSTI'] = (inj['n_stars'], 'injected stars averaged')
        khdr['PSFCDIF'] = (inj.get('charge_diffusion_sigma') or 0.0, 'STPSF charge diffusion sigma (arcsec; 0=default)')
    write_fits(kernel, khdr, os.path.join(output_dir, 'psf_kernel.fits'))
    plot_psf(kernel, epsf_data, star_stamps, scale, fwhm_pix,
             os.path.join(output_dir, 'psf.png'),
             title=f'{label}  {a.filt}  [{method_used}]  ({n_stars} stars)')

    # ── Write the trimmed modelling kernel (psf.fits) into the band's stamp dir ─────
    # stamp_paths.psf_stamp_dir pins it to the default-size tree (the kernel is not
    # size-keyed), beside the sci/noise/mask a fit consumes.
    if route == 'hst':
        record = {
            'method': method_used,
            'n_stars': n_stars,
            'n_crowded_rejected': qa['n_crowded_rejected'],
            'fwhm_pix': round(fwhm_pix, 4) if fwhm_pix is not None else None,
            'oversample': oversample,
            'kernel_size': int(kernel.shape[0]),
            'trimmed_kernel_size': int(trim_size),
            'trim_threshold': a.trim_threshold,
            'pedestal_frac': round(pedestal_frac, 6),
            'sky_level': round(sky_level, 9) if method_used == 'empirical' else None,
            'kernel_sampling': 'point',
            'fwhm_pix_err': round(fwhm_err, 4) if fwhm_err is not None else None,
            'psf_err_frac': round(err_frac, 8) if err_frac is not None else None,
            'err_method': err_method,
            'err_source': err_source,
            'n_boot_valid': n_boot_valid,
        }
    else:
        record = {
            'method': method_used, 'n_stars': n_stars, 'n_crowded_rejected': qa['n_crowded_rejected'],
            'fwhm_pix': round(fwhm_pix, 4) if fwhm_pix is not None else None,
            'fwhm_arcsec': round(fwhm_pix * scale, 4) if fwhm_pix is not None else None,
            'oversample': oversample, 'kernel_size': int(kernel.shape[0]), 'trimmed_kernel_size': int(trim_size),
            'trim_threshold': a.trim_threshold, 'pedestal_frac': round(pedestal_frac, 6),
            'fwhm_pix_err': round(fwhm_err, 4) if fwhm_err is not None else None,
            'psf_err_frac': round(err_frac, 8) if err_frac is not None else None,
            'err_method': err_method, 'err_source': err_source, 'n_boot_valid': n_boot_valid,
            'err_terms_frac': err_terms,
            'variant': variant or 'standard',
            'broadening': {'model_stpsf': 'analytic', 'inject_stpsf': 'injection'}.get(method_used),
            'empirical_check': validation,
            'model_info': model_info or None, **({'pool': fld['pool']} if a.pool else {}),
        }
    if a.pool:
        # a pooled ePSF is a check on the per-lens models, not a product: it goes to no stamp dir
        if a.output:
            dest = os.path.join(a.output, 'lens_psf_pooled_record.json')
            with open(dest, 'w') as f:
                json.dump(record, f, indent=1)
        else:
            info_json.update(info_json.path(ws_path, 'lens_psf_pooled.json'), sample, '_pooled', filt, record)
        print('  done')
        return
    write_band(a, sample, a.lens, filt, kernel, khdr, trimmed, trim_size, err_full, err_trim,
               err_frac, err_method, err_source, n_boot_valid, output_dir, psf_json, record,
               drizzle_pass=drizzle_pass if route == 'hst' else None,
               star_pass=star_pass if route == 'hst' else None,
               remove_stale_err=(route == 'jwst'))
    print('  done')
    rec = record

    # ── HST route: the drizzle-broadened injection chain + the hybrid kernel ──────
    if route == 'hst' and method_used.startswith('model'):
        stamps_dir = a.output or stamp_paths.psf_stamp_dir(ws_path, sample, a.lens, filt)
        # Model tier lacks drizzle broadening (see make_psf_inject's docstring) -- auto-chain
        # the injection + promotion so this single command already leaves the drizzle-broadened
        # kernel as the canonical psf_kernel.fits / psf.fits. Empirical builds are
        # already the drizzled PSF (cut from the mosaic), so this is skipped for them. A failed
        # injection (e.g. data/drizzle_files/ was cleared) degrades to the cheap analytic
        # drop-box broadening fallback rather than silently leaving the sharp, un-broadened
        # analytic model canonical -- and only if that fallback itself fails does the
        # analytic model stay canonical. Suppressed under --output: a scratch run must not
        # promote into the real stamp tree.
        if a.output:
            print('  --output scratch run: the injection chain is suppressed (no promotion)')
        else:
            try:
                import lensfoundry.make_psf_inject as make_psf_inject
                print(f'  model-tier build ({method_used}) -> running drizzle-broadened '
                      f'injection + promoting to canonical ...')
                make_psf_inject.run_injection(a.lens, a.filt, sample,
                                              drizzle_pass=drizzle_pass,
                                              trim_threshold=a.trim_threshold, promote=True)
            except Exception as exc:
                print(f'  WARNING: injection failed ({exc}); trying the cheap analytic '
                      f'drizzle-broadening fallback instead ...')
                try:
                    record2 = make_psf_inject.analytic_broadened_fallback(
                        output_dir, stamps_dir, sci_hdr, method_used, drizzle_pass,
                        trim_threshold=a.trim_threshold)
                    rec = dict(rec, **dict(record2))
                    _record_update(a, psf_json, sample, a.lens, filt, rec)
                    print(f'  promoted: broadened_{method_used} is now the canonical PSF '
                          f'(analytic model kept as *_analytic)')
                except Exception as exc2:
                    print(f'  WARNING: analytic broadening fallback also failed ({exc2}); '
                          f'canonical PSF stays the un-broadened analytic model ({method_used})')

        # The chain's run_injection (or the fallback) has written its own record; re-read it
        # so the check and the hybrid extend THAT, not the pre-chain record.
        if not a.output:
            rec = info_json.load(psf_json)[sample][a.lens][a.filt]

        # ── The empirical check on a model-tier product ──────────────────────────────
        # The field-star ePSF (where there were enough stars) beside the canonical kernel now on
        # disk, as psf_kernel_empirical.fits plus `empirical_check` in the record. Expect its
        # core 10-20% more peaked than the model's (the ERR-weight effect, see above) and a
        # fuller wing: the model ePSFs are ~0.6" wide, the real star has light beyond that.
        if emp is not None:
            canon = fits.getdata(os.path.join(output_dir, 'psf_kernel.fits')).astype(float)
            full = compare_kernels(emp['kernel'], canon)
            check = {k: full[k] for k in ('fwhm_pix', 'fwhm_pix_model', 'ee', 'ee_model',
                                          'ee_radii_px', 'l1_core', 'peak_ratio')}
            check.update(n_stars=n_stars, pedestal_frac=round(emp['pedestal_frac'], 6),
                         poor_wings=bool(emp['poor']))
            vhdr = fits.Header()
            vhdr['PSFMETH'] = ('empirical', 'field-star ePSF: the check on the shipped model')
            vhdr['PSFNSTAR'] = (n_stars, 'stars used')
            vhdr['PSFPXSCL'] = (round(scale, 5), 'kernel pixel scale (arcsec)')
            vhdr['PSFPED'] = (round(emp['pedestal_frac'], 6), 'sky residual removed (fraction of peak)')
            write_fits(emp['kernel'], vhdr, os.path.join(output_dir, 'psf_kernel_empirical.fits'))
            rec = dict(rec, empirical_check=check)
            _record_update(a, psf_json, sample, a.lens, filt, rec)
            print(f'  check: empirical ({n_stars} stars) FWHM {check["fwhm_pix"]} px vs model '
                  f'{check["fwhm_pix_model"]} px, peak ratio {check["peak_ratio"]:.3f}, core L1 {check["l1_core"]:.3f}')
        else:
            f = os.path.join(output_dir, 'psf_kernel_empirical.fits')
            if os.path.exists(f):
                os.remove(f)                       # no check this time; do not leave a stale one

        # ── The HYBRID kernel: model core + empirical wing (canonical where both exist) ────
        # The canonical file at this point is the injected (or analytically broadened) model.
        # With a usable ePSF and a wing_radius for the camera, the shipped kernel becomes the
        # hybrid; the pure model is kept as psf_kernel_model.fits, the blend weight as
        # psf_kernel_blend.fits, and the ePSF's bootstrap/jackknife error map as
        # psf_kernel_empirical_err.fits (make_psf_err_injected.py combines them).
        # A camera and filter with a calibrated pooled wing ships that instead (psf_wing): the
        # per-field ePSF wings were no better than none against held-out stars.
        pooled = None
        if route == 'hst' and not a.output:
            from lensfoundry import psf_wing
            pooled = psf_wing.apply_to_band(sample, a.lens, filt, inst_key, a.trim_threshold)
            if pooled:
                print(f'  pooled wing added: {pooled["pooled_wing_frac"]:.3f} of the flux; '
                      f'trimmed {pooled["trimmed_kernel_size"]} px')
        wing_r = None if pooled else params.get('wing_radius')
        for stale in () if pooled else ('psf_kernel_model.fits', 'psf_kernel_blend.fits', 'psf_kernel_empirical_err.fits'):
            if os.path.exists(os.path.join(output_dir, stale)):
                os.remove(os.path.join(output_dir, stale))
        if emp is not None and not emp['poor'] and wing_r:
            model_method = rec['method']
            canon_path = os.path.join(output_dir, 'psf_kernel.fits')
            with fits.open(canon_path) as hdul:
                model_kernel_h = np.asarray(hdul[0].data, float)
                model_hdr = hdul[0].header.copy()
            hyb, w_blend, _ = hybrid_kernel(model_kernel_h, emp['kernel'], float(wing_r))
            hyb, n_detached_h = remove_detached_components(hyb, a.trim_threshold)
            if n_detached_h:
                hyb = hyb / hyb.sum()
                print(f'  connectivity backstop (hybrid kernel): zeroed {n_detached_h}px in '
                      f'detached blobs')
            # measured AFTER the backstop (2026-11-28): zeroing positive speckle over a
            # negative ePSF floor can tip the wing net-negative (J1023+4230 read +0.051 before
            # the backstop, -0.26 after it), so this is the honest wing fraction
            f_wing = float(((1 - w_blend) * hyb).sum())
            if f_wing <= 0:
                # 2026-11-28 recheck: a net-negative ePSF wing (crowded/shallow-field ePSF
                # floor) would scale the model by 1 - f_wing > 1 and add a negative wing --
                # ship the pure injected model instead of a broken hybrid.
                print(f'  hybrid veto: ePSF wing fraction {f_wing:.4f} <= 0 (net-negative '
                      f'wing); the pure injected model ships instead of a hybrid')
                for key in ('wing_radius_px', 'wing_frac', 'wing_n_stars', 'wing_err_frac',
                            'model_method'):
                    rec.pop(key, None)
                _record_update(a, psf_json, sample, a.lens, filt, rec)
            else:
                shutil.copy(canon_path, os.path.join(output_dir, 'psf_kernel_model.fits'))
                trimmed_h, trim_h = trim_kernel_to_amplitude(hyb, a.trim_threshold)
                fwhm_h = measure_fwhm(hyb)
                hhdr = model_hdr.copy()
                hhdr['PSFMETH'] = (f'hybrid_{model_method}', 'model core + empirical wing')
                hhdr['PSFMODEL'] = (model_method, 'the model the core comes from (psf_kernel_model.fits)')
                hhdr['PSFNSTAR'] = (n_stars, 'stars in the empirical wing')
                hhdr['PSFWINGR'] = (float(wing_r), 'model->ePSF switch radius (px), +-%g px ramp' % HYBRID_TAPER)
                hhdr['PSFWINGF'] = (round(f_wing, 6), 'flux fraction in the empirical wing')
                hhdr['PSFFWHM'] = (round(fwhm_h, 4) if fwhm_h else 0.0, 'fitted kernel FWHM (pixels)')
                hhdr['PSFKIND'] = ('full', 'full kernel (trimmed copy in the psf stamp dir)')
                write_fits(hyb, hhdr, canon_path)
                bhdr = fits.Header()
                bhdr['PSFKIND'] = ('blend', 'hybrid weight of the model core (1) vs the ePSF wing (0)')
                write_fits(w_blend, bhdr, os.path.join(output_dir, 'psf_kernel_blend.fits'))
                plot_psf(hyb, emp['epsf'], emp['star_stamps'], scale, fwhm_h, os.path.join(output_dir, 'psf.png'),
                         title=f'{a.lens}  {a.filt}  [hybrid: {model_method} core + ePSF wing ({n_stars} stars)]')
                thdr = hhdr.copy()
                thdr['PSFKIND'] = ('trimmed', 'amplitude-trimmed modelling kernel')
                thdr['PSFTRIM'] = (a.trim_threshold, 'azimuthal PSF < this x peak sets the radius')
                thdr['PSFPASS'] = (drizzle_pass, 'drizzle pass the PSF matches')
                if star_pass != drizzle_pass:
                    thdr['PSFSTARP'] = (star_pass, 'drizzle pass the ePSF wing was built from')
                write_fits(trimmed_h, thdr, os.path.join(stamps_dir, 'psf.fits'))
                for stale in ('psf_kernel_err.fits', os.path.join(stamps_dir, 'psf_err.fits')):
                    f = stale if os.path.isabs(stale) else os.path.join(output_dir, stale)
                    if os.path.exists(f):
                        os.remove(f)             # described the pure model; make_psf_err_injected rewrites it
                # the ePSF wing's own uncertainty: the star-resample ensemble, as for an empirical build
                emp_err_frac = None
                if do_psf_err and n_stars >= 2:
                    n_boot = a.n_boot if a.n_boot is not None else int(overrides.get('n_boot', 100))
                    print(f'  ePSF wing uncertainty: resampling {n_stars} stars '
                          f'({"jackknife" if n_stars < JACKKNIFE_MAX_STARS else f"bootstrap x{n_boot}"}) ...')
                    ks, emeth, nvalid = build_epsf_ensemble(data, stars_tbl, star_size, oversample, params['maxiters'],
                                                            n_boot, level=emp['sky_level'], wing=emp['wing'])
                    if nvalid >= 2:
                        e_full, _, emp_err_frac, _ = psf_error_map(ks, emeth, (trim_h - 1) // 2)
                        ehdr = fits.Header()
                        ehdr['PSFKIND'] = ('empirical_err', 'per-pixel std of the ePSF (star resample)')
                        ehdr['PSFERR'] = (emeth, 'bootstrap or jackknife')
                        ehdr['PSFNVALD'] = (nvalid, 'valid ensemble members')
                        write_fits(e_full, ehdr, os.path.join(output_dir, 'psf_kernel_empirical_err.fits'))
                rec.update(method=f'hybrid_{model_method}', model_method=model_method,
                           fwhm_pix=round(fwhm_h, 4) if fwhm_h else None, kernel_size=int(hyb.shape[0]),
                           trimmed_kernel_size=int(trim_h), wing_radius_px=float(wing_r), wing_frac=round(f_wing, 6),
                           wing_n_stars=n_stars, wing_err_frac=round(emp_err_frac, 8) if emp_err_frac else None)
                _record_update(a, psf_json, sample, a.lens, filt, rec)
                print(f'  HYBRID shipped: {model_method} core inside {wing_r:g} px, ePSF wing beyond '
                      f'({f_wing:.3f} of the flux; {n_stars} stars); FWHM {fwhm_h:.2f} px, trimmed {trim_h} px')


if __name__ == '__main__':
    main()
