#!/usr/bin/env python
"""
Drizzle/resample-broadened model PSF by artificial-star injection (the Anderson 2016
route).

    uv run python -m lensfoundry.make_psf_inject --lens J0252+0039 --filt f814W    # from lensfoundry-hst
    uv run python -m lensfoundry.make_psf_inject --lens SPT2147-50 --filt F444W    # from lensfoundry-jwst

The model-PSF tier in make_psf.py (STDPSF, the ACS focus-diverse ePSF, the WFPC2
MAST-DB ePSF; STPSF) is a *detector-frame* PSF: psf_models resamples and rotates it to
the North-up output scale analytically, which reproduces the orientation and pixel scale
but NOT the extra blur AstroDrizzle's resampling puts on a point source. So the analytic
model kernel runs slightly sharp (e.g. detector-frame F160W ~3.15px FWHM vs the
drizzle-broadened empirical build ~3.8px; SPT2147-50 F444W 0.154" analytic against
0.164" injected). The rigorous fix, noted in the WFC3/IR ISR (Anderson 2016) and in the
psf_models docstring, is to inject the model PSF as artificial stars into the individual
exposures and drizzle/resample them exactly as the science frames were; the drizzled star
then carries the resampling broadening for free, plus the correct North-up orientation
and the exposure-average weighting -- all produced by the real drizzle rather than
emulated.

For the model-PSF tier this is the CANONICAL downstream product -- empirical builds
already carry the broadening (cut from the drizzled mosaic itself), but a model-tier build
does not, and the injected kernel is strictly the more correct one when it is available.

── This is the lensfoundry-core union of the two satellites' make_psf_inject.py ──
The injection FRAMEWORK (the grid of sub-pixel phases, the per-pass crop machinery, the
kernel post-processing and promotion, the records) is shared; the FRAME STAGING and the
MODEL RENDERER are telescope policy behind the profile seam:
  profile.PSF_MODEL_ROUTE  'hst' (default; data/drizzle_files staging, the focus-diverse/
                           MAST-DB/STDPSF renderers, AstroDrizzle re-drizzle, promotion
                           into the canonical psf_kernel.fits / psf.fits with the analytic
                           model moved aside to *_analytic, and the analytic drop-box
                           fallback) | 'jwst' (cal-frame staging through Image3Pipeline
                           with tweakreg re-run or the recorded LW offsets, the STPSF
                           renderer, the resample step; injected_kernel() returns the
                           kernel to make_psf, no promotion)
  The heavy third-party imports are lazy: drizzlepac is imported inside the drizzle call
  (HST only), jwst.pipeline inside the pipeline staging (JWST only), and reduce_nircam
  inside the JWST frame staging -- so importing this module under either satellite works.

HST usage:
    uv run python -m lensfoundry.make_psf_inject --lens J0252+0039 --filt f814W
    uv run python -m lensfoundry.make_psf_inject --lens J0822+2652 --filt f606W_visit2
"""

import argparse
import glob
import os
import re
import shutil
import time

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.centroids import centroid_com
from scipy.ndimage import map_coordinates

from lensfoundry import mmap_fits_write
# macOS AstroDrizzle write-hang workaround -- must be installed before AstroDrizzle runs
# (see the satellites' AGENTS.md / mmap_fits_write). No-op off macOS.
mmap_fits_write.install()

from lensfoundry import info_json
from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths
from lensfoundry.profile import psf_models             # the satellite's model tier
from lensfoundry.psf_models import analytic_drop_broaden
# Reuse make_psf's kernel post-processing + QA + JSON helpers verbatim so the injected
# product is treated identically to the analytic one. instrument_key / the instrument
# tables also come from there.
from lensfoundry import make_psf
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


# ── Per-instrument drizzle configuration (HST route) ─────────────────────────────
# Every value is lifted directly from the matching drizzle script so the injected re-drizzle
# reproduces the science output grid exactly. `input` selects how inputs are staged;
# `det_scale` is the detector pixel scale the model PSF is rendered at. resetbits matches the
# pass we emulate: 0 keeps the science CR mask (ACS/WFPC2 CR pass), 4096 clears stale CR
# flags on F160W (which has no CR pass). final_pixfrac None -> omit (ACS keeps the default).
# WFPC2 drizzles at its native 0.0996" with the square kernel (2026-12-15 production
# decision: every oversampled grid leaves a non-integer-period resampling checkerboard
# that steers pixelized source fits on steep cores; on the native grid the undersampling
# is ordinary input-pixel sampling the forward model represents). WFC3/IR followed on
# 2026-12-18 (native 0.1283", square): the scale-variant fits showed no oversampled grid
# beating native, and individual-exposure modelling is the likely next step for F160W, so
# the canonical product moves to the native grid the same way WFPC2 did. The injected
# re-drizzle must match the science drizzle exactly. ACS/WFC3-UVIS stay at native scale
# (no beat there).
_DRIZ = {
    'ACS/WFC': dict(input='flc', suffix='drc', det_scale=0.05,
                    driz_sep_scale=0.05, driz_sep_bits='256,64,16',
                    final_scale=0.05, final_pixfrac=None, final_bits='256,64,16',
                    wht_type='ERR', resetbits=0),
    'WFC3/IR': dict(input='flt', suffix='drz', det_scale=0.1283,
                    driz_sep_scale=0.1283, driz_sep_bits='512',
                    final_scale=0.1283, final_pixfrac=1.0, final_bits='512',
                    final_kernel='square', wht_type='ERR', resetbits=4096),
    'WFPC2':   dict(input='wf3', suffix='drw', det_scale=0.0996,
                    driz_sep_scale=0.0996, driz_sep_bits='8,1024',
                    final_scale=0.0996, final_pixfrac=1.0, final_bits='8,1024',
                    wht_type='IVM', resetbits=0),
    'WFC3/UVIS': dict(input='flc', suffix='drc', det_scale=0.0396,
                      driz_sep_scale=0.0396, driz_sep_bits='256,64,16',
                      final_scale=0.0396, final_pixfrac=1.0, final_bits='256,64,16',
                      wht_type='ERR', resetbits=0),
}

_DET_STAMP = 51          # side (detector px) of the rendered model-PSF stamp injected per frame
_INJECT_FLUX = 1.0e4     # arbitrary positive total flux per injected star (kernel is renormalised)
# The kernel is the MEAN of a GRID x GRID grid of injected stars around the lens, each on a
# science-grid pixel centre 1.5 kernels apart (2026-11-03, ported from the JWST repo). One star
# is one sub-pixel phase on each input frame, and on a drizzled undersampled image a star's
# resampled shape depends on that phase (F160W single injected stars: radial FWHM 2.9-3.4 px;
# SPT0418-47 F115W single stars a pixel or two apart ranged 0.049-0.064", 2026-10-30);
# extended emission (the lens light, the arcs) sees the phase AVERAGE, which the mean over the
# grid is. An ePSF built from field stars registers the phases instead (the PSF of a single
# phase), which is why the empirical tier is checked against this one (AGENTS.md *PSF
# generation*). Only stars that fall on exactly the frames the lens does are averaged; with
# fewer than MIN_PHASE_STARS (a lens near a chip edge), further passes with the whole grid
# shifted by whole output pixels follow.
GRID = 5
MIN_PHASE_STARS = 12
PHASE_SHIFTS = [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (-2, 1), (1, -2),
                (2, 2), (-2, 2), (3, 0), (0, 3), (3, 1), (1, 3), (3, 2), (2, 3)]
GRID_PHASE_TOL = 0.01    # px: the injected mosaic must land on the science lattice to this

# JWST staging constants
FOV_PAD = 1.5          # STPSF field = kernel side x this, in detector pixels
SUBGRID_MARGIN = 8     # output px around the kernel in the injected resample
IN_MEMORY_MAX = 40     # more frames than this -> an on-disk ModelLibrary (B1938's 168)


def _set_ref_env():
    """Point CRDS / instrument ref-dir env vars at the cached reference files, so AstroDrizzle
    resolves the distortion references (IDCTAB etc.) at drizzle time -- same as the drizzle
    scripts. The files are already synced from the science run; no bestrefs needed here."""
    ref_path = os.path.join(ws_path, 'data', 'reference_files')
    os.environ['CRDS_SERVER_URL'] = 'https://hst-crds.stsci.edu'
    os.environ['CRDS_PATH'] = ref_path
    for inst in ('acs', 'wfc3', 'wfpc2'):
        var = {'acs': 'jref', 'wfc3': 'iref', 'wfpc2': 'uref'}[inst]
        os.environ[var] = os.path.join(ref_path, 'references', 'hst', inst) + os.sep


# ── Staging the prepared inputs from data/drizzle_files/ (HST route) ──────────────
def stage_inputs(inst_key, src_dir, work_dir):
    """Copy the science-prepared inputs into a fresh work dir and return
    (drizzle_input, sci_paths, ivm_of).

    `sci_paths` are the copied SCI files to inject into; `drizzle_input` is what AstroDrizzle
    is called with (a file list for ACS/WFC3, the copied `@`-association for WFPC2); `ivm_of`
    maps a WFPC2 sci path to its IVM file (empty for ACS/WFC3). Raises FileNotFoundError with
    a clear message if the prepared inputs are missing (drizzle_files was cleared)."""
    os.makedirs(work_dir, exist_ok=True)
    cfg = _DRIZ[inst_key]

    if cfg['input'] in ('flc', 'flt'):
        pat = '*_flc.fits' if cfg['input'] == 'flc' else '*_flt.fits'
        srcs = sorted(glob.glob(os.path.join(src_dir, pat)))
        # Drop EXPTIME=0 frames -- exactly what the science ACS/WFC3 drizzle does (AstroDrizzle
        # silently drops them; lens_products.json records only the survivors). A dud frame left
        # in drizzle_files (e.g. a zero-exposure exposure MAST returned) would otherwise be
        # staged, and for ACS its focus-diverse ePSF lookup fails -> the whole lens wrongly
        # falls back to STDPSF (this is exactly what happened to J1213+6708 f814W).
        kept = []
        for s in srcs:
            try:
                et = float(fits.getheader(s).get('EXPTIME', 0) or 0)
            except Exception:
                et = 0.0
            if et > 0:
                kept.append(s)
            else:
                print(f'  skipping EXPTIME=0 frame {os.path.basename(s)} '
                      f'(dropped by the science drizzle)')
        srcs = kept
    else:  # wf3: read the science IVM association for the exact (sci, ivm) pairs
        assoc = os.path.join(src_dir, 'wf3_ivm_association.lst')
        if not os.path.isfile(assoc):
            raise FileNotFoundError(
                f'no wf3_ivm_association.lst in {src_dir}; re-run the WFPC2 drizzle for this '
                f'lens (data/drizzle_files inputs are required by the injection route).')
        pairs = []
        with open(assoc) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    pairs.append(parts)
        sci_paths, ivm_of = [], {}
        for sci_name, ivm_name in pairs:
            s = shutil.copy(os.path.join(src_dir, sci_name), work_dir)
            shutil.copy(os.path.join(src_dir, ivm_name), work_dir)
            sci_paths.append(s)
            ivm_of[s] = os.path.basename(ivm_name)
        assoc_out = os.path.join(work_dir, 'wf3_ivm_association.lst')
        with open(assoc_out, 'w') as f:
            for s in sci_paths:
                f.write(f'{os.path.basename(s)} {ivm_of[s]}\n')
        return '@wf3_ivm_association.lst', sci_paths, ivm_of

    if not srcs:
        raise FileNotFoundError(
            f'no {cfg["input"]} inputs in {src_dir}; re-run the drizzle for this lens '
            f'(data/drizzle_files inputs are required by the injection route).')
    sci_paths = [shutil.copy(s, work_dir) for s in srcs]
    return [os.path.basename(s) for s in sci_paths], sci_paths, {}


# ── Rendering the detector-frame model PSF onto a frame (HST route) ───────────────
def _render_from_grid(grid, x, y, flux, S=_DET_STAMP):
    """(stamp, iy0, ix0): a photutils GriddedPSFModel (STDPSF) rendered at subpixel (x, y)
    on the detector, unit-sum x flux. grid.evaluate handles the subpixel phase directly."""
    half = S // 2
    ix, iy = int(round(x)), int(round(y))
    xs = np.arange(ix - half, ix + half + 1)
    ys = np.arange(iy - half, iy + half + 1)
    xx, yy = np.meshgrid(xs, ys)
    stamp = np.asarray(grid.evaluate(xx, yy, flux=1.0, x_0=x, y_0=y), float)
    s = stamp.sum()
    return (stamp / s * flux if s > 0 else stamp), iy - half, ix - half


def _render_from_array(P, ov, x, y, flux, S=_DET_STAMP):
    """(stamp, iy0, ix0): a supersampled detector-frame ePSF array `P` (ov source pixels per
    detector pixel) rendered at subpixel (x, y) on the detector, unit-sum x flux. Samples P
    with cubic interpolation; the detector and ePSF-source frames share axes (both detector),
    so the map is a pure scale by `ov` plus the subpixel offset."""
    P = np.asarray(P, float)
    ny, nx = P.shape
    py, px = np.unravel_index(np.argmax(P), P.shape)
    w = 15
    y0, x0 = max(0, py - w // 2), max(0, px - w // 2)
    # centroid_com returns (x, y) -- column first; unpacking it (y, x) transposes the
    # sub-pixel offset and mis-places the rendered star (see make_psf.oversampled_to_kernel).
    cx, cy = centroid_com(P[y0:y0 + w, x0:x0 + w])
    cx, cy = x0 + cx, y0 + cy
    if not (np.isfinite(cx) and np.isfinite(cy)):
        cx, cy = nx / 2.0, ny / 2.0

    half = S // 2
    ix, iy = int(round(x)), int(round(y))
    offs = np.arange(-half, half + 1)
    XX, YY = np.meshgrid(offs, offs)
    # detector offset from (ix, iy) -> source-array coord: cx + (detcol - x)*ov
    srcx = cx + (XX + (ix - x)) * ov
    srcy = cy + (YY + (iy - y)) * ov
    stamp = map_coordinates(P, [srcy.ravel(), srcx.ravel()], order=3,
                            mode='constant', cval=0.0).reshape(S, S)
    stamp = np.clip(stamp, 0.0, None)
    s = stamp.sum()
    return (stamp / s * flux if s > 0 else stamp), iy - half, ix - half


def build_renderers(inst_key, filt, sample, lens, sci_paths, src_dir, coord, blur_sigma_det=None):
    """Return {sci_path: renderer} where renderer(sci_hdr_wcs_shape) -> (stamp, iy0, ix0, ext),
    plus a short method tag. Mirrors make_psf's model-tier selection so the injected PSF is
    built from the SAME model source the analytic kernel would use:

      ACS/WFC  -> focus-diverse ePSF per exposure (native F555W/F814W, focus/position matched),
                  falling back to STDPSF for ALL frames if any retrieval fails.
      WFC3/IR  -> exact-filter STDPSF grid (F160W has a real grid).
      WFPC2    -> the shared native WF3 F606W MAST-DB ePSF, falling back to STDPSF F555W.

    The drizzle itself does the exposure-average and North-up rotation, so each frame simply
    injects its own detector-frame model at its own lens position."""
    # the calibrated extra blur (psf_models.model_blur_sigma; detector px), applied to every
    # rendered detector stamp -- a Gaussian commutes with the pixel integration the ePSF
    # already carries, so blurring the integrated stamp is exact. The calibrated width scale
    # (psf_models.model_width_scale; dimensionless) is applied first -- WFPC2's correction,
    # since its blur is vetoed.
    blur = psf_models.model_blur_sigma(inst_key, filt) if blur_sigma_det is None else blur_sigma_det
    scale = psf_models.model_width_scale(inst_key, filt)

    def blurred(stamp):
        if abs(scale - 1.0) > 1e-6:
            stamp = np.clip(psf_models.scale_kernel(stamp, scale), 0.0, None)
            s_ = stamp.sum()
            stamp = stamp / s_ * _INJECT_FLUX if s_ > 0 else stamp
        if blur and blur > 0:
            stamp = np.clip(psf_models.gaussian_blur(stamp, blur), 0.0, None)
            s_ = stamp.sum()
            stamp = stamp / s_ * _INJECT_FLUX if s_ > 0 else stamp
        return stamp

    def grid_renderer(grid):
        def r(x, y, ext):
            stamp, iy0, ix0 = _render_from_grid(grid, x, y, _INJECT_FLUX)
            return blurred(stamp), iy0, ix0, ext
        return r

    def array_renderer(P, ov):
        def r(x, y, ext):
            stamp, iy0, ix0 = _render_from_array(P, ov, x, y, _INJECT_FLUX)
            return blurred(stamp), iy0, ix0, ext
        return r

    if inst_key == 'ACS/WFC':
        from acstools.focus_diverse_epsfs import interp_epsf
        os.makedirs(psf_models._ACS_FD_CACHE, exist_ok=True)
        per_root, ok = {}, True

        def fd_renderer(grid, chip_of_ext):
            # the focus-diverse ePSF varies over the chip, so it is interpolated at each
            # injected position (the grid stars sit up to ~2 kernels from the lens)
            def r(x, y, ext):
                P = interp_epsf(grid, int(round(x)), int(round(y)), chip_of_ext[ext])
                if P is None or not np.all(np.isfinite(P)) or np.asarray(P).sum() <= 0:
                    raise RuntimeError(f'interp_epsf returned no usable ePSF at ({x:.0f}, {y:.0f})')
                stamp, iy0, ix0 = _render_from_array(np.asarray(P, float),
                                                     psf_models._ACS_FD_SUPERSAMPLE, x, y, _INJECT_FLUX)
                return blurred(stamp), iy0, ix0, ext
            return r

        for sci in sci_paths:
            root = os.path.basename(sci).split('_flc')[0]
            pos = psf_models._fd_detector_position(root, src_dir, coord)
            if pos is None:
                print(f'    {root}: lens position/CD unavailable on FLC; FD unusable')
                ok = False
                break
            try:
                grid = psf_models.acs_fd_grid(root)
            except Exception as exc:
                print(f'    {root}: focus-diverse retrieval failed ({exc})')
                ok = False
                break
            with fits.open(sci) as hdul:
                chip_of_ext = {h.header.get('EXTVER', 1): ('WFC1' if int(h.header.get('CCDCHIP', 1)) == 1 else 'WFC2')
                               for h in hdul if h.header.get('EXTNAME') == 'SCI'}
            per_root[sci] = fd_renderer(grid, chip_of_ext)
        if ok:
            return per_root, 'inject_acs_fdpsf'
        print('    falling back to STDPSF for all ACS frames')
        stdpsf_filt, _ = psf_models._resolve_filter(inst_key, filt)
        grid = psf_models._load_grid(inst_key, stdpsf_filt)
        return {s: grid_renderer(grid) for s in sci_paths}, 'inject_stdpsf'

    db_filt = psf_models._base_filter(filt).upper()
    if inst_key == 'WFPC2' and db_filt in psf_models.WFPC2_DB_FILTERS:
        try:
            P, _samp = psf_models._wfpc2_f606w_db_build(filt=db_filt)
            r = array_renderer(np.asarray(P, float), psf_models._F606W_DB['build_oversample'])
            return {s: r for s in sci_paths}, 'inject_wfpc2_psfdb'
        except Exception as exc:
            print(f'    WFPC2 {db_filt} PSF-DB unavailable ({exc}); falling back to STDPSF')

    if getattr(psf_models, 'has_uvis_focus_model', lambda *_: False)(inst_key, filt):
        # focus-resolved grid: each exposure at its own measured focus, on its own chip
        focus = psf_models.uvis_exposure_focus(sample, lens, filt)

        def focus_renderer(f, chip_of_ext):
            def r(x, y, ext):
                grid = psf_models.uvis_focus_grid(filt, f, chip_of_ext[ext])
                stamp, iy0, ix0 = _render_from_grid(grid, x, y, _INJECT_FLUX)
                return blurred(np.clip(stamp, 0.0, None)), iy0, ix0, ext
            return r

        out = {}
        for sci in sci_paths:
            with fits.open(sci) as hdul:
                chips = {h.header.get('EXTVER', 1): int(h.header['CCDCHIP'])
                         for h in hdul if h.header.get('EXTNAME') == 'SCI'}
            root = os.path.basename(sci).split('_flc')[0]
            if root not in focus:
                print(f'    {root}: no measured focus; using the typical one')
            out[sci] = focus_renderer(focus.get(root), chips)
        return out, 'inject_uvis_focus'

    stdpsf_filt, sub = psf_models._resolve_filter(inst_key, filt)
    if sub:
        print(f'    NOTE: no STDPSF for {inst_key} {filt}; using nearest band {stdpsf_filt}')
    grid = psf_models._load_grid(inst_key, stdpsf_filt)
    return {s: grid_renderer(grid) for s in sci_paths}, 'inject_stdpsf'


def inject_frame(sci_path, renderer, coords):
    """Zero every SCI extension of `sci_path` (in place) and add the rendered model PSF at each
    sky position in `coords` (a SkyCoord or a list of them) on the chip that contains it.
    Multi-chip (ACS/WFC): both chips are zeroed, each star added only to its containing chip.
    Returns a bool array, one per position: True where the star lies WHOLLY on the frame
    (its full rendered stamp inside the chip), False where it is off the frame or clipped by
    an edge. A single SkyCoord returns a single bool, as before."""
    single = not isinstance(coords, (list, tuple))
    coords = [coords] if single else list(coords)
    on = np.zeros(len(coords), dtype=bool)
    with fits.open(sci_path, mode='update') as hdul:
        sci_hdus = [h for h in hdul if h.header.get('EXTNAME') == 'SCI']
        for h in sci_hdus:
            h.data = np.zeros_like(h.data, dtype=np.float32)
        for h in sci_hdus:
            ny, nx = h.data.shape
            w = WCS(h.header, hdul)
            ext = h.header.get('EXTVER', 1)
            for i, c in enumerate(coords):
                if on[i]:
                    continue          # already placed on another chip
                try:
                    # world_to_pixel_values, NOT the frame-aware world_to_pixel: astropy
                    # applies the FK5->ICRS frame transformation (~25 mas ~ 0.5 ACS px)
                    # when the frame header says RADESYS=ICRS but the coordinate is FK5,
                    # while drizzlepac maps the raw ra/dec numbers. On bands mixing FK5-
                    # and ICRS-tagged frames (J1143-0144 f814W, J0217-0513 f606W/f814W)
                    # the transformed render landed ~0.5 px off in the ICRS frames and
                    # the combined kernel sat up to 0.47 px off its lattice (2026-12-22).
                    x, y = w.world_to_pixel_values(c.ra.deg, c.dec.deg)
                except Exception:
                    continue
                if not (0 <= x < nx and 0 <= y < ny):
                    continue
                stamp, iy0, ix0, _ext = renderer(float(x), float(y), ext)
                S = stamp.shape[0]
                # clip the stamp to the frame
                dy0, dx0 = max(0, -iy0), max(0, -ix0)
                gy0, gx0 = max(0, iy0), max(0, ix0)
                gy1, gx1 = min(ny, iy0 + S), min(nx, ix0 + S)
                if gy1 <= gy0 or gx1 <= gx0:
                    continue
                h.data[gy0:gy1, gx0:gx1] += stamp[dy0:dy0 + (gy1 - gy0),
                                                  dx0:dx0 + (gx1 - gx0)].astype(np.float32)
                on[i] = (gy1 - gy0 == S) and (gx1 - gx0 == S)
    return bool(on[0]) if single else on


def untied_science_wcs(sci_hdr, coord):
    """The science mosaic's WCS BEFORE any post-drizzle tie.

    align_wfpc2_to_acs.py / align_field_sources.py edit only CRVAL on the drizzled product
    (GSC240FX / FTORIG1) -- the pixels never move, and the input frames are never touched.
    Every science drizzle pinned CRVAL to the catalogue position (final_ra/final_dec), as does
    the injection drizzle, so the pre-tie WCS is the science header with CRVAL set back to the
    catalogue position. THIS, not the tied science WCS, is the lattice a fresh drizzle of the
    same inputs lands on -- which is where injected stars actually sit in the output array.
    (The catalogue floats are written verbatim, matching what AstroDrizzle wrote, whatever
    RADESYS the header carries.)"""
    w = WCS(sci_hdr)
    w.wcs.crval = [float(coord.ra.deg), float(coord.dec.deg)]
    return w


def grid_positions(sci_hdr, coord, size, shift=(0, 0)):
    """(pixels, skycoords, centre index) of the GRID x GRID injection grid: output-grid pixel
    centres around the lens's pixel, 1.5 kernels apart, shifted by `shift` whole pixels.

    The grid is computed on the UNTIED lattice (untied_science_wcs): a post-drizzle tie moved
    the science header's CRVAL without moving a pixel, so the tied WCS's pixel coordinates sit
    the tie (up to 16 px on WFPC2) away from where a fresh drizzle of the same inputs -- the
    injection -- puts the same sky. Gridding (and later cropping) on the tied WCS cut every
    kernel off its star by exactly the tie, undetected because the GRID_PHASE_TOL check tested
    the WCS transform, never the flux (found 2026-11-12: every tied band's grid-mean kernel
    displaced by precisely its tie)."""
    w = untied_science_wcs(sci_hdr, coord)
    px, py = (float(v) for v in w.world_to_pixel(coord))
    ix, iy = int(round(px)) + shift[0], int(round(py)) + shift[1]
    sp = size + size // 2
    k = GRID // 2
    pix = [(ix + i * sp, iy + j * sp) for j in range(-k, k + 1) for i in range(-k, k + 1)]
    sky = [w.pixel_to_world(x, y) for x, y in pix]
    return pix, sky, GRID * GRID // 2


# ── Drizzle and kernel extraction (HST route) ─────────────────────────────────────
def run_injection_drizzle(inst_key, drizzle_input, coord, cr_masked=True):
    """Run AstroDrizzle on the injected inputs in the current working dir, onto the science
    output grid. Returns the drizzled SCI path. cr_masked=False clears the frames' cosmic-ray
    flags first, as the no-CR mosaic does."""
    from drizzlepac import astrodrizzle     # lazy: HST-only dependency
    cfg = _DRIZ[inst_key]
    kw = dict(output='psf_inject', preserve=False, build=False, context=False,
              skysub=True, skymethod='localmin',
              driz_sep_wcs=True, driz_sep_scale=cfg['driz_sep_scale'],
              driz_sep_bits=cfg['driz_sep_bits'], driz_sep_fillval=-1,
              median=False, blot=False, driz_cr=False,
              resetbits=cfg['resetbits'] if cr_masked else 4096,
              final_fillval=None, final_bits=cfg['final_bits'],
              final_wcs=True, final_scale=cfg['final_scale'],
              final_wht_type=cfg['wht_type'],
              final_rot=0.0, final_ra=float(coord.ra.deg),
              final_dec=float(coord.dec.deg),
              num_cores=1)
    if cfg['final_pixfrac'] is not None:
        kw['final_pixfrac'] = cfg['final_pixfrac']
    if cfg.get('final_kernel') is not None:
        kw['final_kernel'] = cfg['final_kernel']
    print('\n=== AstroDrizzle (injected artificial star) ===')
    astrodrizzle.AstroDrizzle(drizzle_input, **kw)
    for f in glob.glob('*ask.fits'):
        os.remove(f)
    out = sorted(glob.glob('psf_inject*_sci.fits'))
    if not out:
        raise RuntimeError('injection drizzle produced no psf_inject*_sci.fits')
    return out[0]


def extract_kernel(out_sci, coord, size):
    """Cut a centred, unit-sum, odd `size`x`size` image-scale kernel from the drizzled star.

    The drizzled star is already at the science output pixel scale and North-up, so it IS the
    drizzle-broadened PSF -- we only need to centre it on the central pixel. Locate the star at
    the lens sky position, refine with a windowed centroid, then cubic-resample onto a grid
    centred on the centroid (a sub-pixel shift far smaller than the drizzle kernel). Returns
    (kernel, raw_stamp) where raw_stamp is the un-recentred cut for QA."""
    with fits.open(out_sci) as hdul:
        # AstroDrizzle fills uncovered pixels with NaN (final_fillval=None); zero them so
        # argmax / centroid / cubic sampling don't latch onto NaN outside the coverage.
        data = np.nan_to_num(np.asarray(hdul[0].data, float))
        wcs = WCS(hdul[0].header)
    px, py = wcs.world_to_pixel(coord)
    ny, nx = data.shape
    ix, iy = int(round(float(px))), int(round(float(py)))

    # windowed centroid around the local peak near the lens position
    w = max(size, 21)
    y0, x0 = max(0, iy - w // 2), max(0, ix - w // 2)
    sub = data[y0:min(ny, y0 + w), x0:min(nx, x0 + w)]
    py2, px2 = np.unravel_index(np.argmax(sub), sub.shape)
    cw = 11
    yy0, xx0 = max(0, py2 - cw // 2), max(0, px2 - cw // 2)
    # centroid_com returns (x, y) -- column first. Unpacking it as (y, x) transposed the
    # recentring shift, which is why injected kernels came out up to 1.7px off their own
    # array centre (and, convolved, translated the model image by that much).
    cx, cy = centroid_com(sub[yy0:min(sub.shape[0], yy0 + cw),
                              xx0:min(sub.shape[1], xx0 + cw)])
    cy, cx = y0 + yy0 + cy, x0 + xx0 + cx
    if not (np.isfinite(cx) and np.isfinite(cy)):
        cy, cx = float(iy), float(ix)

    half = size // 2
    raw = make_psf._crop_centered(data, size, cx, cy)

    offs = np.arange(size) - half
    XX, YY = np.meshgrid(offs, offs)
    kern = map_coordinates(data, [(cy + YY).ravel(), (cx + XX).ravel()], order=3,
                           mode='constant', cval=0.0).reshape(size, size)
    kern = np.clip(kern, 0.0, None)
    s = kern.sum()
    if s > 0:
        kern = kern / s
    return kern, raw


def _restore_pipeline_err(sci_paths, calibrated_dir):
    """Give the staged frames their pipeline ERR back where the drizzle rewrote it to sky-only
    noise (SKYERR): the no-CR mosaic keeps the pipeline ERR weights, which narrow a bright star
    by up to 3%, so its twins need them too."""
    for path in sci_paths:
        with fits.open(path, mode='update') as h:
            for e in [x for x in h if x.name == 'ERR' and x.header.get('SKYERR')]:
                src, = glob.glob(os.path.join(calibrated_dir, '*', os.path.basename(path)))[:1]
                e.data = fits.getdata(src, extname='ERR', extver=e.ver)
                del e.header['SKYERR']


def _injected_mosaic_hst(sample, lens, filt, coords, blur_sigma_det=None, work_dir=None,
                         cr_masked=True):
    """The model PSF injected noiselessly at every sky position in `coords` into the band's
    staged science frames and drizzled as the science was: (mosaic, the mosaic's WCS, info).

    `coords` must be on the UNTIED lattice (untied_science_wcs; a tie moved the science
    header's CRVAL without moving a pixel), and the returned WCS is the injected mosaic's own
    -- that pair is self-consistent, so a twin lands at the same array pixel (and sub-pixel
    phase) the real star sits at. Used by psf_star_check.py to put a twin at every real PSF
    star. Raises on failure."""
    lens_rel = make_psf._lens_rel(sample, lens)
    drizzled_dir = os.path.join(ws_path, 'data', 'drizzled', lens_rel, filt)
    src_dir = os.path.join(ws_path, 'data', 'drizzle_files', lens_rel, filt)
    has_cr = bool(glob.glob(os.path.join(drizzled_dir, '*_cr_*_sci.fits')))
    sci_file, _ = find_products(drizzled_dir, 'cr' if has_cr else 'nocrrej')
    sci_hdr = fits.getheader(sci_file)
    inst_key = make_psf.instrument_key(sci_hdr)
    coord = catalogue_coord(lens, sample)
    _set_ref_env()
    work_dir = work_dir or os.path.join(src_dir, 'psf_twins')
    shutil.rmtree(work_dir, ignore_errors=True)
    cwd = os.getcwd()
    try:
        drizzle_input, sci_paths, _ = stage_inputs(inst_key, src_dir, work_dir)
        blur = psf_models.model_blur_sigma(inst_key, filt) if blur_sigma_det is None else blur_sigma_det
        renderers, method = build_renderers(inst_key, filt, sample, lens, sci_paths, src_dir,
                                            coord, blur_sigma_det=blur)
        on = np.array([inject_frame(sci, renderers[sci], list(coords)) for sci in sci_paths])
        if not cr_masked:
            _restore_pipeline_err(sci_paths, os.path.join(ws_path, 'data', 'calibrated', lens_rel))
        os.chdir(work_dir)
        try:
            out_sci = run_injection_drizzle(inst_key, drizzle_input, coord, cr_masked=cr_masked)
            mosaic = np.nan_to_num(np.asarray(fits.getdata(out_sci), float))
            owcs = WCS(fits.getheader(out_sci))     # the mosaic's own (untied) lattice
        finally:
            os.chdir(cwd)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work_dir, ignore_errors=True)
    return mosaic, owcs, dict(method=method, n_frames=len(sci_paths), on_frames=on.sum(axis=0).tolist(),
                              blur_sigma_det_px=float(blur or 0.0),
                              width_scale=psf_models.model_width_scale(inst_key, filt))


# ── Promotion: make the injected (drizzle-broadened) kernel the canonical product ──
def _is_model_tier(sample, lens, filt):
    """True if the CURRENT primary build recorded in info/provenance/lens_psf.json for this product is
    on the model tier -- either not yet promoted ('model...') or already promoted
    ('inject...') by a previous run of this function. False for 'empirical' or no record."""
    psf_json = os.path.join(_INFO_ROOT, 'provenance', 'lens_psf.json')
    rec = info_json.load(psf_json).get(sample, {}).get(lens, {}).get(filt)
    method = str((rec or {}).get('method', ''))
    return method.startswith(('model', 'inject', 'hybrid', 'broadened'))


def _promote(psf_dir, stamps_dir):
    """Move the current canonical model-tier files aside to *_analytic (once -- a file
    already carrying PSFINJ=True or PSFBROAD=True is itself a previously-promoted injected
    or analytically-broadened build, not the sharp analytic model, so it is left alone
    rather than clobbering the real analytic backup with a non-analytic file).

    Also moves aside any analytic-tier PSF error map (psf_kernel_err.fits /
    psf_err.fits -- see make_psf.py's ACS focus-diverse / WFPC2 MAST-DB
    ensembles) to *_analytic_err, rather than leaving it under the canonical name where it
    would describe the just-superseded analytic kernel, not the injected one that replaces
    it. The injected kernel has no uncertainty estimate of its own yet, so after promotion
    there is deliberately no canonical psf_kernel_err.fits -- not a wrong one.

    Only a map WITHOUT `PSFINJ=True` whose `PSFMETH` is the analytic kernel's own is analytic.
    A STDPSF build writes no map, so the canonical name can still hold an earlier EMPIRICAL
    kernel's; moving that shipped star-built maps beside analytic kernels (4 bands, found
    2026-12-22). One carrying `PSFINJ` was written by
    make_psf_err_injected.py for a previous injected kernel (STDPSF builds write no error
    map of their own, so on a rebuild that stale map is what sits under the canonical
    name); it describes neither kernel, so it is removed, not moved -- moving it once
    passed a calibrated map off as an analytic ensemble, which make_psf_err_injected.py
    then broadened a second time (2026-09-16, 21 products).
    """
    canonical_kernel = os.path.join(psf_dir, 'psf_kernel.fits')
    analytic_kernel = os.path.join(psf_dir, 'psf_kernel_analytic.fits')
    if os.path.isfile(canonical_kernel):
        hdr = fits.getheader(canonical_kernel)
        already_promoted = bool(hdr.get('PSFINJ', False)) or bool(hdr.get('PSFBROAD', False))
        if not already_promoted:
            shutil.move(canonical_kernel, analytic_kernel)
            png = os.path.join(psf_dir, 'psf.png')
            if os.path.isfile(png):
                shutil.move(png, os.path.join(psf_dir, 'psf_analytic.png'))
            cut = os.path.join(stamps_dir, f'psf.fits')
            if os.path.isfile(cut):
                shutil.move(cut, os.path.join(stamps_dir, f'psf_analytic.fits'))
            for err, analytic_err in (
                    (os.path.join(psf_dir, 'psf_kernel_err.fits'),
                     os.path.join(psf_dir, 'psf_kernel_analytic_err.fits')),
                    (os.path.join(stamps_dir, f'psf_err.fits'),
                     os.path.join(stamps_dir, f'psf_analytic_err.fits'))):
                if not os.path.isfile(err):
                    continue
                ehdr = fits.getheader(err)
                if ehdr.get('PSFINJ', False) or ehdr.get('PSFMETH') != hdr.get('PSFMETH'):
                    os.remove(err)            # another kernel's map: see docstring
                else:
                    shutil.move(err, analytic_err)


def analytic_broadened_fallback(psf_dir, stamps_dir, sci_hdr, method,
                                drizzle_pass, trim_threshold=1e-3):
    """Cheap stand-in for a FAILED run_injection(): approximate AstroDrizzle's resampling
    broadening analytically (analytic_drop_broaden -- a pixfrac-wide box convolution,
    sized from the science drizzle's own D001PIXF/D001ISCL/D001SCAL and the number of
    contributing dithered frames) instead of the real re-drizzle injection. This is
    make_psf.py's fallback when
    run_injection() raises (e.g. data/drizzle_files/ was cleared): rather
    than silently leaving the sharp, un-broadened analytic model canonical, promote the
    analytically-broadened one -- an approximation, but strictly closer to the true
    drizzled PSF than the un-broadened model, same logic as why the real injected kernel is
    promoted when it succeeds. Idempotent like _promote(): a canonical file already carrying
    PSFBROAD=True (from a previous call) is treated as already-promoted and re-broadened in
    place from the untouched *_analytic backup, not re-derived from itself.

    Distinguished from a real injected build by PSFINJ=False / PSFBROAD=True and a
    'broadened_<method>' PSFMETH/info-json method, so nothing downstream mistakes it for
    the rigorous re-drizzled kernel. Also prints a sanity-check FWHM comparison against the
    un-broadened analytic model -- the real injected FWHM, on lenses where both exist, is
    always the one to trust over this approximation.

    Returns the record dict written to info/provenance/lens_psf.json (mirroring run_injection's
    promoted-record shape, minus the injection-only fields), or raises if there is no
    canonical kernel to broaden.
    """
    canonical_kernel = os.path.join(psf_dir, 'psf_kernel.fits')
    if not os.path.isfile(canonical_kernel):
        raise FileNotFoundError(f'{canonical_kernel} missing; nothing to broaden')
    if fits.getheader(canonical_kernel).get('PSFINJ', False):
        raise RuntimeError(f'{canonical_kernel} is already a real injected build; '
                           'refusing to overwrite it with an analytic approximation')

    pixfrac = float(sci_hdr['D001PIXF'])
    native_scale = float(sci_hdr['D001ISCL'])
    out_scale = float(sci_hdr['D001SCAL'])
    # NDRIZIM is the drizzled IMAGE count, not exposure count: ACS/WFC and WFC3/UVIS FLCs
    # are 2-chip MEFs (NDRIZIM = 2x exposures; see AGENTS.md's tracking-JSON section), and
    # both chips of one exposure share the same dither phase, so they must not be counted
    # as two independent phase samples. WFC3/IR and WFPC2 (single chip) need no correction.
    inst_key = make_psf.instrument_key(sci_hdr)
    n_chips = 2 if inst_key in ('ACS/WFC', 'WFC3/UVIS') else 1
    n_frames = max(1, int(sci_hdr.get('NDRIZIM', n_chips)) // n_chips)

    _promote(psf_dir, stamps_dir)   # moves the sharp analytic files aside (no-op
                                              # if already broadened by a prior call)

    analytic_kernel_path = os.path.join(psf_dir, 'psf_kernel_analytic.fits')
    with fits.open(analytic_kernel_path) as hdul:
        analytic_kernel = np.asarray(hdul[0].data, dtype=float)
        analytic_hdr = hdul[0].header.copy()

    broadened, box_width = analytic_drop_broaden(
        analytic_kernel, pixfrac, native_scale, out_scale, n_frames=n_frames)
    broadened = broadened / broadened.sum()          # noiseless: no pedestal to remove (2026-11-03)
    broadened, n_detached = make_psf.remove_detached_components(broadened, trim_threshold)
    if n_detached:
        broadened = broadened / broadened.sum()
        print(f'  connectivity backstop (broadened kernel): zeroed {n_detached}px in '
              f'detached blobs')
    pedestal_frac = 0.0
    fwhm_before = make_psf.measure_fwhm(analytic_kernel)
    fwhm_after = make_psf.measure_fwhm(broadened)
    print(f'  analytic drizzle-broadening fallback: box {box_width:.2f} output-px '
          f'(pixfrac={pixfrac:g}, native={native_scale:.4f}"/px, out={out_scale:.4f}"/px, '
          f'{n_frames} frames)')
    if fwhm_before is not None and fwhm_after is not None:
        print(f'  sanity check: FWHM {fwhm_before:.2f} -> {fwhm_after:.2f} px '
             f'(analytic model -> analytically broadened; trust a real injected FWHM '
             f'over this where one exists)')

    trimmed, trim_size = make_psf.trim_kernel_to_amplitude(broadened, trim_threshold)

    khdr = analytic_hdr
    khdr['PSFMETH'] = (f'broadened_{method}', 'analytic drop-box broadened model PSF')
    khdr['PSFINJ'] = (False, 'NOT built by artificial-star injection + re-drizzle')
    khdr['PSFBROAD'] = (True, 'cheap analytic pixfrac drop-box broadening (fallback)')
    khdr['PSFBOXPX'] = (round(box_width, 4), 'drop-box width applied, output pixels')
    khdr['PSFPED'] = (round(pedestal_frac, 6), 'pedestal removed after broadening (frac of peak)')
    make_psf.write_fits(broadened, khdr, canonical_kernel)

    raw_norm = analytic_kernel / analytic_kernel.max() if analytic_kernel.max() > 0 else analytic_kernel
    make_psf.plot_psf(broadened, None, [raw_norm], out_scale, fwhm_after,
                      os.path.join(psf_dir, 'psf.png'),
                      title=f'{khdr.get("PSFLENS", "")}  {khdr.get("PSFFILT", "")}  '
                            f'[broadened_{method}]  (analytic fallback)')

    thdr = khdr.copy()
    thdr['PSFKIND'] = ('trimmed', 'amplitude-trimmed modelling kernel')
    thdr['PSFTRIM'] = (trim_threshold, 'azimuthal PSF < this x peak sets the radius')
    thdr['PSFPASS'] = (drizzle_pass, 'drizzle pass the PSF matches')
    make_psf.write_fits(trimmed, thdr, os.path.join(stamps_dir, f'psf.fits'))

    return {
        'method': f'broadened_{method}',
        'fwhm_pix': round(fwhm_after, 4) if fwhm_after is not None else None,
        'kernel_size': int(broadened.shape[0]),
        'trimmed_kernel_size': int(trim_size),
        'trim_threshold': trim_threshold,
        'pedestal_frac': round(pedestal_frac, 6),
        'box_width_px': round(box_width, 4),
    }


# ── Callable entry point, HST route (also used by make_psf to auto-chain model-tier) ─
def run_injection(lens, filt, sample=None, drizzle_pass='auto', trim_threshold=1e-3,
                  keep_work=False, promote=None, blur_sigma_det=None):
    """Build the drizzle-broadened injected PSF for (sample, lens, filt) and, when the
    product's primary build is on the model tier, PROMOTE it to the canonical
    psf_kernel.fits / psf.fits (the pre-broadening analytic model is moved
    aside to *_analytic for comparison). Returns the record dict written to
    info/provenance/lens_psf_injected.json, or None on a no-data outcome.

    `promote`: None (default) auto-detects from info/provenance/lens_psf.json (True for a model-tier
    primary, False -- i.e. a parallel, non-canonical '*_injected' product -- for an
    empirical primary, matching the --all validation mode). Pass True/False to override,
    e.g. make_psf.py knows definitively it just built a model-tier product."""
    sample = sample or mast_target_names.DEFAULT_SAMPLE
    lens_rel = make_psf._lens_rel(sample, lens)
    drizzled_dir = os.path.join(ws_path, 'data', 'drizzled', lens_rel, filt)
    src_dir = os.path.join(ws_path, 'data', 'drizzle_files', lens_rel, filt)
    psf_dir = os.path.join(ws_path, 'data', 'psf', lens_rel, filt)
    stamps_dir = stamp_paths.psf_stamp_dir(ws_path, sample, lens, filt)
    json_path = os.path.join(_INFO_ROOT, 'provenance', 'lens_psf_injected.json')

    # No-data outcome: matches the other scripts -- record null, exit 0.
    if not os.path.isdir(drizzled_dir) or not _has_products(drizzled_dir):
        print(f'=== NO DATA: {lens} {filt} (no drizzled products in {drizzled_dir})')
        info_json.update(json_path, sample, lens, filt, None)
        return None

    # Resolve the science pass (recorded in the kernel header + the recentring reference).
    if drizzle_pass == 'auto':
        has_cr = bool(glob.glob(os.path.join(drizzled_dir, '*_cr_*_sci.fits')))
        drizzle_pass = 'cr' if has_cr else 'nocrrej'
    sci_file, _wht = find_products(drizzled_dir, drizzle_pass)
    with fits.open(sci_file) as hdul:
        sci_hdr = hdul[0].header
    inst_key = make_psf.instrument_key(sci_hdr)
    scale = proj_plane_pixel_scales(WCS(sci_hdr).celestial)[0] * 3600.0
    if inst_key not in _DRIZ:
        raise KeyError(f'no injection drizzle config for instrument {inst_key!r}')
    size = int(make_psf._tables()[1][inst_key]['star_size'])
    print(f'{lens} {filt}  [{inst_key}, {drizzle_pass} pass, {scale:.4f}"/px, kernel {size}px]')

    coord = catalogue_coord(lens, sample)   # any sample, through the profile

    _set_ref_env()
    work_dir = os.path.join(src_dir, 'psf_inject')
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)

    cwd = os.getcwd()
    try:
        print('  staging science-prepared inputs ...')
        drizzle_input, sci_paths, _ivm = stage_inputs(inst_key, src_dir, work_dir)
        print(f'  {len(sci_paths)} frames')

        print('  building model-PSF renderers ...')
        blur_sigma = psf_models.model_blur_sigma(inst_key, filt) if blur_sigma_det is None else blur_sigma_det
        renderers, method = build_renderers(inst_key, filt, sample, lens,
                                            sci_paths, src_dir, coord, blur_sigma_det=blur_sigma)
        print(f'  model source: {method}' + (f', blurred by {blur_sigma:.3f} detector px (calibrated)' if blur_sigma else ''))

        # The kernel is the mean of a GRID x GRID grid of stars on science-grid pixel centres
        # (see GRID / MIN_PHASE_STARS above), each pass one injection + drizzle of the same
        # staged frames (the SCI arrays are zeroed and re-filled per pass).
        crops, fwhms, n_passes, n_inj, lens_frames, raw = [], [], 0, 0, None, None
        for shift in [(0, 0)] + PHASE_SHIFTS:
            pix, sky, centre = grid_positions(sci_hdr, coord, size, shift)
            on = np.array([inject_frame(sci, renderers[sci], sky) for sci in sci_paths])  # frames x stars
            if n_passes == 0:
                lens_frames = on[:, centre]
                n_inj = int(lens_frames.sum())
                print(f'  injected the model PSF into {n_inj}/{len(sci_paths)} frames at the lens')
                if n_inj == 0:
                    raise RuntimeError('lens fell off every frame; nothing injected')
            use = [s_ for s_ in range(len(pix)) if np.array_equal(on[:, s_], lens_frames)]
            if centre not in use and np.array_equal(on[:, centre] > 0, lens_frames > 0):
                use.append(centre)        # the lens star itself, even if clipped by a chip edge
            os.chdir(work_dir)
            try:
                for f in glob.glob('psf_inject*'):
                    os.remove(f)
                out_sci = run_injection_drizzle(inst_key, drizzle_input, coord)
                out = np.nan_to_num(np.asarray(fits.getdata(out_sci), float))
                # the injected mosaic's OWN WCS: it is the untied lattice the stars were
                # gridded on (grid_positions), so the crops land on the flux. The science
                # header's tied CRVAL must NOT be adopted here (see grid_positions).
                owcs = WCS(fits.getheader(out_sci))
            finally:
                os.chdir(cwd)
            n_passes += 1
            for s_ in use:
                x, y = (float(v) for v in owcs.world_to_pixel(sky[s_]))
                if max(abs(x - round(x)), abs(y - round(y))) > GRID_PHASE_TOL:
                    raise RuntimeError(f'injected drizzle grid is not the science grid: star {s_} '
                                       f'at ({x:.4f}, {y:.4f})')
                crop = make_psf._crop_centered(out, size, int(round(x)), int(round(y)))
                if crop.sum() <= 0:
                    raise RuntimeError(f'injected star {s_} drizzled to nothing')
                crops.append(crop / crop.sum())
                fwhms.append(make_psf.measure_fwhm(crops[-1]))
                if s_ == centre and n_passes == 1:
                    raw = crop.copy()
            if len(crops) >= MIN_PHASE_STARS:
                break
        if raw is None:
            raw = crops[0].copy()
        print(f'  {len(crops)} grid stars on the lens\'s frames from {n_passes} pass'
              f'{"es" if n_passes > 1 else ""}')
    finally:
        os.chdir(cwd)

    kernel = np.mean(crops, axis=0)
    # the per-pixel scatter of the single-phase stars about their mean: what a COMPACT
    # source (a lens core, a point-like image) can see instead of the mean (JWST repo,
    # err_method model_vs_stars+phase); make_psf_err_injected adds it to the error map
    phase_std = np.std(crops, axis=0, ddof=1) if len(crops) >= 3 else None
    fw = np.array([f for f in fwhms if f is not None], float)

    # Post-process as make_psf does a model kernel: the injected star is noiseless, so no
    # pedestal is removed (until 2026-11-03 the outer-annulus median was; on these truncated
    # ~0.6"-wide models it was ~0 anyway, and on a real wing it removes real flux).
    kernel = kernel / kernel.sum()
    kernel, n_detached = make_psf.remove_detached_components(kernel, trim_threshold)
    if n_detached:
        kernel = kernel / kernel.sum()
        print(f'  connectivity backstop (injected kernel): zeroed {n_detached}px in '
              f'detached blobs')
    pedestal_frac = 0.0
    ped_frac, scat_frac = make_psf.wing_stats(kernel)
    trimmed, trim_size = make_psf.trim_kernel_to_amplitude(kernel, trim_threshold)
    fwhm_pix = make_psf.measure_fwhm(kernel)
    if fwhm_pix is not None:
        print(f'  kernel FWHM: {fwhm_pix:.2f} px = {fwhm_pix * scale:.3f}"')
    print(f'  full kernel {kernel.shape[0]}px -> trimmed {trim_size}px '
          f'(amplitude<{trim_threshold:g} of peak)')

    if promote is None:
        promote = _is_model_tier(sample, lens, filt)

    os.makedirs(psf_dir, exist_ok=True)
    os.makedirs(stamps_dir, exist_ok=True)

    khdr = fits.Header()
    khdr['PSFMETH'] = (method, 'injection-drizzled model PSF (Anderson 2016)')
    khdr['PSFOVSMP'] = (1, 'injected kernel is at image scale (no oversampling)')
    khdr['PSFPXSCL'] = (round(scale, 5), 'kernel pixel scale (arcsec)')
    khdr['PSFFWHM'] = (round(fwhm_pix, 4) if fwhm_pix is not None else 0.0,
                       'fitted kernel FWHM (pixels)')
    khdr['PSFLENS'] = (lens, 'lens')
    khdr['PSFFILT'] = (filt, 'filter')
    khdr['PSFKIND'] = ('full', 'full kernel (trimmed copy in the psf stamp dir)')
    khdr['PSFPED'] = (round(pedestal_frac, 6), 'ePSF-wing pedestal removed (fraction of peak)')
    khdr['PSFINJ'] = (True, 'built by artificial-star injection + re-drizzle')
    khdr['PSFBLUR'] = (round(float(blur_sigma or 0.0), 4), 'calibrated extra blur of the model (detector px)')
    khdr['PSFSCALE'] = (round(psf_models.model_width_scale(inst_key, filt), 4), 'calibrated width scale of the model')
    khdr['PSFNSTI'] = (len(crops), 'injected grid stars averaged (sub-pixel phases)')
    khdr['PSFNPASS'] = (n_passes, 'injection passes (grid shifted per pass)')
    khdr['PSFPHERR'] = (round(float(np.sqrt(np.sum(phase_std ** 2))), 6) if phase_std is not None else 0.0,
                        'integrated sub-pixel-phase scatter of the stars')

    if promote:
        # Move the existing analytic-model files aside, then write the injected build
        # under the CANONICAL names -- this is what downstream (and every other script)
        # reads. No separate "_injected"-suffixed files: promotion means there is exactly
        # one canonical kernel again, just now the drizzle-broadened one.
        _promote(psf_dir, stamps_dir)
        kernel_path = os.path.join(psf_dir, 'psf_kernel.fits')
        png_path = os.path.join(psf_dir, 'psf.png')
        stamp_path = os.path.join(stamps_dir, f'psf.fits')
        title = f'{lens}  {filt}  [{method}]'
    else:
        # Empirical primary (--all validation mode): keep this as a parallel, clearly-named
        # comparison product; nothing canonical changes.
        kernel_path = os.path.join(psf_dir, 'psf_kernel_injected.fits')
        png_path = os.path.join(psf_dir, 'psf_injected.png')
        stamp_path = os.path.join(stamps_dir, f'psf_injected.fits')
        title = f'{lens}  {filt}  [{method}]  (injected)'

    make_psf.write_fits(kernel, khdr, kernel_path)

    # QA panel: reuse make_psf.plot_psf; the "star montage" shows the raw drizzled star.
    raw_norm = raw / raw.max() if raw.max() > 0 else raw
    make_psf.plot_psf(kernel, None, [raw_norm], scale, fwhm_pix, png_path, title=title)

    thdr = khdr.copy()
    thdr['PSFKIND'] = ('trimmed', 'amplitude-trimmed modelling kernel')
    thdr['PSFTRIM'] = (trim_threshold, 'azimuthal PSF < this x peak sets the radius')
    thdr['PSFPASS'] = (drizzle_pass, 'drizzle pass the PSF matches')
    make_psf.write_fits(trimmed, thdr, stamp_path)

    record = {
        'method': method,
        'fwhm_pix': round(fwhm_pix, 4) if fwhm_pix is not None else None,
        'kernel_size': int(kernel.shape[0]),
        'trimmed_kernel_size': int(trim_size),
        'trim_threshold': trim_threshold,
        'pedestal_frac': round(pedestal_frac, 6),
        'wing_scatter': round(scat_frac, 6),
        'n_frames': n_inj,
        'n_stars': len(crops),
        'n_passes': n_passes,
        'blur_sigma_det_px': round(float(blur_sigma or 0.0), 4),
        'width_scale': round(psf_models.model_width_scale(inst_key, filt), 4),
        'star_fwhm_pix': [round(float(fw.min()), 4), round(float(np.median(fw)), 4), round(float(fw.max()), 4)] if len(fw) else None,
        'phase_err_frac': round(float(np.sqrt(np.sum(phase_std ** 2))), 6) if phase_std is not None else None,
    }
    if phase_std is not None:
        phdr = khdr.copy()
        phdr['PSFKIND'] = ('phase_std', 'per-pixel std of the injected stars about the kernel')
        make_psf.write_fits(phase_std, phdr, os.path.join(psf_dir, 'psf_kernel_phase_std.fits'))
    info_json.update(json_path, sample, lens, filt, record)

    if promote:
        # The canonical lens_psf.json entry must describe what's now actually in
        # psf.fits: the injected build, not the superseded analytic one.
        psf_json = os.path.join(_INFO_ROOT, 'provenance', 'lens_psf.json')
        info_json.update(psf_json, sample, lens, filt, dict(record))
        print(f'  promoted: {method} is now the canonical PSF '
              f'(analytic model kept as *_analytic)')

    if not keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    print('  done')
    return record


# ── JWST route: cal-frame staging through Image3Pipeline ──────────────────────────
_crds_pinned = None     # the context use_science_crds set, so a later band can replace it


def use_science_crds(rec):
    """Pin CRDS to the context the science mosaic was made with (its lens_products record).
    tweakreg's parameters come from CRDS, so a newer context can align the injected frames
    differently from the science (SPT2147-50 F444W, jwst_1623 for jwst_1584: a frame shift of
    4.3 mas for 15.8, and up to 2% of the peak in other bands' kernels). A CRDS_CONTEXT set by the user wins.
    Returns the context in use, or None when neither gives one."""
    global _crds_pinned
    current, science = os.environ.get('CRDS_CONTEXT'), str(rec.get('crds_context') or '')
    if current and current != _crds_pinned:
        if current != science:
            print(f'  WARNING: CRDS_CONTEXT={current} is set, but the science mosaic used {science or "an unrecorded one"}')
        return current
    if not re.fullmatch(r'jwst_\d+\.pmap', science):
        os.environ.pop('CRDS_CONTEXT', None)
        _crds_pinned = None
        print('  WARNING: no CRDS context recorded for the science mosaic; using the current default')
        return None
    os.environ['CRDS_CONTEXT'] = _crds_pinned = science
    return science


def science_grid(sample, lens, filt, variant=''):
    """The science mosaic's record, cal files and output grid. Returns a dict."""
    import reduce_nircam     # lazy: the JWST satellite's frame staging
    key = filt + stamp_paths.variant_tag(variant)
    rec = info_json.load(info_json.path(ws_path, 'lens_products.json')).get(sample, {}).get(lens, {}).get(key)
    if not rec:
        raise RuntimeError(f'no lens_products.json record for {sample}/{lens} {key}; reduce it first')
    if variant == 'mastcal':
        cal_dir = os.path.join(ws_path, 'data', 'calibrated', sample, lens, filt)
    else:
        cal_dir = reduce_nircam._stage_dir('stage2', sample, lens, filt, variant)
    cals = [os.path.join(cal_dir, r + '_cal.fits') for r in rec['rootnames']]
    missing = [c for c in cals if not os.path.exists(c)]
    if missing:
        raise RuntimeError(f'{len(missing)} of {len(cals)} cal files missing (e.g. {missing[0]}); '
                           'injection needs the frames the mosaic was made from')
    coord = catalogue_coord(lens, sample)
    scale = float(rec['scale'])
    field = float(rec.get('field_arcsec') or reduce_nircam.DEFAULT_FIELD)
    n = reduce_nircam.mosaic_side(field, scale)
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [coord.ra.deg, coord.dec.deg]
    w.wcs.crpix = [(n - 1) / 2.0 + 1, (n - 1) / 2.0 + 1]        # resample's crpix is 0-based
    w.wcs.cd = [[-scale / 3600.0, 0.0], [0.0, scale / 3600.0]]
    return dict(rec=rec, cals=cals, coord=coord, scale=scale, field=field, n=n, wcs=w,
                tweakreg=rec.get('tweakreg') or 'relative',
                lens_first=bool(rec.get('tweakreg_lens_first')),
                offsets=rec.get('tweak_offsets_mas') if rec.get('tweakreg') == 'from_lw' else None)


def effective_psf(src, oversample=None):
    """(epsf, c): the oversampled STPSF array `src` (star at its centre) pixel-integrated by a
    box of `oversample` subpixels, i.e. an effective PSF whose value at an offset is the flux a
    detector pixel centred there collects; `c` is the star's index in it (both axes)."""
    oversample = psf_models.STPSF_OVERSAMPLE if oversample is None else oversample
    pad = 2 * oversample
    return psf_models.drop_convolve_box(np.pad(src, pad), float(oversample)), (src.shape[0] - 1) / 2.0 + pad


def render_epsf(epsf, c, x, y, half, oversample=None):
    """(stamp, iy0, ix0): the effective PSF as detector pixel values around a star at (x, y),
    a (2*half+1)^2 stamp, unit sum, cubic-sampled at each pixel centre."""
    oversample = psf_models.STPSF_OVERSAMPLE if oversample is None else oversample
    ix, iy = int(round(x)), int(round(y))
    offs = np.arange(-half, half + 1)
    XX, YY = np.meshgrid(offs, offs)
    sx = c + (XX + ix - x) * oversample
    sy = c + (YY + iy - y) * oversample
    stamp = map_coordinates(epsf, [sy.ravel(), sx.ravel()], order=3, mode='constant', cval=0.0)
    stamp = np.clip(stamp.reshape(XX.shape), 0.0, None)
    return stamp / stamp.sum(), iy - half, ix - half


def aligned_library(g, filt, work_dir, name, track=None):
    """The band's cal frames (science_grid `g`) as a ModelLibrary carrying the science WCS:
    tweakreg re-run with the science settings, or, for a `from_lw` SW band, each frame moved
    by its recorded LW offset. Returns (pipe, library, before): `before` is `track`'s
    position on each frame under the a-priori WCS (None if no `track`)."""
    import reduce_nircam
    from jwst.pipeline import Image3Pipeline
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir)
    asn = reduce_nircam.write_asn(g['cals'], name, work_dir)
    mode = 'skip' if g['offsets'] is not None else g['tweakreg']
    steps = reduce_nircam.image3_steps(g['coord'], g['scale'], g['field'], mode, g['lens_first'])
    config, config_file = Image3Pipeline.build_config(asn, steps=steps)
    config.pop('class', None)
    pipe = Image3Pipeline.from_config_section(config, name=config.get('name'), config_file=config_file)
    pipe.in_memory = len(g['cals']) <= IN_MEMORY_MAX
    library = pipe._load_input_as_library(asn)
    before = None
    if track is not None:
        before = {}
        with library:
            for i, model in enumerate(library):
                before[model.meta.filename] = model.meta.wcs.backward_transform(track.ra.deg, track.dec.deg)
                library.shelve(model, i, modify=False)
    if g['offsets'] is not None:
        # a SW band of a tweakreg_sw_from_lw sample: the science moved each frame by its
        # exposure's LW offset instead of fitting it, so the injection does the same
        with library:
            for i, model in enumerate(library):
                o = g['offsets'].get(reduce_nircam._rootname(model.meta.filename))
                if o is not None:
                    model.meta.wcs = reduce_nircam.shift_wcs(model.meta.wcs, o)
                library.shelve(model, i, modify=o is not None)
    else:
        library = pipe.tweakreg.run(library)
    return pipe, library, before


def inject_stars(library, stars, filt, fov, anchor=None, before=None, charge_diffusion=None, cache=None):
    """Replace every frame's SCI by STPSF stars at `stars` (SkyCoord array; NaN pixels stay
    NaN, ERR/DQ/variances untouched, so the ivm weights are the science ones), in place.

    With `anchor` (an index into `stars`), one STPSF per frame at that star, or the on-frame
    star nearest it: right for a grid of stars ~15" across, where the field dependence is far
    below the phase effect. Without it, each star gets the STPSF at its own detector position
    (cached per 256-px cell), for stars spread over a field. Returns (frames, on, cache):
    a record per frame (of the anchor star, with `before` its a-priori position), each star's
    flux fraction on each frame, and the STPSF cache."""
    det_scale = mast_target_names.NATIVE_SCALE[mast_target_names.channel(filt)]
    half = fov // 2
    frames, cache = [], ({} if cache is None else cache)
    on = np.zeros((len(library), len(stars)))
    with library:
        for i, model in enumerate(library):
            sci = np.where(np.isfinite(model.data), 0.0, np.nan).astype(np.float32)
            ny, nx = sci.shape
            xs, ys = (np.asarray(v, float) for v in model.meta.wcs.backward_transform(stars.ra.deg, stars.dec.deg))
            rec = dict(file=os.path.basename(model.meta.filename), tweakreg=model.meta.cal_step.tweakreg)
            if anchor is not None:
                rec.update(x=round(float(xs[anchor]), 3), y=round(float(ys[anchor]), 3))
                if before is not None:
                    x0, y0 = before[model.meta.filename]
                    rec['tweak_shift_mas'] = round(float(np.hypot(xs[anchor] - x0, ys[anchor] - y0)) * det_scale * 1e3, 1)
            near = np.isfinite(xs) & np.isfinite(ys) & (xs > -half) & (xs < nx + half) & (ys > -half) & (ys < ny + half)
            det, date = model.meta.instrument.detector, model.meta.observation.date_beg
            sinfo = None
            for s in np.flatnonzero(near):
                if anchor is not None:
                    idx = np.flatnonzero(near)
                    s0 = anchor if near[anchor] else int(idx[np.argmin(np.abs(idx - anchor))])
                else:
                    s0 = s
                key = (det, str(date)[:10], round(xs[s0] / 256), round(ys[s0] / 256))
                if key not in cache:
                    # a star just off the detector still spills light onto it; STPSF wants an
                    # on-detector position, and the PSF varies slowly there
                    sx_, sy_ = float(np.clip(xs[s0], 0, nx - 1)), float(np.clip(ys[s0], 0, ny - 1))
                    src, info = psf_models.stpsf_detector_psf(filt, det, sx_, sy_, date, fov,
                                                              charge_diffusion=charge_diffusion)
                    cache[key] = (effective_psf(src), info)
                (epsf, c), sinfo = cache[key]
                stamp, sy0, sx0 = render_epsf(epsf, c, xs[s], ys[s], half)
                gy0, gx0 = max(0, sy0), max(0, sx0)
                gy1, gx1 = min(ny, sy0 + fov), min(nx, sx0 + fov)
                if gy1 > gy0 and gx1 > gx0:
                    part = stamp[gy0 - sy0:gy1 - sy0, gx0 - sx0:gx1 - sx0]
                    sci[gy0:gy1, gx0:gx1] += _INJECT_FLUX * part
                    on[i, s] = part.sum()
            if anchor is not None and on[i, anchor] > 0 and sinfo is not None:
                rec.update(detector=sinfo['detector'], opd=sinfo['opd'], flux_on_frame=round(float(on[i, anchor]), 4))
            model.data = sci
            model.meta.background.level = 0.0
            model.meta.background.subtracted = True
            frames.append(rec)
            library.shelve(model, i, modify=True)
    return frames, on, cache


def _injected_mosaic_jwst(sample, lens, filt, coords, size, variant='', work_dir=None,
                          charge_diffusion=None):
    """STPSF stars at `coords` (each with the PSF at its own detector position) injected into
    the band's cal frames and resampled onto the FULL science grid, as the science was.
    Returns (data, wcs, info): the mosaic (NaN -> 0), its gwcs, and the STPSF info of one call.
    psf_star_check puts a noiseless twin under every real PSF star this way."""
    import reduce_nircam
    reduce_nircam.setup_crds()
    g = science_grid(sample, lens, filt, variant)
    use_science_crds(g['rec'])
    work_dir = work_dir or os.path.join(ws_path, 'data', 'psf', sample, lens, filt, '_twins_work')
    try:
        pipe, library, _ = aligned_library(g, filt, work_dir, f'{lens.replace("+", "p")}_{filt}_twins'.lower())
        fov = int(np.ceil(size * g['scale'] / mast_target_names.NATIVE_SCALE[mast_target_names.channel(filt)] * FOV_PAD)) | 1
        _, on, cache = inject_stars(library, coords, filt, fov, charge_diffusion=charge_diffusion)
        r = pipe.resample
        r.save_results = False
        r.in_memory = True
        result = r.run(library)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return np.nan_to_num(np.asarray(result.data, float)), result.meta.wcs, dict(
        n_stpsf_calls=len(cache), stars_on_frames=[int(v) for v in (on > 0).sum(axis=0)],
        **next(iter(cache.values()))[1])


def injected_kernel(sample, lens, filt, size, variant='', work_dir=None, keep_work=False):
    """The resample-broadened STPSF kernel for one band: (size x size, unit sum, North-up at
    the mosaic scale, centred on the central pixel), an info dict, and the per-pixel std of the
    stars about it (the sub-pixel-phase scatter; None with fewer than 3 stars). Raises on
    failure.

    A GRID x GRID grid of stars around the lens, each on an output-pixel centre, so each lands
    at a different sub-pixel phase on the detectors; the kernel is their mean. One star is one
    phase, and with 2-4 dithers an undersampled SW star's resampled width depends on it: on
    SPT0418-47 F115W, single stars a pixel or two apart ranged 0.049-0.064" (2026-10-30). Only
    stars that fall wholly on exactly the frames the lens does are used, so every star has the
    lens's depth and weights."""
    import reduce_nircam
    t0 = time.time()
    reduce_nircam.setup_crds()
    g = science_grid(sample, lens, filt, variant)
    crds_context = use_science_crds(g['rec'])
    w, scale, n = g['wcs'], g['scale'], g['n']
    deflector = getattr(mast_target_names, 'deflector_coord')
    target = deflector(lens, sample) or g['coord']
    px, py = (float(v) for v in w.world_to_pixel(target))
    ix, iy = int(np.floor(px + 0.5)), int(np.floor(py + 0.5))   # at a pixel corner (crval), the upper pixel
    sp = size + size // 2
    k = GRID // 2
    grid = [(ix + i * sp, iy + j * sp) for j in range(-k, k + 1) for i in range(-k, k + 1)]
    stars = w.pixel_to_world([p[0] for p in grid], [p[1] for p in grid])
    centre = GRID * GRID // 2                                 # the star at the lens
    m = 2 * k * sp + size + 2 * SUBGRID_MARGIN + 1
    m += m % 2                                                # even, as the science side
    ox, oy = ix - m // 2, iy - m // 2                        # sub-grid pixel 0 = science pixel o
    print(f'  injection: {len(g["cals"])} cal frames, {len(grid)} stars every {sp} px around science pixel '
          f'({ix}, {iy}), sub-grid {m} px, tweakreg {g["tweakreg"]}', flush=True)

    work_dir = work_dir or os.path.join(ws_path, 'data', 'psf', sample, lens, filt, '_inject_work')
    lens_star = stars[centre]
    crops, fwhms, n_passes, cache = [], [], 0, {}
    try:
        pipe, library, before = aligned_library(g, filt, work_dir, f'{lens.replace("+", "p")}_{filt}_inject'.lower(),
                                                track=lens_star)
        fov = int(np.ceil(size * scale / mast_target_names.NATIVE_SCALE[mast_target_names.channel(filt)] * FOV_PAD)) | 1
        r = pipe.resample
        r.output_shape = [m, m]
        r.crpix = [(n - 1) / 2.0 - ox, (n - 1) / 2.0 - oy]
        r.save_results = False
        r.in_memory = True
        # Pass 1 is the grid as placed. A star is used when it lies wholly on exactly the frames
        # the lens lies on. Near detector edges few do (one on COSJ100024+015334), and one star is one
        # sub-pixel phase, so passes with the grid shifted by whole output pixels follow until
        # MIN_PHASE_STARS stars are averaged; every pass's star at the lens stays on its frames.
        for dx, dy in [(0, 0)] + PHASE_SHIFTS:
            pgrid = [(x + dx, y + dy) for x, y in grid]
            pstars = w.pixel_to_world([p[0] for p in pgrid], [p[1] for p in pgrid])
            first = n_passes == 0
            pframes, on, cache = inject_stars(library, pstars, filt, fov, anchor=centre,
                                              before=before if first else None, cache=cache)
            if first:
                frames = pframes
                lens_frames = on[:, centre] > 0
                n_inj = int(lens_frames.sum())
                if n_inj == 0:
                    raise RuntimeError('the lens falls on no frame')
            use = [s_ for s_ in range(len(pgrid))
                   if np.array_equal(on[:, s_] > 0, lens_frames) and np.all(on[lens_frames, s_] > 0.999)]
            if centre not in use and (first or np.array_equal(on[:, centre] > 0, lens_frames)):
                use.append(centre)        # the star at the lens, whatever its coverage (it may sit near
                                          # a detector edge, as on COSJ100024+015334), if on the lens's frames
            result = r.run(library)
            data = np.nan_to_num(np.asarray(result.data, float))
            n_passes += 1
            cxs, cys = (np.asarray(v, float) for v in result.meta.wcs.backward_transform(pstars.ra.deg, pstars.dec.deg))
            for s_ in use:
                ex, ey = pgrid[s_][0] - ox, pgrid[s_][1] - oy
                if max(abs(cxs[s_] - ex), abs(cys[s_] - ey)) > 1e-3:
                    raise RuntimeError(f'injected resample grid is not the science grid: star {s_} at '
                                       f'({cxs[s_]:.4f}, {cys[s_]:.4f}), expected ({ex}, {ey})')
                crop = make_psf._crop_centered(data, size, ex, ey)
                if crop.sum() <= 0:
                    raise RuntimeError(f'injected star {s_} resampled to nothing')
                crops.append(crop / crop.sum())
                fwhms.append(make_psf.measure_fwhm(crops[-1]))
            if len(crops) >= MIN_PHASE_STARS:
                break
        print(f'  injected into {n_inj}/{len(frames)} frames at the lens ({len(cache)} STPSF calls), '
              f'{len(crops)} stars from {n_passes} pass{"es" if n_passes > 1 else ""}; tweakreg '
              + ', '.join(f"{f['tweakreg']} {f['tweak_shift_mas']} mas" for f in frames if 'detector' in f), flush=True)
    finally:
        if not keep_work:
            shutil.rmtree(work_dir, ignore_errors=True)

    kernel = np.mean(crops, axis=0)
    kernel /= kernel.sum()
    # the kernel a COMPACT source sees is one phase's, not the mean: a bright lens core lands at
    # one sub-pixel position on each detector, so its PSF scatters about the mean by this much
    # (extended emission averages it away)
    phase_std = np.std(crops, axis=0, ddof=1) if len(crops) >= 3 else None
    h = size // 2
    dx, dy = centroid_com(kernel[h - 3:h + 4, h - 3:h + 4])
    fw = np.array([f for f in fwhms if f is not None]) * scale
    info = dict(n_frames=len(frames), n_injected=n_inj, n_stars=len(crops), n_passes=n_passes, star_spacing_px=sp,
                frames=frames, tweakreg=g['tweakreg'], crds_context=crds_context,
                lens_star_ra=round(lens_star.ra.deg, 8), lens_star_dec=round(lens_star.dec.deg, 8),
                star_fwhm_arcsec=[round(float(fw.min()), 4), round(float(np.median(fw)), 4), round(float(fw.max()), 4)],
                centroid_offset_mas=[round((dx - 3) * scale * 1e3, 2), round((dy - 3) * scale * 1e3, 2)],
                stpsf_version=next(iter(cache.values()))[1]['stpsf_version'], stpsf_fov_pixels=fov,
                charge_diffusion_sigma=next(iter(cache.values()))[1]['charge_diffusion_sigma'],
                phase_err_frac=round(float(np.sqrt(np.sum(phase_std ** 2))), 5) if phase_std is not None else None,
                seconds=round(time.time() - t0, 1))
    print(f'  injected kernel: mean of {len(crops)} stars (single-star FWHM {fw.min():.4f}-{fw.max():.4f}", '
          f'median {np.median(fw):.4f}"), core centroid offset ({info["centroid_offset_mas"][0]:+.1f}, '
          f'{info["centroid_offset_mas"][1]:+.1f}) mas, {info["seconds"]:.0f}s', flush=True)
    return kernel, info, phase_std


def injected_mosaic(sample, lens, filt, coords, size=None, blur_sigma_det=None, variant='',
                    work_dir=None, charge_diffusion=None, cr_masked=True):
    """A noiseless injected twin mosaic at every sky position in `coords`, drizzled/resampled
    as the science was: (mosaic, the mosaic's WCS, info). psf_star_check puts a twin under
    every real PSF star this way. The staging is telescope policy: the HST route stages the
    science-prepared drizzle_files and re-drizzles (coords must be on the UNTIED lattice,
    untied_science_wcs), the JWST route stages the cal frames through Image3Pipeline and
    resamples onto the full science grid (size = the kernel side in output px, required).
    cr_masked=False (HST route) matches the no-CR mosaic: its pipeline ERR weights, and no
    cosmic-ray flags (they sit on many star cores and would punch holes in the twins)."""
    route = _policy('PSF_MODEL_ROUTE', 'hst')
    if route == 'hst':
        return _injected_mosaic_hst(sample, lens, filt, coords, blur_sigma_det=blur_sigma_det,
                                    work_dir=work_dir, cr_masked=cr_masked)
    if route == 'jwst':
        if size is None:
            raise TypeError("injected_mosaic under the 'jwst' route needs `size` (the kernel "
                            'side in output pixels)')
        return _injected_mosaic_jwst(sample, lens, filt, coords, size, variant=variant,
                                     work_dir=work_dir, charge_diffusion=charge_diffusion)
    raise SystemExit(f"profile PSF_MODEL_ROUTE {route!r} is not 'hst' or 'jwst'")


# ── Main ──────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lens', required=True)
    p.add_argument('--filt', required=True)
    p.add_argument('--sample', type=mast_target_names.sample_arg, default=None,
                   help='default: the sample --lens is in')
    p.add_argument('--pass', dest='drizzle_pass', choices=['auto', 'cr', 'nocrrej'],
                   default='auto', help="science pass the trimmed kernel is recorded against (PSFPASS) "
                                        "and star recentring (default auto: CR if present). HST route only.")
    p.add_argument('--variant', default='',
                   help="which reduction variant's mosaic to inject from (i2d source only; "
                        "default standard)")
    p.add_argument('--trim-threshold', dest='trim_threshold', type=float, default=None,
                   help='amplitude fraction of peak at which the trimmed modelling kernel is '
                        'cut (matches make_psf; default: the profile PSF_TRIM_THRESHOLD).')
    p.add_argument('--keep-work', action='store_true',
                   help='keep the injection working dir for inspection instead of removing it')
    a = p.parse_args()
    sample = mast_target_names.resolve_sample(p, a)
    canon = getattr(mast_target_names, 'canonical_filter', None)
    filt = canon(a.filt) if canon else a.filt   # JWST uppercases; HST names are canonical
    trim = (a.trim_threshold if a.trim_threshold is not None
            else float(make_psf._policy('PSF_TRIM_THRESHOLD', 1e-3)))
    route = _policy('PSF_MODEL_ROUTE', 'hst')

    if route == 'hst':
        run_injection(a.lens, filt, sample, drizzle_pass=a.drizzle_pass,
                      trim_threshold=trim, keep_work=a.keep_work)
        return

    # JWST validation route: the injected kernel as a parallel comparison product,
    # touching neither psf.fits nor lens_psf.json.
    ch = mast_target_names.channel(filt)
    size = int(make_psf._tables()[1][f'NIRCAM/{ch}']['star_size']) | 1
    print(f'{a.lens} {filt}  [NIRCAM/{ch}, kernel {size} px]')
    kernel, info, _ = injected_kernel(sample, a.lens, filt, size, a.variant, keep_work=a.keep_work)

    fwhm = make_psf.measure_fwhm(kernel)
    scale = science_grid(sample, a.lens, filt, a.variant)['scale']
    out_dir = os.path.join(ws_path, 'data', 'psf', sample, a.lens, filt)
    os.makedirs(out_dir, exist_ok=True)
    hdr = fits.Header()
    hdr['PSFMETH'] = ('inject_stpsf', 'STPSF injected into the cal frames + resample')
    hdr['PSFINJ'] = (True, 'built by artificial-star injection + resample')
    hdr['PSFPXSCL'] = (round(scale, 5), 'kernel pixel scale (arcsec)')
    hdr['PSFFWHM'] = (round(fwhm, 4) if fwhm else 0.0, 'fitted kernel FWHM (pixels)')
    hdr['PSFLENS'], hdr['PSFFILT'] = a.lens, filt
    hdr['PSFNINJ'] = (info['n_injected'], 'frames holding the lens star')
    hdr['PSFNSTI'] = (info['n_stars'], 'injected stars averaged')
    make_psf.write_fits(kernel, hdr, os.path.join(out_dir, 'psf_kernel_injected.fits'))
    make_psf.plot_psf(kernel, None, [], scale, fwhm, os.path.join(out_dir, 'psf_injected.png'),
                      title=f'{a.lens}  {filt}  [inject_stpsf]  ({info["n_stars"]} stars, {info["n_injected"]} frames)')

    shipped = info_json.load(info_json.path(ws_path, 'lens_psf.json')).get(sample, {}).get(a.lens, {}).get(filt) or {}
    record = dict(info, fwhm_pix=round(fwhm, 4) if fwhm else None,
                  fwhm_arcsec=round(fwhm * scale, 4) if fwhm else None,
                  compared_with=shipped.get('method'), compared_fwhm_arcsec=shipped.get('fwhm_arcsec'))
    info_json.update(info_json.path(ws_path, 'lens_psf_injected.json'), sample, a.lens, filt, record)
    if fwhm and shipped.get('fwhm_arcsec'):
        print(f'  FWHM injected {fwhm * scale:.4f}" vs shipped {shipped["method"]} {shipped["fwhm_arcsec"]:.4f}" '
              f'(ratio shipped/injected {shipped["fwhm_arcsec"] / (fwhm * scale):.3f})')
    print('=== done')


if __name__ == '__main__':
    main()
