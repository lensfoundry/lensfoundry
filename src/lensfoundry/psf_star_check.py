#!/usr/bin/env python
"""
The injected PSF model against the real PSF stars, one by one: check it, calibrate its
width, and measure its error.

    uv run python -m lensfoundry.psf_star_check --sample slacs --lens J0728+3835 --filt f160W   # from lensfoundry-hst
    uv run python -m lensfoundry.psf_star_check --lens SPT2147-50 --filt F444W                  # from lensfoundry-jwst
    uv run python -m lensfoundry.psf_star_check --calibrate          # the extra blur per camera+filter / charge diffusion
    uv run python -m lensfoundry.psf_star_check --error-maps         # model-vs-star error maps

Band mode. The band's PSF stars are make_psf.prepare_field's selection, the ones the
empirical check and the hybrid wing use. The model (the same source make_psf_inject uses)
is injected noiselessly at each star's own sky position into every staged science frame
and drizzled/resampled as the science was (make_psf_inject.injected_mosaic). Each real
star therefore has a twin at the same sub-pixel position, on the same frames, with the
same ERR/ivm weights, and nothing else differs -- a like-for-like test of the model that
no ePSF build can give. Per star it records the Gaussian FWHM of the real star and its
twin and their ratio, the peak fractions, the core amplitude fit real = a * twin + b, and
`extended` (real more than EXTENDED_RATIO broader than its twin: a compact galaxy or a
blend). Crops go to data/psf/<...>/star_check.npz, the summary to
info/provenance/lens_psf_starcheck.json.

── This is the lensfoundry-core union of the two satellites' psf_star_check.py ──
The HST band() is the superset: the split S/N gates (CAL_MIN_SNR for the blur
calibration, ERR_MIN_SNR for the error pool), the untied-lattice twin placement (a no-op
where no post-drizzle tie exists), the centroid guards, the error-map pool outliers, and
--calibrate-scale. The calibration JSON schema is telescope policy (both schemas are
kept, never unified into one):
  profile.PSF_CAL_SCHEMA  'blur_sigma' (default under the 'hst' model route: the extra
                          Gaussian blur in DETECTOR px per camera+filter,
                          blur_sigma_det_px + width_scale in
                          info/overrides/psf_model_calibration.json, which
                          psf_models.model_blur_sigma / model_width_scale apply) |
                          'charge_diffusion' (default under 'jwst': STPSF's charge
                          diffusion in ARCSEC per channel, charge_diffusion_sigma, which
                          psf_models.stpsf_detector_psf applies)
  The err_key and the calibration JSON entries follow the schema ('ACSWFC_F814W' vs
  'F444W'), as do the crop parameters (HST's flat CROP=31 with the psf_fwhm-scaled FWHM
  box vs the per-channel CROP/FWHM_BOX tables) and the sigma grid (output px vs
  milliarcsec).
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

import numpy as np

from lensfoundry import info_json
from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import psf_models             # the satellite's model tier
from lensfoundry.psf_models import gaussian_blur
from lensfoundry import make_psf
from lensfoundry import make_psf_inject
from lensfoundry import make_stamps

ws_path = mast_target_names.ws_path   # the satellite checkout's root, through the profile seam

EXTENDED_RATIO = 1.15       # real/twin FWHM above this: not a point source
CAL_MIN_SNR = 100.0         # peak S/N of a star used for the blur calibration (100 over 50: lower-S/N stars read
                            # systematically wider -- F555W blur 0.075/0.048/0.029/0.000 at snr 50/100/150/200 -- so a
                            # low gate biases the fit high; 2026-11-09 scan)
ERR_MIN_SNR = 50.0          # peak S/N for the error-map pool (50 over 100: same err_frac on well-populated filters,
                            # better-sampled sparse ones; noise only leaks in below 50)
CROP = 31                   # star crops (output px) for the record (blur_sigma schema); the calibration uses r_fit
CROP_CH = {'SW': 41, 'LW': 31}     # charge_diffusion schema: star crops (1.2" SW, 1.9" LW): the trimmed kernels' extent
FWHM_BOX_CH = {'SW': 21, 'LW': 15} # charge_diffusion schema: the FWHM fit's box (small, so neighbours stay out)
SIGMA_GRID = np.arange(0.0, 1.501, 0.05)   # extra blur grid, OUTPUT px (blur_sigma schema)
SIGMA_GRID_MAS = np.arange(0.0, 40.01, 1.0)  # extra blur grid, milliarcsec (charge_diffusion schema)
SCALE_GRID = np.arange(0.50, 1.201, 0.02)   # width-scale grid (dimensionless; blur_sigma schema)
STPSF_DEFAULT_CD = {'SW': 0.0062, 'LW': 0.018}   # stpsf.constants, NIRCam (arcsec)
STARCHECK_JSON = os.environ.get('PSF_STARCHECK_JSON') or os.path.join(ws_path, 'info', 'provenance', 'lens_psf_starcheck.json')
MODEL_ERROR_DIR = os.path.join(ws_path, 'data', 'psf', '_model_error')


def _policy(name, default):
    """An optional telescope-policy attribute of the satellite's profile module; the
    default is the HST behaviour (a profile that never heard of the attribute runs as
    the HST repo always has)."""
    return getattr(mast_target_names, name, default)


def _cal_schema():
    """The calibration JSON schema: the profile's PSF_CAL_SCHEMA, else derived from the
    model route ('jwst' -> 'charge_diffusion', else 'blur_sigma')."""
    return (getattr(mast_target_names, 'PSF_CAL_SCHEMA', None)
            or ('charge_diffusion' if _policy('PSF_MODEL_ROUTE', 'hst') == 'jwst'
                else 'blur_sigma'))


def err_key(inst_key, filt):
    """The pool key: camera+filter under the blur_sigma schema ('ACSWFC_F814W'), the bare
    filter under charge_diffusion ('F444W' -- charge diffusion is a detector property and
    the filters of a channel share it)."""
    if _cal_schema() == 'charge_diffusion':
        return filt
    return f'{inst_key.replace("/", "")}_{psf_models._base_filter(filt).upper()}'


def core_fit(r, t, e, rad, r_fit):
    """Weighted least squares real = a * twin + b within r_fit px: (a, b, chi2, n)."""
    m = (rad <= r_fit) & np.isfinite(r) & (e > 0)
    w = 1.0 / e[m] ** 2
    A = np.column_stack([t[m], np.ones(m.sum())])
    coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], r[m] * np.sqrt(w), rcond=None)[0]
    chi2 = float(np.sum(w * (r[m] - A @ coef) ** 2))
    return float(coef[0]), float(coef[1]), chi2, int(m.sum())


def _ns(filt):
    """A namespace for make_psf.prepare_field's cli slot under the i2d source: all tunables
    unset (None), the standard variant, auto method."""
    a = argparse.Namespace(variant='', method='auto', filt=filt)
    for k in ('threshold_scale', 'fwhm', 'psf_fwhm', 'min_sep', 'crowd_sep_frac', 'lens_mask_radius',
              'max_stars', 'min_stars', 'star_size', 'oversample', 'kernel_size'):
        setattr(a, k, None)
    return a


def band(sample, lens, filt, override=None):
    """Check one band: inject the model at every PSF star and record real-vs-twin per star.
    `override` is the twin width override: blur sigma in detector px under the blur_sigma
    schema, the charge diffusion in arcsec (or 'default') under charge_diffusion."""
    from astropy.io import fits
    t0 = time.time()
    route = _policy('PSF_MODEL_ROUTE', 'hst')
    schema = _cal_schema()
    if route == 'hst':
        fld = make_psf.prepare_field(sample, lens, filt, quiet=True)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            fld = make_psf.prepare_field(sample, lens, filt, cli=_ns(filt))
    if fld is None:
        print(f'{lens} {filt}: no mosaic')
        return
    tbl, sc, inst_key = fld['stars_tbl'], fld['scale'], fld['inst_key']
    rec = dict(n_stars=len(tbl), scale=sc)
    if schema == 'blur_sigma':
        rec.update(instrument=inst_key, star_pass=fld['star_pass'])
    if len(tbl) == 0:
        print(f'{lens} {filt}: no PSF stars')
        info_json.update(STARCHECK_JSON, sample, lens, filt, rec)
        return
    x, y = np.asarray(tbl['x'], float), np.asarray(tbl['y'], float)
    if route == 'hst':
        # The twins must land on the same ARRAY pixel (and sub-pixel phase) as the real stars.
        # A post-drizzle tie edited only CRVAL -- the pixels never moved -- and the injection
        # drizzle re-pins CRVAL to the catalogue position, so convert pixel->sky on the UNTIED
        # lattice (CRVAL set back to the catalogue position, as AstroDrizzle wrote it pre-tie),
        # not on the tied header WCS (miscut every twin by the tie on tied bands, 2026-11-12).
        coord0 = make_psf_inject.catalogue_coord(lens, sample)
        untied = fld['wcs'].deepcopy()
        untied.wcs.crval = [float(coord0.ra.deg), float(coord0.dec.deg)]
        coords = [untied.pixel_to_world(float(xi), float(yi)) for xi, yi in zip(x, y)]
        # A no-CR comparison mosaic has pipeline ERR weights and no WHTMODEL card. WFC3/IR's own
        # science mosaic is also named nocrrej, but has the science weights: go by the card.
        comparison = fld['star_pass'] == 'nocrrej' and fld['sci_hdr'].get('WHTMODEL') != 'SKY'
        size, kwargs = None, dict(blur_sigma_det=override, cr_masked=not comparison)
    else:
        coords = fld['wcs'].pixel_to_world(x, y)
        size = int(fld['params']['star_size']) | 1
        kwargs = dict(charge_diffusion=override)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            twin, twcs, inj = make_psf_inject.injected_mosaic(sample, lens, filt, coords,
                                                              size=size, **kwargs)
    except KeyError as e:
        # No model source for this filter (STDPSF/focus-diverse have no f475X or f600LP
        # grid, and every such band is empirical anyway): record a deliberate skip so the
        # calibration excludes the band instead of dying.
        if 'unknown filter' not in str(e):
            raise
        rec.update(model=None, skipped=f'no model PSF source: {e}', seconds=round(time.time() - t0, 1))
        info_json.update(STARCHECK_JSON, sample, lens, filt, rec)
        print(f'{lens} {filt}: skipped ({e})')
        return
    # the real star's noise: drizzle source -- the star pass's weight map (K/sqrt(WHT) is the
    # per-pixel sigma, K the units correction the stamps' noise maps take: the frame EXPTIME for
    # WFC3/IR, 1 elsewhere); i2d source -- the mosaic's own ERR extension.
    if route == 'hst':
        k_sigma, _ = make_stamps.weight_to_sigma_scale(fld['sci_hdr'])
        err = k_sigma * np.sqrt(1.0 / np.clip(fld['wht'], 1e-30, None))
        err = make_stamps.add_source_noise(err, fld['data'], fld['sci_hdr'])
        err[~np.isfinite(fld['wht']) | (fld['wht'] <= 0)] = 0.0
    else:
        err = np.nan_to_num(np.asarray(fits.getdata(fld['i2d'], 'ERR'), float), nan=0.0)
    if schema == 'charge_diffusion':
        ch = mast_target_names.channel(filt)
        C, B = CROP_CH[ch], FWHM_BOX_CH[ch]
    else:
        C = CROP
        B = max(15, int(round(6 * fld['params']['psf_fwhm'])) | 1)
    yy, xx = np.mgrid[:C, :C]
    rad = np.hypot(xx - C // 2, yy - C // 2)
    r_fit = 3.0 * float(fld['params']['psf_fwhm'])
    R, T, E, stars = [], [], [], []
    for xi, yi, c in zip(x, y, coords):
        cx, cy = int(round(xi)), int(round(yi))
        if route == 'hst':
            tx, ty = (float(v) for v in twcs.world_to_pixel(c))
            # the twin mosaic is the science lattice up to an integer crop offset: the star's
            # sub-pixel phase must agree, its pixel index may not
            dx, dy = tx - xi, ty - yi
            if max(abs(dx - round(dx)), abs(dy - round(dy))) > 0.05:
                print(f'  WARNING: twin lattice off by ({dx - round(dx):+.3f}, {dy - round(dy):+.3f}) px at star ({xi:.1f}, {yi:.1f})')
            t = make_psf._crop_centered(twin, C, cx + int(round(dx)), cy + int(round(dy)))
        else:
            t = make_psf._crop_centered(twin, C, cx, cy)
        r = make_psf._crop_centered(fld['data'], C, cx, cy)
        e = make_psf._crop_centered(err, C, cx, cy)
        if t.sum() <= 0:
            continue
        # the twin must land where the real star is: stars at the mosaic edge (or with a
        # lattice mismatch) get a miscut twin crop whose 'ratio' and residual are garbage --
        # 15 of 26 WFPC2 f606W records were such junk before this guard (2026-11-09; the
        # lattice miscuts themselves were the science_lattice_wcs bug, fixed 2026-11-12).
        # Centroids are measured on the inner 15x15: on a full 31-px crop a halo/gradient
        # under the real star pulls centroid_com by several px (the noiseless twin has no
        # gradient), tripping the guard on good pairs -- a truly miscut twin is many px off
        # even in the inner window, so a 2 px cut there keeps the guard's teeth.
        rr_ = np.clip(r - np.median(r), 0.0, None)[8:23, 8:23]
        tt_ = np.clip(t - np.median(t), 0.0, None)[8:23, 8:23]
        if rr_.sum() > 0 and tt_.sum() > 0:
            from photutils.centroids import centroid_com
            cr, ct = centroid_com(rr_), centroid_com(tt_)
            coff = float(np.hypot(cr[0] - ct[0], cr[1] - ct[1]))
            if coff > 2.0:
                print(f'  skipping star at ({xi:.1f}, {yi:.1f}): real/twin crops disagree by {coff:.1f} px')
                continue
        a, b, chi2, npx = core_fit(r, t, e, rad, r_fit)
        rb, tb = (make_psf._crop_centered(v, B, C // 2, C // 2) for v in (r - b, t))
        fr = make_psf.measure_fwhm(rb / rb.sum()) if rb.sum() > 0 else None
        ft = make_psf.measure_fwhm(tb / tb.sum())
        ratio = fr / ft if fr and ft else None
        peak_snr = float(np.max((r - b)[rad <= 1.5] / np.maximum(e[rad <= 1.5], 1e-30)))
        stars.append(dict(x=round(float(xi), 2), y=round(float(yi), 2), flux=round(a * float(t.sum()), 4),
                          peak_snr=round(peak_snr, 1), fwhm_real=round(fr * sc, 5) if fr else None,
                          fwhm_twin=round(ft * sc, 5) if ft else None,
                          ratio=round(ratio, 4) if ratio else None,
                          peak_frac_real=round(float((r - b).max() / max((r - b)[rad <= C // 2].sum(), 1e-30)), 4),
                          peak_frac_twin=round(float(t.max() / t[rad <= C // 2].sum()), 4),
                          chi2_per_px=round(chi2 / max(npx - 2, 1), 3),
                          extended=bool(ratio is not None and ratio > EXTENDED_RATIO)))
        R.append(r); T.append(t); E.append(e)
    out = os.path.join(ws_path, 'data', 'psf', make_psf._lens_rel(sample, lens), filt)
    os.makedirs(out, exist_ok=True)
    npz = dict(real=np.array(R, np.float32), twin=np.array(T, np.float32),
               err=np.array(E, np.float32), ratio=np.array([s['ratio'] or np.nan for s in stars]),
               peak_snr=np.array([s['peak_snr'] for s in stars]),
               extended=np.array([s['extended'] for s in stars]),
               scale=sc, r_fit=r_fit)
    pts = [s['ratio'] for s in stars if s['ratio'] and not s['extended']]
    if schema == 'blur_sigma':
        npz.update(blur_sigma_det=inj['blur_sigma_det_px'],
                   det_scale=make_psf_inject._DRIZ[inst_key]['det_scale'])
        rec.update(stars=stars, n_extended=sum(s['extended'] for s in stars), n_point=len(pts),
                   median_ratio=round(float(np.median(pts)), 4) if pts else None,
                   model=inj['method'], blur_sigma_det_px=inj['blur_sigma_det_px'],
                   seconds=round(time.time() - t0, 1))
    else:
        cd = inj.get('charge_diffusion_sigma') or STPSF_DEFAULT_CD[ch]
        npz.update(charge_diffusion=cd)
        rec.update(stars=stars, n_extended=sum(s['extended'] for s in stars), n_point=len(pts),
                   median_ratio=round(float(np.median(pts)), 4) if pts else None,
                   charge_diffusion_sigma=cd, stpsf_version=inj.get('stpsf_version'),
                   seconds=round(time.time() - t0, 1))
    np.savez_compressed(os.path.join(out, 'star_check.npz'), **npz)
    info_json.update(STARCHECK_JSON, sample, lens, filt, rec)
    print(f'{lens} {filt}: {len(stars)} stars ({rec["n_extended"]} extended), real/twin FWHM median '
          f'{rec["median_ratio"]}, {rec["seconds"]:.0f}s')


def load_checks(snr_min=CAL_MIN_SNR, narrow_ok=False):
    """{pool key: [(r, t, e, scale, det, used, r_fit, sample, lens, filt), ...]} over every band's
    saved crops, point-like stars at or above snr_min. The key is err_key's: camera+filter
    under blur_sigma, the bare filter under charge_diffusion. `det` is the detector px scale
    (the blur_sigma conversion) and `used` the width the twins carried (blur sigma or charge
    diffusion). `narrow_ok` keeps stars NARROWER than their twin (ratio < 1/EXTENDED_RATIO):
    right for a scale fit or error map on a too-wide model, wrong for the blur calibration
    (a blur cannot shrink, so those stars carry no information and a narrow CR spike would
    bias the fit)."""
    schema = _cal_schema()
    rec = info_json.load(STARCHECK_JSON)
    out = {}
    for sample, lenses in rec.items():
        for lens, filts in lenses.items():
            for filt, r in filts.items():
                if not r or not r.get('stars'):
                    continue
                f = os.path.join(ws_path, 'data', 'psf', make_psf._lens_rel(sample, lens), filt, 'star_check.npz')
                if not os.path.isfile(f):
                    continue
                z = np.load(f)
                key = err_key(r.get('instrument'), filt)
                if schema == 'charge_diffusion':
                    ch = mast_target_names.channel(filt)
                    det, used = float(mast_target_names.NATIVE_SCALE[ch]), float(z['charge_diffusion'])
                else:
                    det, used = float(z['det_scale']), float(z['blur_sigma_det'])
                from photutils.centroids import centroid_com
                for i in range(len(z['ratio'])):
                    ratio = z['ratio'][i]
                    if not np.isfinite(ratio) or z['peak_snr'][i] < snr_min or ratio > EXTENDED_RATIO:
                        continue
                    if not narrow_ok and ratio < 1 / EXTENDED_RATIO:
                        continue
                    # drop miscut twin crops (pre-guard records): real/twin centroids must agree
                    rr_ = np.clip(z['real'][i].astype(float) - np.median(z['real'][i]), 0.0, None)
                    tt_ = np.clip(z['twin'][i].astype(float) - np.median(z['twin'][i]), 0.0, None)
                    if rr_.sum() > 0 and tt_.sum() > 0:
                        cr, ct = centroid_com(rr_), centroid_com(tt_)
                        if np.hypot(cr[0] - ct[0], cr[1] - ct[1]) > 1.0:
                            continue
                    out.setdefault(key, []).append((z['real'][i].astype(float), z['twin'][i].astype(float),
                                                    z['err'][i].astype(float), float(z['scale']), det, used,
                                                    float(z['r_fit']), sample, lens, filt))
    return out


def pool_outliers(cal, key):
    """{(sample, lens)} the calibration JSON excludes from key's error-map pool (recorded under
    'error_map_pool_outliers'; see the note there)."""
    return {(o.get('sample'), o['lens']) for o in cal.get('error_map_pool_outliers', {}).get(key, [])
            if isinstance(o, dict) and 'lens' in o}


def _load_cal():
    if os.path.isfile(psf_models.CALIBRATION_JSON):
        with open(psf_models.CALIBRATION_JSON) as f:
            return json.load(f)
    return {}


def calibrate():
    """The blur_sigma calibration: per camera+filter, the extra Gaussian blur of the twin in
    DETECTOR px (median over the stars), iterated with the secant zero, written to the
    calibration JSON as blur_sigma_det_px (psf_models.model_blur_sigma applies it to every
    later injection and analytic model)."""
    cal = _load_cal()
    cal.setdefault('blur_sigma_det_px', {})
    hist = cal.setdefault('iterations', {})
    fits_ = cal.setdefault('calibration_fit', {})
    for key, stars in sorted(load_checks().items()):
        best = []
        for r, t, e, sc, det, used, r_fit, sample, lens, filt in stars:
            C = r.shape[0]
            yy, xx = np.mgrid[:C, :C]
            rad = np.hypot(xx - C // 2, yy - C // 2)
            chi = np.array([core_fit(r, gaussian_blur(t, sg), e, rad, r_fit)[2] for sg in SIGMA_GRID])
            k = int(np.argmin(chi))
            b = SIGMA_GRID[k]
            if 0 < k < len(chi) - 1:
                c0, c1, c2 = chi[k - 1], chi[k], chi[k + 1]
                b += 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2) * (SIGMA_GRID[1] - SIGMA_GRID[0])
            best.append(b * sc / det)          # output px -> detector px
        best = np.array(best)
        med = float(np.median(best))
        used = stars[0][5]
        inst, filt = key.split('_')
        inst_key = {'ACSWFC': 'ACS/WFC', 'WFC3IR': 'WFC3/IR', 'WFC3UVIS': 'WFC3/UVIS', 'WFPC2': 'WFPC2'}[inst]
        h = [it for it in hist.get(key, []) if abs(it['blur_used'] - used) > 1e-6]
        h.append(dict(blur_used=round(used, 4), residual_det_px=round(med, 4), n_stars=len(best)))
        hist[key] = h
        if len(h) >= 2:
            (u0, e0), (u1, e1) = [(it['blur_used'] ** 2, it['residual_det_px'] ** 2) for it in h[-2:]]
            new = float(np.sqrt(max(u1 - e1 * (u1 - u0) / (e1 - e0), 0.0))) if e1 != e0 else float(np.sqrt(u1 + e1))
        else:
            new = float(np.hypot(used, med))
        cal['blur_sigma_det_px'].setdefault(inst_key, {})[filt] = round(new, 4)
        fits_[key] = dict(n_stars=len(best), residual_det_px=round(med, 4),
                          residual_16_84_det_px=[round(float(v), 4) for v in np.percentile(best, [16, 84])],
                          blur_used=round(used, 4), blur_next=round(new, 4))
        print(f'{key}: {len(best)} stars, residual blur {med:.3f} detector px (16-84% '
              f'{np.percentile(best, 16):.3f}-{np.percentile(best, 84):.3f}) at {used:.3f} -> {new:.3f}')
    cal['_how'] = ('psf_star_check.py --calibrate: each real PSF star against its noiseless twin injected at the '
                   f'same position into the same frames (point-like stars, peak S/N >= {CAL_MIN_SNR:g}); per star the '
                   'extra Gaussian blur of the twin that minimises the core chi^2, the median over the stars, in '
                   'detector px; iterated (secant) because a blur on the resampled star stands in for one on the detector.')
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    print(f'wrote {psf_models.CALIBRATION_JSON}')


def calibrate_charge_diffusion():
    """The charge_diffusion calibration: per filter the extra Gaussian blur of the twin in
    milliarcsec (median over the stars), pooled per CHANNEL (charge diffusion is a detector
    property) and written to the calibration JSON as charge_diffusion_sigma, which
    psf_models.stpsf_detector_psf applies. Iterated like the blur_sigma schema: the first
    pass adds the residual in quadrature; later passes take the secant zero, logged in
    `iterations`. STPSF's own widths (SW 0.0062", LW 0.018") are, in its words, placeholders
    "to be updated based on comparisons with data and ePSFs"."""
    cal = _load_cal()
    cds, fits_, per_channel = {}, {}, {}
    for filt, stars in sorted(load_checks().items()):
        best = []
        for r, t, e, sc, det, used, r_fit, sample, lens, _band in stars:
            C = r.shape[0]
            yy, xx = np.mgrid[:C, :C]
            rad = np.hypot(xx - C // 2, yy - C // 2)
            chi = np.array([core_fit(r, gaussian_blur(t, smas / 1e3 / sc), e, rad, r_fit)[2]
                            for smas in SIGMA_GRID_MAS])
            k = int(np.argmin(chi))
            b = SIGMA_GRID_MAS[k]
            if 0 < k < len(chi) - 1:             # parabolic refinement
                c0, c1, c2 = chi[k - 1], chi[k], chi[k + 1]
                b += 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2) * (SIGMA_GRID_MAS[1] - SIGMA_GRID_MAS[0])
            best.append(b)
        best = np.array(best)
        med = float(np.median(best))
        cd_used = stars[0][5]
        new = float(np.hypot(cd_used, med / 1e3))
        per_channel.setdefault(mast_target_names.channel(filt), (cd_used, []))[1].extend(best)
        fits_[filt] = dict(n_stars=len(stars), sigma_extra_mas=round(med, 2),
                           sigma_extra_16_84_mas=[round(float(v), 2) for v in np.percentile(best, [16, 84])],
                           sigma_extra_sem_mas=round(float(1.2533 * best.std(ddof=1) / np.sqrt(len(best))), 2)
                           if len(best) > 1 else None,
                           charge_diffusion_used=cd_used)
        print(f'{filt}: {len(stars)} stars, extra blur {med:.1f} mas (16-84% {np.percentile(best, 16):.1f}-'
              f'{np.percentile(best, 84):.1f}) -> charge diffusion {cd_used * 1e3:.1f} -> {new * 1e3:.1f} mas')
    # Charge diffusion is a detector property, and the fits say so: the extra blur is the same in
    # every filter of a channel and twice as large in LW, the ratio of the pixel pitches. So one
    # width per channel (the median over all its stars); the per-filter fits are the record.
    hist = cal.get('iterations', {})
    for ch, (cd_used, best) in sorted(per_channel.items()):
        med = float(np.median(best))
        h = [it for it in hist.get(ch, []) if abs(it['charge_diffusion_used'] - cd_used) > 1e-7]
        h.append(dict(charge_diffusion_used=cd_used, sigma_extra_mas=round(med, 2), n_stars=len(best)))
        hist[ch] = h
        if len(h) >= 2:
            (c0, e0), (c1, e1) = [(it['charge_diffusion_used'] ** 2, (it['sigma_extra_mas'] / 1e3) ** 2) for it in h[-2:]]
            new = float(np.sqrt(c1 - e1 * (c1 - c0) / (e1 - e0))) if e1 != e0 else float(np.sqrt(c1 + e1))
        else:
            new = float(np.hypot(cd_used, med / 1e3))
        cds[ch] = round(new, 5)
        fits_[ch] = dict(n_stars=len(best), sigma_extra_mas=round(med, 2), charge_diffusion_used=cd_used,
                         sigma_extra_detector_px=round(med / 1e3 / mast_target_names.NATIVE_SCALE[ch], 3))
        print(f'{ch}: {len(best)} stars, residual blur {med:.1f} mas = {fits_[ch]["sigma_extra_detector_px"]:.2f} '
              f'detector px at charge diffusion {cd_used * 1e3:.2f} mas -> {cds[ch] * 1e3:.2f} mas')
    cal['iterations'] = hist
    cal['charge_diffusion_sigma'] = cds
    cal['calibration_fit'] = fits_
    cal['_how'] = ('psf_star_check.py --calibrate: each real PSF star against its noiseless STPSF twin '
                   'injected at the same position into the same cal frames (non-extended stars, peak S/N >= '
                   f'{CAL_MIN_SNR:g}): per star the extra Gaussian blur of the twin that minimises the core '
                   'chi^2, the median over the filter\'s stars added in quadrature to the charge diffusion '
                   'the twins were made with.')
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    print(f'wrote {psf_models.CALIBRATION_JSON}')


def calibrate_scale():
    """Per camera+filter, the median per-star width scale s (real = a * twin(x/s) + b, core
    chi^2) over the well-centred stars at ERR_MIN_SNR, narrow stars kept (they are the
    informative ones for a scale). Written to the calibration JSON as width_scale; consumed
    by psf_models.model_width_scale. Twins carry that camera+filter's calibrated blur, so the
    scale measures what the blur did not fix -- for blur-calibrated cameras it should read
    ~1. For WFPC2 (blur vetoed) it IS the width correction. blur_sigma schema only."""
    from scipy.ndimage import map_coordinates

    def scaled(t, s):
        C = t.shape[0]
        c = (C - 1) / 2.0
        yy, xx = np.mgrid[:C, :C].astype(float)
        return map_coordinates(t, [c + (yy - c) / s, c + (xx - c) / s], order=3, mode='constant', cval=0.0) / s ** 2

    cal = _load_cal()
    ws = cal.setdefault('width_scale', {})
    fits_ = cal.setdefault('scale_fit', {})
    for key, stars in sorted(load_checks(snr_min=ERR_MIN_SNR, narrow_ok=True).items()):
        inst, filt = key.split('_', 1)
        inst_key = {'ACSWFC': 'ACS/WFC', 'WFC3IR': 'WFC3/IR', 'WFC3UVIS': 'WFC3/UVIS', 'WFPC2': 'WFPC2'}[inst]
        per = []
        for r, t, e, sc, det, used, r_fit, sample, lens, filt in stars:
            C = r.shape[0]
            yy, xx = np.mgrid[:C, :C]
            rad = np.hypot(xx - C // 2, yy - C // 2)
            chi = np.array([core_fit(r, scaled(t, s), e, rad, r_fit)[2] for s in SCALE_GRID])
            k = int(np.argmin(chi))
            s = SCALE_GRID[k]
            if 0 < k < len(chi) - 1:
                c0, c1, c2 = chi[k - 1], chi[k], chi[k + 1]
                s += 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2) * (SCALE_GRID[1] - SCALE_GRID[0])
            per.append(s)
        per = np.array(per)
        med = float(np.median(per))
        ws.setdefault(inst_key, {})[filt] = round(med, 4)
        fits_[key] = dict(n_stars=len(per), scale=round(med, 4),
                          scale_16_84=[round(float(v), 4) for v in np.percentile(per, [16, 84])])
        print(f'{key}: {len(per)} stars, scale {med:.3f} (16-84% {np.percentile(per, 16):.3f}-{np.percentile(per, 84):.3f})')
    cal['_how_scale'] = ('psf_star_check.py --calibrate-scale: each real PSF star against its noiseless twin, '
                         f'well-centred pairs at peak S/N >= {ERR_MIN_SNR:g}, narrow stars kept; per star the '
                         'width scale of the twin that minimises the core chi^2 (flux-conserving stretch), the '
                         'median over the stars. Twins carry the calibrated blur, so ~1 is expected for '
                         'blur-calibrated cameras; for WFPC2 (blur vetoed) it is the width correction.')
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    print(f'wrote {psf_models.CALIBRATION_JSON}')


def error_maps():
    """Per pool key, over the same stars, the per-pixel rms residual of the flux-normalised
    real star about its twin beyond its own noise (sigma-clipped mean of r^2 - e^2) goes to
    data/psf/_model_error/<KEY>.fits; make_psf_err_injected / the injected kernel ships it as
    the model term of the error map (err_method model_vs_stars). Per filter (or camera+filter
    under blur_sigma), not per lens, at the stars' sub-pixel phases."""
    from astropy.io import fits
    from astropy.stats import sigma_clip
    schema = _cal_schema()
    cal = _load_cal()
    os.makedirs(MODEL_ERROR_DIR, exist_ok=True)
    errs = cal.setdefault('model_error', {})
    from lensfoundry import psf_wing
    wings = {f'{inst.replace("/", "")}_{f}': w for inst, ws in cal.get('wing', {}).items()
             if isinstance(ws, dict) for f, w in ws.items()}
    for key, stars in sorted(load_checks(snr_min=ERR_MIN_SNR).items()):
        if key in cal.get('error_maps_from_frames', {}).get('keys', ()):
            print(f'{key}: measured on the calibrated frames by the satellite, left alone')
            continue
        if schema == 'blur_sigma':
            outl = pool_outliers(cal, key)
            if outl:
                kept = [s for s in stars if (s[7], s[8]) not in outl]
                if len(kept) != len(stars):
                    print(f'{key}: excluded {len(stars) - len(kept)} outlier star(s) '
                          f'{sorted(outl & {(s[7], s[8]) for s in stars})} (error_map_pool_outliers)')
                stars = kept
        # A residual per pixel only describes the pixel grid it was measured on.
        scales = sorted({round(s[3], 4) for s in stars})
        if len(scales) != 1:
            raise SystemExit(f'{key}: star checks at mixed pixel scales {scales}; re-run the bands '
                             f'measured on a superseded grid before building the error map')
        wing = wings.get(key)
        res, var = [], []
        for r, t, e, sc, det, used, r_fit, sample, lens, filt in stars:
            C = r.shape[0]
            yy, xx = np.mgrid[:C, :C]
            rad = np.hypot(xx - C // 2, yy - C // 2)
            if wing is not None:          # the shipped kernels carry the pooled wing
                bare = psf_wing.bare_model(os.path.join(
                    ws_path, 'data', 'psf', make_psf._lens_rel(sample, lens), filt))[0]
                t = psf_wing.add_wing(t, wing, psf_wing.core_loss(t, bare)) * t.sum()
            a, b, _, _ = core_fit(r, t, e, rad, r_fit)
            tot = t.sum()
            res.append(((r - b) / a - t) / tot)
            var.append((e / (a * tot)) ** 2)
        res, var = np.array(res), np.array(var)
        sq = sigma_clip(res ** 2 - var, sigma=3.0, axis=0)
        em = np.sqrt(np.clip(np.ma.mean(sq, axis=0).filled(0.0), 0.0, None))
        hdr = fits.Header()
        if schema == 'blur_sigma':
            hdr['PSFEKEY'] = (key, 'camera_filter')
            hdr['PSFBLUR'] = (stars[0][5], 'blur the twins carried (detector px)')
        else:
            hdr['PSFFILT'] = key
        hdr['PSFERR'] = ('model_vs_stars', 'rms real-star residual about its injected twin')
        hdr['PSFPXSCL'] = (scales[0], 'pixel scale the residuals were measured on (arcsec)')
        hdr['PSFNSTAR'] = (len(stars), 'stars (point-like, peak S/N >= %g)' % ERR_MIN_SNR)
        fits.PrimaryHDU(em.astype(np.float32), hdr).writeto(os.path.join(MODEL_ERROR_DIR, f'{key}.fits'), overwrite=True)
        errs[key] = dict(n_stars=len(stars), err_frac=round(float(np.sqrt(np.sum(em ** 2))), 5))
        print(f'{key}: {len(stars)} stars, model error fraction {errs[key]["err_frac"]:.4f}')
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    print(f'wrote {psf_models.CALIBRATION_JSON} and {MODEL_ERROR_DIR}/<KEY>.fits')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lens')
    p.add_argument('--filt')
    p.add_argument('--sample', type=mast_target_names.sample_arg, default=None,
                   help='default: the sample --lens is in')
    p.add_argument('--blur', type=float, default=None,
                   help='extra blur of the twins in detector px (blur_sigma schema; default: the calibrated one; 0 for none)')
    p.add_argument('--charge-diffusion', default=None,
                   help="charge_diffusion schema: 'default' for STPSF's own width, a value in arcsec, or none for the calibrated one")
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--calibrate-scale', action='store_true',
                   help='the width scale per camera+filter (blur_sigma schema only; WFPC2: the '
                        'width correction; blur-calibrated cameras should read ~1)')
    p.add_argument('--error-maps', action='store_true')
    a = p.parse_args()
    warnings.simplefilter('ignore')
    schema = _cal_schema()
    if a.calibrate:
        return calibrate_charge_diffusion() if schema == 'charge_diffusion' else calibrate()
    if a.calibrate_scale:
        if schema != 'blur_sigma':
            raise SystemExit('--calibrate-scale is a blur_sigma-schema tool (the HST model '
                             'widths); there is no width scale to fit under the '
                             'charge_diffusion schema')
        return calibrate_scale()
    if a.error_maps:
        return error_maps()
    if not (a.lens and a.filt):
        p.error('give --lens and --filt, or --calibrate / --calibrate-scale / --error-maps')
    sample = mast_target_names.resolve_sample(p, a)
    canon = getattr(mast_target_names, 'canonical_filter', None)
    filt = canon(a.filt) if canon else a.filt   # JWST uppercases; HST names are canonical
    if schema == 'charge_diffusion':
        override = a.charge_diffusion
        if override not in (None, 'default'):
            override = float(override)
    else:
        override = a.blur
    band(sample, a.lens, filt, override)
    return 0


if __name__ == '__main__':
    sys.exit(main())
