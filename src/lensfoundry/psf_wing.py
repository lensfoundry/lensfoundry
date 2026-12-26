#!/usr/bin/env python
"""The pooled PSF wing: starlight the library models leave out, measured once per filter.

The STDPSF, focus-diverse and PSF-database grids fade out about 6 px from the core, so an injected
model kernel holds only about half the light real stars have between 6 and 12 px, and none beyond.
The missing light is nearly the same in every field of a camera and filter, so it is measured once,
as the median over fields of (stars - injected model) in annuli, and added to every model kernel:

    K = model / model(r < 5 px) + wing(r),   renormalised to unit sum

Stars and models are measured the same way: each star is resampled onto the output grid as the
drizzle does it (equal pixels, pixfrac 1: bilinear), and both take the plain mean of each annulus, so
the diffraction spikes count. Neighbours are removed pixel by pixel instead (`_symmetric`). The
difference is signed: where a model is already too bright the wing takes light away.

It is measured on the calibrated single frames, NOT on the mosaics: the drizzle weights include each
pixel's source noise, so a bright star's core is down-weighted there and loses 20-60% of its flux,
which inflated a wing measured relative to that core by a third to a half. A faint source has no
such bias, so the frames give the PSF it sees.

WFPC2 mosaics cannot even show which stars to use (their cosmic-ray masks remove a star's sharp core,
and half the sources left are compact galaxies), so its field stars come from the satellite's list of
Gaia stars, info/overrides/wfpc2_field_stars.json. The other cameras use only the star-check stars that
Gaia shows to move (info/overrides/gaia_field_stars.json), so no galaxy can enter.

Two samples: the bands' own field stars, and exposures of flux-standard stars from the archive
(data/reference_files/standard_stars/<camera>_<filter>/, listed by the satellite). They agree, and the
standards are added wherever the field stars alone do not settle the wing.

    uv run python -m lensfoundry.psf_wing --measure            # needs the calibrated frames and star checks
    uv run python -m lensfoundry.psf_wing --apply [--lens L] [--filt F]

--measure writes `wing` in the satellite's psf_model_calibration.json. Re-run it whenever a
camera's core model changes, then --apply. --apply starts from the bare model each time
(psf_kernel_model.fits), so it can be repeated.
"""
import argparse
import glob
import json
import os
import shutil
import warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates, uniform_filter

from lensfoundry import info_json, make_psf
from lensfoundry import profile as mast_target_names
from lensfoundry.profile import psf_models, stamp_paths

ws_path = mast_target_names.ws_path
EDGES = np.array([5, 6, 7, 8, 9, 10, 11, 12, 14, 17, 20, 25.])             # output px
AREA = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
MID = 0.5 * (EDGES[1:] + EDGES[:-1])
R_CORE = 5.0                        # px: the wing is in units of the flux inside this radius
HALF, GRID = 62, 40                 # px: half-size of a star cutout (sky beyond GRID) and of the output grid
# A WFPC2 standard's sky is known to about 0.1 DN, a few 1e-5 of the star per pixel, as large as the wing:
# every WFPC2 star is levelled to the light the ACS and UVIS stars show at these radii
WFPC2_LEVEL = (20, 30, 1.0e-5)      # px, px, light per px over the core's
MIN_SNR, MIN_SNR_STD = 100, 150     # peak S/N of a field star (mosaic) and of a standard (one frame)
MIN_BANDS, MAX_ERR = 5, 0.004       # field stars suffice alone with this many fields and this error
MAX_STARS, MAX_FRAMES = 8, 8        # per band
DQ_BAD, DQ_CORE = 4 | 8 | 16 | 32 | 256 | 512 | 4096 | 8192, 256 | 2048 | 4096 | 8192
WF3_SATURATED = 3300                # DN in a WFPC2 c0m, which carries no DQ
STANDARDS = ('GRW+70', 'G191B2', 'GD71', 'GD-71', 'GD153', 'GD-153', 'P330E', 'P330-E')
HYBRID_KEYS = ('wing_radius_px', 'wing_frac', 'wing_n_stars', 'wing_err_frac', 'model_method')


def entry(inst_key, filt):
    """The calibrated wing of a camera and filter, or None."""
    path = getattr(psf_models, 'CALIBRATION_JSON', None)
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        cal = json.load(f)
    return cal.get('wing', {}).get(inst_key, {}).get(filt.split('_')[0].upper())


def _radius(img):
    """Radius of every pixel of `img` from the flux centroid of its core."""
    yy, xx = np.indices(img.shape, float)
    yy, xx = yy - img.shape[0] // 2, xx - img.shape[1] // 2
    w = np.clip(img, 0, None) * (np.hypot(xx, yy) < 4)
    return np.hypot(xx - (w * xx).sum() / w.sum(), yy - (w * yy).sum() / w.sum())


def light(wing, r):
    """The wing at radius `r` (px), faded in over the edge of the core. r^2 x light is what is
    interpolated: it varies slowly, may change sign, and continues beyond the last annulus as r^-2."""
    r0 = np.asarray(wing['radius_px'], float)
    r = np.maximum(r, 1e-3)
    h = np.interp(r, r0, np.asarray(wing['per_px'], float) * r0 ** 2) / np.maximum(r, r0[0]) ** 2
    return h * np.clip(r - (R_CORE - 0.5), 0, 1)


def add_wing(kernel, wing, core_loss=1.0):
    """`kernel` (a bare model, any normalisation) with the pooled wing, at unit sum. `core_loss`
    scales the wing for a star whose drizzled core was down-weighted (see `core_loss`)."""
    k = np.clip(np.asarray(kernel, float), 0, None)
    r = _radius(k)
    k = np.clip(k / k[r < R_CORE].sum() + core_loss * light(wing, r), 0, None)
    return k / k.sum()


def core_loss(twin, kernel):
    """How far the drizzle weights dimmed a bright star's core: the light at 5-8 px over the core
    light in its noiseless `twin`, relative to the band's bare `kernel` (sky weights)."""
    f = []
    for k in (twin, kernel):
        k = np.clip(np.asarray(k, float), 0, None)
        r = _radius(k)
        f.append(k[(r >= R_CORE) & (r < 8)].mean() / k[r < R_CORE].sum())
    return float(np.clip(f[0] / f[1], 1, 3))


# ── Measurement ─────────────────────────────────────────────────────────────────
def _annuli(img):
    """Mean light per pixel in each annulus, in units of the light inside R_CORE."""
    r = _radius(np.nan_to_num(img))
    return np.array([np.nanmean(img[(r >= a) & (r < b)]) for a, b in zip(EDGES[:-1], EDGES[1:])]) \
        / np.nansum(img[r < R_CORE])


def _symmetric(img, sd):
    """A star's image with every pixel far brighter than its point reflection (a neighbour or a cosmic
    ray, never a diffraction spike) replaced by the reflection; missing pixels too."""
    a = np.where(np.isnan(img), img[::-1, ::-1], img)
    b = a[::-1, ::-1]
    far = _radius(np.nan_to_num(img)) > R_CORE - 0.5
    return np.where((a - b > 4 * sd + 0.7 * np.clip(b, 0, None)) & far, b, a)


def _star(data, dq, wcs, i, j, scale, search, counts=False, resample=True):
    """(annulus light, concentration, peak S/N) of the star nearest detector pixel (i, j), resampled
    onto a north-up grid of `scale` arcsec; None if it cannot be used. `resample=False` for an image
    that is already drizzled."""
    n = HALF
    if not (n + search < i < data.shape[1] - n - search and n + search < j < data.shape[0] - n - search):
        return None
    z = uniform_filter(np.nan_to_num(data[j - search:j + search + 1, i - search:i + search + 1]), 3)
    a, b = np.unravel_index(z.argmax(), z.shape)
    j, i = int(j + a - search), int(i + b - search)
    c = np.array(data[j - n:j + n + 1, i - n:i + n + 1], float)
    yy, xx = np.indices(c.shape) - n
    near = np.hypot(xx, yy)
    bad = ~np.isfinite(c)
    if dq is not None:
        q = dq[j - n:j + n + 1, i - n:i + n + 1].astype(int)
        if (q[near < 2.5] & DQ_CORE).any():
            return None
        bad |= ((q & DQ_BAD) > 0) & (near > 2.5)
    if bad[near < 2.5].any():
        return None
    sky = c[(near > GRID) & ~bad]
    if sky.size < 500:
        return None
    med = np.median(sky)
    sd = 1.48 * np.median(abs(sky - med))
    # a WFPC2 frame holds whole DN with a sky of about zero, so its median sky moves in steps
    keep = sky[abs(sky - med) <= 3 * (max(sd, 1) if counts else sd)]
    c = np.where(bad, 0, c - (np.mean(keep) if counts else med))
    v = np.clip(c, 0, None) * (near < 3)
    if v.sum() <= 0:
        return None
    cx, cy = (v * xx).sum() / v.sum(), (v * yy).sum() / v.sum()
    U, V = np.meshgrid(np.arange(-GRID, GRID + 1), np.arange(-GRID, GRID + 1))
    if resample:
        ra, dec = (float(t) for t in wcs.all_pix2world(i + cx, j + cy, 0))
        step = scale / 3600
        p0 = np.array(wcs.all_world2pix(ra, dec, 0), float)
        jx = np.array(wcs.all_world2pix(ra - step / np.cos(np.radians(dec)), dec, 0), float) - p0
        jy = np.array(wcs.all_world2pix(ra, dec + step, 0), float) - p0
        X, Y = n + cx + U * jx[0] + V * jy[0], n + cy + U * jx[1] + V * jy[1]
    else:
        X, Y = n + round(cx) + U, n + round(cy) + V
    img = map_coordinates(c, [Y, X], order=1)
    hole = map_coordinates(bad.astype(float), [Y, X], order=1, cval=1) > 0.01
    img = np.where(hole & (np.hypot(U, V) > 2.5), np.nan, img)
    img = _symmetric(img, sd)
    prof = _annuli(img)
    r = _radius(np.nan_to_num(img))
    core = np.nansum(img[r < R_CORE])
    if counts:
        far = (r >= WFPC2_LEVEL[0]) & (r < WFPC2_LEVEL[1])
        prof = prof + WFPC2_LEVEL[2] - np.nanmean(img[far]) / core
    if not np.isfinite(prof).all() or core <= 0:
        return None
    return prof, np.nansum(img[r < 1.5]) / core, np.nanmax(c[near < 3]) / max(sd, 1e-9)


def _model(sample, lens, filt):
    return _annuli(np.clip(bare_model(os.path.join(
        ws_path, 'data', 'psf', stamp_paths.lens_rel(sample, lens), filt))[0], 0, None))


def _sci(hdul, wfpc2):
    return [x for x in hdul if x.name == 'SCI' and x.data is not None
            and (not wfpc2 or x.header.get('DETECTOR') == 3)]


def _residuals(got, model):
    """[star - model] from {star: [_star results]}: stars seen in two frames, less the odd ones out."""
    out = [(np.median([q[0] for q in v], 0), np.median([q[1] for q in v]))
           for v in got.values() if len(v) >= 2]
    conc = np.median([c for _, c in out]) if out else 1
    return [d - model for d, c in out if abs(c / conc - 1) < 0.15]


def _band(args):
    """(the bare model's annuli, [stars - model per star]) of one band, from its calibrated frames."""
    sample, lens, filt, inst, scale, stars = args
    warnings.filterwarnings('ignore')
    model, wfpc2 = _model(sample, lens, filt), inst == 'WFPC2'
    rel = os.path.join(stamp_paths.lens_rel(sample, lens), filt)
    got = defaultdict(list)
    if wfpc2:
        for k, s in enumerate(stars):
            for name, (i, j) in s['frames'].items():
                with fits.open(os.path.join(ws_path, 'data', 'calibrated', rel, name)) as h:
                    for x in _sci(h, True):
                        q = _star(x.data, None, WCS(x.header, h), i, j, scale, 1, True)
                        if q:
                            got[k].append(q)
        return model, _residuals(got, model)
    mosaics = glob.glob(os.path.join(ws_path, 'data', 'drizzled', rel, '*sci.fits'))
    frames = []
    for kind in ('flc', 'flt'):
        frames = frames or sorted(glob.glob(os.path.join(ws_path, 'data', 'calibrated', rel,
                                                         f'*_{kind}.fits')))
    stars = sorted([s for s in stars if not s.get('extended') and s['peak_snr'] >= MIN_SNR],
                   key=lambda s: -s['peak_snr'])[:MAX_STARS]
    if not mosaics or not frames or not stars:
        return model, []
    with fits.open(sorted(mosaics, key=lambda f: '_cr_' not in os.path.basename(f))[0]) as h:
        ref = WCS(next(x for x in h if x.data is not None).header)
    for f in frames[:MAX_FRAMES]:
        with fits.open(f) as h:
            for x in _sci(h, False):
                w, dq = WCS(x.header, h), h['DQ', x.ver].data
                for k, s in enumerate(stars):
                    try:
                        p = w.all_world2pix(*ref.all_pix2world(s['x'], s['y'], 0), 0, quiet=True)
                        q = _star(x.data, dq, w, int(round(float(p[0]))), int(round(float(p[1]))),
                                  scale, 10)
                    except Exception:                   # off this chip: the SIP inverse diverges
                        continue
                    if q:
                        got[k].append(q)
    return model, _residuals(got, model)


def _standard(args):
    """((star, programme), light, concentration) of one standard-star exposure, or None."""
    path, inst, scale = args
    warnings.filterwarnings('ignore')
    wfpc2, best = inst == 'WFPC2', None
    with fits.open(path) as h:
        name = str(h[0].header.get('TARGNAME', '')).upper()
        if not name.startswith(STANDARDS):
            return None
        for x in _sci(h, wfpc2):
            s = uniform_filter(np.nan_to_num(np.asarray(x.data, float)), 5)
            e = 75 if wfpc2 else 5                      # WF3's first rows and columns are vignetted
            s[:e] = s[-e:] = -np.inf
            s[:, :e] = s[:, -e:] = -np.inf
            j, i = np.unravel_index(s.argmax(), s.shape)
            if best is None or s[j, i] > best[0]:
                best = (s[j, i], x, int(i), int(j))
        if best is None:
            return None
        _, x, i, j = best
        if wfpc2 and x.data[max(j - 3, 0):j + 4, max(i - 3, 0):i + 4].max() > WF3_SATURATED:
            return None
        dq = h['DQ', x.ver].data if ('DQ', x.ver) in h else None
        q = _star(x.data, dq, WCS(x.header, h), i, j, scale, 3, wfpc2,
                  not path.endswith(('_drz.fits', '_drc.fits')))
        if not q or q[2] < MIN_SNR_STD:
            return None
        return (name[:4], h[0].header.get('PROPOSID')), q[0], q[1]


def _spread(d):
    """Standard error of the median total, from the samples' median absolute deviation."""
    t = (d * AREA).sum(axis=1)
    return 1.25 * 1.48 * np.median(abs(t - np.median(t))) / np.sqrt(len(t))


def measure(workers=8):
    rec = info_json.load(os.path.join(ws_path, 'info', 'provenance', 'lens_psf_starcheck.json'))
    jobs, keys, scale = [], [], {}
    listed = info_json.load(os.path.join(ws_path, 'info', 'overrides', 'wfpc2_field_stars.json'))
    gaia = info_json.load(os.path.join(ws_path, 'info', 'overrides', 'gaia_field_stars.json'))
    for sample, lenses in rec.items():
        for lens, bands in lenses.items():
            for filt, r in bands.items():
                if r:
                    k = (r['instrument'], filt.split('_')[0].upper())
                    scale[k] = round(r['scale'], 4)
                    stars = r.get('stars') or []
                    if k[0] == 'WFPC2':
                        stars = list(listed.get(sample, {}).get(lens, {}).get(filt, {}).values())
                    elif gaia:
                        sure = gaia.get(sample, {}).get(lens, {}).get(filt, [])
                        stars = [s for s in stars if any(np.hypot(s['x'] - x, s['y'] - y) < 2 for x, y in sure)]
                    jobs.append((sample, lens, filt, k[0], scale[k], stars))
                    keys.append(k)
    std, skeys = [], []
    for k in sorted(scale):
        folder = os.path.join(ws_path, 'data', 'reference_files', 'standard_stars',
                              f'{k[0].replace("/", "-")}_{k[1]}')
        files = sorted(glob.glob(os.path.join(folder, '*.fits')))
        std += [(f, k[0], scale[k]) for f in files]
        skeys += [k] * len(files)
    with Pool(workers) as p:
        a, b = p.map_async(_band, jobs, chunksize=1), p.map_async(_standard, std, chunksize=2)
        own, got = a.get(), b.get()
    wings = {}
    for k in sorted(scale):
        model = np.median([m for (m, _), q in zip(own, keys) if q == k], axis=0)
        v = [d for (_, d), q in zip(own, keys) if q == k and d]
        field = np.array([np.median(d, axis=0) for d in v])
        s = [g for g, q in zip(got, skeys) if q == k and g]
        conc = np.median([g[2] for g in s]) if s else 1
        groups = defaultdict(list)
        for prog, light, c in s:
            if abs(c / conc - 1) < 0.1:
                groups[prog].append(light - model)
        stand = np.array([np.median(g, axis=0) for g in groups.values()])
        alone = len(field) >= MIN_BANDS and _spread(field) < MAX_ERR
        d = field if alone or not len(stand) else np.concatenate([field.reshape(-1, len(AREA)), stand])
        if not len(d):
            continue
        per_px = np.median(d, axis=0)
        e = dict(radius_px=MID.tolist(), per_px=[float(f'{x:.4g}') for x in per_px],
                 flux=round(float((per_px * AREA).sum()), 5),
                 flux_err=round(float(_spread(d)), 5) if len(d) > 2 else None,
                 source='field stars' if d is field else 'field stars + standards' if v else 'standards',
                 n_fields=len(v), n_stars=sum(map(len, v)), n_standard_programmes=len(groups),
                 n_standard_exposures=sum(map(len, groups.values())))
        for name, x in (('flux_field_stars', field), ('flux_standards', stand)):
            if len(x):
                e[name] = round(float((np.median(x, axis=0) * AREA).sum()), 5)
        wings.setdefault(k[0], {})[k[1]] = e
    with open(psf_models.CALIBRATION_JSON) as f:
        cal = json.load(f)
    cal['wing'] = dict(_note='lensfoundry.psf_wing: light real stars have beyond the injected library '
                             'model, measured on calibrated frames, per output px, in units of the '
                             'flux inside 5 px', **wings)
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    for inst in wings:
        for filt, w in wings[inst].items():
            print(f'{inst} {filt}: {100 * w["flux"]:.1f}% +- {100 * (w["flux_err"] or 0):.1f} of the core '
                  f'flux ({w["source"]}; {w["n_stars"]} stars in {w["n_fields"]} fields '
                  f'{100 * w.get("flux_field_stars", np.nan):.1f}%, {w["n_standard_exposures"]} standard '
                  f'exposures {100 * w.get("flux_standards", np.nan):.1f}%)')


# ── Application ─────────────────────────────────────────────────────────────────
def bare_model(psf_dir):
    """(data, header, path) of the band's injected model without a star-built or pooled wing."""
    path = os.path.join(psf_dir, 'psf_kernel.fits')
    hdr = fits.getheader(path)
    if not str(hdr.get('PSFMETH')).startswith(('inject_', 'broadened_')) or hdr.get('PSFWING'):
        path = os.path.join(psf_dir, 'psf_kernel_model.fits')
        hdr = fits.getheader(path)
    if not str(hdr.get('PSFMETH')).startswith(('inject_', 'broadened_')) or hdr.get('PSFWING'):
        raise ValueError(f'{path}: {hdr.get("PSFMETH")} is not a bare injected model')
    return np.asarray(fits.getdata(path), float), hdr, path


def apply_to_band(sample, lens, filt, inst_key, trim_threshold=1e-3, record=None):
    """Ship the band's bare model with the pooled wing. Returns its record, or None without a
    calibrated wing. Error maps on disk described the previous kernel, so they are removed.
    A caller running bands in parallel passes the current `record` and writes the result itself."""
    wing = entry(inst_key, filt)
    if wing is None:
        return None
    psf_dir = os.path.join(ws_path, 'data', 'psf', stamp_paths.lens_rel(sample, lens), filt)
    stamps_dir = stamp_paths.psf_stamp_dir(ws_path, sample, lens, filt)
    model, hdr, path = bare_model(psf_dir)
    keep = os.path.join(psf_dir, 'psf_kernel_model.fits')
    if path != keep:
        shutil.copy(path, keep)
    full = add_wing(model, wing)
    # no blob backstop: nothing here is star-built, and it would zero pixels of the smooth wing
    trimmed, trim = make_psf.trim_kernel_to_amplitude(full, trim_threshold, backstop=False)
    fwhm = make_psf.measure_fwhm(full)
    pos = np.clip(model, 0, None)
    r = _radius(pos)
    frac = float(1 - pos.sum() / pos[r < R_CORE].sum() * full[r < R_CORE].sum())
    c, half = full.shape[0] // 2, trim // 2
    lost = float(1 - full[c - half:c + half + 1, c - half:c + half + 1].sum())
    h = hdr.copy()
    h['PSFWING'] = ('pooled', 'wing added to the model (lensfoundry.psf_wing)')
    h['PSFWINGF'] = (round(frac, 6), 'flux fraction in the pooled wing')
    h['PSFFWHM'] = (round(fwhm, 4) if fwhm else 0.0, 'fitted kernel FWHM (pixels)')
    h['PSFKIND'] = ('full', 'full kernel (trimmed copy in the psf stamp dir)')
    t = h.copy()
    t['PSFKIND'] = ('trimmed', 'amplitude-trimmed modelling kernel')
    t['PSFTRIM'] = (trim_threshold, 'azimuthal PSF < this x peak sets the radius')
    t['PSFTRIMF'] = (round(lost, 6), 'full-kernel flux outside the trim')
    old = os.path.join(stamps_dir, 'psf.fits')
    if os.path.isfile(old) and 'PSFPASS' in fits.getheader(old):
        t['PSFPASS'] = (fits.getheader(old)['PSFPASS'], 'drizzle pass the PSF matches')
    make_psf.write_fits(full, h, os.path.join(psf_dir, 'psf_kernel.fits'))
    make_psf.write_fits(trimmed, t, old)
    for f in ('psf_kernel_err.fits', 'psf_kernel_blend.fits', 'psf_kernel_empirical_err.fits'):
        if os.path.exists(os.path.join(psf_dir, f)):
            os.remove(os.path.join(psf_dir, f))
    if os.path.exists(os.path.join(stamps_dir, 'psf_err.fits')):
        os.remove(os.path.join(stamps_dir, 'psf_err.fits'))
    psf_json = os.path.join(ws_path, 'info', 'provenance', 'lens_psf.json')
    rec = dict(record if record is not None else info_json.load(psf_json)[sample][lens][filt])
    for k in HYBRID_KEYS:
        rec.pop(k, None)
    rec.update(method=str(hdr['PSFMETH']), wing='pooled', pooled_wing_frac=round(frac, 6),
               fwhm_pix=round(fwhm, 4) if fwhm else None, kernel_size=int(full.shape[0]),
               trimmed_kernel_size=int(trim), trimmed_flux_frac=round(lost, 6))
    if record is None:
        info_json.update(psf_json, sample, lens, filt, rec)
    make_psf.plot_psf(full, full, [], float(h['PSFPXSCL']), fwhm, os.path.join(psf_dir, 'psf.png'),
                      title=f'{lens}  {filt}  [{hdr["PSFMETH"]} + pooled wing]')
    return rec


def _apply(a):
    try:
        return a, apply_to_band(*a[:4], record=a[4]), None
    except Exception as exc:
        return a, None, repr(exc)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--measure', action='store_true')
    p.add_argument('--apply', action='store_true')
    p.add_argument('--lens', nargs='+')
    p.add_argument('--filt', nargs='+')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    if a.measure:
        measure(a.workers)
    if not a.apply:
        return 0
    inst = info_json.load(os.path.join(ws_path, 'info', 'provenance', 'lens_instrument.json'))
    rec = info_json.load(os.path.join(ws_path, 'info', 'provenance', 'lens_psf.json'))
    jobs = []
    for s, lenses in rec.items():
        for lens, bands in (lenses or {}).items():
            for b, e in (bands or {}).items():
                if e and (not a.lens or lens in a.lens) and (not a.filt or b in a.filt):
                    i = str(inst[s][lens][b])
                    jobs.append((s, lens, b, 'WFPC2' if i.startswith('WFPC2') else i, e))
    with Pool(a.workers) as pool:
        res = pool.map(_apply, jobs, chunksize=4)
    for j, r, err in res:
        if r is None:
            print(f'NOT APPLIED {j[:4]}: {err or "no calibrated wing"}')
        else:
            info_json.update(os.path.join(ws_path, 'info', 'provenance', 'lens_psf.json'), *j[:3], r)
    print(f'{sum(r is not None for _, r, _ in res)} of {len(jobs)} kernels carry the pooled wing')
    return int(any(r is None for _, r, _ in res))


if __name__ == '__main__':
    raise SystemExit(main())
