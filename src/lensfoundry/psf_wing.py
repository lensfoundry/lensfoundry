#!/usr/bin/env python
"""The pooled PSF wing: starlight the library models leave out, measured once per filter.

The STDPSF, focus-diverse and PSF-database grids fade out about 6 px from the core, so an injected
model kernel holds only about half the light real stars have between 6 and 12 px, and none beyond.
The missing light is nearly the same in every field of a camera and filter, so it is measured once,
as the median over fields of (stars - injected model) in annuli, and added to every model kernel:

    K = model / model(r < 5 px) + wing(r),   renormalised to unit sum

It replaces the hybrid kernels (each field's own ePSF beyond 12 px), whose wings were dominated by
star-stack noise. Validated 2026-12-23 on ACS and UVIS stars of a field left out of the pool: the
squared residual is 0.4-0.5 (5-8 px), 0.1-0.25 (8-12 px) and 0.2-0.5 (beyond) of the bare
model's; the hybrids scored 0.7-1.0, 0.6-0.9 and 1.0-1.3.

    uv run python -m lensfoundry.psf_wing --measure            # needs the mosaics and star checks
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
from multiprocessing import Pool

import numpy as np
from astropy.io import fits

from lensfoundry import info_json, make_psf
from lensfoundry import profile as mast_target_names
from lensfoundry.profile import psf_models, stamp_paths

ws_path = mast_target_names.ws_path
EDGES = np.array([5, 6, 7, 8, 10, 12, 14, 17, 20, 25.])                    # output px
AREA = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
MID = 0.5 * (EDGES[1:] + EDGES[:-1])
R_CORE = 5.0                        # px: the wing is in units of the flux inside this radius
SKY = (32, 44)                      # px: the local sky annulus of a star
MIN_SNR, MIN_SNR_SPARSE = 200, 100  # peak S/N of a star; the lower gate where fields are few
MIN_BANDS = 5
# A filter with too few bright stars borrows its neighbours' wings, weighted in wavelength.
MIX = {('WFC3/UVIS', 'F475X'): {'F438W': 0.60, 'F606W': 0.40},
       ('WFC3/UVIS', 'F600LP'): {'F606W': 0.27, 'F814W': 0.73},
       ('WFPC2', 'F450W'): {'F606W': 1.0}, ('WFPC2', 'F814W'): {'F606W': 1.0}}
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


def add_wing(kernel, wing):
    """`kernel` (a bare model, any normalisation) with the pooled wing, at unit sum."""
    k = np.clip(np.asarray(kernel, float), 0, None)
    r = _radius(k)
    h = np.exp(np.interp(r, wing['radius_px'], np.log(np.maximum(wing['per_px'], 1e-6))))
    k = k / k[r < R_CORE].sum() + h * np.clip(r - (R_CORE - 0.5), 0, 1)
    return k / k.sum()


# ── Measurement ─────────────────────────────────────────────────────────────────
def _annuli(img, r, robust):
    """Flux in each annulus; `robust` takes the median of eight sector means, so a neighbour
    that spoils one or two sectors does not count."""
    yy, xx = np.indices(img.shape)
    th = np.arctan2(yy - img.shape[0] // 2, xx - img.shape[1] // 2)
    sec = ((th + np.pi) / (np.pi / 4)).astype(int) % 8
    out = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (r >= a) & (r < b)
        if not m.any():
            out.append(0.0)
        elif robust:
            out.append(np.median([img[m & (sec == t)].mean() for t in range(8)]))
        else:
            out.append(img[m].mean())
    return np.array(out) * AREA


def _band(args):
    """[(peak S/N, stars - model per annulus)] of one band, in units of the core flux."""
    sample, lens, filt, stars = args
    warnings.filterwarnings('ignore')
    rel = os.path.join(stamp_paths.lens_rel(sample, lens), filt)
    mosaics = glob.glob(os.path.join(ws_path, 'data', 'drizzled', rel, '*sci.fits'))
    if not mosaics:
        return []
    m = np.clip(bare_model(os.path.join(ws_path, 'data', 'psf', rel))[0], 0, None)
    r = _radius(m)
    model = _annuli(m / m[r < R_CORE].sum(), r, robust=False)
    with fits.open(sorted(mosaics, key=lambda f: '_cr_' not in os.path.basename(f))[0]) as h:
        img = next(x for x in h if x.data is not None).data
    out = []
    for s in stars:
        if s.get('extended') or s['peak_snr'] < MIN_SNR_SPARSE:
            continue
        i, j = int(round(s['x'])), int(round(s['y']))
        c = np.array(img[max(j - 45, 0):j + 46, max(i - 45, 0):i + 46], float)
        if c.shape != (91, 91) or not np.isfinite(c).all():
            continue
        yy, xx = np.indices(c.shape) - 45
        sky = c[(np.hypot(xx, yy) > SKY[0]) & (np.hypot(xx, yy) < SKY[1])]
        med = np.median(sky)
        c = c - np.median(sky[abs(sky - med) < 3 * 1.48 * np.median(abs(sky - med))])
        r = _radius(c)
        out.append((s['peak_snr'], _annuli(c, r, robust=True) / c[r < R_CORE].sum() - model))
    return out


def measure(workers=8):
    rec = info_json.load(os.path.join(ws_path, 'info', 'provenance', 'lens_psf_starcheck.json'))
    jobs, keys = [], []
    for sample, lenses in rec.items():
        for lens, bands in lenses.items():
            for filt, r in bands.items():
                if r and r.get('stars'):
                    jobs.append((sample, lens, filt, r['stars']))
                    keys.append((r['instrument'], filt.split('_')[0].upper()))
    with Pool(workers) as p:
        got = p.map(_band, jobs, chunksize=2)
    wings = {}
    for key in sorted(set(keys)):
        fields = [g for g, k in zip(got, keys) if k == key]
        for gate in (MIN_SNR, MIN_SNR_SPARSE):
            v = [[d for snr, d in g if snr >= gate] for g in fields]
            v = [x for x in v if x]
            if len(v) >= MIN_BANDS:
                break
        if not v:
            continue
        d = np.array([np.median(x, axis=0) for x in v])
        per_px = np.maximum(np.median(d, axis=0), 0) / AREA
        sem = 1.25 * d.std(axis=0) / np.sqrt(len(d))
        wings.setdefault(key[0], {})[key[1]] = dict(
            radius_px=MID.tolist(), per_px=[float(f'{x:.4g}') for x in per_px],
            flux=round(float((per_px * AREA).sum()), 5),
            flux_err=round(float(np.sqrt((sem ** 2).sum())), 5) if len(d) > 1 else None,
            n_fields=len(v), n_stars=sum(map(len, v)), min_peak_snr=gate)
    for (inst, filt), parts in MIX.items():
        have = wings.get(inst, {})
        if have.get(filt, {}).get('n_fields', 0) >= MIN_BANDS or not all(p in have for p in parts):
            continue
        per_px = sum(w * np.array(have[p]['per_px']) for p, w in parts.items())
        have[filt] = dict(radius_px=MID.tolist(), per_px=[float(f'{x:.4g}') for x in per_px],
                          flux=round(float((per_px * AREA).sum()), 5), mixed_from=parts)
    with open(psf_models.CALIBRATION_JSON) as f:
        cal = json.load(f)
    cal['wing'] = dict(_note='lensfoundry.psf_wing: light real stars have beyond the injected library '
                             'model, per output px, in units of the flux inside 5 px', **wings)
    with open(psf_models.CALIBRATION_JSON, 'w') as f:
        json.dump(cal, f, indent=4)
    for inst in wings:
        for filt, w in wings[inst].items():
            src = (f'{w["n_stars"]} stars in {w["n_fields"]} fields' if 'n_stars' in w
                   else 'mixed from ' + ', '.join(f'{p} x {q}' for p, q in w['mixed_from'].items()))
            print(f'{inst} {filt}: {100 * w["flux"]:.1f}% of the core flux ({src})')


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
