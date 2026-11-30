"""
Measure the noise-map inflation factor for every stamp -> info/overrides/noise_corr_factors.json.

    uv run python -m lensfoundry.measure_corr_factor [--sample S ...] [--jobs 8]

Union merge, 2026-11-30 (HST base, JWST unioned in). The MACHINERY is shared; the applied
statistic is per-telescope policy (the divergence inventory's verdict): the HST factor is
the kernel-window ACF, patch-medianed since 2026-10-06; the JWST factor is the blank-sky
block-sum ratio at the source-pixel scale (0.1-0.3"), because the residual 1/f after
clean_flicker_noise is correlated over ~3" along detector rows and a 1-px window does not
see it. The mosaic read follows the profile's STAMP_SOURCE ('drizzle' default: the
per-pass sci/wht pair, var = NOISEK^2 / WHT; 'i2d': the mosaic's SCI/ERR/WHT extensions,
var = ERR^2). BLOCKS_ARCSEC defaults to the HST tuple; the JWST profile declares its own
(0.05-3" with the source-pixel scales). See each repo's AGENTS.md *Noise* before changing
which quantity is used.

Drizzle correlates neighbouring output pixels but conserves noise: for white input noise
the sigma-normalised ACF has C(0) < 1, positive neighbours, and sum C = 1 over the drop
width, so 1/sqrt(WHT) is already right for any patch >= the drop and drizzle itself needs
no factor. What the measured sum C > 1 catches is upstream of drizzle: an ERR-array deficit
(~10-20% rms in ACS/UVIS FLCs, white) plus a few percent of faint unmasked structure.

Per stamp:
  * The stamp's own mosaic (same pass, same reduction) is checked to still reproduce the
    stamp's sci pixels; one that doesn't is measured anyway and flagged `stale` (exact
    array_equal for the drizzle source; allclose for i2d, whose stamps zero their bad
    pixels where the mosaic has NaN).
  * Region: +-HALF arcsec about the stamp centre, minus r < LENS_R, minus detected sources
    (photutils segmentation, dilated), minus WHT <= 0. Run at two detection thresholds;
    3 sigma is the one used, 1.5 sigma is the sensitivity check.

Writes every measurement to diagnostics/corr_factor/ and prints the per-(instrument,
filter) medians in the shape of info/overrides/noise_corr_factors.json (which it does NOT
write -- copy the values in by hand after reading them).

**The full record, corr_factor_measurements.json, is written only by a complete run:**
every sample in the roster, no --lens/--filt, and no stamp that failed (e.g. a purged
mosaic). Anything less goes to corr_factor_measurements_<samples>.json. On 2026-10-05 an
SL2S-only run overwrote the 157-stamp SLACS/GALLERY record, which could not be rebuilt
because those mosaics had been purged. (This guard is new for the JWST repo, which had
no protection; HST behaviour unchanged.)
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.convolution import Gaussian2DKernel, convolve
from scipy import ndimage

from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths
from lensfoundry.make_stamps import find_products

ws_path = mast_target_names.ws_path   # the satellite checkout's root, through the profile seam

HALF = 30.0                              # arcsec half-width of the measurement region
LENS_R = 6.0                             # arcsec radius around the lens left out
THRESHOLDS = (1.5, 3.0)                  # detection thresholds (x background rms)
N_BOOT = 300

PATCH_ARCSEC = 10.0                       # side of the sub-patches for the patch-median ACF
PATCH_MIN_USABLE = 0.7                    # a patch needs this usable fraction to count
OVERRIDE_MIN_DEV = 0.10                   # override rule: |patch - band| > this AND band median outside the lens's 16-84% patch range
ACF_MAXLAG = 5                            # kernel windows L = 0..ACF_MAXLAG px
FLOOR_LAGS = (7, 12)                      # Chebyshev-lag annulus that defines the floor
HIPASS = 51                               # px median filter removed before the ACF


def _policy(name, default):
    """An optional telescope-policy attribute of the satellite's profile module; the
    default is the HST behaviour."""
    return getattr(mast_target_names, name, default)


def blocks_arcsec():
    """The block-sum scales. The HST default spans 0.05-2"; the JWST profile declares
    CORR_BLOCKS_ARCSEC with the source-pixel scales (0.1-0.3") included, since its applied
    factor is the block ratio there."""
    return _policy('CORR_BLOCKS_ARCSEC', (0.05, 0.25, 0.5, 1.0, 1.5, 2.0))


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def source_mask(img, good, nsig):
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import detect_sources
    data = np.where(good, img, 0.0)
    bkg = Background2D(data, 64, filter_size=3, mask=~good,
                       bkg_estimator=MedianBackground())
    sm = convolve(data - bkg.background, Gaussian2DKernel(1.5), mask=~good)
    seg = detect_sources(sm, nsig * bkg.background_rms, npixels=8, mask=~good)
    if seg is None:
        return np.zeros_like(good)
    return ndimage.binary_dilation(seg.data > 0, iterations=7)


def block_ratio(img, var, usable, n, rng):
    ny, nx = img.shape[0] // n, img.shape[1] // n
    if ny < 1 or nx < 3:
        return None
    sl = (slice(0, ny * n), slice(0, nx * n))
    S = img[sl].reshape(ny, n, nx, n).sum(axis=(1, 3))
    V = var[sl].reshape(ny, n, nx, n).sum(axis=(1, 3))
    ok = usable[sl].reshape(ny, n, nx, n).all(axis=(1, 3))
    # Pairs one block apart horizontally (a gap of one block width, so the pair shares no
    # drizzle-correlated pixels across their touching edge).
    pair = ok[:, :-2] & ok[:, 2:]
    z = ((S[:, :-2] - S[:, 2:]) / np.sqrt(V[:, :-2] + V[:, 2:]))[pair]
    if z.size < 20:
        return None
    r = robust_std(z)
    boot = [robust_std(rng.choice(z, z.size)) for _ in range(N_BOOT)]
    return dict(ratio=float(r), err=float(np.std(boot)), npairs=int(z.size))


def acf_ratio(img, var, usable):
    """Noise-map inflation factor from the sigma-normalised blank-sky ACF.

    C(d) = <u(x) u(x+d)> with u = (sky - local median) / sigma_map, so C(0) is the
    per-pixel (emp/map)^2 and the integrated factor over a window |dx|,|dy| <= L is
    R(L) = sqrt(sum C). Three parts: drizzle redistribution (C(0) < 1, neighbours > 0,
    summing to exactly 1 by the drop width -- Casertano's R is 1/sqrt of its C(0)); a white
    ERR deficit that scales every lag alike; and a weak long-range floor (~0.01-0.05 per
    lag from faint sources / sky and flat residuals) that never stops adding up -- which is
    why a block-sum ratio does not plateau. The floor is the mean C over the FLOOR_LAGS
    annulus; R_sub(L) subtracts it from every lag in the window. R_sub at the drop window
    is the --corr-factor quantity."""
    from numpy.fft import rfft2, irfft2
    filled = np.where(usable, img, np.median(img[usable]))
    u = np.where(usable, (img - ndimage.median_filter(filled, size=HIPASS)) /
                 np.sqrt(np.where(usable, var, 1.0)), 0.0)
    m = usable.astype(np.float64)
    sh = [2 * n for n in u.shape]
    fu, fm = rfft2(u, sh), rfft2(m, sh)
    cu, cm = irfft2(fu * np.conj(fu), sh), irfft2(fm * np.conj(fm), sh)
    L = FLOOR_LAGS[1]
    idx = np.r_[-L:0, 0:L + 1]
    C = cu[np.ix_(idx, idx)] / np.maximum(cm[np.ix_(idx, idx)], 1)   # lag 0 at [L, L]
    cheb = np.maximum(*np.abs(np.mgrid[-L:L + 1, -L:L + 1]))
    floor = float(C[(cheb >= FLOOR_LAGS[0]) & (cheb <= FLOOR_LAGS[1])].mean())
    raw, sub = {}, {}
    for l in range(ACF_MAXLAG + 1):
        w = cheb <= l
        raw[str(l)] = float(np.sqrt(max(C[w].sum(), 0)))
        sub[str(l)] = float(np.sqrt(max((C[w] - floor).sum(), 0)))
    return dict(c0=float(C[L, L]), c1=float((C[L, L + 1] + C[L + 1, L]) / 2),
                floor=floor, R_raw=raw, R_sub=sub)


def patch_acf(img, var, usable, scale, L):
    """Patch-median ACF factor (2026-10-06): R_sub(L) on every PATCH_ARCSEC sub-patch of the
    region that is >= PATCH_MIN_USABLE usable, then the median. The region-wide ACF (acf_ratio
    on the whole +-HALF region) is pulled up by localised structure the source mask leaves:
    a star halo, a large neighbour, the deflector's own outskirts. J2302-0840 F606W measured
    12.5 region-wide, yet its clean patches match the controls; J0841+3824 F160W (a spiral)
    measured 2.29. The patch median is robust to structure confined to a few patches."""
    n = max(int(round(PATCH_ARCSEC / scale)), 4 * HIPASS // 3)
    vals = []
    for y in range(0, img.shape[0] - n + 1, n):
        for x in range(0, img.shape[1] - n + 1, n):
            u = usable[y:y + n, x:x + n]
            if u.mean() < PATCH_MIN_USABLE:
                continue
            vals.append(acf_ratio(img[y:y + n, x:x + n], var[y:y + n, x:x + n], u)
                        ['R_sub'][str(L)])
    if not vals:
        return None
    v = np.array(vals)
    return dict(median=float(np.median(v)), p16=float(np.percentile(v, 16)),
                p84=float(np.percentile(v, 84)), n=int(v.size), L=int(L))


def kernel_window(r):
    """Drizzle kernel half-width in output px: the drop is pixfrac * native/output px wide,
    so beyond round(that) lag the kernel overlap is negligible (ACS/UVIS 1, WFPC2/F160W 2)."""
    return max(1, int(round(float(r['pixfrac']) * float(r['native_scale']) / r['scale'])))


def measure(job):
    sample, lens, filt, stamp, lens_r, half = job
    out = dict(sample=sample, lens=lens, filt=filt, stamp=os.path.basename(stamp))
    source = _policy('STAMP_SOURCE', 'drizzle')
    if source == 'drizzle':
        out.update(lens_r=lens_r, half=half)
    try:
        variant = stamp_paths.stamp_variant(stamp)
        stamp_sci = fits.getdata(stamp).astype(np.float64)
        nh = fits.getheader(stamp.replace('_sci.fits', '_noise.fits'))
        sh = fits.getheader(stamp)
        if source == 'i2d':
            mdir = stamp_paths.mosaic_dir(ws_path, sample, lens, filt, variant)
            i2d = stamp_paths.find_i2d(mdir)
            with fits.open(i2d, memmap=True) as h:
                phdr = h[0].header
                hdr = h['SCI'].header
                wcs = WCS(hdr)
                sky0 = WCS(sh).celestial.pixel_to_world(0, 0)
                x0, y0 = (int(round(float(v))) for v in wcs.world_to_pixel(sky0))
                ny, nx = stamp_sci.shape
                mos_patch = np.asarray(h['SCI'].data[y0:y0 + ny, x0:x0 + nx], dtype=np.float64)
                # the stamp zeroes its bad pixels, the mosaic has NaN there
                out['stale'] = not (mos_patch.shape == stamp_sci.shape and
                                    np.allclose(np.nan_to_num(mos_patch), stamp_sci, equal_nan=True))
                scale = proj_plane_pixel_scales(wcs.celestial)[0] * 3600.0
                cx, cy = x0 + (nx - 1) / 2.0, y0 + (ny - 1) / 2.0
                hw = int(half / scale)
                Y0, Y1 = max(0, int(cy) - hw), min(hdr['NAXIS2'], int(cy) + hw)
                X0, X1 = max(0, int(cx) - hw), min(hdr['NAXIS1'], int(cx) + hw)
                img = np.asarray(h['SCI'].data[Y0:Y1, X0:X1], dtype=np.float64)
                err = np.asarray(h['ERR'].data[Y0:Y1, X0:X1], dtype=np.float64)
                wht = np.asarray(h['WHT'].data[Y0:Y1, X0:X1], dtype=np.float64)
            channel = mast_target_names.channel(filt)
            good = np.isfinite(img) & np.isfinite(err) & (err > 0) & np.isfinite(wht) & (wht > 0)
            var = np.where(good, err ** 2, 0.0)
            meta = dict(instrume='NIRCAM', detector=channel,
                        ndrizim=phdr.get('NDRIZIM', hdr.get('NDRIZIM')),
                        pixfrac=float(hdr.get('PIXFRAC', phdr.get('PIXFRAC', 1.0))),
                        native_scale=mast_target_names.NATIVE_SCALE[channel])
        else:
            ddir = os.path.join(stamp_paths.drizzled_root(ws_path, variant),
                                stamp_paths.lens_rel(sample, lens), filt)
            sci_f, wht_f = find_products(ddir, stamp_paths.stamp_pass(stamp))
            k = float(nh.get('NOISEK', 1.0))
            with fits.open(sci_f, memmap=True) as h:
                hdr = h[0].header
                wcs = WCS(hdr)
                # Stamp pixel (0,0) in the mosaic, via the sky (Cutout2D keeps whole pixels).
                sky0 = WCS(sh).celestial.pixel_to_world(0, 0)
                x0, y0 = (int(round(float(v))) for v in wcs.world_to_pixel(sky0))
                ny, nx = stamp_sci.shape
                mos_patch = np.asarray(h[0].data[y0:y0 + ny, x0:x0 + nx], dtype=np.float64)
                out['stale'] = not (mos_patch.shape == stamp_sci.shape and
                                    np.array_equal(mos_patch, stamp_sci, equal_nan=True))
                scale = proj_plane_pixel_scales(wcs.celestial)[0] * 3600.0
                cx, cy = x0 + (nx - 1) / 2.0, y0 + (ny - 1) / 2.0
                hw = int(half / scale)
                Y0, Y1 = max(0, int(cy) - hw), min(hdr['NAXIS2'], int(cy) + hw)
                X0, X1 = max(0, int(cx) - hw), min(hdr['NAXIS1'], int(cx) + hw)
                img = np.asarray(h[0].data[Y0:Y1, X0:X1], dtype=np.float64)
            with fits.open(wht_f, memmap=True) as h:
                wht = np.asarray(h[0].data[Y0:Y1, X0:X1], dtype=np.float64)
            good = np.isfinite(img) & np.isfinite(wht) & (wht > 0)
            var = np.where(good, k * k / np.where(good, wht, 1.0), 0.0)
            meta = dict(instrume=str(hdr.get('INSTRUME', '')).strip(),
                        detector=str(hdr.get('DETECTOR', '')).strip(),
                        ndrizim=hdr.get('NDRIZIM'),
                        pixfrac=hdr.get('D001PIXF'), native_scale=hdr.get('D001ISCL'))
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        good &= np.hypot(xx - cx, yy - cy) * scale > lens_r
        img = np.where(good, img, 0.0)
        out.update(scale=float(scale), **meta, casr=nh.get('CASR'),
                   region_arcsec=[(X1 - X0) * scale, (Y1 - Y0) * scale])
        rng = np.random.default_rng(0)
        for nsig in THRESHOLDS:
            usable = good & ~source_mask(img, good, nsig)
            res = {}
            for b in blocks_arcsec():
                n = max(1, int(round(b / scale)))
                r = block_ratio(img, var, usable, n, rng)
                if r is not None:
                    res[f'{n * scale:.2f}'] = dict(npix=n, **r)
            out[f'thr{nsig:g}'] = dict(frac_usable=float(usable.sum() / good.sum()),
                                       blocks=res, acf=acf_ratio(img, var, usable))
            if source == 'drizzle':
                # the patch median is the HST adopted statistic; under i2d the applied
                # factor is the source-scale block ratio, so the patch pass is skipped
                out[f'thr{nsig:g}']['acf_patch'] = patch_acf(img, var, usable, scale,
                                                             kernel_window(out))
    except Exception as e:                                   # noqa: BLE001
        out['error'] = f'{type(e).__name__}: {e}'
    return out


def summarise(results, thr='thr3'):
    groups = {}
    for r in results:
        if 'error' in r:
            continue
        inst = 'WFPC2' if r['instrume'] == 'WFPC2' else f"{r['instrume']}/{r['detector']}"
        groups.setdefault((inst, r['filt'].split('_')[0]), []).append(r)
    print(f'\nper-(instrument, filter) factor, {thr} mask, kernel-window ACF (median, 16-84%):')
    have_patch = any(r[thr].get('acf_patch') for r in results if 'error' not in r)
    if have_patch:
        print('  region-wide ACF | patch-median ACF (the adopted statistic since 2026-10-06)')
    for (inst, band), rs in sorted(groups.items()):
        v = [r[thr]['acf']['R_sub'][str(kernel_window(r))] for r in rs]
        line = (f'  {inst:10s} {band:6s} n={len(rs):3d}  L={kernel_window(rs[0])}  '
                f'{max(1.0, np.median(v)):.2f}  [{np.percentile(v, 16):.2f}-'
                f'{np.percentile(v, 84):.2f}]'
                + ('  (floored at 1.0)' if np.median(v) < 1 else ''))
        pv = [r[thr]['acf_patch']['median'] for r in rs if r[thr].get('acf_patch')]
        if have_patch:
            line += ('   |  ' + f'{max(1.0, np.median(pv)):.2f}  [{np.percentile(pv, 16):.2f}-'
                     f'{np.percentile(pv, 84):.2f}]' if pv else '   |  n/a')
        print(line)
    if not have_patch:
        return
    # Override rule on the patch-median statistic (revised 2026-10-06): a lens gets its own value
    # when it sits more than OVERRIDE_MIN_DEV from its band median AND the band median falls
    # outside the lens's own 16-84% patch range, i.e. the excess is uniform across its field. An
    # earlier "3 band-sigma" form could not fire on a bimodal band. WFC3/UVIS F475X is bimodal by
    # sky level within GO-17130, so its band sigma covers both modes.
    print(f'\nsuggested _lens_overrides (patch median > {OVERRIDE_MIN_DEV} from the band median, '
          f'band median outside the lens\'s own 16-84% patch range):')
    for (inst, band), rs in sorted(groups.items()):
        pts = [r for r in rs if r[thr].get('acf_patch')]
        if len(pts) < 5:
            continue
        m = np.median([r[thr]['acf_patch']['median'] for r in pts])
        for r in pts:
            pa = r[thr]['acf_patch']
            if abs(pa['median'] - m) > OVERRIDE_MIN_DEV and not (pa['p16'] <= m <= pa['p84']):
                print(f'  {inst:10s} {band:6s} {r["sample"]:13s} {r["lens"]:11s} {r["filt"]:8s} '
                      f'{max(1.0, pa["median"]):.2f}  [{pa["p16"]:.2f}-{pa["p84"]:.2f}]  '
                      f'(band {m:.2f}, {pa["n"]} patches)')


def jobs_for(samples, filts=None):
    """(sample, lens, filt, stamp-path) per stamp dir holding one, in the profile's own
    layout (the drizzle tree is globbed per lens dir; the i2d tree per band dir)."""
    root = stamp_paths.stamps_root(ws_path)
    if _policy('STAMP_SOURCE', 'drizzle') == 'i2d':
        for sample in samples:
            for d in stamp_paths.band_dirs(root, sample):
                if filts and os.path.basename(d) not in filts:
                    continue
                prefix = stamp_paths.stamp_prefix(stamp_paths.resolve_size(d))
                stamps = list(stamp_paths.list_stamps(d, prefix).values())
                if stamps:
                    lens, filt = d.split(os.sep)[-2:]
                    yield sample, lens, filt, stamps[0]
    else:
        for sample in samples:
            for d in sorted(glob.glob(os.path.join(stamp_paths.lens_glob(root, sample), '*'))):
                if filts and os.path.basename(d) not in filts:
                    continue
                for prefix in stamp_paths.prefixes(stamp_paths.resolve_size(d)):
                    stamps = list(stamp_paths.list_stamps(d, prefix).values())
                    if stamps:
                        lens, filt = d.split(os.sep)[-2:]
                        yield sample, lens, filt, stamps[0]
                        break


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample', type=mast_target_names.sample_arg, nargs='+', default=None,
                   help='samples to measure (default: the sample --lens is in, else every '
                        'sample in the roster)')
    p.add_argument('--lens', default=None, help='restrict to one lens (testing)')
    p.add_argument('--lens-r', type=float, default=LENS_R,
                   help=f'radius (arcsec) around the lens left out (default {LENS_R}). Raise it '
                        'for a deflector whose own light reaches the sky region (J0841+3824, '
                        'a spiral); recorded per measurement and never a complete run')
    p.add_argument('--half', type=float, default=HALF,
                   help=f'half-width (arcsec) of the measurement region (default {HALF})')
    p.add_argument('--filt', nargs='+', default=None,
                   help='restrict to these band directories (e.g. the camera/bands a new sample '
                        'shares with the old ones: f814W f606W f160W). Always a partial run.')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--out', default=None,
                   help='output path. Default: the full record for a complete run, else '
                        'corr_factor_measurements_<samples>.json (see the docstring)')
    a = p.parse_args()
    if a.lens:
        a.sample = [mast_target_names.resolve_sample(
            p, argparse.Namespace(lens=a.lens, sample=None))]
    elif a.sample is None:
        a.sample = mast_target_names.samples()
    jobs = [j + (a.lens_r, a.half) for j in jobs_for(a.sample, a.filt)
            if a.lens is None or j[1] == a.lens]
    print(f'{len(jobs)} stamps')
    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(measure, jobs))
    rec_dir = os.path.join(ws_path, 'diagnostics', 'corr_factor')
    full = os.path.join(rec_dir, 'corr_factor_measurements.json')
    complete = (set(a.sample) == set(mast_target_names.samples()) and a.lens is None
                and a.filt is None and a.lens_r == LENS_R and a.half == HALF
                and not any('error' in r for r in results))
    if a.out is None:
        a.out = full if complete else os.path.join(
            rec_dir, 'corr_factor_measurements_' + '+'.join(sorted(a.sample))
            + (f'_{a.lens}' if a.lens else '')
            + ('_' + '+'.join(sorted(a.filt)) if a.filt else '')
            + (f'_r{a.lens_r:g}' if a.lens_r != LENS_R else '')
            + (f'_h{a.half:g}' if a.half != HALF else '') + '.json')
    elif os.path.abspath(a.out) == full and not complete:
        sys.exit(f'refusing to overwrite the full record {full} with a partial run '
                 f'(samples {a.sample}, lens {a.lens}, '
                 f'{sum("error" in r for r in results)} failed stamps)')
    if not complete:
        print(f'partial run -> {os.path.basename(a.out)} (the full record is untouched)')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=1)
    for r in results:
        if 'error' in r:
            print(f"ERROR {r['sample']} {r['lens']} {r['filt']}: {r['error']}")
    print(f'wrote {a.out}')
    summarise(results)


if __name__ == '__main__':
    main()
