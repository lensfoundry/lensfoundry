"""Measure the blank-sky noise ACF kernel of every stamp -> stamp<S>_noise_acf.fits.

    uv run python -m lensfoundry.make_noise_acf [--source mosaic] [--sample S ...]

The drizzle lattice (kernel/pixfrac/output scale) sets how neighbouring output-pixel
noise is correlated; the scalar NOISECOR in the stamp noise map is only the C(0)-level
companion. This ships the shape: the sigma-normalised blank-sky 2D ACF, floor-subtracted
and normalised to K(0) = 1, out to a lag that covers the ~0.25-0.29" resampling lattice
(the WFPC2 moire work of 2026-12 showed most blank-sky fluctuation power beyond the
immediate drop lives there). The fitting side convolves it with its sigma field to get
the full noise covariance; the raw C(0) and the subtracted floor are in the header
(ACFC0, ACFFLOOR) so the un-normalised ACF is recoverable. ACFWSG = sqrt(ACFC0) /
NOISECOR is the whitening gain: the per-pixel sigma of the whitened map is
noise_map x ACFWSG (the ACF was measured against the pre-NOISECOR noise, so the
map's NOISECOR inflation must be divided back out before the C(0) gain is applied).
ACFWSG is copied onto the stamp noise map's own header too, and both files carry a
COMMENT block warning against counting the correlation twice (kernel + the
NOISECOR-inflated map as shipped: sigma 10-18% too high) -- the white route uses the
map alone, the correlated route the kernel with map x ACFWSG.

--source mosaic (default): the measure_corr_factor region -- the stamp's own mosaic
(same pass, same reduction), +-30" about the stamp centre minus 6" around the lens,
minus detected sources (3 sigma), then the patch-median kernel: the median of the
per-10"-tile kernels (the corr-factor campaign's statistic applied to the shape),
falling back to the whole-region kernel only when fewer than 8 tiles qualify. The
patch median is needed, not cosmetic: a smooth large-scale component (deflector
outskirts, group members) is correlated at EVERY lag, so a region-wide ACF reads it
as noise correlation at lags 1-4 px too -- 2026-12-13: J2302-0840 f606W read K(0,1)
0.92 / lattice-lag 0.55 whole-region vs 0.72 / 0.03 patch-median, the patch values
matching clean fields and the campaign's patch factors; on clean fields the two
statistics agree to ~0.002. Needs the drizzled mosaics (a disk layer in the HST
repo). This is the route the corr factors themselves are measured on, and the only
clean one for 12" stamps of massive deflectors: on J0044+0113 the lens light reaches
the stamp edge (+2 sigma at the corners) and its asymmetric outer halo defeats every
stamp-local subtraction tried (median high-pass, fixed-centre isophote model,
free-centre fit, 6" corner cut) -- the stamp kernels came out inflated at lags 1-4 by
2-3x against the mosaic-measured R ladder (2026-12-12).

--source stamp: the stamp's own pixels (no disk needed), with the isophote model
subtracted first, source detection on the high-passed u, and an adaptive radius scan
that excludes any annulus with real structure (std(u) >= 0.70) or unsubtracted light
(|mean u| >= 0.6). Documented fallback for large stamps / sparse fields; expect it to
fail loudly on 12" stamps of bright deflectors.

Both routes use measure_corr_factor.acf_ratio's recipe (high-pass by a median filter,
FFT cross-correlation against the usable mask, the floor the mean C over a Chebyshev
annulus) with all lengths in arcsec so the product is scale-independent across the
0.05-0.10" variants.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy import ndimage

from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths
from lensfoundry.measure_corr_factor import jobs_for
from lensfoundry.isophote_model import isophote_subtract

ws_path = mast_target_names.ws_path   # the satellite checkout's root, through the profile seam

LENS_R = 3.5                     # arcsec minimum central cut around the stamp centre
NSIG = 3.0                       # detection threshold (x background rms)
HIPASS_ARCSEC = 2.55             # high-pass median filter (= 51 px at 0.05")
LATTICE_ARCSEC = 0.30            # kernel covers lags out to ceil(this / scale)
FLOOR_ANNULUS_ARCSEC = (0.35, 0.60)   # Chebyshev annulus defining the ACF floor
PATCH_ARCSEC = 10.0              # patch-median tile size (the corr-factor statistic)
PATCH_MIN_USABLE = 0.3           # a tile counts when >= this fraction is usable sky
MIN_PATCHES = 8                  # fewer -> fall back to the whole-region kernel
SENTINEL = 1.0e7                 # noise maps mark excluded pixels at 1e8
MIN_USABLE = 900                 # refuse to measure on less sky than this
MASK_DILATE = 2                  # px the contaminant mask is dilated by

# Usage text shipped in the FITS headers (2026-12-19, at the modelling side's request:
# a user who whitens with this kernel while keeping the noise map as shipped counts the
# correlation twice -- NOISECOR is derived from this same kernel and is already in the
# map -- and gets a sigma 10-18% too high). Single source: the backfill script imports
# these constants.
KERNEL_WSG_CARD = 'whitened sigma = noise map x ACFWSG'
NOISEMAP_WSG_CARD = 'per-pixel sigma = this map x ACFWSG (noise_acf)'
# Each line <= 68 chars: astropy wraps longer COMMENT values mid-word onto
# continuation cards, which reads badly in the header.
KERNEL_USAGE_COMMENT = (
    'Blank-sky noise autocorrelation of this stamp, K(0) = 1,',
    'floor-subtracted. The stamp noise map already includes NOISECOR,',
    'the white-noise stand-in for this correlation. Use EITHER the noise',
    'map alone (white likelihood) OR this kernel with the per-pixel sigma',
    'noise_map * ACFWSG. Never the kernel with the noise map as is: that',
    'counts the correlation twice (sigma 10-18% too high).',
)
NOISE_MAP_USAGE_COMMENT = (
    'This map is the effective sigma for extended residuals in a white',
    'likelihood (NOISECOR included), not the per-pixel sigma. A',
    'correlated likelihood with the noise_acf kernel uses the per-pixel',
    'sigma = this map x ACFWSG; a fit to the noise level gives',
    '~ACFWSG^2 chi-squared per pixel, not 1.',
)


def add_comment_block(hdr, lines, marker):
    """Append COMMENT cards unless the marker line is already present (idempotent)."""
    existing = hdr.get('COMMENT', [])
    if isinstance(existing, str):
        existing = [existing]
    if any(marker in str(c) for c in existing):
        return False
    for line in lines:
        hdr['COMMENT'] = line
    return True


def propagate_wsg_to_noise_map(noise_path, wsg):
    """Copy ACFWSG onto the stamp noise map: the map alone serves the white likelihood,
    map x ACFWSG the correlated one (see NOISE_MAP_USAGE_COMMENT). Called by both
    measure routes and by rescale_noise_factor (a NOISECOR change moves ACFWSG)."""
    if not os.path.exists(noise_path):
        print(f'WARNING: no noise map beside the kernel, ACFWSG not copied: {noise_path}')
        return
    with fits.open(noise_path, mode='update') as h:
        hdr = h[0].header
        hdr['ACFWSG'] = (wsg, NOISEMAP_WSG_CARD)
        add_comment_block(hdr, NOISE_MAP_USAGE_COMMENT,
                          'effective sigma for extended residuals')
        h.flush()
CLEAN_BIN_ARCSEC = 0.5           # annulus width of the adaptive-radius scan
CLEAN_STD = 0.70                 # an annulus is clean when its std(u) is below this
                                 # (clean drizzle sky reads ~0.55-0.68; J0044's
                                 # contaminated 5.5-6.5" reads 0.74-0.90)
CLEAN_MEAN_U = 0.6               # ... and |mean u| below this (a failed isophote fit
                                 # leaves +1.4..+6.8 sigma; the uniform -0.2 offset a
                                 # good subtraction leaves is the floor's business)


def _odd(n):
    return max(1, int(round(n)) // 2 * 2 + 1)


def _u_map(img, noise, usable, hipass_px):
    """The high-passed, map-normalised image on usable pixels (zero elsewhere). The
    unusable interior is filled with the median of the usable sky before the median
    filter, so the filter is unbiased wherever the fill value matches the true
    background -- which is what the adaptive-radius pass below ensures."""
    filled = np.where(usable, img, np.median(img[usable]))
    return np.where(usable, (img - ndimage.median_filter(filled, size=hipass_px)) /
                    np.where(usable, noise, 1.0), 0.0)


def detect_u(u, usable, nsig):
    """Source mask on the normalised high-pass u: with the background and the
    normalisation already in u, no Background2D is needed (measure_corr_factor's
    detector needs 64-px boxes, which a 12" stamp with a masked centre does not
    have)."""
    from photutils.segmentation import detect_sources
    sm = convolve(u, Gaussian2DKernel(1.5), mask=~usable)
    seg = detect_sources(sm, nsig, npixels=8, mask=~usable)
    if seg is None:
        return np.zeros_like(usable)
    return ndimage.binary_dilation(seg.data > 0, iterations=5)


def clean_radius(u, usable, rr, lens_r, bin_arcsec):
    """The radius beyond which the sky is clean, as the outer edge of the LAST bad
    0.5" annulus (bad = std(u) >= CLEAN_STD, i.e. real structure, or |mean u| >=
    CLEAN_MEAN_U, i.e. unsubtracted light). Judging by the std, not the mean: a good
    isophote subtraction leaves a uniform ~-0.2 sigma offset (the floor subtraction
    removes exactly that large-scale systematic), while arcs and model imperfections
    show up as scatter. Returns None when the bad annuli reach the stamp edge."""
    bins = np.arange(lens_r, rr[usable].max(), bin_arcsec)
    last_bad = None
    for i, (r0, r1) in enumerate(zip(bins[:-1], bins[1:])):
        m = usable & (rr >= r0) & (rr < r1)
        if m.sum() < 50:
            continue
        if float(u[m].std()) >= CLEAN_STD or abs(float(u[m].mean())) >= CLEAN_MEAN_U:
            last_bad = i
    if last_bad is None:
        return float(lens_r)
    if last_bad >= len(bins) - 3:        # the outermost annulus is bad: no clean sky
        return None
    return float(bins[last_bad + 1])


def acf_2d(img, noise, usable, hipass_px, lag_max):
    """The sigma-normalised ACF of img on usable pixels, recipe identical to
    measure_corr_factor.acf_ratio but returning the full 2D array out to lag_max.
    C[lag_max + dy, lag_max + dx] = <u(x) u(x+d)> with u the high-passed, map-normalised
    image, pair-count-normalised by the usable-mask autocorrelation."""
    from numpy.fft import rfft2, irfft2
    filled = np.where(usable, img, np.median(img[usable]))
    u = np.where(usable, (img - ndimage.median_filter(filled, size=hipass_px)) /
                 np.where(usable, noise, 1.0), 0.0)
    m = usable.astype(np.float64)
    sh = [2 * n for n in u.shape]
    fu, fm = rfft2(u, sh), rfft2(m, sh)
    cu, cm = irfft2(fu * np.conj(fu), sh), irfft2(fm * np.conj(fm), sh)
    idx = np.r_[-lag_max:0, 0:lag_max + 1]
    return cu[np.ix_(idx, idx)] / np.maximum(cm[np.ix_(idx, idx)], 1)



def kernel_tail(img, noise, usable, scale, pixfrac, native):
    """ACF -> floor-subtracted, C(0)-normalised kernel + the window cross-check.
    Shared by both sources."""
    hipass_px = _odd(HIPASS_ARCSEC / scale)
    lag_f1 = int(np.ceil(FLOOR_ANNULUS_ARCSEC[0] / scale))
    lag_f2 = max(int(FLOOR_ANNULUS_ARCSEC[1] / scale), lag_f1 + 2)
    lag = int(np.ceil(LATTICE_ARCSEC / scale))
    C = acf_2d(img, noise, usable, hipass_px, lag_f2)
    z = lag_f2
    cheb = np.maximum(*np.abs(np.mgrid[-z:z + 1, -z:z + 1]))
    floor = float(C[(cheb >= lag_f1) & (cheb <= lag_f2)].mean())
    win = (C[z - lag:z + lag + 1, z - lag:z + lag + 1] - floor)
    c0 = float(C[z, z])
    k0 = float(win[lag, lag])
    if not np.isfinite(k0) or k0 <= 0:
        raise ValueError(f'non-positive kernel centre ({k0})')
    # cross-check: R_sub at the drizzle kernel window ~ the NOISECOR of the map
    kw = max(1, int(round(pixfrac * native / scale)))
    r_win = float(np.sqrt(max((C[cheb <= kw] - floor).sum(), 0)))
    return dict(kernel=(win / k0).astype(np.float32), lag=lag, c0=c0, floor=floor,
                r_win=r_win, hipass_px=hipass_px)


def kernel_tail_patches(img, noise, usable, scale, pixfrac, native):
    """Median of the per-tile kernel_tail over PATCH_ARCSEC tiles -- the
    corr-factor campaign's patch-median statistic applied to the kernel shape.
    A smooth large-scale component (deflector outskirts, group members) is
    correlated at EVERY lag, so a single region-wide ACF reads it as noise
    correlation at lags 1-4 px as well (2026-12-13: J2302-0840 f606W read
    K(0,1) 0.92 / lattice-lag 0.55 whole-region vs 0.72 / 0.03 patch-median,
    the patch values matching clean fields and the campaign's patch factors).
    On clean fields the two agree to ~0.002, so this is the default for the
    mosaic source. Returns None when fewer than MIN_PATCHES tiles qualify."""
    pw = int(PATCH_ARCSEC / scale)
    ny, nx = img.shape
    kernels, c0s, floors, rwins = [], [], [], []
    for y0 in range(0, ny - pw + 1, pw):
        for x0 in range(0, nx - pw + 1, pw):
            sl = np.s_[y0:y0 + pw, x0:x0 + pw]
            if usable[sl].mean() < PATCH_MIN_USABLE:
                continue
            try:
                t = kernel_tail(img[sl], noise[sl], usable[sl], scale, pixfrac,
                                native)
            except ValueError:
                continue
            kernels.append(t['kernel'])
            c0s.append(t['c0'])
            floors.append(t['floor'])
            rwins.append(t['r_win'])
    if len(kernels) < MIN_PATCHES:
        return None
    return dict(kernel=np.median(np.array(kernels), axis=0).astype(np.float32),
                lag=kernels[0].shape[0] // 2, c0=float(np.median(c0s)),
                floor=float(np.median(floors)), r_win=float(np.median(rwins)),
                hipass_px=_odd(HIPASS_ARCSEC / scale), n_patch=len(kernels))


def write_kernel(stamp, kernel, cards):
    prefix = os.path.basename(stamp).split('_sci.fits')[0]
    hdr = fits.Header()
    for key, (val, comment) in cards.items():
        hdr[key] = (val, comment)
    add_comment_block(hdr, KERNEL_USAGE_COMMENT, 'white-noise stand-in')
    hdr['DATE'] = (datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'), 'UTC')
    out_path = os.path.join(os.path.dirname(stamp), f'{prefix}_noise_acf.fits')
    fits.writeto(out_path, kernel, hdr, overwrite=True)
    return os.path.basename(out_path)


def measure_mosaic(sample, lens, filt, stamp, lens_r, half):
    """The measure_corr_factor region on the stamp's own mosaic (mirrors
    measure_corr_factor.measure's drizzle branch), then kernel_tail."""
    from lensfoundry.make_stamps import find_products
    from lensfoundry.measure_corr_factor import source_mask
    variant = stamp_paths.stamp_variant(stamp)
    noise_path = stamp.replace('_sci.fits', '_noise.fits')
    stamp_sci = fits.getdata(stamp).astype(np.float64)
    sh = fits.getheader(stamp)
    nh = fits.getheader(noise_path)
    ddir = os.path.join(stamp_paths.drizzled_root(ws_path, variant),
                        stamp_paths.lens_rel(sample, lens), filt)
    sci_f, wht_f = find_products(ddir, stamp_paths.stamp_pass(stamp))
    k = float(nh.get('NOISEK', 1.0))
    with fits.open(sci_f, memmap=True) as h:
        hdr = h[0].header
        wcs = WCS(hdr)
        sky0 = WCS(sh).celestial.pixel_to_world(0, 0)
        x0, y0 = (int(round(float(v))) for v in wcs.world_to_pixel(sky0))
        ny, nx = stamp_sci.shape
        mos_patch = np.asarray(h[0].data[y0:y0 + ny, x0:x0 + nx], dtype=np.float64)
        # Tolerance, not bitwise equality: a stamp re-cut through float64 re-rounds the
        # last float32 bit, which bitwise-compared stale on 37 bands (2026-12-13).
        stale = not (mos_patch.shape == stamp_sci.shape and
                     np.allclose(mos_patch, stamp_sci, rtol=1e-6, atol=1e-8,
                                 equal_nan=True))
        scale = float(proj_plane_pixel_scales(wcs.celestial)[0] * 3600.0)
        cx, cy = x0 + (nx - 1) / 2.0, y0 + (ny - 1) / 2.0
        hw = int(half / scale)
        Y0, Y1 = max(0, int(cy) - hw), min(hdr['NAXIS2'], int(cy) + hw)
        X0, X1 = max(0, int(cx) - hw), min(hdr['NAXIS1'], int(cx) + hw)
        img = np.asarray(h[0].data[Y0:Y1, X0:X1], dtype=np.float64)
        pixfrac = float(hdr.get('D001PIXF', 1.0))
        native = float(hdr.get('D001ISCL', scale))
    with fits.open(wht_f, memmap=True) as h:
        wht = np.asarray(h[0].data[Y0:Y1, X0:X1], dtype=np.float64)
    good = np.isfinite(img) & np.isfinite(wht) & (wht > 0)
    var = np.where(good, k * k / np.where(good, wht, 1.0), 0.0)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    good &= np.hypot(xx - cx, yy - cy) * scale > lens_r
    img = np.where(good, img, 0.0)
    usable = good & ~source_mask(img, good, NSIG)
    n_usable = int(usable.sum())
    if n_usable < MIN_USABLE:
        raise ValueError(f'only {n_usable} usable sky pixels (< {MIN_USABLE})')
    t = kernel_tail_patches(img, np.sqrt(var), usable, scale, pixfrac, native)
    patch_median = t is not None
    if not patch_median:
        t = kernel_tail(img, np.sqrt(var), usable, scale, pixfrac, native)
    noisecor = float(nh.get('NOISECOR', 1.0))
    wsg = round(t['c0'] ** 0.5 / noisecor, 6)
    cards = dict(
        SAMPLE=(sample, 'sample'), LENS=(lens, 'lens'), FILT=(filt, 'band dir'),
        VARIANT=(variant or 'canonical', 'reduction variant'),
        STAMP=(os.path.basename(stamp), 'kernel grid of'),
        ACFSRC=('mosaic', 'measurement source'),
        ACFREG=(f'+/-{half:g}" r>{lens_r:g}"', 'sky region'),
        SCALE=(round(scale, 6), 'arcsec/px'),
        NOISEK=(k, 'of the noise map'),
        NOISECOR=(noisecor, 'of the noise map'),
        PIXFRAC=(pixfrac, 'drizzle pixfrac'),
        NATIVE=(native, 'native det scale arcsec'),
        ACFPIX=(round(scale, 6), 'arcsec per kernel px'),
        ACFL=(t['lag'], 'kernel half-size px'),
        ACFC0=(round(t['c0'], 6), 'raw ACF at lag 0'),
        ACFFLOOR=(round(t['floor'], 8), 'subtracted floor'),
        ACFWSG=(wsg, KERNEL_WSG_CARD),
        ACFANN1=(FLOOR_ANNULUS_ARCSEC[0], 'floor annulus in arcsec'),
        ACFANN2=(FLOOR_ANNULUS_ARCSEC[1], 'floor annulus out arcsec'),
        ACFRWIN=(round(t['r_win'], 4), 'R_sub at drizzle window'),
        ACFNU=(n_usable, 'usable sky px'),
        ACFLR=(lens_r, 'central cut arcsec'),
        ACFNSIG=(NSIG, 'source-mask sigma'),
        ACFHIP=(t['hipass_px'], 'high-pass median px'),
        ACFPMED=(int(patch_median), 'patch-median 10" tiles (0=whole region)'),
        ACFNPTCH=(t.get('n_patch', 0), 'tiles in the patch median'),
        ACFSTALE=(int(stale), 'mosaic != stamp'),
    )
    name = write_kernel(stamp, t['kernel'], cards)
    propagate_wsg_to_noise_map(noise_path, wsg)
    return dict(kernel=name, source='mosaic', scale=scale, lag=t['lag'], c0=t['c0'],
                floor=t['floor'], r_win=t['r_win'],
                noisecor=noisecor, n_usable=n_usable,
                stale=bool(stale), variant=variant or 'canonical',
                n_patch=t.get('n_patch', 0))


def measure_stamp(sample, lens, filt, stamp, lens_r):
    """The stamp's own pixels: isophote-subtracted, detected, adaptive-radius scan,
    then kernel_tail. Fallback for when the mosaics are unavailable; contaminated on
    12" stamps of bright deflectors (see the module docstring)."""
    variant = stamp_paths.stamp_variant(stamp)
    noise_path = stamp.replace('_sci.fits', '_noise.fits')
    sci = fits.getdata(stamp).astype(np.float64)
    noise = fits.getdata(noise_path).astype(np.float64)
    sh = fits.getheader(stamp)
    nh = fits.getheader(noise_path)
    scale = float(proj_plane_pixel_scales(WCS(sh).celestial)[0] * 3600.0)
    ny, nx = sci.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy) * scale
    usable = np.isfinite(sci) & np.isfinite(noise) & (noise > 0) & (noise < SENTINEL)
    prefix = os.path.basename(stamp).split('_sci.fits')[0]
    mask_path = os.path.join(os.path.dirname(stamp), f'{prefix}_mask.fits')
    mask_used = 'NONE'
    if os.path.exists(mask_path):
        m = fits.getdata(mask_path) != 0
        usable &= ~ndimage.binary_dilation(m, iterations=MASK_DILATE)
        mask_used = os.path.basename(mask_path)
    img = np.where(usable, sci, 0.0)
    resid = isophote_subtract(img, scale, exclude=~usable)
    iso_applied = not np.array_equal(resid, img)
    usable &= rr > lens_r
    img = np.where(usable, resid, 0.0)
    hipass_px = _odd(HIPASS_ARCSEC / scale)
    u = _u_map(img, noise, usable, hipass_px)
    try:
        smask = detect_u(u, usable, NSIG)
        n_src = int(smask.sum())
    except Exception:                                # noqa: BLE001
        smask = np.zeros_like(usable)
        n_src = -1
    usable &= ~smask
    r_clean = clean_radius(u, usable, rr, lens_r, CLEAN_BIN_ARCSEC)
    if r_clean is None:
        raise ValueError('no clean outer annulus (lens light reaches the stamp '
                         'edge; needs the mosaic route)')
    usable &= rr >= r_clean
    n_usable = int(usable.sum())
    if n_usable < MIN_USABLE:
        raise ValueError(f'only {n_usable} usable sky pixels (< {MIN_USABLE})')
    img = np.where(usable, img, 0.0)
    pixfrac = float(nh.get('D001PIXF', sh.get('D001PIXF', 1.0)))
    native = float(nh.get('D001ISCL', sh.get('D001ISCL', scale)))
    t = kernel_tail(img, noise, usable, scale, pixfrac, native)
    noisecor = float(nh.get('NOISECOR', 1.0))
    wsg = round(t['c0'] ** 0.5 / noisecor, 6)
    cards = dict(
        SAMPLE=(sample, 'sample'), LENS=(lens, 'lens'), FILT=(filt, 'band dir'),
        VARIANT=(variant or 'canonical', 'reduction variant'),
        STAMP=(os.path.basename(stamp), 'measured from'),
        ACFSRC=('stamp', 'measurement source'),
        ACFREG=(f'stamp r>{r_clean:g}"', 'sky region'),
        SCALE=(round(scale, 6), 'arcsec/px'),
        NOISEK=(float(nh.get('NOISEK', 1.0)), 'of the noise map'),
        NOISECOR=(noisecor, 'of the noise map'),
        PIXFRAC=(pixfrac, 'drizzle pixfrac'),
        NATIVE=(native, 'native det scale arcsec'),
        ACFPIX=(round(scale, 6), 'arcsec per kernel px'),
        ACFL=(t['lag'], 'kernel half-size px'),
        ACFC0=(round(t['c0'], 6), 'raw ACF at lag 0'),
        ACFFLOOR=(round(t['floor'], 8), 'subtracted floor'),
        ACFWSG=(wsg, KERNEL_WSG_CARD),
        ACFANN1=(FLOOR_ANNULUS_ARCSEC[0], 'floor annulus in arcsec'),
        ACFANN2=(FLOOR_ANNULUS_ARCSEC[1], 'floor annulus out arcsec'),
        ACFRWIN=(round(t['r_win'], 4), 'R_sub at drizzle window'),
        ACFNU=(n_usable, 'usable sky px'),
        ACFLR=(lens_r, 'minimum central cut arcsec'),
        ACFRC=(round(r_clean, 3), 'adopted clean radius arcsec'),
        ACFISO=(int(iso_applied), 'isophote model subtracted'),
        ACFNSIG=(NSIG, 'source-mask sigma'),
        ACFHIP=(t['hipass_px'], 'high-pass median px'),
        ACFMASK=(mask_used, 'contaminant mask'),
        ACFSRCM=(n_src, 'source-mask px (-1 n/a)'),
    )
    name = write_kernel(stamp, t['kernel'], cards)
    propagate_wsg_to_noise_map(noise_path, wsg)
    return dict(kernel=name, source='stamp', scale=scale, lag=t['lag'], c0=t['c0'],
                floor=t['floor'], r_win=t['r_win'],
                noisecor=noisecor, n_usable=n_usable,
                mask=mask_used, r_clean=r_clean, isophote=bool(iso_applied),
                variant=variant or 'canonical')


def measure(job):
    sample, lens, filt, stamp, source, lens_r, half = job
    out = dict(sample=sample, lens=lens, filt=filt, stamp=os.path.basename(stamp))
    try:
        if source == 'mosaic':
            out.update(measure_mosaic(sample, lens, filt, stamp, lens_r, half))
        else:
            out.update(measure_stamp(sample, lens, filt, stamp, lens_r))
    except Exception as e:                                   # noqa: BLE001
        out['error'] = f'{type(e).__name__}: {e}'
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample', type=mast_target_names.sample_arg, nargs='+', default=None,
                   help='samples to measure (default: the sample --lens is in, else every '
                        'sample in the roster)')
    p.add_argument('--lens', default=None, help='restrict to one lens (testing)')
    p.add_argument('--filt', nargs='+', default=None,
                   help='restrict to these band directories (e.g. f606W f606W_g08). '
                        'Always a partial run.')
    p.add_argument('--source', choices=('mosaic', 'stamp'), default='mosaic',
                   help='sky for the ACF: the stamp\'s mosaic region (default; needs '
                        'the drizzled mosaics) or the stamp\'s own pixels (fallback)')
    p.add_argument('--lens-r', type=float, default=None,
                   help='radius (arcsec) of the central cut (default 6.0 mosaic, '
                        '3.5 stamp)')
    p.add_argument('--half', type=float, default=30.0,
                   help='mosaic route: half-width (arcsec) of the measurement region '
                        '(default 30.0)')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--out', default=None,
                   help='record path. Default: diagnostics/noise_acf/noise_acf_<samples>.json')
    a = p.parse_args()
    if a.lens:
        a.sample = [mast_target_names.resolve_sample(
            p, argparse.Namespace(lens=a.lens, sample=None))]
    elif a.sample is None:
        a.sample = mast_target_names.samples()
    lens_r = a.lens_r if a.lens_r is not None else (6.0 if a.source == 'mosaic' else LENS_R)
    jobs = [j + (a.source, lens_r, a.half) for j in jobs_for(a.sample, a.filt)
            if a.lens is None or j[1] == a.lens]
    print(f'{len(jobs)} stamps ({a.source} source)')
    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(measure, jobs))
    if a.out is None:
        a.out = os.path.join(ws_path, 'diagnostics', 'noise_acf',
                             'noise_acf_' + a.source
                             + '_' + '+'.join(sorted(a.sample))
                             + (f'_{a.lens}' if a.lens else '')
                             + ('_' + '+'.join(sorted(a.filt)) if a.filt else '')
                             + (f'_r{lens_r:g}' if a.lens_r is not None else '') + '.json')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=1)
    bad = 0
    for r in results:
        if 'error' in r:
            bad += 1
            print(f"ERROR {r['sample']} {r['lens']} {r['filt']}: {r['error']}")
        else:
            extra = (f"r_clean={r['r_clean']:.1f}\" " if 'r_clean' in r else
                     ('stale ' if r.get('stale') else ''))
            print(f"{r['sample']:13s} {r['lens']:11s} {r['filt']:14s} "
                  f"L={r['lag']} c0={r['c0']:.3f} floor={r['floor']:+.4f} "
                  f"R_win={r['r_win']:.2f} (NOISECOR {r['noisecor']:.2f}) "
                  f"{extra}n={r['n_usable']}")
    print(f'wrote {a.out} ({len(results) - bad} kernels, {bad} failed)')


if __name__ == '__main__':
    main()
