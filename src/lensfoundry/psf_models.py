#!/usr/bin/env python
"""Shared model-PSF geometry and kernel utilities for the lensfoundry satellites.

Union merge, 2026-11-30. What lives here is the code both repos' psf_models.py already
shared (verified line-identical, then single-homed): the detector-frame -> North-up
rotation (`_northup_M`, `_grid_from_M`, `resample_centered`), the analytic drizzle-drop
broadening (`drop_convolve_box`, `analytic_drop_broaden`), the exact Gaussian blur and
width-scale resample (`gaussian_blur`, `scale_kernel`), and the connectivity pair
(`remove_detached_components` from the HST make_psf.py kernel finalizer, and
`connected_support` from its psf_models.py MAST-DB build -- NOT the same function: the
first removes only detached >= threshold blobs, the second is a support cut that also
zeroes the sub-threshold wing; both preserved verbatim after the merge surfaced the
difference).

What deliberately does NOT live here: the model PSF TIER. That is per-telescope and
stays in the satellite's own scripts/psf_models.py, reached through the profile seam
(`lensfoundry.profile.psf_models`, the same way as stamp_paths): the HST repo's STDPSF
library + WFPC2 MAST-DB ePSF + ACS focus-diverse ePSF and its blur/width calibration
JSON, and the JWST repo's STPSF NIRCam builder and its charge-diffusion calibration.
"""

import numpy as np


# ── Detector-frame -> North-up rotation ──────────────────────────────────────────
# Every model ePSF (STDPSF, the WFPC2 F606W DB build, the ACS focus-diverse ePSF, STPSF)
# is in the *detector* frame: its x/y axes are the exposure's detector axes, so its
# diffraction spikes and asymmetric wing structure are rotated by the exposure roll
# (ORIENTAT) relative to the North-up drizzled science image (rotation=0). Resampling to
# the output scale WITHOUT this rotation leaves the model PSF misoriented against the
# data. The empirical ePSF is immune -- it is built from the North-up mosaic itself. The
# rotation goes via the exposure CD matrix rather than an ORIENTAT angle so rotation,
# parity (detector-to-sky handedness) and scale are all handled at once.

def _northup_M(cd_det, out_scale, oversample, pix_per_src):
    """2x2 map: output-subpixel index offset [i(col); j(row)] -> source-pixel offset
    [dcol; drow], taking a detector-frame ePSF into the North-up output grid.

    `cd_det` is the exposure CD (deg per detector pixel; its columns are how detector
    x,y map to sky). The output grid is North-up at `out_scale` arcsec/output-pixel
    (CD_out = diag(-s, s), matching every resampled product with rotation=0). `pix_per_src`
    is source pixels per detector pixel (the ePSF supersampling; 1 when sampling a
    GriddedPSFModel directly in detector pixels). Reduces to an isotropic scale when the
    detector frame is itself North-up.
    """
    s = out_scale / 3600.0
    cd_out = np.array([[-s, 0.0], [0.0, s]])
    return pix_per_src * (np.linalg.inv(np.asarray(cd_det, float)) @ cd_out) / oversample


def _grid_from_M(cx, cy, M, n):
    """Sampling coords (xx=col, yy=row) for an n x n stamp centred at (cx, cy) under map M."""
    offs = np.arange(n) - (n - 1) / 2.0
    I, J = np.meshgrid(offs, offs)          # I: col(x) offset, J: row(y) offset
    xx = cx + M[0, 0] * I + M[0, 1] * J
    yy = cy + M[1, 0] * I + M[1, 1] * J
    return xx, yy


def resample_centered(src, src_scale, out_scale, oversample, size,
                      cd_detector=None, det_scale=None):
    """Cubic-resample `src` (centred on its centroid) onto the make_psf output grid.

    `src` is sampled at `src_scale` arcsec/pixel; the returned (size*oversample)^2 stamp is
    at `out_scale/oversample` arcsec/pixel -- matching the satellites' model_psf()
    convention so oversampled_to_kernel() can bin it. Unit-sum normalised.

    When `cd_detector` (exposure CD, deg/detector-pixel) and `det_scale` (arcsec/detector-
    pixel) are given, the detector-frame `src` is rotated into the North-up output frame;
    otherwise it is only scaled (legacy behaviour, leaving the roll misorientation in place).
    """
    from photutils.centroids import centroid_com
    from scipy.ndimage import map_coordinates
    src = np.asarray(src, dtype=float)
    ny, nx = src.shape
    # centre on the ePSF core (fall back to the geometric centre if the centroid is bad)
    py, px = np.unravel_index(np.argmax(src), src.shape)
    win = 15
    y0, x0 = max(0, py - win // 2), max(0, px - win // 2)
    # centroid_com returns (x, y) -- column first (see make_psf.oversampled_to_kernel).
    cx, cy = centroid_com(src[y0:y0 + win, x0:x0 + win])
    cx, cy = x0 + cx, y0 + cy
    if not (np.isfinite(cx) and np.isfinite(cy)):
        cx, cy = nx / 2.0, ny / 2.0

    n = size * oversample
    if cd_detector is not None and det_scale is not None:
        # src is supersampled relative to the detector by det_scale/src_scale.
        M = _northup_M(cd_detector, out_scale, oversample,
                       pix_per_src=det_scale / src_scale)
        xx, yy = _grid_from_M(cx, cy, M, n)
    else:
        step = (out_scale / oversample) / src_scale     # source pixels per output subpixel
        offs = (np.arange(n) - (n - 1) / 2.0) * step
        xx, yy = np.meshgrid(cx + offs, cy + offs)
    stamp = map_coordinates(src, [yy.ravel(), xx.ravel()], order=3,
                            mode='constant', cval=0.0).reshape(n, n)
    stamp = np.clip(stamp, 0.0, None)
    if stamp.sum() > 0:
        stamp /= stamp.sum()
    return stamp


# The HST repo's historical private name; the canonical name is resample_centered.
_resample_centered = resample_centered


# ── Cheap analytic drizzle-broadening (fast fallback for make_psf_inject) ────────
# Artificial-star injection + re-drizzle is the rigorous way to give a model-tier kernel
# the resampling broadening AstroDrizzle puts on a real point source (Anderson 2016) --
# but it needs the persisted drizzle inputs and a real re-drizzle per lens. When that
# isn't available (inputs cleared, injection failed for any other reason), this gives a
# cheap analytic stand-in: convolve the already-built, already-North-up analytic kernel
# with a box the width the drizzle drop projects onto the OUTPUT grid --
# `pixfrac * native_scale / out_scale` output pixels -- in Fourier space (exact for a
# fractional box width). Doing it post-resample, on an already-North-up array, needs no
# detector CD/Jacobian machinery at all -- the real drizzle drop is a square in DETECTOR
# pixels, which after rotation to North-up is a rotated square in output-pixel space, not
# axis-aligned unless the roll is ~0; approximating it as axis-aligned here is exactly
# the "cheap" trade this function is for. It is not a substitute for the real injection
# where that's available.

def drop_convolve_box(kernel, box_width_pix):
    """Convolve `kernel` with a `box_width_pix`-wide box (axis-aligned, same width both
    axes), done in Fourier space so a fractional width is exact: the box's transform is
    `sinc(box_width_pix * f)` per axis. `box_width_pix <= 0` is a no-op (returns `kernel`
    unchanged) -- native-scale drizzle with no oversampling has nothing to broaden.
    """
    if box_width_pix <= 0:
        return np.asarray(kernel, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    ny, nx = kernel.shape
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    transfer = np.sinc(box_width_pix * fy) * np.sinc(box_width_pix * fx)
    return np.fft.irfft2(np.fft.rfft2(kernel) * transfer, s=kernel.shape)


def analytic_drop_broaden(kernel, pixfrac, native_scale, out_scale, n_frames=1):
    """Cheap analytic approximation to AstroDrizzle's resampling broadening of a point
    source, applied to an already-North-up, output-pixel-scale kernel (e.g. the analytic
    model kernel make_psf.py just wrote, before injection promotion).

    `n_frames` (contributing dithered exposures) matters: a single frame's drop-box is the
    full `pixfrac * native_scale / out_scale` box, but with N frames at different sub-pixel
    dither phases the box averages down -- the same "interlacing limit" (r -> 1, R -> 1 as
    dithering gets dense) casertano_r assumes in make_stamps.py -- so the effective box is
    scaled by `1/sqrt(n_frames)`. This is calibrated, not guessed: on J0008-0004 F606W
    (pixfrac=1, native/out=1.99, 4 frames) the n=1 box overshoots the real injected FWHM
    (4.35 -> 4.67px analytic vs the true re-drizzled 4.42px); n=4 lands at 4.43px, matching
    to 0.01px. `n_frames=1` (default) is the conservative no-dither-correction box, for a
    caller that doesn't know or care to pass the frame count.

    Returns `(broadened, box_width_pix)`: the drop-convolved, unit-sum-renormalised kernel
    (clipped to non-negative first -- the Fourier convolution can ring slightly negative at
    the sub-percent level in the wings) and the box width actually used (output pixels,
    post dither-scaling), for the caller to log. See the section docstring above for why
    this is only a cheap stand-in, not the real re-drizzle injection.
    """
    box_width = (pixfrac * native_scale / out_scale) / np.sqrt(max(1, n_frames))
    broadened = drop_convolve_box(kernel, box_width)
    broadened = np.clip(broadened, 0.0, None)
    total = broadened.sum()
    if total > 0:
        broadened = broadened / total
    return broadened, box_width


# ── Kernel shape utilities ───────────────────────────────────────────────────────

def scale_kernel(img, s):
    """`img` resampled about its centre so features move to s x their radius (s < 1 narrows),
    flux-conserving (the resample preserves surface brightness, so the sum scales as s^2).
    Cubic interpolation, matching resample_centered."""
    if s is None or abs(s - 1.0) < 1e-6:
        return img
    from scipy.ndimage import map_coordinates
    img = np.asarray(img, float)
    c = [(n - 1) / 2.0 for n in img.shape]
    yy, xx = np.indices(img.shape, dtype=float)
    out = map_coordinates(img, [c[0] + (yy - c[0]) / s, c[1] + (xx - c[1]) / s],
                          order=3, mode='constant', cval=0.0)
    return out / s ** 2


def gaussian_blur(img, sigma_px):
    """`img` convolved with a Gaussian of `sigma_px`, exactly, through its Fourier transfer
    function. scipy.ndimage.gaussian_filter truncates its kernel at 4 sigma and so does
    nothing below sigma ~0.13 px and only crudely below ~0.5 px (the JWST repo's first
    calibration mistook that for a 0.33 px blur)."""
    if sigma_px is None or sigma_px <= 0:
        return img
    img = np.asarray(img, float)
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2 * np.pi ** 2 * sigma_px ** 2 * (kx ** 2 + ky ** 2))))


def remove_detached_components(kernel, threshold=1e-3):
    """Zero every blob >= `threshold` x peak that is not 8-connected to the peak component.

    A real PSF is CONNECTED above any level in its wing -- core, spikes and ghosts join the
    peak through pixels above the level; a blob that detaches from the peak component at the
    trim threshold is not PSF structure. It is a contaminant the build missed: a CR / hot
    pixel surviving a star stack (the WFPC2 MAST-DB checkerboard of 2026-11-17, fixed at the
    source by the HST model tier's _clean_db_stamp) or a faint companion inside one field
    star's ePSF cutout (the f160W wing blobs). This is the backstop that keeps such a blob
    out of every shipped kernel; it is deliberately a no-op on a clean kernel.
    Returns (cleaned kernel, n_pixels_zeroed).

    PER-INSTRUMENT: this backstop belongs to the HST products, whose blobs are star-stack
    noise. The JWST NIRCam kernels carry REAL ring nodes (the hexagonal pupil; 2026-11-28
    adjudication, both repos' AGENTS.md) -- never run it on a JWST kernel.
    """
    from scipy import ndimage
    arr = np.asarray(kernel, float).copy()
    peak = arr.max()
    if peak <= 0:
        return arr, 0
    lab, n = ndimage.label(arr >= threshold * peak)      # default structuring element: 8-connect
    if n <= 1:
        return arr, 0
    keep = lab[np.unravel_index(np.argmax(arr), arr.shape)]
    drop = (lab > 0) & (lab != keep)
    arr[drop] = 0.0
    return arr, int(drop.sum())


def connected_support(data, thresh=1e-3):
    """Zero everything outside the >=thresh x peak component that holds the peak.

    NOT interchangeable with remove_detached_components (the "keep the two in step" note
    that paired them overstated it): this is a SUPPORT cut — pixels below thresh x peak are
    zeroed whether connected or not, so the kernel comes out with nothing outside its
    connected support. remove_detached_components only zeroes DETACHED blobs at >= thresh
    and leaves the below-threshold wing untouched.

    The HST WFPC2 MAST-DB build's historical `_connected_support`: the DB cutouts are all
    cut on the INTEGER detector lattice, and with ~130 stars the wing of the EPSFBuilder
    result is unconstrained: the measured per-star wing noise (~2e-3 of the star peak)
    should average down to ~2e-4 over 128 stars, but the build amplifies it ~20x (ensemble
    std 3e-3), landing as a lattice of clumps AND holes at 1e-3-3e-2 of peak across the
    whole grid (found 2026-11-17). They carry ~0 net flux (the clumps and holes cancel to
    0.4%) but up to 9% in |flux|. A real PSF is connected at every level in its wing, so
    the cut removes only noise: FWHM unchanged, flux change <0.5%.
    """
    from scipy import ndimage
    arr = np.asarray(data, float)
    peak = arr.max()
    if peak <= 0:
        return arr
    lab, n = ndimage.label(arr >= thresh * peak)
    if n <= 1:
        return np.where(lab == 1, arr, 0.0)
    keep = lab[np.unravel_index(np.argmax(arr), arr.shape)]
    return np.where(lab == keep, arr, 0.0)
