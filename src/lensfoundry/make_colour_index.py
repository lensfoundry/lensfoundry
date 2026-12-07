#!/usr/bin/env python
"""
The colour-index map of every multi-band lens, written as a shipped product:
data/stamps/<sample>/.../<lens>/stamp<S>_colour_index.fits (+ a quick-look .png).

    uv run python -m lensfoundry.make_colour_index                       # every lens of every sample
    uv run python -m lensfoundry.make_colour_index --sample slacs [--lens LENS ...]

The map is the one the mask and positions GUIs show in their colour panel
(make_masks.colour_index_map, unchanged): log10[(B/R) / (B/R)_deflector] of the BLUEST over
the REDDEST band of the lens, PSF-matched (each band convolved with the other's kernel),
resampled onto the finest band's grid through the WCS, divided by the deflector's own median
ratio within 0.3" of the deflector (the stamp centre, or the profile's deflector_radec on a
group-centred stamp) so the deflector reads 0, lightly smoothed (1 px), and
NaN where the red band's S/N < 3. POSITIVE = BLUER than the deflector (the lensed source,
typically), negative = redder. Display with a diverging map where positive is blue (matplotlib
'RdBu', NOT 'RdBu_r'), symmetric limits; the GUIs use +-0.3 dex.

It needs two different filters (a split visit, f606W + f606W_visit2, is one filter) with a
PSF each; when the bluest band gives no deflector reference (its deflector undetected, as on
some gallery F438W stamps) the next-bluest is used, and CIBLUE says which; single-band lenses get no file. A viewing and classification aid -- which blobs share
the source's colour -- not calibrated photometry: no colour terms, no zero points, and the
deflector-relative normalisation removes the absolute colour.

The FITS is float32 on the finest band's stamp grid and carries that band's celestial WCS, so
it overlays the base band's sci/mask/positions pixel for pixel. Header keys: CIBLUE / CIRED (the
two bands), CIBASE (the grid's band), CIDEFRAD, CISNRMIN, CISMOOTH (the map's parameters),
BUNIT 'dex'. The PNG draws it North DOWN, East LEFT (display_look.ORIGIN), RdBu at +-0.3 dex,
with a colourbar: the GUIs' panel.

Regenerable from the stamps, so it follows the stamp products: in the release archives; under
git only where the repo tracks its stamp products.
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from lensfoundry import display_look
from lensfoundry import make_masks
from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths

ws_path = mast_target_names.ws_path

VLIM = 0.3            # dex, the GUIs' symmetric display range
CMAP = 'RdBu'         # positive (bluer than the deflector) = blue
DEFLECTOR_RADIUS = 0.3
SNR_FLOOR = 3.0
SMOOTH_PX = 1.0


def _base(filt):
    return filt.split('_')[0]


def lens_bands(sample, lens):
    """(prefix, lens_dir, [band dicts]) for the lens's modelling-size stamps: every band
    directory holding that prefix's sci stamp, loaded as make_masks.colour_index_map wants
    them ({filt, data, hdr, ps, noise, psf})."""
    prefix = stamp_paths.stamp_prefix(stamp_paths.modelling_size(lens, sample))
    lens_dir = stamp_paths.lens_dir(ws_path, 'stamps', sample, lens)
    bands = []
    for d in sorted(glob.glob(os.path.join(lens_dir, '*'))):
        filt = os.path.basename(d)
        if not os.path.isdir(d) or not filt.startswith(('f', 'F')):
            continue
        sci = stamp_paths.find_stamp(d, prefix, 'sci')
        if not sci or not os.path.isfile(sci):
            continue
        hdr = fits.getheader(sci)
        noise = stamp_paths.find_stamp(d, prefix, 'noise')
        psf = os.path.join(d, 'psf.fits')
        bands.append({'filt': filt, 'data': fits.getdata(sci), 'hdr': hdr,
                      'ps': make_masks.pixel_scale_from_header(hdr),
                      'noise': (np.asarray(fits.getdata(noise), float)
                                if noise and os.path.isfile(noise) else None),
                      'psf': (np.nan_to_num(np.asarray(fits.getdata(psf), float))
                              if os.path.isfile(psf) else None)})
    return prefix, lens_dir, bands


def pick_bands(bands):
    """The bands the map is made from: one per filter (a split visit's first-named
    directory, i.e. the plain f606W over f606W_visit2), with a PSF. Returns [] when fewer
    than two filters remain."""
    by_filter = {}
    for b in sorted(bands, key=lambda b: b['filt']):
        if b['psf'] is not None:
            by_filter.setdefault(_base(b['filt']), b)
    return list(by_filter.values()) if len(by_filter) >= 2 else []


def write(sample, lens, png=True):
    """Write the lens's colour-index FITS (+ PNG). Returns the FITS path, or None for a lens
    with fewer than two filters (or no usable deflector ratio)."""
    prefix, lens_dir, bands = lens_bands(sample, lens)
    use = pick_bands(bands)
    if not use:
        return None
    # the reference ratio is taken on the deflector: the profile's position where the stamp
    # centre is not it (group-centred multi_galaxy stamps; JWST measured centres)
    try:
        got = mast_target_names.deflector_radec(lens, sample)
    except (KeyError, SystemExit):
        got = None
    centre = got[:2] if got else None
    # bluest over reddest; when the bluest band cannot give a deflector reference (its
    # deflector undetected -- gallery F438W), step to the next-bluest
    order = sorted(use, key=lambda b: make_masks.band_pivot_wavelength(b['filt']))
    cmap = None
    while cmap is None and len(order) >= 2:
        cmap, base = make_masks.colour_index_map(order, deflector_radius=DEFLECTOR_RADIUS,
                                                 snr_floor=SNR_FLOOR, smooth_px=SMOOTH_PX,
                                                 centre_radec=centre)
        if cmap is None:
            order = order[1:]
    if cmap is None:
        return None
    blue, red = order[0]['filt'], order[-1]['filt']
    hdr = WCS(base['hdr']).celestial.to_header()
    hdr['BUNIT'] = ('dex', 'log10 of (blue/red) over the deflector ratio')
    hdr['CIBLUE'] = (blue, 'bluest band (numerator)')
    hdr['CIRED'] = (red, 'reddest band (denominator)')
    hdr['CIBASE'] = (base['filt'], 'band whose stamp grid and WCS this is')
    hdr['CIDEFRAD'] = (DEFLECTOR_RADIUS, 'arcsec, deflector reference radius')
    hdr['CIREFCEN'] = ('deflector_radec' if centre else 'stamp centre', 'where the reference sits')
    hdr['CISNRMIN'] = (SNR_FLOOR, 'red-band S/N floor; NaN below')
    hdr['CISMOOTH'] = (SMOOTH_PX, 'px, Gaussian smoothing sigma')
    hdr['COMMENT'] = 'Colour index: log10[(B/R)/(B/R)_deflector], PSF-matched. POSITIVE ='
    hdr['COMMENT'] = 'BLUER than the deflector. A viewing aid, not photometry.'
    hdr['COMMENT'] = 'Made by lensfoundry.make_colour_index (make_masks.colour_index_map).'
    out = os.path.join(lens_dir, f'{prefix}_colour_index.fits')
    fits.PrimaryHDU(cmap.astype(np.float32), header=hdr).writeto(out, overwrite=True)
    if png:
        render_png(cmap, base['ps'], blue, red, lens, out[:-5] + '.png')
    return out


def render_png(cmap, ps, blue, red, lens, out):
    """The quick-look: the GUIs' colour panel, North down, East left, with a colourbar."""
    from matplotlib.figure import Figure      # no pyplot: keep GUI backends untouched
    ny, nx = cmap.shape
    hw, hh = nx * ps / 2, ny * ps / 2
    fig = Figure(figsize=(5.4, 4.6))
    ax = fig.add_axes([0.10, 0.10, 0.70, 0.78])
    # row 0 at the top (display_look.ORIGIN): North (+row) reads DOWN, as in every render.
    # No ticks, as the GUIs' panel; a 1" bar gives the scale.
    im = ax.imshow(cmap, origin=display_look.ORIGIN, cmap=CMAP, vmin=-VLIM, vmax=VLIM,
                   extent=[-hw, hw, -hh, hh], interpolation='nearest')
    ax.set_facecolor('0.55')                  # NaN (red-band S/N < 3): mid grey
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([hw - 1.3, hw - 0.3], [-hh + 0.4] * 2, color='black', lw=2.5)
    ax.text(hw - 0.8, -hh + 0.55, '1"', ha='center', va='bottom', fontsize=9)
    ax.set_title(f'{lens}  colour index {blue}/{red}\nblue = bluer than the deflector; '
                 f'North down, East left', fontsize=9)
    cax = fig.add_axes([0.83, 0.10, 0.035, 0.78])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('dex')
    fig.savefig(out, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample', type=mast_target_names.sample_arg, default=None,
                   help='default: every sample')
    p.add_argument('--lens', nargs='*', default=None, help='one or more lenses (default: all)')
    p.add_argument('--no-png', action='store_true', help='write the FITS only')
    a = p.parse_args()
    for lens in a.lens or []:
        mast_target_names.resolve_sample(p, argparse.Namespace(lens=lens, sample=a.sample))
    warnings.simplefilter('ignore')
    n = 0
    for sample in ([a.sample] if a.sample else mast_target_names.samples()):
        for lens in mast_target_names.lenses(sample):
            if a.lens and lens not in a.lens:
                continue
            out = write(sample, lens, png=not a.no_png)
            if out:
                n += 1
                print(f'{lens}: {os.path.relpath(out, ws_path)}', flush=True)
    print(f'{n} colour-index maps written')


if __name__ == '__main__':
    sys.exit(main())
