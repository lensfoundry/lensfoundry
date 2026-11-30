#!/usr/bin/env python
"""
Render PyAutoLens `subplot_dataset` QC images from the stamp products.

For each (lens, filt) stamp, assembles a PyAutoLens `al.Imaging` dataset from the four
FITS products that a lens model actually consumes -- signal, noise, PSF, mask -- applies
the mask, and writes a 3x3 `aplt.subplot_imaging_dataset` PNG (data, data-log10, noise,
PSF, PSF-log10, S/N, and the two over-sample-size panels the mask induces). This is the
same dataset object and the same subplot a modelling run would build, so the image is a
direct QC of what will be fed to the fit -- crucially it shows the *mask* laid over the
data/noise/S/N, which none of the pipeline's other QC PNGs do.

All four inputs must exist for a (lens, filt) or it is skipped with a note listing what is
missing -- a subplot cannot be built from a partial dataset. In particular the MASK is
hand-drawn by make_masks.py and is not regenerable, so a lens that has not been
masked yet is simply reported and skipped, not an error.

All four come from the ONE stamp dir for the band (stamp_paths resolves the one
reduction present there, so there is no priority-tree search to do and no way for the
mask to describe a different reduction than the sci beside it). The PSF is the one
exception, and
only along the size axis: it is resolved through stamp_paths.psf_stamp_dir, which always
points at the default-size tree because the kernel is trimmed by amplitude and is not
size-keyed -- so a --size 20 run pairs its stamps with that same kernel rather than
reporting it missing.

Output: `{prefix}_dataset.png` written into that stamp dir, where `{prefix}` is
`stamp<S>` (the stamp size) exactly as make_stamps.py named the products. Provenance (which
reduction the stamp came from, pixel scale, masked-pixel fraction) is recorded per
(sample, lens, filt) in info/provenance/lens_dataset_subplots.json.

Union merge, 2026-11-30 (HST base; JWST contributed the display_look.norm factoring, the
per-sci-file gitignore check and the resolve_sample --sample pattern; discovery is the
layout-agnostic walk, so neither repo's stamp_paths needs the other's glob helper).

Usage:
    uv run python -m lensfoundry.make_dataset_subplots --lens J0008-0004 --filt f814W
    uv run python -m lensfoundry.make_dataset_subplots --sample slacs
    uv run python -m lensfoundry.make_dataset_subplots --sample slacs --filt f814W
    uv run python -m lensfoundry.make_dataset_subplots --sample slacs --force
"""

import argparse
import contextlib
import os
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.colors import LogNorm

# autonerves prints a workspace-version-mismatch UserWarning on import in this repo (it's
# not an autonerves checkout) -- harmless, silence it so it doesn't repeat per lens.
warnings.filterwarnings('ignore', category=UserWarning, module='autonerves')

import autolens as al
import autolens.plot as aplt

from lensfoundry import display_look
from lensfoundry import info_json
from lensfoundry import profile as mast_target_names   # the satellite's sample registry
from lensfoundry.profile import stamp_paths

ws_path = mast_target_names.ws_path   # the satellite checkout's root, through the profile seam

SUBPLOTS_JSON = os.path.join(ws_path, 'info', 'provenance', 'lens_dataset_subplots.json')

# The four FITS products a lens model consumes; all required to build the dataset.
COMPONENTS = ('sci', 'noise', 'psf', 'mask')

# Default appearance: the repo's one look (display_look.py) is defined by these panels.
# PyAutoLens's vendored
# plot_array only knows linear / LogNorm norms, so the asinh stretch is injected via a
# context-managed Axes.imshow patch (asinh_norm_patch) rather than a public argument.
DEFAULT_CMAP = display_look.CMAP
ASINH_PCT = display_look.PERCENTILE


@contextlib.contextmanager
def asinh_norm_patch(pct=ASINH_PCT):
    """Temporarily make matplotlib's ``Axes.imshow`` apply the repo's one look
    (``display_look.norm``: ``PercentileInterval(pct)`` limits + ``AsinhStretch``),
    computed per panel from the array being shown.

    Only the linear panels are affected -- ``aplt.subplot_imaging_dataset``'s Data / Noise /
    S/N / over-sample panels, which autolens draws with matplotlib's default linear norm.
    The dedicated log10 panels (drawn with a ``LogNorm``) are left untouched, and so are RGB
    images and the translucent ``array_overlay`` imshow, so those keep their intended look.
    """
    from matplotlib.axes import Axes
    orig_imshow = Axes.imshow

    def patched(self, X, *args, **kwargs):
        norm = kwargs.get('norm', None)
        arr = np.asarray(X)
        skip = (
            isinstance(norm, LogNorm)             # log10 panels: keep the log stretch
            or arr.ndim != 2                      # RGB image
            or kwargs.get('alpha') is not None    # translucent array_overlay
            or kwargs.get('cmap') == 'Greys'      # array_overlay
        )
        if not skip and np.isfinite(arr).any():
            kwargs['norm'] = display_look.norm(arr, pct=pct)
            kwargs.pop('vmin', None)
            kwargs.pop('vmax', None)
        return orig_imshow(self, X, *args, **kwargs)

    Axes.imshow = patched
    try:
        yield
    finally:
        Axes.imshow = orig_imshow


def pixel_scale_from_header(hdr):
    """arcsec/pixel from a stamp FITS header's WCS (a plain float, as Array2D wants)."""
    return float(proj_plane_pixel_scales(WCS(hdr).celestial)[0] * 3600.0)


# Stamp size; main() sets it from --size (None: each lens's modelling size).
STAMP_SIZE = None


def find_prefix(stamp_dir, drizzle_pass='auto'):
    """Delegates to stamp_paths.find_prefix: 'stamp<S>' (the lens's modelling size, or
    STAMP_SIZE) for this band, whichever
    reduction its stamp is from -- the stamp names are variant-
    tagged, so this is the one place that knows how to find them."""
    return stamp_paths.find_prefix(stamp_dir, drizzle_pass, STAMP_SIZE)


def discover_targets(root, sample, lens=None, filt=None, include_ignored=False):
    """Yield (lens, filt, stamp_dir) for every band with a stamp under `root`, sorted for
    a reproducible run order.

    Layout-agnostic: walks the sample tree and takes every directory find_prefix
    recognises as a band dir (the parent dir's name is the lens in both repos' layouts).
    """
    found = {}
    # Gitignored stamp DIRS are not science products -- see make_masks.discover_targets.
    # This tool only writes a QC PNG, so the cost of touching one is small, but a subplot of
    # a diagnostic band in a tracked-looking place is still a lie; skip them the same way.
    # The check is on the DIRECTORY, not the sci file: where the bulk products are untracked
    # (the HST repo since 2026-11-27) every sci file is gitignored while the band dir --
    # which still holds the tracked masks and positions -- is not.
    base = os.path.join(root, sample)
    candidates = []
    for dirpath, _dirs, files in os.walk(base):
        if not any(f.startswith('stamp') and f.endswith('_sci.fits') for f in files):
            continue
        this_filt = os.path.basename(dirpath)
        this_lens = os.path.basename(os.path.dirname(dirpath))
        if (lens and this_lens != lens) or (filt and this_filt != filt):
            continue
        candidates.append((this_lens, this_filt, dirpath))
    ignored = set() if include_ignored else stamp_paths.gitignored([c[2] for c in candidates])
    for this_lens, this_filt, dirpath in candidates:
        if os.path.abspath(dirpath) in ignored:
            continue
        if find_prefix(dirpath, 'auto') is None:
            continue
        found[(this_lens, this_filt)] = dirpath
    if not found:
        # A fresh clone carries no data products (they live on Zenodo, not in git) -- same
        # hint as make_masks.discover_targets.
        what = lens or f"sample {sample}"
        print(f"  no stamps found for {what} under {base}")
        hint = stamp_paths.fetch_hint(sample, filt)
        if hint:
            print(f"  if {what} has data products, fetch them from Zenodo with:")
            print(f"      {hint}")
    for key in sorted(found):
        yield key[0], key[1], found[key]


def resolve_components(stamp_dir, drizzle_pass, psf_dir=None):
    """Locate the four components for one band. The drizzle prefix (cr/nocrrej) is fixed
    once from the sci file, so all four come from the same pass. Returns
    (prefix, {component: path}, missing_list).

    `psf_dir` (stamp_paths.psf_stamp_dir) overrides `stamp_dir` for the psf component
    only, and matters only for a non-default --size: the kernel is trimmed by amplitude and
    is not size-keyed, so it lives in the default-size tree and a size-variant run must
    read it from there rather than report it missing.
    """
    prefix = find_prefix(stamp_dir, drizzle_pass)
    if prefix is None:
        return None, {}, list(COMPONENTS)

    resolved, missing = {}, []
    for comp in COMPONENTS:
        src_dir = psf_dir if (comp == 'psf' and psf_dir is not None) else stamp_dir
        if comp in stamp_paths.STAMP_KINDS:
            # sci/noise carry the reduction tag in their name; psf/mask do not (same grid).
            path = stamp_paths.find_stamp(src_dir, prefix, comp)
        elif comp == 'psf':
            path = os.path.join(src_dir, stamp_paths.psf_name())   # one kernel per band, no prefix
        else:
            path = os.path.join(src_dir, f'{prefix}_{comp}.fits')
        if path is not None and os.path.exists(path):
            resolved[comp] = path
        else:
            missing.append(comp)
    return prefix, resolved, missing


def build_and_plot(lens, filt, sample, prefix, resolved, output_dir, check_noise_map,
                   asinh=True, cmap=DEFAULT_CMAP):
    """Assemble the al.Imaging dataset, apply the mask, and write the subplot PNG. Returns
    a provenance dict (also recorded in the tracking JSON by the caller).

    NORTH DOWN, East left (2026-11-28, the merged-repos convention, display_look.ORIGIN):
    autolens draws row 0 at the top and the stamps' row 0 is SOUTH, so the products as
    they are plot North-down -- the one convention of both repos. Display only; the
    products are untouched."""
    sci_path = resolved['sci']
    sci_hdr = fits.getheader(sci_path)
    pixel_scales = pixel_scale_from_header(sci_hdr)

    dataset = al.Imaging.from_fits(
        pixel_scales=pixel_scales,
        data_path=sci_path,
        noise_map_path=resolved['noise'],
        psf_path=resolved['psf'],
        check_noise_map=check_noise_map,
    )
    mask = al.Mask2D.from_fits(file_path=resolved['mask'], pixel_scales=pixel_scales)
    frac_masked = float(np.asarray(mask).astype(bool).mean())
    dataset = dataset.apply_mask(mask=mask)

    os.makedirs(output_dir, exist_ok=True)
    # asinh + inferno (the pipeline's own plot look) via the imshow patch; a no-op
    # nullcontext restores stock autolens linear/default when --stretch default is chosen.
    with (asinh_norm_patch() if asinh else contextlib.nullcontext()):
        aplt.subplot_imaging_dataset(
            dataset=dataset,
            output_path=output_dir,
            output_filename=f'{prefix}_dataset',
            output_format='png',
            colormap=cmap,
        )
    out_png = os.path.join(output_dir, f'{prefix}_dataset.png')
    print(f"  wrote {out_png}")
    return {
        'prefix': prefix,
        # 'single' where the repo has no CR-pass concept (bc1c158's convention)
        'drizzle_pass': stamp_paths.stamp_pass(sci_path) or 'single',
        'stretch': 'asinh' if asinh else 'default',
        'cmap': cmap,
        'pixel_scale_arcsec': round(pixel_scales, 6),
        'frac_masked': round(frac_masked, 6),
        # Which reduction the stamp came from, read from its own header rather than its
        # path -- the one tree holds both (stamp_paths.py). bcfill is the HST repo's
        # variant vocabulary, REDUCVAR the JWST repo's; both are recorded.
        'bcfill': bool(sci_hdr.get('BCFILL', False)),
        'variant': str(sci_hdr.get('REDUCVAR', 'standard')),
        'output': os.path.relpath(out_png, ws_path),
    }


def process(lens, filt, sample, stamp_dir, drizzle_pass, force,
            check_noise_map, asinh=True, cmap=DEFAULT_CMAP):
    """Resolve components, build the dataset, and write the subplot. Returns True on write,
    False on skip (missing component or already present without --force)."""
    prefix, resolved, missing = resolve_components(
        stamp_dir, drizzle_pass,
        psf_dir=stamp_paths.psf_stamp_dir(ws_path, sample, lens, filt))
    if prefix is None:
        print(f"{lens} {filt}: no stamp sci for --pass {drizzle_pass}, skipping")
        return False
    if missing:
        print(f"{lens} {filt} [{prefix}]: missing {missing} "
              f"(have {sorted(resolved) or 'nothing'}) -- cannot build dataset, skipping")
        return False

    output_dir = stamp_dir
    out_png = os.path.join(output_dir, f'{prefix}_dataset.png')
    if os.path.exists(out_png) and not force:
        print(f"{lens} {filt} [{prefix}]: {os.path.basename(out_png)} exists, "
              f"skipping (--force to redraw)")
        return False

    print(f"\n{lens} {filt} [{prefix}]")
    provenance = build_and_plot(lens, filt, sample, prefix, resolved, output_dir,
                                check_noise_map, asinh=asinh, cmap=cmap)
    info_json.update(SUBPLOTS_JSON, sample, lens, filt, provenance)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample', type=mast_target_names.sample_arg, default=None,
                   help='sample subdirectory of data/stamps/ (default: the sample --lens is in, '
                        f'else {mast_target_names.DEFAULT_SAMPLE})')
    p.add_argument('--lens', default=None,
                   help='restrict to one lens; default every lens with stamps in --sample')
    p.add_argument('--filt', default=None,
                   help='restrict to one filter; default every filter the lens has')
    p.add_argument('--pass', dest='drizzle_pass', choices=['auto', 'cr', 'nocrrej'],
                   default='auto',
                   help="which stamp pass to use, matching make_stamps.py's --pass: "
                        "'auto' (default) uses the band's science stamp (stamp<S>_*: the CR pass, "
                        "or the no-CR pass where none exists, F160W -- the JWST repo has a "
                        "single pass, so this changes nothing there); 'cr'/'nocrrej' ask for one pass")
    p.add_argument('--size', type=float, default=None,
                   help='stamp size in arcsec (default: each lens\'s modelling size, its stamp_size in '
                        'info/samples/lens_samples.json, else 12"). Only modelling-size stamps are '
                        'tracked, so another size is skipped unless --include-ignored')
    p.add_argument('--stretch', choices=['asinh', 'default'], default='asinh',
                   help="colour stretch for the linear panels (Data/Noise/S-N/over-sample): "
                        "'asinh' (default) matches the pipeline's own plots "
                        "(display_look.norm: PercentileInterval(99) + AsinhStretch); "
                        "'default' restores stock autolens linear scaling. "
                        "The dedicated log10 panels stay log10 either way")
    p.add_argument('--cmap', default=DEFAULT_CMAP,
                   help=f'matplotlib colormap for every panel (default {DEFAULT_CMAP}, matching '
                        f'the pipeline plots)')
    p.add_argument('--force', action='store_true', default=False,
                   help='redraw a subplot PNG that already exists (default: skip it)')
    p.add_argument('--include-ignored', action='store_true', default=False,
                   help='also draw subplots for gitignored (diagnostic / non-default-size) '
                        'stamp dirs')
    p.add_argument('--check-noise-map', action='store_true', default=False,
                   help="run al.Imaging's noise-map sanity check (off by default: this "
                        "pipeline's ERR/IVM noise maps are legitimate and can trip the "
                        "heuristic at low-coverage edges)")
    a = p.parse_args()
    mast_target_names.resolve_sample(p, a, default=mast_target_names.DEFAULT_SAMPLE)

    global STAMP_SIZE
    STAMP_SIZE = a.size
    root = stamp_paths.stamps_root(ws_path)
    targets = list(discover_targets(root, a.sample, a.lens, a.filt, a.include_ignored))
    if not targets:
        raise SystemExit(f"no stamps found under {root} for sample {a.sample} matching "
                         f"lens={a.lens!r} filt={a.filt!r}")

    print(f"{len(targets)} lens/filter stamp(s) to process")
    made = skipped = 0
    for lens, filt, stamp_dir in targets:
        if process(lens, filt, a.sample, stamp_dir, a.drizzle_pass,
                   a.force, a.check_noise_map, asinh=(a.stretch == 'asinh'), cmap=a.cmap):
            made += 1
        else:
            skipped += 1

    print(f"\nDone: {made} subplot(s) written, {skipped} skipped")


if __name__ == '__main__':
    main()
