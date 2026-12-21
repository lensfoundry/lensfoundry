"""
The 3x3 dataset QC figure, in plain matplotlib.

Written 2026-12-19 for the de-pyauto of the GUI stack; replaces
`aplt.subplot_imaging_dataset` (autolens + autoarray's `plot_array`). The panel
recipe reproduces the released autolens/autonerves look exactly, so the new
PNGs read identically to every existing `{prefix}_dataset.png`:

* 3x3 grid, figsize (18, 18): Data, Data (log10), Noise-Map, Point Spread
  Function, PSF (log10), Signal-To-Noise Map, Over Sample Size (Light
  Profiles), Over Sample Size (Pixelization); the ninth panel is off.
* Linear panels use the repo's one look (`display_look.norm`:
  PercentileInterval(99) + AsinhStretch(0.1)); the two log10 panels use a
  `LogNorm` floored at 1.0e-4 with 10 log-spaced value-labelled contours.
* Masked pixels are zeroed (they render at the norm floor) and the mask's
  outer kept-pixel ring is dotted black (s=1) on every stamp panel.
* Arcsec axes: limits at the array half-width, three inward ticks (factor
  0.75) rounded to 2 significant figures, ``4.5"``-style labels, tick
  labelsize 22, y labels rotated 90.
* Colorbars: fraction 0.047, pad 0.01, labelsize 16, rotation 90, three ticks
  (min / geometric-or-linear mid / max), the unit string on the middle label
  (``e- s-1`` on the Data / Noise panels, blank elsewhere).
* Titles fontsize 20; `tight_layout()` before saving.

The over-sample panels reproduce autoarray's default over-sample grids: the
factor 4 on every kept pixel, 0 where masked.
"""

import numpy as np

from lensfoundry import display_look
from lensfoundry.gui.display_util import mask_boundary

#: The look parameters, inherited from the autonerves defaults the released
#: renderer read from its config (see the module docstring).
CB_FRACTION = 0.047
CB_PAD = 0.01
CB_LABELSIZE = 16
CB_UNIT_FLUX = r"$\,\,\mathrm{e^{-}}\,\mathrm{s^{-1}}$"
TITLE_FONTSIZE = 20
TICK_FONTSIZE = 22
LOG10_MIN = 1.0e-4
N_CONTOURS = 10
OVER_SAMPLE_SIZE = 4.0
FIGSIZE = (18, 18)

#: Unicode superscripts for the compact ×10ⁿ colour-bar notation.
_SUPERSCRIPT_DIGITS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _zoom_around_mask(array, mask, buffer=1):
    """Crop *array* and *mask* to the mask's unmasked bounding box plus *buffer*
    pixels (zero-padded where the window leaves the frame), as autoarray's
    `Zoom2D(buffer=1)` does -- the `zoom_around_mask` behaviour the old
    renderer's config had on. Returns (zoomed_array, zoomed_mask, window),
    where window is the (r0, c0) index of the zoomed array's first pixel in the
    original frame, or (array, mask, (0, 0)) when nothing is masked.
    """
    kept = ~np.asarray(mask, dtype=bool)
    if kept.all():
        return array, mask, (0, 0)
    rows = np.nonzero(kept.any(axis=1))[0]
    cols = np.nonzero(kept.any(axis=0))[0]
    y0, y1 = rows[0] - buffer, rows[-1] + 1 + buffer
    x0, x1 = cols[0] - buffer, cols[-1] + 1 + buffer

    def extract(a):
        a = np.asarray(a)
        out = np.zeros((y1 - y0, x1 - x0), dtype=a.dtype)
        sy0, sy1 = max(y0, 0), min(y1, a.shape[0])
        sx0, sx1 = max(x0, 0), min(x1, a.shape[1])
        out[sy0 - y0:sy0 - y0 + (sy1 - sy0), sx0 - x0:sx0 - x0 + (sx1 - sx0)] = (
            a[sy0:sy1, sx0:sx1])
        return out

    z_array = extract(array)
    z_mask = extract(np.asarray(mask, dtype=bool)).astype(bool)
    return z_array, z_mask, (y0, x0)


def _window_extent(full_shape, window, win_shape, pixel_scales):
    """The (xmin, xmax, ymin, ymax) arcsec extent of a window cut from a centred
    frame (row 0 at the top, +y up -- the stamps' convention)."""
    ny, nx = full_shape
    (r0, c0), (h, w) = window, win_shape
    x_left = (c0 - (nx - 1) / 2.0 - 0.5) * pixel_scales
    x_right = x_left + w * pixel_scales
    y_top = ((ny - 1) / 2.0 - r0 + 0.5) * pixel_scales
    y_bottom = y_top - h * pixel_scales
    return (x_left, x_right, y_bottom, y_top)


def _inward_ticks(lo, hi, factor=0.75, n=3):
    """*n* tick positions pulled inward from the extent edges by *factor*."""
    centre = (lo + hi) / 2.0
    return np.linspace(centre + (lo - centre) * factor,
                       centre + (hi - centre) * factor, n)


def _round_ticks(values, sig=2):
    """Round tick positions to *sig* significant figures (noise -> 0)."""
    values = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        nonzero = np.where(values != 0, np.abs(values), 1.0)
        mags = np.where(values != 0, 10 ** (sig - 1 - np.floor(np.log10(nonzero))), 1.0)
    rounded = np.round(values * mags) / mags
    scale = float(np.max(np.abs(rounded))) if len(rounded) > 0 else 1.0
    if scale > 0:
        rounded[np.abs(rounded) < scale * 1e-10] = 0.0
    return rounded


def _arcsec_labels(ticks):
    """``['-4.5"', '0.0"', '4.5"']``; a mixed set keeps integers at one decimal."""
    labels = [f"{v:g}" for v in ticks]
    if any("." in label for label in labels):
        labels = [label if "." in label else f"{float(v):.1f}"
                  for label, v in zip(labels, ticks)]
    return [f'{label}"' for label in labels]


def _apply_extent(ax, extent):
    """Axis limits at the extent, with the inward, rounded, arcsec-labelled ticks."""
    xmin, xmax, ymin, ymax = extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    xticks = _round_ticks(_inward_ticks(xmin, xmax))
    yticks = _round_ticks(_inward_ticks(ymin, ymax))
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels(_arcsec_labels(xticks))
    ax.set_yticklabels(_arcsec_labels(yticks))
    for label in ax.get_yticklabels():
        label.set_verticalalignment("center")


def _to_scientific(v):
    """Unicode scientific notation (``4.3×10⁴``), or None below the g-format threshold."""
    s = f"{v:.2g}"
    if "e" not in s:
        return None
    mantissa, exp = s.split("e")
    sign = "-" if exp.startswith("-") else ""
    exp_num = exp.lstrip("+-").lstrip("0") or "0"
    return f"{mantissa}×10{f'{sign}{exp_num}'.translate(_SUPERSCRIPT_DIGITS)}"


def _fmt_tick(v):
    """One colour-bar tick value: compact ×10ⁿ outside [0.001, 10000), else ``:.2f``."""
    abs_v = abs(v)
    if abs_v != 0 and (abs_v >= 10000 or abs_v < 0.001):
        sci = _to_scientific(v)
        return sci if sci is not None else f"{v:.2g}"
    return f"{v:.2f}"


def _apply_colorbar(im, ax, cb_unit):
    """Three-tick vertical colour bar (min / mid / max), unit on the middle label."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    norm = im.norm
    lo, hi = float(norm.vmin), float(norm.vmax)
    mid = (10 ** ((np.log10(lo) + np.log10(hi)) / 2.0)
           if isinstance(norm, LogNorm) else (lo + hi) / 2.0)
    tick_values = [lo, mid, hi]

    labels = [_fmt_tick(v) for v in tick_values]
    if any("×10" in lbl for lbl in labels):
        for i, (lbl, v) in enumerate(zip(labels, tick_values)):
            if "×10" not in lbl:
                labels[i] = "0" if v == 0 else (_to_scientific(v) or lbl)
    labels[1] = f"{labels[1]}{cb_unit}"

    cb = plt.colorbar(im, ax=ax, fraction=CB_FRACTION, pad=CB_PAD, ticks=tick_values)
    cb.ax.set_yticklabels(labels, va="center", fontsize=CB_LABELSIZE)
    cb.ax.tick_params(axis="y", labelsize=CB_LABELSIZE, labelrotation=90)
    cb.ax.yaxis.set_tick_params(labelsize=CB_LABELSIZE, labelrotation=90)


def _log_norm(array):
    """The LogNorm for a log10 panel: floored at LOG10_MIN, vmax at the clipped max."""
    from matplotlib.colors import LogNorm

    with np.errstate(all="ignore"):
        vmax = float(np.nanmax(np.clip(array, LOG10_MIN, None)))
    if not np.isfinite(vmax) or vmax <= LOG10_MIN:
        vmax = LOG10_MIN * 10.0
    return LogNorm(vmin=LOG10_MIN, vmax=vmax)


def _log_contours(ax, array, extent):
    """The value-labelled log-spaced contours of a log10 panel (black, alpha 0.5)."""
    positive = array[array > 0]
    if positive.size == 0:
        return
    min_value = max(float(np.nanmin(positive)), LOG10_MIN)
    levels = np.logspace(np.log10(min_value), np.log10(float(np.nanmax(array))),
                         N_CONTOURS)
    ny, nx = array.shape[:2]
    xs = np.linspace(extent[0], extent[1], nx)
    ys = np.linspace(extent[3], extent[2], ny)  # origin 'upper': row 0 at ymax
    X, Y = np.meshgrid(xs, ys)
    try:
        cs = ax.contour(X, Y, array, levels=levels, colors="k", alpha=0.5)
        cs.clabel(levels=levels, inline=True, fontsize=10, fmt="%.2g")
    except (ValueError, IndexError):
        pass


def _mask_edge_dots(ax, mask, extent, pixel_scales):
    """Black s=1 dots on the kept-pixel ring just outside the mask, in arcsec coords."""
    edge = mask_boundary(~np.asarray(mask, dtype=bool))  # kept pixels touching the mask
    if not edge.any():
        return
    rows, cols = np.nonzero(edge)
    ys = extent[3] - (rows + 0.5) * pixel_scales
    xs = extent[0] + (cols + 0.5) * pixel_scales
    ax.scatter(xs, ys, s=1, c="k")


def _panel(ax, array, title, pixel_scales, colormap, cb_unit, extent,
           use_log10=False, asinh=True, mask=None):
    """Draw one panel of the 3x3 figure (see the module docstring for the recipe)."""
    array = np.asarray(array, dtype=float)
    if use_log10:
        norm = _log_norm(array)
    elif asinh:
        norm = display_look.norm(array)
    else:
        norm = None
    im = ax.imshow(array, cmap=colormap, norm=norm, extent=extent,
                   aspect="auto", origin=display_look.ORIGIN)
    ax.set_aspect(1.0, adjustable="box")
    _apply_colorbar(im, ax, cb_unit=cb_unit)
    if use_log10:
        _log_contours(ax, array, extent)
    if mask is not None:
        _mask_edge_dots(ax, mask, extent, pixel_scales)
    ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.tick_params(axis="x", labelsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE, labelrotation=90)
    _apply_extent(ax, extent)


def subplot_dataset(data, noise, psf_kernel, mask, pixel_scales,
                    output_path, output_filename, colormap=None, asinh=True,
                    output_format="png"):
    """Write the 3x3 dataset QC figure to `<output_path>/<output_filename>.png`.

    Parameters
    ----------
    data, noise
        The 2D signal and noise arrays (the stamp sci / noise).
    psf_kernel
        The 2D PSF kernel (trimmed; its own smaller shape sets its extent).
    mask
        Boolean contaminant mask of the data's shape (True = excluded).
    pixel_scales
        The stamp's arcsec/pixel; the PSF shares it.
    asinh
        The repo look on the linear panels (default). ``False`` restores the
        plain linear scale (the old tool's ``--stretch default``).
    """
    import matplotlib.pyplot as plt

    colormap = colormap or display_look.CMAP
    data = np.asarray(data, dtype=float)
    noise = np.asarray(noise, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    frame_shape = data.shape
    # The mask is applied and the arrays zoomed around the unmasked bbox with a
    # 1-px zero-padded buffer, exactly as the old renderer (its config's
    # zoom_around_mask) did. One window for every stamp panel.
    data_m, z_mask, window = _zoom_around_mask(np.where(mask, 0.0, data), mask)
    noise_m, _, _ = _zoom_around_mask(np.where(mask, 0.0, noise), mask)
    snr_full = np.zeros_like(data)
    good = (~mask) & np.isfinite(noise) & (noise > 0)
    # Negative S/N is clipped to zero (the autolens convention: an S/N map shows the
    # significance of positive signal), and masked pixels are zero.
    snr_full[good] = np.clip(data[good] / noise[good], 0.0, None)
    snr, _, _ = _zoom_around_mask(snr_full, mask)
    over_sample, _, _ = _zoom_around_mask(np.where(mask, 0.0, OVER_SAMPLE_SIZE), mask)
    extent = _window_extent(frame_shape, window, data_m.shape, pixel_scales)
    psf_extent = _window_extent(psf_kernel.shape, (0, 0), psf_kernel.shape,
                                pixel_scales)

    fig, axes = plt.subplots(3, 3, figsize=FIGSIZE)
    axes = axes.flatten()

    _panel(axes[0], data_m, "Data", pixel_scales, colormap, CB_UNIT_FLUX, extent,
           asinh=asinh, mask=z_mask)
    _panel(axes[1], data_m, "Data (log10)", pixel_scales, colormap, CB_UNIT_FLUX,
           extent, use_log10=True, mask=z_mask)
    _panel(axes[2], noise_m, "Noise-Map", pixel_scales, colormap, CB_UNIT_FLUX,
           extent, asinh=asinh, mask=z_mask)
    _panel(axes[3], psf_kernel, "Point Spread Function", pixel_scales, colormap, "",
           psf_extent, asinh=asinh)
    _panel(axes[4], psf_kernel, "PSF (log10)", pixel_scales, colormap, "",
           psf_extent, use_log10=True)
    _panel(axes[5], snr, "Signal-To-Noise Map", pixel_scales, colormap, "",
           extent, asinh=asinh, mask=z_mask)
    _panel(axes[6], over_sample, "Over Sample Size (Light Profiles)",
           pixel_scales, colormap, "", extent, asinh=asinh, mask=z_mask)
    _panel(axes[7], over_sample, "Over Sample Size (Pixelization)",
           pixel_scales, colormap, "", extent, asinh=asinh, mask=z_mask)
    axes[8].axis("off")

    plt.tight_layout()
    fig.savefig(f"{output_path}/{output_filename}.{output_format}")
    plt.close(fig)
