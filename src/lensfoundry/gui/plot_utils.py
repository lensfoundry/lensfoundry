"""Small colour-scale helpers for the lensfoundry GUIs, vendored from PyAuto.

`norm_from` is autoarray's `autoarray.plot.utils.norm_from` with the config
lookups inlined (the log10 floor is the same 1.0e-4 the autonerves default
carries); `_resolve_colormap` and `imshow_origin` take the repo's own look from
`lensfoundry.display_look` instead of a PyAuto config. Vendored 2026-12-19 when
the GUI stack was de-pyauto'd — ported and modified from PyAutoLens /
PyAutoGalaxy, © James Nightingale, Richard Hayes and contributors, MIT License
(Nightingale et al. 2021, JOSS 6(58), 2825); see the README's Credit section.
Behaviour is unchanged.
"""

import numpy as np

from lensfoundry import display_look

#: The floor autonerves' default `visualize/general.yaml` sets for log10 colour scales.
LOG10_MIN_VALUE = 1.0e-4


def imshow_origin() -> str:
    """The one imshow origin (`display_look.ORIGIN`): row 0 at the top."""
    return display_look.ORIGIN


def _resolve_colormap(colormap):
    """Resolve 'default' or None to the repo's one colormap (`display_look.CMAP`)."""
    if colormap in ("default", None):
        return display_look.CMAP
    return colormap


def norm_from(array, use_log10=False, vmin=None, vmax=None):
    """Build the matplotlib colour norm for *array* from flat arguments.

    The same behaviour autoarray's `plot.utils.norm_from` implements (the GUI
    colour scale the Scribbler / Clicker draw with), with the autonerves config
    reads replaced by the `LOG10_MIN_VALUE` constant above:

    * `use_log10=True` returns a `LogNorm` floored at `LOG10_MIN_VALUE`; a
      degenerate range is widened so matplotlib never sees `vmax <= vmin`.
    * explicit `vmin` / `vmax` return a plain `Normalize`.
    * both `None` and linear: `None`, so matplotlib applies its own default.

    Parameters
    ----------
    array
        The values being coloured. Only read when *use_log10* is True and no
        finite *vmax* is given.
    """
    if use_log10:
        log10_min = LOG10_MIN_VALUE

        vmin_log = vmin if (vmin is not None and np.isfinite(vmin)) else log10_min

        if vmax is not None and np.isfinite(vmax):
            vmax_log = vmax
        elif array is None:
            vmax_log = np.nan
        else:
            with np.errstate(all="ignore"):
                vmax_log = np.nanmax(np.clip(array, log10_min, None))

        if not np.isfinite(vmax_log) or vmax_log <= vmin_log:
            vmax_log = vmin_log * 10.0

        from matplotlib.colors import LogNorm

        return LogNorm(vmin=vmin_log, vmax=vmax_log)

    if vmin is not None or vmax is not None:
        from matplotlib.colors import Normalize

        return Normalize(vmin=vmin, vmax=vmax)

    return None
