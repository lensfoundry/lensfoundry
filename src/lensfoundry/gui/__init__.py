"""
The lensfoundry GUI stack: the mask-drawing `Scribbler` and its display helpers.

Vendored 2026-12-19 (the de-pyauto of the GUI stack): everything here was
lifted from PyAutoGalaxy's `autogalaxy.gui` and adapted onto plain numpy arrays
and the repo's own look (`lensfoundry.display_look`). The positions GUI is not
here -- it has always been lensfoundry's own code in `make_positions.py`.
"""

from lensfoundry.gui.scribbler import Scribbler
from lensfoundry.gui.dataset_subplot import subplot_dataset
from lensfoundry.gui.display_util import (
    arcsinh_stretch,
    composite_panels,
    fold_panels,
    mask_boundary,
    mask_regridded_from,
    radial_median_subtract,
)
