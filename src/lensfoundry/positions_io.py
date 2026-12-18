"""
Read and write `{prefix}_positions.json` files that hold one OR MORE position sets.

A position set is the lensed images of ONE source (or one source plane): the multiple images
a positions likelihood asks a mass model to map back to one point. Most lenses have one. A
double source plane, or two distinct sources behind the same deflector, needs one set each,
because their images trace back to DIFFERENT source-plane points (2026-11-01).
make_positions.py marks them with the number keys: 1 = source 1 (the default),
2 = source 2, and so on.

THE FORMAT IS BACKWARD COMPATIBLE BY CONSTRUCTION. It is autoconf's JSON schema (the
modelling side reads these files with PyAutoLens's `al.from_json`, and older files were
written with `al.output_to_json`):
  * one set is written EXACTLY as before: a single `Grid2DIrregular` instance, so every
    existing file is a valid one-set file and every existing reader still reads a one-set
    file the same way;
  * two or more sets are written as autoconf's native list type (`{"type": "list", "values":
    [Grid2DIrregular, ...]}`), which `al.from_json` turns back into a Python list.
`read_sets` always returns a list of sets, so a reader never has to care which one it got.
A deliberately empty file (no images marked, e.g. counter-images below the noise) stays a
single empty Grid2DIrregular: one set with no positions.

Vendored 2026-12-19 (the de-pyauto of the GUI stack): the reader/writer are now local,
serialising the identical schema byte-for-byte (json.dump(indent=4), no trailing newline),
so the modelling side's `al.from_json` is unaffected. The same helpers are proposed
upstream next to `al.Clicker` (PyAutoGalaxy `feature/clicker-position-sets`).
"""
import json
import os

import numpy as np

#: The autoconf class path every positions grid is written under. The modelling side
#: resolves it to autoarray's Grid2DIrregular; it is part of the file format, not an import.
_GRID_CLASS_PATH = "autoarray.structures.grids.irregular_2d.Grid2DIrregular"


def _grid_dict(values):
    """One position set as an autoconf `instance` dict (a (n, 2) float64 ndarray)."""
    values = np.asarray(list(values), dtype=float).reshape(-1, 2)
    return {"type": "instance",
            "class_path": _GRID_CLASS_PATH,
            "arguments": {"values": {"type": "ndarray",
                                     "array": values.tolist(),
                                     "dtype": "float64"}}}


def _read_grid(obj):
    """One autoconf `instance` dict back to a list of (y, x) float pairs."""
    if obj.get("type") != "instance" or _GRID_CLASS_PATH not in obj.get("class_path", ""):
        raise ValueError(f"not a positions grid: {obj.get('type')}/{obj.get('class_path')}")
    values = np.asarray(obj["arguments"]["values"]["array"], dtype=float).reshape(-1, 2)
    return [(float(y), float(x)) for (y, x) in values]


def read_sets(path):
    """[[(y, x), ...], ...] arcsec, one inner list per position set, in file order."""
    with open(path) as f:
        obj = json.load(f)
    grids = obj["values"] if obj.get("type") == "list" else [obj]
    return [_read_grid(g) for g in grids]


def write_sets(sets, path):
    """Write position sets; one set is written in the original single-grid format."""
    # A (n, 2) float array, (0, 2) when empty: an empty Python list would serialise as
    # autoconf's "list" type rather than the "ndarray" every existing empty file holds.
    grids = [_grid_dict(s) for s in sets] or [_grid_dict(np.zeros((0, 2)))]
    obj = grids[0] if len(grids) == 1 else {"type": "list", "values": grids}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def flatten(sets):
    """Every position of every set, in order (for displays that do not care which set)."""
    return [p for s in sets for p in s]
