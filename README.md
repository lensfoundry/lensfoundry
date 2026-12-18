# lensfoundry

The shared core of the lensfoundry strong-lens reduction repos: the GUI tools, PSF
tooling and data utilities that
[lensfoundry-hst](https://github.com/lensfoundry/lensfoundry-hst) and
[lensfoundry-jwst](https://github.com/lensfoundry/lensfoundry-jwst) both use, kept here
once. **How-to docs for the whole project live in
[lensfoundry/guide](https://github.com/lensfoundry/guide).**

The code is telescope-agnostic; each satellite supplies its own profile — the sample
registry, the stamp layout, the telescope policy — through `lensfoundry.profile`
(resolution order: an explicit `profile.use(...)` call, the `LENSFOUNDRY_PROFILE`
environment variable, or the current working directory's `scripts/` folder, which is the
normal case since every entry point runs from a satellite checkout).

**Orientation convention everywhere: North DOWN, East LEFT** (`display_look.ORIGIN`).

## Install

The package is not on PyPI; pin it as a git dependency:

```toml
dependencies = [
    "lensfoundry @ git+https://github.com/lensfoundry/lensfoundry@v1.0.0",
]
```

## Entry points

The GUI tools run as modules from a satellite checkout, e.g.

```bash
uv run python -m lensfoundry.make_masks --sample slacs
uv run python -m lensfoundry.make_positions --lens J0029-0055
uv run python -m lensfoundry.choose_best_band --sample cowls-mahler
uv run python -m lensfoundry.make_colour_index                 # colour-index maps, every multi-band lens
```

## Credit and licence

If you use this package, please credit the repository and **Samuel C. Lange (The Chinese
University of Hong Kong)**. MIT License (the data products of the satellite repos are
CC BY 4.0 — see their own records).

Parts of the GUI stack — the mask-drawing `Scribbler` and its display helpers in
`lensfoundry.gui` — were ported and modified from
[PyAutoLens](https://github.com/PyAutoLabs/PyAutoLens) (the `autogalaxy.gui` modules of
[PyAutoGalaxy](https://github.com/PyAutoLabs/PyAutoGalaxy), © James Nightingale,
Richard Hayes and contributors, MIT License; Nightingale et al. 2021, JOSS 6(58), 2825).
The positions JSON I/O reads and writes the autoconf serialization schema those projects
use.
