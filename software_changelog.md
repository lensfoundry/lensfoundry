# Software changelog — lensfoundry (the shared core)

The philosophical changes per release, newest first — the design decisions and what they
mean for the satellites, not every line that changed. The git history and the GitHub
releases carry the detail; the release-process record lives in `AGENTS.md`.

## v1.2.0 (2026-12-22)

**Native-scale production support.** The moiré investigation on the HST side concluded
that resampling an undersampled detector onto an oversampled output grid imprints a
checkerboard that can steer a pixelized source fit on a steep core — so the injected-PSF
re-drizzles move to the detectors' native pixel scales (WFPC2 0.0996″, WFC3/IR
0.1283″/px, square kernel, pixfrac 1.0), with the PSF star-selection gates rescaled to
each band's actual drizzle scale.

**The noise model grows a shape.** `make_noise_acf` makes the blank-sky
noise-correlation kernel a stamp product — the shape companion to the scalar noise
correction, for fits that model the correlated drizzle noise; its headers spell out how
to combine it with the noise map so the correlation is not counted twice.

**Grid provenance on the hand-made products.** Masks now carry the science stamp's WCS
and positions records carry a per-band grid record: a re-cut can keep the stamp centre
while moving the grid under pixel-pinned masks, and a consumer checking only array
shapes could not see it.

**The GUI stack is vendored (`lensfoundry.gui`, autolens dependency dropped).** The
mask and positions GUIs are hand-work tools of these repos; every improvement (erase-wins
overlap strokes, the Scribbler's display helpers) had been waiting on an upstream
release cycle. Mask outlines become thin vector contours rather than burned pixel rings
— at the native pixel scales a burned ring covers real signal.

## v1.1.0 (2026-12-07)

**The colour-index map becomes a product** (`make_colour_index`): the PSF-matched
bluest/reddest ratio over the deflector, shipped in the satellites' release archives
rather than git.

## v1.0.1 (2026-12-06)

Lazy-import fixes missed by the split — two crashes, and two swallowed import failures
that had silently degraded both PSF routes in the satellites.

## v1.0.0 (2026-12-01)

**The core split.** The shared GUI, PSF and data tooling of the two satellites is
extracted into this package behind the profile seam (`lensfoundry.profile`): one home
for the mask/positions/best-band GUIs, the PSF machinery and the stamp tools, with the
telescope policy declared per satellite. The satellites pin the package as a git
dependency and import it as `lensfoundry.*`.
