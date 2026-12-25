# Software changelog — lensfoundry (the shared core)

The philosophical changes per release, newest first — the design decisions and what they
mean for the satellites, not every line that changed. The git history and the GitHub
releases carry the detail; the release-process record lives in `AGENTS.md`.

## v1.3.0 (2026-12-25)

**One measured wing per camera and filter replaces the hybrid PSF kernels.** The library models
fade out about 6 px from the core. `lensfoundry.psf_wing` measures the missing starlight once, from
all bright stars of a camera and filter, and adds it to every injected kernel. It works on the
calibrated frames, because drizzle weights dim a bright star's core in a mosaic, and can add archive
exposures of standard stars where a filter has few stars of its own. The hybrids' wings
came from each field's own star stack and were mostly noise.

WFPC2 mosaics cannot show which sources are stars, and their cosmic-ray masks remove bright cores, so
there the satellite supplies a list of Gaia stars and its own error maps, measured on the frames.

Stars and models are measured through identical steps, on Gaia-certain stars where the satellite lists them.

**Stamps no longer hold NaN.** Where no exposure has data, `make_stamps` writes 0 in the image and 1e8 in the
noise map.

**v1.2.1 regression.** Its clip of negative kernel pixels turned negative star-stack noise into a
false positive halo. Star-built kernels made with v1.2.1 should be rebuilt; injected models were
not affected.

**Sky-only drizzle weights are supported.** For a mosaic marked `WHTMODEL='SKY'`, `make_stamps` adds the source noise back
into the noise map. Other mosaics are handled as before.

**JWST PSFs use the calibration files of their image.** The injection now pins CRDS to the context recorded for the science
mosaic; the newest context could align the injected frames differently and change the kernel by up to 2% of its peak.
A `CRDS_CONTEXT` set by the user still wins. The shipped JWST kernels do not change.

**Also:** stamp headers no longer hold local paths, a WFC3/UVIS focus-resolved model (needs satellite support in `psf_models`), star-check
twins that carry the wing, and tracking JSONs written atomically, so parallel runs can no longer
read a half-written file.

## v1.2.1 (2026-12-23)

**PSF kernels are centred to their sub-pixel phase.** Two independent centring defects,
both invisible to the per-kernel peak-pixel checks (those test integer pixels, and the
mis-centring was sub-pixel): (1) `make_psf.oversampled_to_kernel` rounded the ePSF core
to the nearest oversampled sample, leaving up to ±0.25 px/axis of sub-pixel phase in
model-tier kernels — the one broadened-fallback product (HST J1213+6708 f814W) sat
0.39 px off; the kernel now samples the oversampled grid at the exact core position by
cubic interpolation. (2) `make_psf_inject.inject_frame` rendered injected stars through
the frame-aware `world_to_pixel`, applying the FK5→ICRS transform (~25 mas ≈ 0.5 ACS px)
on ICRS-tagged frames while drizzlepac maps raw ra/dec — only the three mixed-RADESYS
bands in the HST sample were affected (J1143-0144 f814W, J0217-0513 f606W/f814W; the
science mosaics were always clean — injection chain only); stars now render at the raw
pixel position. Satellites: no action beyond the repin; the HST satellite rebuilt the
four affected kernels (all 303 HST kernels now ≤0.16 px).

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
