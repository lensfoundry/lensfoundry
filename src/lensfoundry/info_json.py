#!/usr/bin/env python
"""
Sample-nested tracking-JSON helpers shared by the drizzle/reduce and PSF scripts.

Every tracking JSON in info/ (lens_products.json, lens_exptime.json,
lens_instrument.json, lens_psf.json, lens_psf_injected.json, psf_stars.json) is nested
{sample: {lens: {key: value}}}, mirroring both info/samples/lens_samples.json's own
top-level-by-sample layout and the data/<tree>/<sample>/.../<lens>/<filt>/ directories (the
band_mode and category levels in between are not in the JSON keys: a reclassification moves
directories, not records). Before this module, the tracking JSONs were flat {lens: {...}} with
no sample namespace -- harmless only because no lens name has ever collided across samples;
nesting by sample removes that latent trap and lets a JSON diff show which sample changed.

**Where each file lives (2026-10-26).** info/ is split by who writes a file, and `path()`
below is the one place that knows which subfolder:

    samples/      lens_samples.json                         the sample definition
    coords/       lens_coords.py + one *_coords.py per sample (HST repo only)
    catalogues/   lens_einstein_radii.json                  literature values per lens (HST repo)
    overrides/    hand-edited per-lens settings the scripts consult
    provenance/   records the pipeline writes as it runs

Merged 2026-11-28 across the HST and JWST repos (the file is identical in both): INFO_LAYOUT
is the union of both repos' file sets -- a name mapped here but never written in a repo costs
nothing -- and update() holds an exclusive lock (the JWST repo's fix: parallel 4-band batches
were dropping each other's records).
"""
import json
import os

INFO_LAYOUT = {
    'samples': ('lens_samples.json',),
    'catalogues': ('lens_einstein_radii.json',),
    'overrides': ('lens_cr_params.json', 'psf_stars.json', 'noise_corr_factors.json',
                  'wfpc2_alignment.json', 'lens_crfill.json', 'psf_model_calibration.json'),
    'provenance': ('lens_products.json', 'lens_instrument.json', 'lens_exptime.json',
                   'lens_stamp_qc.json', 'lens_masks.json', 'lens_arc_masks.json',
                   'lens_positions.json', 'lens_psf.json', 'lens_psf_injected.json',
                   'lens_psf_pooled.json', 'lens_psf_starcheck.json',
                   'lens_field_ties.json', 'lens_dataset_subplots.json',
                   'lens_primary_band.json', 'lens_downloads.json', 'lens_exports.json',
                   'lens_extra_galaxies.json'),
}
_SUBFOLDER = {name: sub for sub, names in INFO_LAYOUT.items() for name in names}


def path(ws_path, name):
    """Absolute path of info file `name` (e.g. 'lens_psf.json') in its subfolder.
    Size variants of the stamp-QC record ('lens_stamp_qc_20arcsec.json') go with it."""
    sub = _SUBFOLDER.get(name) or ('provenance' if name.startswith('lens_stamp_qc') else None)
    if sub is None:
        raise KeyError(f'{name} is not a known info/ file (see info_json.INFO_LAYOUT)')
    return os.path.join(ws_path, 'info', sub, name)


def load(path):
    """Whole tracking JSON, or {} if it doesn't exist yet."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _write(path, data):
    """Write `data` beside `path`, then swap it in: load() takes no lock, so a parallel run
    must never see a half-written file."""
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=4)
    os.replace(tmp, path)


def update(path, sample, lens, key, value):
    """Merge {sample: {lens: {key: value}}} into `path`, sorted at every level. Holds an
    exclusive lock on `path`.lock for the read-modify-write, so parallel runs (4 bands at a
    time, as the COWLS batches do) cannot drop each other's records."""
    import fcntl
    with open(path + '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = load(path)
        sample_data = data.setdefault(sample, {})
        lens_entry = sample_data.setdefault(lens, {})
        lens_entry[key] = value
        sample_data[lens] = dict(sorted(lens_entry.items()))
        data[sample] = dict(sorted(sample_data.items()))
        _write(path, dict(sorted(data.items())))


def prune_lens_keys(path, sample, lens, keep):
    """Drop every key of {sample: {lens: ...}} except `keep`, rewriting the file.

    For records of which there is exactly ONE per lens -- e.g. lens_positions.json, where
    the key is the MARKED band: a re-mark on a different band (the 2026-11 GUI marks on the
    primary band, not necessarily the band the old record was keyed under) would otherwise
    leave the old record in place, describing a product the broadcast just overwrote.
    Returns the list of dropped keys."""
    data = load(path)
    lens_entry = data.get(sample, {}).get(lens, {})
    dropped = [k for k in lens_entry if k != keep]
    if not dropped:
        return []
    for k in dropped:
        del lens_entry[k]
    _write(path, data)
    return dropped


def band_owner_conflict(path, sample, lens, key, instrument_prefix):
    """The instrument recorded for this lens's band in `path` (lens_instrument.json) if it is
    a DIFFERENT instrument from `instrument_prefix`, else None.

    The pipeline keys products by filter alone (data/<tree>/<sample>/.../<lens>/<filt>/, and
    every tracking JSON), so one filter can hold one instrument's product per lens. On
    2026-10-04 the UVIS runner, looping F814W over SL2S, found J0959+0206's ACS F814W FLCs in
    that band's calibrated dir, took them as its own download and replaced the ACS product,
    and its F606W "no data" exit nulled the WFPC2 F606W records. The drizzle scripts call
    this first and leave a band owned by another instrument untouched."""
    owner = entry(path, sample, lens, key)
    if owner and not str(owner).startswith(instrument_prefix):
        return owner
    return None


def entry(path, sample, lens, key, default=None):
    """Read {sample: {lens: {key: ...}}} from `path`, or `default` if any level
    is absent. The read-only counterpart to update(); used for per-lens override
    JSONs (e.g. info/overrides/lens_cr_params.json) that a script consults but never writes."""
    return load(path).get(sample, {}).get(lens, {}).get(key, default)
