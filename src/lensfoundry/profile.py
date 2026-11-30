"""The lensfoundry profile seam: how core modules reach per-repo content.

Core code is telescope-agnostic; what differs between the satellites — the sample registry
(`mast_target_names` in lensfoundry-hst, `lens_samples` in lensfoundry-jwst), the stamp
layout (`stamp_paths`), the repo root and telescope policy — is supplied by the satellite
at runtime. Core modules use this module in place of those imports:

    from lensfoundry import profile as mast_target_names   # then mast_target_names.<fn>
    from lensfoundry.profile import stamp_paths            # then stamp_paths.<fn>
    ws_path = profile.ws_path

Resolution order, first hit wins:

1. an explicit `profile.use(...)` call (analysis code, tests),
2. the `LENSFOUNDRY_PROFILE` environment variable ('hst', 'jwst', or a module name),
3. the current working directory: `<cwd>/scripts/lens_samples.py` marks the JWST
   satellite, `<cwd>/scripts/mast_target_names.py` the HST one — the normal case, since
   every entry point runs from a satellite checkout.

Anything unresolved raises a loud RuntimeError naming all three mechanisms; nothing fails
silently on an import-order mistake.
"""
import importlib
import os
import sys

_REPO_KEYS = {'jwst': 'lens_samples', 'hst': 'mast_target_names'}

_samples_module = None
_stamp_paths_module = None
_psf_models_module = None
_ws_path = None


def use(samples_module, ws_path=None):
    """Register the satellite's profile explicitly: its sample-registry module (name or
    module object — 'mast_target_names' / 'lens_samples', or the shorthands 'hst' /
    'jwst') and optionally the repo root (default: the parent of the module's scripts/
    directory)."""
    global _samples_module, _stamp_paths_module, _psf_models_module, _ws_path
    name = _REPO_KEYS.get(samples_module, samples_module) if isinstance(samples_module, str) \
        else samples_module
    module = importlib.import_module(name) if isinstance(name, str) else name
    _samples_module = module
    scripts_dir = os.path.dirname(os.path.abspath(module.__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    _stamp_paths_module = importlib.import_module('stamp_paths')
    _psf_models_module = importlib.import_module('psf_models')
    _ws_path = ws_path or os.path.dirname(scripts_dir)


def _autodetect():
    env = os.environ.get('LENSFOUNDRY_PROFILE')
    if env:
        use(env)
        return
    cwd = os.getcwd()
    for key, module_name in _REPO_KEYS.items():
        scripts_dir = os.path.join(cwd, 'scripts')
        if os.path.isfile(os.path.join(scripts_dir, f'{module_name}.py')):
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            use(module_name, ws_path=cwd)
            return
    raise RuntimeError(
        'lensfoundry profile not configured. Either call lensfoundry.profile.use() '
        "first, set LENSFOUNDRY_PROFILE ('hst' / 'jwst' / a module name), or run from a "
        'satellite checkout (no scripts/lens_samples.py or scripts/mast_target_names.py '
        f'found under {cwd}).')


def _samples():
    if _samples_module is None:
        _autodetect()
    return _samples_module


def __getattr__(name):
    """Delegate sample-registry attributes (samples, lenses, entry, theta_e, redshifts,
    resolve_sample, ...) to the satellite's profile module; 'stamp_paths', 'psf_models'
    (the satellite's model-PSF tier) and 'ws_path' resolve through the same seam."""
    if name == 'stamp_paths':
        _samples()
        return _stamp_paths_module
    if name == 'psf_models':
        _samples()
        return _psf_models_module
    if name == 'ws_path':
        _samples()
        return _ws_path
    if name in ('use', '_autodetect', '_samples'):
        raise AttributeError(name)
    return getattr(_samples(), name)
