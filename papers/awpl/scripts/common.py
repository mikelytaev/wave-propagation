"""Shared helpers of the scripts that make the figures and the tables of the AWPL letter.

Run the scripts from the repository root with the project environment, e.g.::

    .venv/bin/python papers/awpl/scripts/fig2_slope_fields.py

Terrain profiles are stored in ``scripts/data``; large raw results go to
``scripts/cache`` (both folders are created on demand).
"""
import math as fm
import os
import sys
import time
from copy import deepcopy

HERE = os.path.dirname(os.path.abspath(__file__))
AWPL = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(AWPL, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np  # noqa: E402

FIGS = os.path.join(AWPL, 'figs')
DATA = os.path.join(HERE, 'data')
CACHE = os.path.join(HERE, 'cache')
C0 = 3e8

# complex relative permittivities at 300 MHz (ITU-R P.527-type ground classes)
GROUNDS = {'wet': 25 + 1.2j, 'dry': 4 + 0.006j, 'sea': 70 + 300j}


def ensure_dirs():
    for d in (FIGS, DATA, CACHE):
        os.makedirs(d, exist_ok=True)


def k_of(freq_hz):
    return 2 * np.pi * freq_hz / C0


# --------------------------------------------------------------------------- data
def despike(grid, half=3, jump=300.0):
    """Elevation grid without the isolated cells that stick out of the tile set (single
    cells thousands of metres high, also over the sea): a cell more than ``jump`` above
    the median of its ``(2 half + 1)``-cell square is replaced by that median."""
    from scipy.ndimage import median_filter
    out = np.array(grid, dtype=float)
    for _ in range(3):
        med = median_filter(out, size=2 * half + 1, mode='nearest')
        bad = out - med > jump
        out[bad] = med[bad]
    return out


def profile(name, p1=None, p2=None, n_points=1500, resolution=0.0005):
    """Great-circle terrain profile ``x`` (m) and ``h`` (m ASL) of a path.

    Stored in ``scripts/data/profile_<name>.npz``.  When the file is missing, the
    elevation is sampled from SRTM-type tiles with the environment module of the
    package (``p1``/``p2`` = (lat, lon) of the end points), as
    ``get_troposphere_model`` does, after :func:`despike`.
    """
    ensure_dirs()
    path = os.path.join(DATA, f'profile_{name}.npz')
    if os.path.exists(path):
        with np.load(path) as d:
            return d['x'], d['h']
    if p1 is None or p2 is None:
        raise FileNotFoundError(f'{path} not found and no end points given')
    from pywaveprop.environment.models import GeoTerrain
    from pywaveprop.environment.terrain import ElevationTileCache
    bbox = (min(p1[1], p2[1]) - 0.01, min(p1[0], p2[0]) - 0.01, max(p1[1], p2[1]) + 0.01, max(p1[0], p2[0]) + 0.01)
    tiles = ElevationTileCache(resolution=resolution).load(bbox)
    terrain = GeoTerrain(lons=np.asarray(tiles.lons), lats=np.asarray(tiles.lats),
                         grid=despike(np.maximum(np.asarray(tiles.grid, dtype=float), 0.0)))
    x, h = terrain.profile(p1[1], p1[0], p2[1], p2[0], n_points=n_points)
    x, h = np.asarray(x, float), np.asarray(h, float)
    np.savez_compressed(path, x=x, h=h, p1=p1, p2=p2)
    return x, h


# ----------------------------------------------------------------------- exact fields
def csp(x, z, xs, zs, ang, k, b):
    """Complex-source-point beam: exact solution of the Helmholtz equation."""
    r = np.sqrt((x - xs - 1j * b * np.cos(ang)) ** 2 + (z - zs - 1j * b * np.sin(ang)) ** 2)
    from scipy.special import hankel1
    return 0.25j * hankel1(0, k * r)


def pec_slope_exact(k, slope_deg, inc_deg, xs, zs, b=100.0):
    """Total field of a CSP beam reflected by a perfectly conducting plane slope:
    the beam plus its mirror image in the slope line (exact, Dirichlet).  The beam
    leaves the waist ``(xs, zs)`` at the elevation ``inc_deg`` < 0."""
    th = np.radians(slope_deg)
    s = np.tan(th)
    n = np.array([-s, 1.0]) / np.hypot(s, 1.0)
    refl = np.eye(2) - 2 * np.outer(n, n)
    ri = refl @ np.array([xs, zs])
    ei = refl @ np.array([np.cos(np.radians(inc_deg)), np.sin(np.radians(inc_deg))])
    ang_i = np.arctan2(ei[1], ei[0])

    def raw(x, z):
        return csp(x, z, xs, zs, np.radians(inc_deg), k, b) - csp(x, z, ri[0], ri[1], ang_i, k, b)

    nm = np.abs(raw(np.array([0.0]), np.array([zs])))[0]

    def exact(x, z):
        return raw(np.asarray(x, float), np.asarray(z, float)) / nm
    return exact


def impedance_slope_exact(k, slope_deg, eps, pol, xs, zs, inc_deg=-5.0, dphi_deg=2.0, n_phi=4001):
    """Gaussian beam reflected by an impedance plane slope: the plane-wave
    superposition in which every plane wave at grazing angle ``phi`` to the slope
    carries the exact Leontovich reflection coefficient ``R(phi)``."""
    th = np.radians(slope_deg)
    c, s = np.cos(th), np.sin(th)
    xc, zc = xs * c + zs * s, -xs * s + zs * c                  # waist in slope coordinates
    phi0 = th - np.radians(inc_deg)
    dphi = np.radians(dphi_deg)
    phi = np.linspace(max(phi0 - 6 * dphi, 1e-3), min(phi0 + 6 * dphi, np.pi / 2 - 1e-3), n_phi)
    d = np.sqrt(complex(eps) - 1.0)
    if d.imag < 0:
        d = -d
    d = d if pol == 'H' else d / eps
    refl = (np.sin(phi) - d) / (np.sin(phi) + d)
    amp = np.exp(-((phi - phi0) / dphi) ** 2) * np.exp(-1j * k * (xc * np.cos(phi) - zc * np.sin(phi)))
    w = amp * np.gradient(phi)
    kx, kz = k * np.cos(phi), k * np.sin(phi)

    def raw(x, z):
        x = np.asarray(x, dtype=float)
        z = np.asarray(z, dtype=float)
        xp, zp = (x * c + z * s).ravel(), (-x * s + z * c).ravel()
        out = np.empty(xp.size, dtype=complex)
        for i in range(0, xp.size, 2000):
            X, Z = xp[i:i + 2000, None], zp[i:i + 2000, None]
            e = np.exp(1j * kx * X)
            out[i:i + 2000] = (e * (np.exp(-1j * kz * Z) + refl * np.exp(1j * kz * Z))) @ w
        return out.reshape(x.shape)

    nm = np.abs(raw(np.array([0.0]), np.array([zs])))[0]

    def exact(x, z):
        return raw(x, z) / nm
    return exact


# ------------------------------------------------------------- package staircase
def ground_material(eps, freq_hz):
    """``GroundMaterial`` with the complex permittivity ``eps`` at ``freq_hz``."""
    from pywaveprop.rwp_jax import GroundMaterial
    return GroundMaterial(eps=eps.real, sigma=eps.imag / (60.0 * (C0 / freq_hz)))


class ExactFieldSourceModel:
    """Source model for ``rwp_jax`` whose aperture is a prescribed field on the vertical
    line ``x = 0`` (zero below the ground)."""

    def __init__(self, freq_hz, field, polarization, max_angle_deg):
        self.freq_hz, self.field = freq_hz, field
        self.polarization, self.max_angle_deg = polarization, max_angle_deg

    def aperture(self, z):
        import jax.numpy as jnp
        z = np.asarray(z)
        return jnp.asarray(np.where(z >= 0.0, self.field(np.zeros_like(z), z), 0.0))


def rwp_model_on_grid(src, env, params, beta, dx, dz):
    """The staircase propagator of ``rwp_jax`` on the prescribed steps and reference
    wavenumber instead of the grid its optimizer selects: the model that
    ``create_rwp_model`` builds is kept whole (medium, terrain, ground condition) and
    only its grid is replaced."""
    from pywaveprop.helmholtz_jax import RationalHelmholtzPropagator
    from pywaveprop.rwp_jax import create_rwp_model
    own = create_rwp_model(src, env, params)
    if own.has_lower_nlbc:
        raise NotImplementedError('the lower NLBC of a flat ground belongs to the grid it is created on')
    impedance = own.lower_impedance
    return RationalHelmholtzPropagator(
        order=own.order, beta=beta, dx_m=dx, dz_m=dz,
        x_n=int(np.ceil(params.max_range_m / dx)) + 1, z_n=int(np.ceil(params.max_height_m / dz)) + 1,
        x_grid_scale=int(round(params.dx_m / dx)), z_grid_scale=int(round(params.dz_m / dz)),
        freq_hz=own.freq_hz, wave_speed=own.wave_speed,
        lower_terrain=own.lower_terrain, lower_layer=own.lower_layer,
        lower_impedance_alpha=None if impedance is None else impedance[0],
        impedance_closure='compact' if impedance is None else impedance[1])


def march(model, src, h0=0.0):
    """What ``rwp_forward_task`` does once its model is created.  With ``h0`` > 0 the
    Gaussian source stands on the ground at ``h0``: its aperture is built relative to
    the ground, as the terrain-following front-end does, and zeroed below it."""
    import jax.numpy as jnp
    from pywaveprop.rwp_field import RWPField
    if h0:
        src = deepcopy(src)
        src.height_m = src.height_m - h0
        zg = np.asarray(model.z_computational_grid())
        init = jnp.asarray(np.where(zg >= h0, np.asarray(src.aperture(model.z_computational_grid() - h0)), 0.0))
    else:
        init = src.aperture(model.z_computational_grid())
    return RWPField(x_grid=model.x_output_grid(), z_grid=model.z_output_grid(), freq_hz=src.freq_hz,
                    field=model.compute(init))


def terrain_env(x, h, ground=None, grad=0.118, z_top=3000.0, terrain=None):
    """Troposphere with the terrain ``(x, h)`` (or the given terrain model ``terrain``),
    the standard refractivity gradient ``grad`` (M-units/m) and an optional
    ``GroundMaterial``; the top of the domain of the solver is at ``z_top`` (m ASL).
"""
    from pywaveprop.helmholtz_jax import PiecewiseLinearTerrainModel
    from pywaveprop.rwp_jax import TroposphereModel, PiecewiseLinearNProfileModel
    # the front-end makes the domain 10 % taller than the N profile; the profile is
    # linear and is extrapolated, so its top is put where this gives the top ``z_top``
    z = np.array([0.0, z_top / 1.1 - 1.0])
    nprof = PiecewiseLinearNProfileModel.create_from_M_profile(z, grad * z)
    if terrain is None:
        terrain = PiecewiseLinearTerrainModel(x, h)
    return TroposphereModel(N_profile=nprof, M0=0.0, slope=grad, terrain=terrain, ground_material=ground)


def path_loss(u, x, freq_hz):
    """Path loss (dB) of the reduced field ``u`` at the range ``x`` (free space:
    20 log10(4 pi x / lambda))."""
    lam = C0 / freq_hz
    x = np.maximum(np.asarray(x, float), 1e-30)
    return -20 * np.log10(np.abs(u) + 1e-30) + 20 * np.log10(4 * np.pi) + 10 * np.log10(x) - 30 * np.log10(lam)


# ---------------------------------------------------------------------------- misc
def save_json(name, obj):
    ensure_dirs()
    path = os.path.join(FIGS, name)
    with open(path, 'w') as f:
        json_dump(obj, f)
    return path


def json_dump(obj, f):
    import json

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = o.item()
        if isinstance(o, np.complexfloating):
            o = o.item()
        if isinstance(o, complex):
            return [o.real, o.imag]
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, float) and not fm.isfinite(o):
            return None
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    json.dump(clean(obj), f, indent=1)


def sci(v, digits=1):
    """``v`` as (mantissa string, exponent) with ``digits`` decimals of the mantissa."""
    e = int(np.floor(np.log10(v)))
    m = v / 10 ** e
    if round(m, digits) >= 10.0:
        m, e = m / 10.0, e + 1
    return f'{m:.{digits}f}', e


def sci_math(v, digits=1):
    """``v`` in scientific notation as mathtext (the same string is valid LaTeX)."""
    m, e = sci(v, digits)
    return f'${m}\\cdot10^{{{e}}}$'


def ieee_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'font.family': 'sans-serif', 'mathtext.fontset': 'dejavusans',
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'lines.linewidth': 1.0, 'axes.grid': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 110,
    })


class Timer:
    """Wall-clock timer of a block: ``with Timer() as t: ...`` then ``t.seconds``."""

    def __init__(self):
        self.seconds = None

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self._t0


# ------------------------------------------------------------------------ run times
TIMING_CPU = 2                                 # the CPU core of the run times of the letter


def pin_to_one_cpu():
    """Puts the calling thread on one CPU core (Linux).  Give it as ``preexec_fn`` to
    ``subprocess`` for a worker whose march is timed: the worker starts on that core, thus
    all its threads stay on it, the thread pools of JAX and NumPy included.  On several
    cores the march runs in bursts on many threads and its run time changes from one
    session to the other."""
    if hasattr(os, 'sched_setaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[min(TIMING_CPU, len(cpus) - 1)]})
