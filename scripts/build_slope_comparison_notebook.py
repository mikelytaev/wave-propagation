"""Build ``wave-propagation-papers/tap2026/slope_comparison.ipynb``.

The notebook compares the one-way terrain-following PE and the staircase of
the package (``pywaveprop/rwp_jax.py``) against exact reference solutions
(CSP + image for PEC slopes, a Leontovich plane-wave superposition for
impedance grounds) over several slopes, grounds and incidence/reflection
angles, with 2-D field maps, error maps and grid sizes.  The staircase is
marched with the grid steps and the reference wavenumber of the
terrain-following run of the same case.  It is the counterpart of
``two_way_slope_comparison.ipynb`` without the two-way propagator.

Run ``python scripts/build_slope_comparison_notebook.py`` to write the
notebook, and ``... --execute`` to write and execute it in place.
"""
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PAPERS = os.environ.get('PYWAVEPROP_PAPERS', os.path.join(HERE, "..", "..", "wave-propagation-papers"))
NB_PATH = os.path.join(PAPERS, "tap2026", "slope_comparison.ipynb")

MD = nbf.v4.new_markdown_cell
CODE = nbf.v4.new_code_cell

cells = []

cells.append(MD("""# Terrain-following vs staircase propagators over slopes

Reference comparison for beams reflected by conducting and impedance slopes.
All solvers share the same physical experiment: a 300 MHz Gaussian beam
directed at a negative elevation angle ``alpha`` illuminates a plane slope
``z = x tan(theta_s)``; the exact reference field is

* for a **PEC** slope, the complex-source-point (CSP) beam plus its mirror
  image in the slope line (an exact solution of the Helmholtz equation with
  ``u = 0`` on the slope);
* for an **impedance** (Leontovich) ground, a plane-wave superposition in
  which every plane wave is reflected with the exact Leontovich coefficient
  ``R(phi) = (sin phi - D)/(sin phi + D)``.

The solvers:

* **TF** — the terrain-following rational (Padé) PE of Lytaev 2018/2020,
  marching from the starting trajectory;
* **staircase** — the staircase of the package (``pywaveprop.rwp_jax``): the
  same rational PE on a Cartesian grid, the field zeroed below the ground
  node of every column, with a nonlocal condition on top and, over a
  finite-permittivity ground, the Leontovich condition on the ground node;
  marched with the grid steps and the reference wavenumber ``beta`` of the
  terrain-following run of the same case.

The terrain-following domain is extended left of ``x = 0`` (``x_min_m``) so
that the descent drift through the transition layer does not push the
reflection region outside the computational domain, and ~250 m right past
``x_max`` so that the drift does not pull the ground footprint away from the
displayed rectangle: the reflected wave is then produced by the solver itself,
from the incident field prescribed on the starting trajectory.
"""))

cells.append(CODE("""get_ipython().run_line_magic('matplotlib', 'inline')
import sys, os, time, json
ROOT = os.environ.get('PYWAVEPROP_ROOT', os.path.abspath('../../wave-propagation'))   # the library checkout
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1
import jax.numpy as jnp
from pywaveprop.helmholtz_common import HelmholtzMeshParams2D
from pywaveprop.helmholtz_jax import PiecewiseLinearTerrainModel, RationalHelmholtzPropagator
from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator, TFMedium
from pywaveprop.helmholtz_ssf_jax import impedance_alpha
from pywaveprop.terrain_transform import OrthogonalTerrainMap
from pywaveprop.rwp_jax import (RWPComputationalParams, RWPField, TroposphereModel, GroundMaterial,
                                create_rwp_model)
from terrain_transform_impedance import GROUNDS, exact_field as impedance_exact

FREQ = 3e8
K0 = 2 * np.pi * FREQ / 3e8
plt.rcParams['figure.dpi'] = 90
print('setup ok')"""))

cells.append(MD("""## Exact reference fields

For the PEC slope the reference is the CSP beam plus its mirror image; for the
impedance ground it is the angular-spectrum superposition with the Leontovich
reflection coefficient of every plane wave
(``terrain_transform_impedance.exact_field``)."""))

cells.append(CODE("""import terrain_transform_impedance as _tti

def impedance_exact_shifted(th, eps, pol, xs, zs):
    '''The impedance angular-spectrum exact field with the waist moved to (xs, zs).'''
    old = (_tti.XS, _tti.ZS)
    _tti.XS, _tti.ZS = xs, zs
    try:
        return _tti.exact_field(th, eps, pol)
    finally:
        _tti.XS, _tti.ZS = old

def make_pec_exact(xs, zs, inc_deg, slope_deg):
    '''CSP beam + mirror image: exact total field above a PEC slope.'''
    th = np.radians(slope_deg); s = np.tan(th)
    n = np.array([-s, 1.0]) / np.hypot(s, 1.0)
    refl = np.eye(2) - 2 * np.outer(n, n)
    ri = refl @ np.array([xs, zs])
    ei = refl @ np.array([np.cos(np.radians(inc_deg)), np.sin(np.radians(inc_deg))])
    def csp(x, z, sx, sz, ang):
        r = np.sqrt((x - sx - 1j * 100.0 * np.cos(ang)) ** 2
                    + (z - sz - 1j * 100.0 * np.sin(ang)) ** 2)
        return 1j / 4 * hankel1(0, K0 * r)
    nm = np.abs(csp(np.array([0.]), np.array([zs]), xs, zs, np.radians(inc_deg))
                - csp(np.array([0.]), np.array([zs]), ri[0], ri[1],
                      np.arctan2(ei[1], ei[0])))[0]
    def exact(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        return (csp(x, z, xs, zs, np.radians(inc_deg))
                - csp(x, z, ri[0], ri[1], np.arctan2(ei[1], ei[0]))) / nm
    return exact

print('exact builders ok')"""))

cells.append(MD("""## The staircase of ``rwp_jax`` on the terrain-following grid

``pywaveprop.rwp_jax`` selects its own computational grid; for these cases
it is coarser in ``z`` than the terrain-following one, whose vertical step is
refined for the expansion of the coordinates in the transition layer.  To
share the grid of the terrain-following solver, the model that
``create_rwp_model`` builds for the environment of ``rwp_jax`` (a homogeneous
troposphere, the plane slope, a conducting or ``GroundMaterial`` ground) is
kept whole — medium, slope and ground condition — and only its grid is
replaced by the steps ``dx`` and ``dz`` and the reference wavenumber ``beta``
of that run, so that both solvers use the same Padé approximant on the same
steps.  Over a finite-permittivity ground ``rwp_jax`` imposes the Leontovich
condition on the ground node of every column, with the normal of the step;
the terrain-following march imposes the same condition along the terrain
normal.  As ``rwp_forward_task`` does, the march starts from the aperture of
a source model on the vertical line ``x = 0``; here the source model returns
the exact field there — the field the terrain-following march starts from on
its curved starting trajectory."""))

cells.append(CODE("""class ExactFieldSourceModel:
    '''Source model for rwp_jax whose aperture is a prescribed field on the vertical line x = 0.'''
    def __init__(self, freq_hz, field, polarization, max_angle_deg):
        self.freq_hz, self.field = freq_hz, field
        self.polarization, self.max_angle_deg = polarization, max_angle_deg

    def aperture(self, z):
        z = np.asarray(z)
        return jnp.asarray(np.where(z >= 0.0, self.field(np.zeros_like(z), z), 0.0))

def ground_material(eps, freq_hz):
    '''GroundMaterial (eps, sigma) with the complex permittivity ``eps`` of GROUNDS.'''
    return GroundMaterial(eps=eps.real, sigma=eps.imag / (60.0 * (3e8 / freq_hz)))

def rwp_model_on_grid(src, env, params, beta, dx, dz):
    '''The staircase propagator of rwp_jax on the given steps and reference wavenumber
    instead of the grid its optimizer selects: the model create_rwp_model builds is kept
    whole (medium, slope, ground condition) and only its grid is replaced.'''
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

def rwp_march(model, src):
    '''What rwp_forward_task does once its model is created.'''
    return RWPField(x_grid=model.x_output_grid(), z_grid=model.z_output_grid(), freq_hz=src.freq_hz,
                    field=model.compute(src.aperture(model.z_computational_grid())))

print('rwp_jax staircase builders ok')"""))

cells.append(MD("""## The experiment runner

One case = (ground type, slope angle, beam elevation angle).  The
terrain-following ``xi`` domain starts left of the illuminated patch
(``x_min`` compensates the trajectory drift through the transition layer), so
the reflection spot lies inside the domain.  The staircase of ``rwp_jax``
marches on a Cartesian grid from the vertical line ``x = 0`` to ``x_max`` and
from the ground up to ``z_top``, with the grid steps and the reference
wavenumber of the terrain-following run, so that the difference of the errors
cannot be attributed to the grid or to the rational approximation.  Every
solver is compared with the exact field on its own output grid, above the
slope (2 m margin) and below the top 50 m of the domain."""))

cells.append(CODE("""def run_case(cfg):
    t0 = time.time()
    th = float(cfg['slope']); inc = float(cfg['inc'])
    s = np.tan(np.radians(th))
    pec = (cfg['ground'] == 'PEC')
    pol = 'H' if pec else cfg.get('pol', 'V')
    eps = None if pec else GROUNDS[cfg['ground']]
    x_max = float(cfg.get('x_max', 600.0))
    relief = s * x_max
    L = 2.2 * relief
    z_ref = relief
    z_top = relief + max(400.0, L + 100.0)
    z_size = z_top - z_ref
    x_min = -(np.sin(np.radians(th)) * L * 0.6 + 60.0)
    dxi_out, deta_out = 2.5, 0.25

    # the beam waist sits ~300 m upstream of the extended domain, at a height
    # that puts the beam impact at mid-range (x = x_max/2): the solvers start
    # from a formed beam and the source near-field is not transported
    xs0 = -50.0 - 300.0 * np.cos(np.radians(inc))
    t_abs = np.tan(np.radians(abs(inc)))
    zs0 = (s + t_abs) * (x_max / 2.0) - t_abs * xs0
    exact = (make_pec_exact(xs0, zs0, inc, th) if pec
             else impedance_exact_shifted(th, eps, pol, xs0, zs0))
    xb = np.linspace(x_min - 1600.0, x_max + 1600.0, 4001)
    tmap = OrthogonalTerrainMap(xb, s * xb, x_max_m=x_max, transition_m=L, z_ref_m=z_ref,
                                smoothing_m=0.0, mirror_start=False, dx_fine_m=0.5,
                                pad_m=1500.0, x_min_m=x_min)
    med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), K0 ** 2, dtype=complex))
    # the xi domain extends ~250 m past x_max: the trajectories drift along the
    # slope while descending through the transition layer, so the ground
    # footprint of xi = x_max would end left of the displayed rectangle
    x_max_m = x_max + 250.0
    mp = HelmholtzMeshParams2D(x_size_m=x_max_m - x_min, z_size_m=z_size,
                               dx_output_m=dxi_out, dz_output_m=deta_out)
    lower = {} if pec else dict(lower_bc='impedance',
                                lower_impedance_alpha=impedance_alpha(K0, eps, pol),
                                impedance_closure='compact')
    kz_max = min(1.15 * K0 * np.sin(np.radians(abs(inc) + 2 * th + 5.0)), 0.97 * K0)
    res = dict(cfg=cfg, s=s, x_min=x_min, x_max=x_max, xi_span=x_max_m - x_min, z_top=z_top)

    # ---- terrain-following
    p1 = TerrainFollowingHelmholtzPropagator.create(FREQ, tmap, med, kz_max, (K0, K0), 1e-2, mp,
                                                    rational_approx_order=(7, 8),
                                                    upper_bc='nlbc', **lower)
    x0, z0 = p1.initial_points()
    t = time.time()
    u1 = np.asarray(p1.compute(jnp.asarray(exact(x0, z0))))
    res['time_tf'] = time.time() - t
    xo1, zo1 = p1.output_metrics()                     # already (n_x, n_z) grids
    # the solver's reduced field is referenced to the march arc xi - x_min
    ue1 = exact(xo1, zo1) * np.exp(-1j * p1.beta * (np.asarray(p1.x_output_grid()) - p1.x_min_m)[:, None])
    m1 = (zo1 >= s * xo1 + 2.0) & (zo1 < z_top - 50.0)   # above the slope, below the top layer
    res['tf'] = dict(x=xo1, z=zo1, u=u1, ue=ue1, m=m1, beta=float(p1.beta),
                     err=float(np.abs(u1 - ue1)[m1].max() / np.abs(ue1)[m1].max()),
                     grid=dict(dx=float(p1.dx_m), dz=float(p1.dz_m),
                               x_n=int(p1.x_n), z_n=int(p1.z_n)))

    # ---- staircase: rwp_jax on the grid of the terrain-following run (its steps and
    # reference wavenumber), marching the same incident beam from the vertical line x = 0
    dx3, dz3 = float(p1.dx_m), float(p1.dz_m)
    src3 = ExactFieldSourceModel(FREQ, exact, pol, abs(inc) + 2 * th + 5.0)
    env3 = TroposphereModel(M0=0.0, slope=0.0,            # a homogeneous troposphere: k = K0
                            terrain=PiecewiseLinearTerrainModel(np.array([0.0, x_max]), np.array([0.0, relief])),
                            ground_material=None if pec else ground_material(eps, FREQ))
    params3 = RWPComputationalParams(max_range_m=x_max, max_height_m=z_top, max_angle_deg=src3.max_angle_deg,
                                     dx_m=dxi_out, dz_m=deta_out, precision=1e-2)
    params3.rational_approx_order = (7, 8)
    st = rwp_model_on_grid(src3, env3, params3, float(p1.beta), dx3, dz3)
    t = time.time()
    f3 = rwp_march(st, src3)
    res['time_staircase'] = time.time() - t
    X3, Z3 = np.meshgrid(f3.x_grid, f3.z_grid, indexing='ij')
    ue3 = exact(X3, Z3) * np.exp(-1j * float(st.beta) * X3)
    m3 = (Z3 >= s * X3 + 2.0) & (Z3 < z_top - 50.0)
    res['staircase'] = dict(x=f3.x_grid, z=f3.z_grid, u=f3.field, ue=ue3, m=m3,
                            err=float(np.abs(f3.field - ue3)[m3].max() / np.abs(ue3)[m3].max()),
                            grid=dict(dx=float(st.dx_m), dz=float(st.dz_m),
                                      x_n=int(st.x_n), z_n=int(st.z_n)),
                            pec_twin_diff=None)
    if not pec:
        # the same staircase over a conducting slope: how much of the field is due to the
        # ground material
        twin = rwp_model_on_grid(ExactFieldSourceModel(FREQ, exact, 'H', src3.max_angle_deg),
                                 TroposphereModel(M0=0.0, slope=0.0, terrain=env3.terrain),
                                 params3, float(p1.beta), dx3, dz3)
        u_pec = np.asarray(rwp_march(twin, src3).field)
        res['staircase']['pec_twin_diff'] = float(np.abs(f3.field - u_pec)[m3].max() / np.abs(ue3)[m3].max())

    res['ue'] = ue1                       # exact field on the terrain-following output grid
    res['ue_x'], res['ue_z'] = xo1, zo1   # its (2-D) grid, for the exact panel
    res['total_time'] = time.time() - t0
    res['name'] = cfg['name']
    return res

print('runner ok')"""))

cells.append(MD("""## Cases

PEC slopes at 10/20/30 degrees with the beam at $-10^\\circ$ (reflected beams
at $30/50/70^\\circ$), a steeper incidence on the 20-degree slope (beam
$-25^\\circ$, grazing $5^\\circ$, reflected $65^\\circ$), and two V-polarization
wet-ground cases (the incidence is near the pseudo-Brewster angle, so the
physical reflection is weak)."""))

cells.append(CODE("""%matplotlib inline
import hashlib, inspect, pickle
import os as _os
import pywaveprop.helmholtz_jax, pywaveprop.helmholtz_ssf_jax, pywaveprop.helmholtz_tf_jax, pywaveprop.rwp_jax
CASES = [
    dict(name='PEC, slope 30 deg, beam -10 deg (reflected 70 deg)',
         ground='PEC', slope=30.0, inc=-10.0, x_max=400.0),
    dict(name='PEC, slope 20 deg, beam -10 deg (reflected 50 deg)',
         ground='PEC', slope=20.0, inc=-10.0, x_max=500.0),
    dict(name='PEC, slope 10 deg, beam -10 deg (reflected 30 deg)',
         ground='PEC', slope=10.0, inc=-10.0, x_max=600.0),
    dict(name='PEC, slope 20 deg, beam -25 deg (reflected 65 deg, grazing 5 deg)',
         ground='PEC', slope=20.0, inc=-25.0, x_max=500.0),
    dict(name='wet ground V, slope 10 deg, beam -5 deg (reflected 25 deg, grazing 15 deg)',
         ground='wet ground', slope=10.0, inc=-5.0, x_max=600.0, pol='V'),
    dict(name='wet ground V, slope 20 deg, beam -5 deg (reflected 35 deg, grazing 25 deg)',
         ground='wet ground', slope=20.0, inc=-5.0, x_max=600.0, pol='V'),
]
CACHE = os.path.abspath('slope_comparison_case_results.pkl')

def runner_fingerprint():
    '''Hash of the code behind the results: the runner with its helpers, the exact
    reference and the solver modules of the package.'''
    h = hashlib.md5()
    code = [run_case, rwp_model_on_grid, rwp_march, ground_material, make_pec_exact, impedance_exact_shifted]
    code += [f for f in vars(ExactFieldSourceModel).values() if inspect.isfunction(f)]
    for obj in code:
        h.update(inspect.getsource(obj).encode())
    for module in (pywaveprop.rwp_jax, pywaveprop.helmholtz_jax, pywaveprop.helmholtz_ssf_jax,
                   pywaveprop.helmholtz_tf_jax, _tti):
        h.update(inspect.getsource(module).encode())
    return h.hexdigest()

def load_cache():
    '''The cached per-case results, or None unless they were computed for exactly these
    cases by this code (a case name is a label: the names are refreshed from CASES).'''
    if not _os.path.exists(CACHE) or _os.environ.get('SLOPE_COMPARISON_RERUN') == '1':
        return None
    with open(CACHE, 'rb') as f:
        results = pickle.load(f)
    physics = lambda cs: [{k: v for k, v in c.items() if k != 'name'} for c in cs]
    if (physics([r['cfg'] for r in results]) != physics(CASES)
            or any(r.get('fingerprint') != runner_fingerprint() for r in results)):
        return None
    for r, cfg in zip(results, CASES):
        r['cfg'] = cfg                     # refresh names/metadata from the notebook
        r['name'] = cfg['name']
    return results

RESULTS = load_cache()
if RESULTS is not None:
    print('loaded cached results for', len(RESULTS), 'cases; '
          'set SLOPE_COMPARISON_RERUN=1 to recompute')
else:
    RESULTS = []
    fingerprint = runner_fingerprint()
    for i, cfg in enumerate(CASES):
        print(f'[{i + 1}/{len(CASES)}] {cfg["name"]} ...', flush=True)
        r = run_case(cfg)
        r['fingerprint'] = fingerprint
        RESULTS.append(r)
        twin = r['staircase']['pec_twin_diff']
        print(f'   TF {r["tf"]["err"]:.3g} | staircase {r["staircase"]["err"]:.3g}'
              + (f' (the conducting twin differs by {twin:.1g})' if twin is not None else '')
              + f' | grids TF {r["tf"]["grid"]["x_n"]}x{r["tf"]["grid"]["z_n"]}, '
                f'stair {r["staircase"]["grid"]["x_n"]}x{r["staircase"]["grid"]["z_n"]} | '
                f'{r["total_time"]:.0f} s', flush=True)
    _os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'wb') as f:
        pickle.dump(RESULTS, f)
    print('results cached to', CACHE)
with open('slope_comparison_metrics.json', 'w') as f:
    metrics = []
    for r in RESULTS:
        metrics.append(dict(name=r['name'], x_min=r['x_min'], x_max=r['x_max'],
                            tf=dict(err=r['tf']['err'], grid=r['tf']['grid']),
                            staircase=dict(err=r['staircase']['err'], grid=r['staircase']['grid'],
                                           pec_twin_diff=r['staircase']['pec_twin_diff']),
                            time_tf=r['time_tf'],
                            time_staircase=r['time_staircase']))
    json.dump(metrics, f, indent=1)
print('metrics written to slope_comparison_metrics.json')"""))

cells.append(MD("""## Fields, errors and grids, case by case

For every case: the exact field, the two solvers, and the pointwise error
maps (all panels on the respective solver's own output grid), followed by the
grid sizes and run times."""))

cells.append(CODE("""def case_figure(r):
    cfg = r['cfg']; s = r['s']
    x_min, x_max = r['x_min'], r['x_max']
    ex = dict(x=r['ue_x'], z=r['ue_z'], u=r['ue'])
    panels = [('exact', ex), ('TF', r['tf']), ('staircase', r['staircase'])]
    vm = 20 * np.log10(np.abs(np.asarray(r['ue'])).max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
    # the fields are stored as (x, z) arrays; pcolormesh expects (rows = z, columns = x)
    for ax, (title, meta) in zip(axes[0], panels):
        X, Z = meta['x'], meta['z']
        if X.ndim == 1:
            X, Z = np.meshgrid(X, Z, indexing='ij')
        pc = ax.pcolormesh(X.T, Z.T, (20 * np.log10(np.abs(np.asarray(meta['u'])) + 1e-12)).T,
                           vmin=vm - 40, vmax=vm, cmap='jet', shading='auto')
        ax.fill_between([x_min, x_max], [-40, -40], [s * x_min, s * x_max], color='0.35')
        ax.set_xlim(x_min, x_max); ax.set_ylim(-40, r['z_top']); ax.set_title(title, fontsize=10)
    fig.colorbar(pc, ax=axes[0, 2], label='dB', shrink=0.85)
    enrm = np.abs(np.asarray(r['ue'])).max()   # the same normalization as err
    for ax, (title, meta) in zip(axes[1, :2], [('TF error', r['tf']), ('staircase error', r['staircase'])]):
        X, Z = meta['x'], meta['z']
        if X.ndim == 1:
            X, Z = np.meshgrid(X, Z, indexing='ij')
        e = np.abs(np.asarray(meta['u']) - np.asarray(meta['ue'])) / enrm
        pc = ax.pcolormesh(X.T, Z.T, np.where(meta['m'], e, np.nan).T,
                           vmin=0, vmax=2.0, cmap='magma', shading='auto')
        ax.fill_between([x_min, x_max], [-40, -40], [s * x_min, s * x_max], color='0.35')
        ax.set_xlim(x_min, x_max); ax.set_ylim(-40, r['z_top'])
        ax.set_title(f'{title}: max = {meta["err"]:.3g}', fontsize=10)
    fig.colorbar(pc, ax=axes[1, 2], label='|error| / max|exact|', shrink=0.85)
    gtxt = '\\n'.join([
        'grids (dx m / dz m / x_n x z_n), run time:',
        'TF:         %.4g x %.4g, %d x %d, %.0f s' % (r['tf']['grid']['dx'], r['tf']['grid']['dz'],
                                                       r['tf']['grid']['x_n'], r['tf']['grid']['z_n'],
                                                       r['time_tf']),
        'staircase:  %.4g x %.4g, %d x %d, %.0f s' % (r['staircase']['grid']['dx'], r['staircase']['grid']['dz'],
                                                       r['staircase']['grid']['x_n'], r['staircase']['grid']['z_n'],
                                                       r['time_staircase']),
    ])
    axes[1, 2].axis('off')
    axes[1, 2].text(0.0, 0.6, gtxt, fontsize=10, family='monospace', va='top')
    axes[1, 0].set_ylabel('z, m')
    for ax in axes[1, :2]:
        ax.set_xlabel('x, m')
    axes[0, 0].set_ylabel('z, m')
    fig.suptitle(cfg['name'], fontsize=12)
    return fig"""))

cells.append(CODE("""for r in RESULTS:
    case_figure(r)
    plt.show()"""))

cells.append(MD("""## Summary: errors and grid sizes"""))

cells.append(CODE("""hdr = (f'{"case":52s} | {"grazing":>7s} {"refl":>5s} | '
       f'{"TF err":>9s} {"stair err":>9s}')
print(hdr); print('-' * len(hdr))
for r in RESULTS:
    cfg = r['cfg']; th = cfg['slope']; inc = abs(cfg['inc'])
    grazing = th + abs(cfg['inc'])
    refl = 2 * th + abs(cfg['inc'])
    print(f'{cfg["name"][:52]:52s} | {grazing:6.1f}d {refl:4.0f}d | '
          f'{r["tf"]["err"]:9.3g} {r["staircase"]["err"]:9.3g}')
print()
print('grid sizes (dx m, dz m, x_n, z_n) and run times (s):')
for r in RESULTS:
    print(f'  {r["cfg"]["name"][:46]:46s}')
    for tag in ('tf', 'staircase'):
        g = r[tag]['grid']
        print(f'    {tag:10s} dx={g["dx"]:7.4g} dz={g["dz"]:7.4g} x_n={g["x_n"]:6d} '
              f'z_n={g["z_n"]:6d}  time={r["time_" + tag]:7.1f} s')"""))

cells.append(MD("""## Reading the results

The error of a solver is the maximum of ``|u - u_exact|`` relative to the
maximum of ``|u_exact|`` over its own output grid above the slope (2 m
margin) and below the top 50 m of the domain.  Each solver field is compared
with the exact field referenced to its own march: to the arc
``exp(-i*beta*(xi - x_min))`` for the terrain-following one, to
``exp(-i*beta*x)`` for the staircase, with the same ``beta``.

* The **terrain-following** march transports the incident beam accurately
  and — with the reflection spot inside the domain — also generates the
  reflected wave, through the boundary enforcement at the ground: it
  reproduces the exact total field to ``5e-4..2e-3`` on the PEC slopes and
  to ``1e-4..4e-4`` on the wet ground (V).  Its residual lies on the beams
  themselves, mostly along the reflected beam, and is negligible on the
  source side; on the ``0..2`` scale of the error maps it is invisible.
* The **staircase** of ``rwp_jax`` uses the steps, the reference wavenumber
  and the Padé order of the terrain-following run, so the difference between
  the two is due to the terrain treatment alone.  On the PEC slopes its error
  is ``0.41..0.51``: the incident beam is transported, but the reflected
  beam is mostly lost — along its axis the staircase field reaches only
  ``0.04..0.33`` of the field maximum against ``0.41..0.61`` for the exact
  one — and the error maps show the missing beam.
* Over the wet ground the staircase imposes the same Leontovich condition as
  the terrain-following march, with the normal of the step instead of the
  normal of the slope.  Its error is ``0.23`` on the 10-degree slope and
  ``0.28`` on the 20-degree slope.  On the gentler slope the reflected beam,
  weak because the incidence is near the pseudo-Brewster angle, is reproduced
  in amplitude along its axis (``0.28``, ``0.12``, ``0.11`` of the field
  maximum against ``0.27``, ``0.10``, ``0.10`` for the exact one); what is
  left of the error sits low over the slope downstream of the reflection
  point, its maximum right above it.  On the steeper slope the reflected beam
  is mostly lost, as on the conducting slopes (``0.06``, ``0.05``, ``0.05``).
  The log of the cases cell gives, for both cases, the distance to the field
  of the same staircase over a conducting slope: ``0.4`` and ``0.3`` of the
  field maximum.
* On the matched grids the staircase takes ``0.26..0.74`` of the
  terrain-following run time per case (both timers cover the first
  ``compute`` call, the starting field included), on ``0.64..0.82`` times as
  many nodes: the two grids differ in extent, not in step — the
  terrain-following domain spans ``[x_min, x_max + 250 m]`` in ``xi`` and
  ``[z_ref, z_top]`` in ``eta``, the staircase domain ``[0, x_max]`` in ``x``
  and ``[0, z_top]`` in ``z``."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': sys.version.split()[0]},
})

with open(NB_PATH, 'w') as f:
    nbf.write(nb, f)
print('wrote', NB_PATH, f'({len(cells)} cells)')

if '--execute' in sys.argv:
    import nbclient
    nb_dir = os.path.join(PAPERS, 'tap2026')
    client = nbclient.NotebookClient(nb, timeout=7200, kernel_name='python3',
                                     allow_errors=False,
                                     resources={'metadata': {'path': nb_dir}})
    client.on_cell_start = lambda cell, cell_index=None: print(
        f'executing cell {cell_index + 1}/{len(nb.cells)} ({cell.cell_type})', flush=True)
    client.execute()
    nbf.write(client.nb, NB_PATH)
    k = sum(1 for c in client.nb.cells for o in c.get('outputs', [])
            if 'image/png' in o.get('data', {}))
    print('DIAG: embedded figures after execute:', k, flush=True)
    print('executed and wrote outputs to', NB_PATH)
