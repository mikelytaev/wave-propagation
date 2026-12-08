"""Beams reflected by plane slopes over a conducting or an impedance ground: the exact
reference fields and the two solvers of the letter (shared by the table and by the
field maps of the slope examples).

Experiment (300 MHz, homogeneous medium): a Gaussian beam leaves a waist about 300 m
upstream of the domain at the elevation ``inc`` < 0 and meets the plane slope
``z = x tan(theta_s)``.  The exact total field is the CSP beam plus its image (PEC) or
the plane-wave superposition with the Leontovich reflection coefficient (impedance
ground).

Solvers: the terrain-following rational propagator (NLBC on top, ground condition on
the slope) and the package staircase (``rwp_jax``: Cartesian grid, field masked below
the ground node, NLBC on top, Leontovich condition on the ground node over a
finite-permittivity ground) marched with the steps, the reference wavenumber and the
Pade approximant of the terrain-following run.

The error is ``max |u - u_exact| / max |u_exact|`` on the output grid of each solver,
above the slope (2 m margin) and below the top 50 m of the domain.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cw  # noqa: E402

FREQ = 3e8
K = cw.k_of(FREQ)
ORDER = (7, 8)
DXI_OUT, DETA_OUT = 2.5, 0.25          # output steps (m)
PRECISION = 1e-2

CASES = [
    dict(ground='PEC', pol='H', slope=10.0, inc=-10.0, x_max=600.0),
    dict(ground='PEC', pol='H', slope=20.0, inc=-10.0, x_max=500.0),
    dict(ground='PEC', pol='H', slope=30.0, inc=-10.0, x_max=400.0),
    dict(ground='PEC', pol='H', slope=20.0, inc=-25.0, x_max=500.0),
    dict(ground='wet', pol='H', slope=10.0, inc=-10.0, x_max=600.0),
    dict(ground='wet', pol='V', slope=10.0, inc=-5.0, x_max=600.0),
    dict(ground='dry', pol='V', slope=20.0, inc=-10.0, x_max=500.0),
    dict(ground='sea', pol='V', slope=5.0, inc=-5.0, x_max=600.0),
]
REFINE_CASES = [1, 5]                 # indices of CASES in the grid-refinement table


def find_case(**kw):
    for i, c in enumerate(CASES):
        if all(c[k] == v for k, v in kw.items()):
            return i
    raise KeyError(kw)


class SlopeCase:
    def __init__(self, cfg):
        from pywaveprop.helmholtz_tf_jax import TFMedium
        from pywaveprop.terrain_transform import OrthogonalTerrainMap
        self.cfg = dict(cfg)
        th, inc = float(cfg['slope']), float(cfg['inc'])
        self.pec = cfg['ground'] == 'PEC'
        self.pol = 'H' if self.pec else cfg['pol']
        self.eps = None if self.pec else cw.GROUNDS[cfg['ground']]
        self.s = np.tan(np.radians(th))
        self.x_max = float(cfg['x_max'])
        relief = self.s * self.x_max
        self.L = 2.2 * relief
        self.z_ref = relief
        self.z_top = relief + max(400.0, self.L + 100.0)
        self.z_size = self.z_top - self.z_ref
        # the xi domain starts left of the illuminated patch, so that the reflection
        # spot lies inside it although the trajectories drift along the slope while
        # they descend through the transition layer; it ends 250 m past x_max
        self.x_min = -(np.sin(np.radians(th)) * self.L * 0.6 + 60.0)
        self.xi_span = self.x_max + 250.0 - self.x_min
        self.theta_max = abs(inc) + 2 * th + 5.0            # aperture (deg)
        # the beam waist: the impact point at mid-range, a formed beam at the start
        xs = -50.0 - 300.0 * np.cos(np.radians(inc))
        t_abs = np.tan(np.radians(abs(inc)))
        zs = (self.s + t_abs) * (self.x_max / 2.0) - t_abs * xs
        self.exact = (cw.pec_slope_exact(K, th, inc, xs, zs) if self.pec
                      else cw.impedance_slope_exact(K, th, self.eps, self.pol, xs, zs, inc_deg=inc))
        xb = np.linspace(self.x_min - 1600.0, self.x_max + 1600.0, 4001)
        self.tmap = OrthogonalTerrainMap(xb, self.s * xb, x_max_m=self.x_max, transition_m=self.L,
                                         z_ref_m=self.z_ref, smoothing_m=0.0, mirror_start=False,
                                         dx_fine_m=0.5, pad_m=1500.0, x_min_m=self.x_min)
        self.med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), K ** 2, dtype=complex))
        self.kz_max = min(1.15 * K * np.sin(np.radians(self.theta_max)), 0.97 * K)
        self.lower = {} if self.pec else self._impedance_bc()

    def _impedance_bc(self):
        from pywaveprop.helmholtz_ssf_jax import impedance_alpha
        return dict(lower_bc='impedance', lower_impedance_alpha=impedance_alpha(K, self.eps, self.pol),
                    impedance_closure='compact')

    def mask(self, x, z):
        """Evaluation region of the error: above the slope, below the top layer."""
        return (z >= self.s * x + 2.0) & (z < self.z_top - 50.0)

    def error(self, u, ue, m):
        return float(np.abs(u - ue)[m].max() / np.abs(ue)[m].max())

    # -------------------------------------------------------------- terrain-following
    def tf(self, precision=PRECISION, grid=None):
        """Terrain-following solver.  ``grid=None``: the grid of the optimizer for
        ``precision``; otherwise ``(beta, dx, deta)`` prescribed.  Returns the field on
        the output grid (physical coordinates of the nodes), the exact field there, the
        mask, the error, the grid data and the run time of the march."""
        import jax.numpy as jnp
        from pywaveprop.helmholtz_common import HelmholtzMeshParams2D
        from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator
        if grid is None:
            mp = HelmholtzMeshParams2D(x_size_m=self.xi_span, z_size_m=self.z_size,
                                       dx_output_m=DXI_OUT, dz_output_m=DETA_OUT)
            p = TerrainFollowingHelmholtzPropagator.create(FREQ, self.tmap, self.med, self.kz_max, (K, K), precision,
                                                           mp, rational_approx_order=ORDER, upper_bc='nlbc', **self.lower)
        else:
            p = self._tf_on_grid(*grid)
        x0, z0 = p.initial_points()
        init = jnp.asarray(self.exact(x0, z0))
        p.compute(init)                               # compiles the march
        with cw.Timer() as t:
            u = np.asarray(p.compute(init))
        x, z = p.output_metrics()
        ue = self.exact(x, z) * np.exp(-1j * float(p.beta) * (np.asarray(p.x_output_grid()) - p.x_min_m)[:, None])
        m = self.mask(x, z)
        return dict(x=x, z=z, u=u, ue=ue, m=m, err=self.error(u, ue, m), time=t.seconds,
                    grid=dict(beta=float(p.beta), dx=float(p.dx_m), deta=float(p.dz_m), x_n=int(p.x_n), z_n=int(p.z_n),
                              order=list(p.order), nodes=int(p.x_n * p.z_n), precision=precision))

    def tf_grid_size(self, dx, deta):
        """Numbers of columns and rows of the terrain-following grid of the steps ``dx``
        and ``deta`` (the grid of ``_tf_on_grid``)."""
        return int(np.ceil(self.xi_span / dx)) + 1, int(np.ceil(self.z_size / deta)) + 1

    def _tf_on_grid(self, beta, dx, deta):
        """The terrain-following propagator on a prescribed grid (NLBC on top)."""
        import jax.numpy as jnp  # noqa: F401
        from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator
        x_n, z_n = self.tf_grid_size(dx, deta)
        tables = TerrainFollowingHelmholtzPropagator.build_tables(self.tmap, self.med, beta=beta, dxi=dx, deta=deta,
                                                                  x_n=x_n, z_n=z_n)
        return TerrainFollowingHelmholtzPropagator(
            order=ORDER, beta=beta, dx_m=dx, dz_m=deta, x_n=x_n, z_n=z_n,
            x_grid_scale=int(round(DXI_OUT / dx)), z_grid_scale=int(round(DETA_OUT / deta)),
            freq_hz=FREQ, tables=tables, terrain_map=self.tmap, upper_bc='nlbc', x_min_m=self.x_min, **self.lower)

    # ------------------------------------------------------------------- staircase
    def staircase_env(self):
        from pywaveprop.helmholtz_jax import PiecewiseLinearTerrainModel
        from pywaveprop.rwp_jax import TroposphereModel
        return TroposphereModel(M0=0.0, slope=0.0,            # homogeneous troposphere: k = K
                                terrain=PiecewiseLinearTerrainModel(np.array([0.0, self.x_max]),
                                                                    np.array([0.0, self.s * self.x_max])),
                                ground_material=None if self.pec else cw.ground_material(self.eps, FREQ))

    def staircase(self, beta, dx, dz, pol=None):
        """Package staircase on the Cartesian domain ``[0, x_max] x [0, z_top]`` with the
        steps ``dx``, ``dz`` and the reference wavenumber ``beta``.  The march starts
        from the exact field on the vertical line ``x = 0``."""
        from pywaveprop.rwp_jax import RWPComputationalParams
        env = self.staircase_env()
        pol = pol or self.pol
        src = cw.ExactFieldSourceModel(FREQ, self.exact, pol, self.theta_max)
        params = RWPComputationalParams(max_range_m=self.x_max, max_height_m=self.z_top, max_angle_deg=self.theta_max,
                                        dx_m=DXI_OUT, dz_m=DETA_OUT, precision=PRECISION)
        params.rational_approx_order = ORDER
        model = cw.rwp_model_on_grid(src, env, params, float(beta), float(dx), float(dz))
        cw.march(model, src)                          # compiles the march
        with cw.Timer() as t:
            f = cw.march(model, src)
        X, Z = np.meshgrid(f.x_grid, f.z_grid, indexing='ij')
        ue = self.exact(X, Z) * np.exp(-1j * float(model.beta) * X)
        m = self.mask(X, Z)
        return dict(x=f.x_grid, z=f.z_grid, X=X, Z=Z, u=np.asarray(f.field), ue=ue, m=m,
                    err=self.error(np.asarray(f.field), ue, m), time=t.seconds,
                    grid=dict(beta=float(model.beta), dx=float(model.dx_m), dz=float(model.dz_m), x_n=int(model.x_n),
                              z_n=int(model.z_n), order=list(model.order), nodes=int(model.x_n * model.z_n)))

    def run(self, precision=PRECISION):
        """Both solvers, the staircase on the grid of the terrain-following run."""
        tf = self.tf(precision)
        st = self.staircase(tf['grid']['beta'], tf['grid']['dx'], tf['grid']['deta'])
        return tf, st
