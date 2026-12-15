"""
Tests for the orthogonal terrain-following coordinates
(:mod:`pywaveprop.terrain_transform`) and the rational propagator built on them
(:mod:`pywaveprop.helmholtz_tf_jax`).

* geometry of the map: orthogonality, exact boundary, identity region, vertical
  starting trajectory;
* flat ground: the terrain-following propagator reproduces
  :class:`pywaveprop.helmholtz_jax.RationalHelmholtzPropagator` to round-off,
  including the upper nonlocal boundary condition;
* an exact solution (complex-source-point beam reflected by a perfectly
  conducting slope) is reproduced to well below the staircase error;
* the Leontovich impedance condition: discrete reflection coefficient of the
  compact closure, and an exact beam reflected by a sloping impedance plane;
* the slope examples of the AWPL letter (``wave-propagation-papers/awpl``):
  beams reflected by slopes of 5 to 30 degrees over a perfect conductor and
  over wet, dry and sea grounds, the terrain-following solver against the
  package staircase on the same grid (``TEST_SLOW=1`` runs them: about seven
  minutes);
* the troposphere and underwater front-ends run end to end.
"""
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import hankel1

from pywaveprop.helmholtz_common import HelmholtzMeshParams2D
from pywaveprop.helmholtz_jax import (ConstWaveSpeedModel, LinearSlopeWaveSpeedModel, PiecewiseLinearTerrainModel,
                                      RationalHelmholtzPropagator)
from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator, TFMedium, fourth_root_factors
from pywaveprop.helmholtz_ssf_jax import impedance_alpha
from pywaveprop.rwp_jax import (GroundMaterial, PiecewiseLinearNProfileModel, ProxyWaveSpeedModel, RWPComputationalParams, RWPGaussSourceModel, TroposphereModel,
                                create_rwp_model, create_rwp_ssf_model, rwp_forward_task)
from pywaveprop.rwp_field import RWPField, TerrainFollowingRWPField
from pywaveprop.terrain_transform import OrthogonalTerrainMap
from pywaveprop.uwa_jax import UnderwaterEnvironmentModel, UnderwaterLayerModel, UWAGaussSourceModel, uwa_forward_task
from pywaveprop.uwa_utils import UWAComputationalParams


def _fd_metrics(m, xi, eta):
    X, Z = m.x, m.z
    tx = np.gradient(X, xi, axis=0), np.gradient(Z, xi, axis=0)
    te = np.gradient(X, eta, axis=1), np.gradient(Z, eta, axis=1)
    cos = (tx[0] * te[0] + tx[1] * te[1]) / np.hypot(*tx) / np.hypot(*te)
    return cos, np.hypot(*tx), np.hypot(*te)


def csp_beam(k, x, z, xs, zs, ang, b=100.0):
    """Complex-source-point beam: the waist ``(xs, zs)``, the axis at the elevation ``ang``."""
    r = np.sqrt((x - xs - 1j * b * np.cos(ang)) ** 2 + (z - zs - 1j * b * np.sin(ang)) ** 2)
    return 0.25j * hankel1(0, k * r)


def pec_slope_exact(k, slope_deg, inc_deg, xs, zs):
    """Field of a CSP beam reflected by the perfectly conducting slope ``z = x tan(slope)``:
    the beam and its mirror image in the slope.  The beam leaves the waist ``(xs, zs)``
    at the elevation ``inc_deg`` < 0."""
    s = np.tan(np.radians(slope_deg))
    n = np.array([-s, 1.0]) / np.hypot(s, 1.0)
    refl = np.eye(2) - 2 * np.outer(n, n)
    ri = refl @ np.array([xs, zs])
    ei = refl @ np.array([np.cos(np.radians(inc_deg)), np.sin(np.radians(inc_deg))])

    def exact(x, z):
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        return csp_beam(k, x, z, xs, zs, np.radians(inc_deg)) - csp_beam(k, x, z, ri[0], ri[1], np.arctan2(ei[1], ei[0]))
    return exact


def impedance_slope_exact(k, slope_deg, eps, pol, xs, zs, inc_deg=-5.0, dphi_deg=2.0, n_phi=4001, chunk=4096):
    """Gaussian beam of the angular width ``dphi_deg`` as a sum of ``n_phi`` plane waves, each
    reflected by the sloping plane with the Leontovich coefficient: exact for the impedance
    condition.  The beam leaves the waist ``(xs, zs)`` at the elevation ``inc_deg`` < 0; the
    plane waves cover six beam widths on either side of the axis.  The field is evaluated
    in jitted blocks of ``chunk`` points."""
    th = np.radians(slope_deg)
    c, s = np.cos(th), np.sin(th)
    xc, zc = xs * c + zs * s, -xs * s + zs * c                    # the waist in the coordinates of the slope
    phi0 = th - np.radians(inc_deg)
    dphi = np.radians(dphi_deg)
    phi = np.linspace(max(phi0 - 6 * dphi, 1e-3), min(phi0 + 6 * dphi, np.pi / 2 - 1e-3), n_phi)
    d = np.sqrt(complex(eps) - 1)
    d = -d if d.imag < 0 else d
    d = d if pol == 'H' else d / eps
    refl, kx, kz = (jnp.asarray(a) for a in ((np.sin(phi) - d) / (np.sin(phi) + d), k * np.cos(phi), k * np.sin(phi)))
    w = jnp.asarray(np.exp(-((phi - phi0) / dphi) ** 2 - 1j * k * (xc * np.cos(phi) - zc * np.sin(phi)))
                    * np.gradient(phi))

    @jax.jit
    def block(X, Z):                                              # X, Z: (chunk, 1), the slope coordinates
        up = jnp.exp(1j * kz * Z)
        return (jnp.exp(1j * kx * X) * (jnp.conj(up) + refl * up)) @ w

    def exact(x, z):
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        xp, zp = (x * c + z * s).ravel(), (-x * s + z * c).ravel()
        n = xp.size
        xp, zp = np.concatenate([xp, np.zeros(-n % chunk)]), np.concatenate([zp, np.zeros(-n % chunk)])
        out = [np.asarray(block(xp[i:i + chunk, None], zp[i:i + chunk, None])) for i in range(0, xp.size, chunk)]
        return np.concatenate(out)[:n].reshape(x.shape)
    return exact


class TestOrthogonalTerrainMap(unittest.TestCase):

    def test_half_space_map(self):
        xs = np.linspace(0, 5000, 501)
        hs = 150 * np.exp(-((xs - 2500) / 400) ** 2)
        tm = OrthogonalTerrainMap(xs, hs, x_max_m=5000, transition_m=400, smoothing_m=20)
        eta = np.arange(0, 700, 0.5)
        xi = np.arange(0, 5000, 5.0)
        m = tm.metrics(xi, eta)
        cos, hx, he = _fd_metrics(m, xi, eta)
        inner = (slice(2, -2), slice(2, int(tm.eta_lab / 0.5)))
        self.assertLess(np.abs(cos[inner]).max(), 1e-3)
        self.assertLess(np.abs(hx / m.h_xi - 1)[inner].max(), 1e-3)
        self.assertLess(np.abs(he / m.h_eta - 1)[inner].max(), 2e-3)
        np.testing.assert_allclose(m.z[:, 0], tm.boundary(m.x[:, 0]), atol=1e-9)
        np.testing.assert_allclose(m.x[:, -1], xi)
        np.testing.assert_allclose(m.z[:, -1], eta[-1] + tm.z_off)
        self.assertLess(np.abs(m.x[0]).max(), 1e-9)  # vertical starting trajectory

    def test_strip_map_interface(self):
        xs = np.linspace(0, 5000, 501)
        d = 200 - 120 * np.exp(-((xs - 2500) / 500) ** 2) + 0.02 * xs
        tm = OrthogonalTerrainMap(xs, d, x_max_m=5000, kind='strip', transition_m=300, smoothing_m=20,
                                  eta_b_m=float(np.ceil(d.max())))
        eta = np.arange(0, 700, 0.5)
        xi = np.arange(0, 5000, 10.0)
        m = tm.metrics(xi, eta)
        j_b = int(round(tm.eta_b / 0.5))
        np.testing.assert_allclose(m.z[:, j_b], tm.boundary(m.x[:, j_b]), atol=1e-9)
        np.testing.assert_allclose(m.z[:, 0], 0.0, atol=1e-9)
        # h_xi is continuous across the seabed level, h_eta is one-sided
        self.assertLess(np.abs(m.h_xi[:, j_b + 1] - m.h_xi[:, j_b - 1]).max(), 1e-2)
        self.assertTrue(np.all(m.h_eta_below > 0))

    def test_fourth_root_factors(self):
        """The flux-factor pairs use f(L1) / f(L2): what matters is the
        logarithmic derivative of the approximant, and that no pole or zero lies
        on the real axis (evanescent spectrum)."""
        L = np.linspace(-0.5, 0.2, 50)
        exact = 0.25 / (1 + L)
        for q, tol in ((2, 5e-2), (3, 5e-3)):
            f = fourth_root_factors(q)
            ld = sum(a / (1 + a * L) - b / (1 + b * L) for a, b in f)
            self.assertLess(np.max(np.abs(ld - exact) / exact), tol)
            for a, b in f:
                self.assertGreater(abs((-1 / a).imag), 1e-2)
                self.assertGreater(abs((-1 / b).imag), 1e-2)


class TestFlatGroundEquivalence(unittest.TestCase):

    def test_matches_rational_propagator(self):
        f = 3e8
        ws = ProxyWaveSpeedModel(TroposphereModel())
        order, beta, dx, dz, x_n, z_n = (6, 7), 2 * np.pi, 5.0, 0.25, 201, 801
        ref = RationalHelmholtzPropagator(order=order, beta=beta, dx_m=dx, dz_m=dz, x_n=x_n, z_n=z_n,
                                          x_grid_scale=10, z_grid_scale=4, freq_hz=f, wave_speed=ws)
        tm = OrthogonalTerrainMap([0, 3000], [0, 0], x_max_m=1000, transition_m=100.0, smoothing_m=10.0)
        med = TFMedium(k2_above=lambda x, z: (2 * np.pi * f / np.asarray(ws(jnp.asarray(z)))) ** 2)
        tables = TerrainFollowingHelmholtzPropagator.build_tables(tm, med, beta=beta, dxi=dx, deta=dz,
                                                                  x_n=x_n, z_n=z_n)
        tf = TerrainFollowingHelmholtzPropagator(order=order, beta=beta, dx_m=dx, dz_m=dz, x_n=x_n, z_n=z_n,
                                                 x_grid_scale=10, z_grid_scale=4, freq_hz=f, tables=tables,
                                                 terrain_map=tm)
        src = RWPGaussSourceModel(freq_hz=f, height_m=50, beam_width_deg=20, elevation_angle_deg=3)
        init = src.aperture(ref.z_computational_grid())
        a = np.asarray(ref.compute(init))
        b = np.asarray(tf.compute(init))
        self.assertLess(np.abs(a - b).max() / np.abs(a).max(), 1e-11)

    def test_output_rows_match_output_grid(self):
        """One output row per point of x_output_grid(), also when x_n is a multiple
        of the output stride."""
        f, beta, dx, dz, x_n, z_n = 3e8, 2 * np.pi, 5.0, 0.25, 200, 400
        tm = OrthogonalTerrainMap([0, 3000], [0, 0], x_max_m=1000, transition_m=30.0, smoothing_m=10.0)
        med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), beta ** 2, dtype=complex))
        tables = TerrainFollowingHelmholtzPropagator.build_tables(tm, med, beta=beta, dxi=dx, deta=dz,
                                                                  x_n=x_n, z_n=z_n)
        tf = TerrainFollowingHelmholtzPropagator(order=(3, 4), beta=beta, dx_m=dx, dz_m=dz, x_n=x_n, z_n=z_n,
                                                 x_grid_scale=10, z_grid_scale=4, freq_hz=f, tables=tables,
                                                 terrain_map=tm)
        out = tf.compute(jnp.zeros(z_n, dtype=complex))
        self.assertEqual(out.shape[0], len(tf.x_output_grid()))
        self.assertEqual(out.shape, tf.output_metrics()[0].shape)

    def test_dirichlet_row_after_jit(self):
        """Regression: after the pytree round trip of jax.jit the zero placeholder
        of the lower NLBC kernels must not switch the lower NLBC on."""
        ref = RationalHelmholtzPropagator(order=(3, 4), beta=2 * np.pi, dx_m=5.0, dz_m=0.25, x_n=60, z_n=400,
                                          x_grid_scale=1, z_grid_scale=1, freq_hz=3e8,
                                          wave_speed=ConstWaveSpeedModel(3e8))
        src = RWPGaussSourceModel(freq_hz=3e8, height_m=10, beam_width_deg=30, elevation_angle_deg=-10)
        f = np.asarray(ref.compute(src.aperture(ref.z_computational_grid())))
        self.assertLess(np.abs(f[:, 0]).max(), 1e-12 * np.abs(f).max())


class TestExactSlope(unittest.TestCase):
    """Complex-source-point beam reflected by a perfectly conducting 10 degree slope."""

    def test_reflected_beam(self):
        freq, k0 = 3e8, 2 * np.pi
        slope = np.tan(np.radians(10.0))
        exact = pec_slope_exact(k0, 10.0, -10.0, -50.0, 30.0)
        x_max = 250.0
        relief = slope * x_max
        xb = np.linspace(-2000, x_max + 2000, 4001)
        tm = OrthogonalTerrainMap(xb, slope * xb, x_max_m=x_max, transition_m=2.5 * relief, z_ref_m=relief,
                                  smoothing_m=0.0, mirror_start=False, dx_fine_m=0.5, pad_m=1500)
        med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), k0 ** 2, dtype=complex))
        z_top = relief + 2.5 * relief + 150
        kz_max = k0 * np.sin(np.radians(40.0))
        mp = HelmholtzMeshParams2D(x_size_m=x_max, z_size_m=z_top - relief, dx_output_m=5.0, dz_output_m=1.0)
        tf = TerrainFollowingHelmholtzPropagator.create(freq, tm, med, kz_max, (k0, k0), 0.1, mp,
                                                        rational_approx_order=(7, 8))
        x0, z0 = tf.initial_points()
        u = np.asarray(tf.compute(jnp.asarray(exact(x0, z0))))
        xo, zo = tf.output_metrics()
        ue = exact(xo, zo) * np.exp(-1j * tf.beta * np.asarray(tf.x_output_grid())[:, None])
        inside = zo < z_top - 50
        err_tf = np.abs(u - ue)[inside].max() / np.abs(ue[inside]).max()

        st = RationalHelmholtzPropagator.create(
            freq_hz=freq, wave_speed=ConstWaveSpeedModel(3e8), kz_max=kz_max, k_bounds=(k0, k0), precision=0.1,
            mesh_params=HelmholtzMeshParams2D(x_size_m=x_max, z_size_m=z_top, dx_output_m=5.0, dz_output_m=1.0),
            lower_terrain=PiecewiseLinearTerrainModel(np.array([0.0, x_max]), np.array([0.0, relief])),
            rational_approx_order=(7, 8))
        zg = np.asarray(st.z_computational_grid())
        us = np.asarray(st.compute(jnp.asarray(exact(np.zeros_like(zg), zg))))
        XX, ZZ = np.meshgrid(np.asarray(st.x_output_grid()), np.asarray(st.z_output_grid()), indexing='ij')
        ues = exact(XX, ZZ) * np.exp(-1j * st.beta * XX)
        ok = (ZZ > slope * XX + 2) & (ZZ < z_top - 50)
        err_st = np.abs(us - ues)[ok].max() / np.abs(ues[ok]).max()
        self.assertLess(err_tf, 5e-3)
        self.assertLess(10 * err_tf, err_st)


class TestImpedanceGround(unittest.TestCase):

    def test_compact_closure_reflection(self):
        """|R_h - R| <= 2 |1 - S/q| / (S/q), S = 3 sin q / (2 + cos q), for any passive ground."""
        theta = np.radians(np.linspace(0.5, 85, 200))
        for eps in (4 + 0.006j, 25 + 1.2j, 70 + 300j):
            for pol in ('H', 'V'):
                d = np.sqrt(eps - 1)
                d = d if pol == 'H' else d / eps
                r_exact = (np.sin(theta) - d) / (np.sin(theta) + d)
                for tau in (0.25, 0.5, 1.0):
                    q, g = tau * np.sin(theta), 1j * tau * d
                    p0, q0 = (4 * g / 3) / (1 - g / 3), (1 + g / 3) / (1 - g / 3)
                    r_h = -(np.exp(1j * q) - p0 - q0 * np.exp(-1j * q)) / (np.exp(-1j * q) - p0 - q0 * np.exp(1j * q))
                    sigma = 3 * np.sin(q) / (2 + np.cos(q)) / q
                    self.assertTrue(np.all(np.abs(r_h - r_exact) <= 2 * np.abs(1 - sigma) / sigma + 1e-12))

    def test_impedance_slope_exact(self):
        freq, k0 = 3e8, 2 * np.pi
        slope_deg, x_max = 10.0, 250.0
        slope = np.tan(np.radians(slope_deg))
        relief = slope * x_max
        xb = np.linspace(-2000, x_max + 2000, 4001)
        tm = OrthogonalTerrainMap(xb, slope * xb, x_max_m=x_max, transition_m=2.5 * relief, z_ref_m=relief,
                                  smoothing_m=0.0, mirror_start=False, dx_fine_m=0.5, pad_m=1500)
        med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), k0 ** 2, dtype=complex))
        z_top = relief + 2.5 * relief + 150
        mp = HelmholtzMeshParams2D(x_size_m=x_max, z_size_m=z_top - relief, dx_output_m=5.0, dz_output_m=1.0)
        eps = 25 + 1.2j
        for pol in ('H', 'V'):
            exact = impedance_slope_exact(k0, slope_deg, eps, pol, -50.0, 30.0)
            tf = TerrainFollowingHelmholtzPropagator.create(
                freq, tm, med, k0 * np.sin(np.radians(35.0)), (k0, k0), 0.1, mp, rational_approx_order=(7, 8),
                lower_bc='impedance', lower_impedance_alpha=impedance_alpha(k0, eps, pol))
            x0, z0 = tf.initial_points()
            u = np.asarray(tf.compute(jnp.asarray(exact(x0, z0))))
            xo, zo = tf.output_metrics()
            ue = exact(xo, zo) * np.exp(-1j * tf.beta * np.asarray(tf.x_output_grid())[:, None])
            inside = zo < z_top - 50
            err = np.abs(u - ue)[inside].max() / np.abs(ue[inside]).max()
            self.assertLess(err, 5e-3, pol)


class _ExactFieldSourceModel:
    """Source model for ``rwp_jax`` whose aperture is a prescribed field on the vertical
    line ``x = 0`` (zero below the ground)."""

    def __init__(self, freq_hz, field, polarization, max_angle_deg):
        self.freq_hz, self.field = freq_hz, field
        self.polarization, self.max_angle_deg = polarization, max_angle_deg

    def aperture(self, z):
        z = np.asarray(z)
        return jnp.asarray(np.where(z >= 0.0, self.field(np.zeros_like(z), z), 0.0))


def _rwp_model_on_grid(src, env, params, beta, dx, dz):
    """The staircase of ``rwp_jax`` on the prescribed steps and reference wavenumber instead
    of the grid its optimizer selects: the model that ``create_rwp_model`` builds is kept
    whole (medium, terrain, ground condition) and only its grid is replaced."""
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


class _SlopeCase:
    """One slope example of the AWPL letter (``awpl/scripts/slope_cases.py`` of the
    ``wave-propagation-papers`` repository): the exact reference, the coordinate map, the
    two solvers and the error metric."""

    FREQ, C0 = 3e8, 3e8
    K = 2 * np.pi * FREQ / C0
    GROUNDS = {'wet': 25 + 1.2j, 'dry': 4 + 0.006j, 'sea': 70 + 300j}       # relative permittivities at 300 MHz
    ORDER, PRECISION = (7, 8), 1e-2
    DX_OUT, DZ_OUT = 2.5, 0.25                                              # output steps, m

    def __init__(self, ground, pol, slope_deg, inc_deg, x_max):
        self.pec = ground == 'PEC'
        self.pol = 'H' if self.pec else pol
        self.eps = None if self.pec else self.GROUNDS[ground]
        self.s = np.tan(np.radians(slope_deg))
        self.x_max = float(x_max)
        relief = self.s * self.x_max
        self.L = 2.2 * relief
        self.z_top = relief + max(400.0, self.L + 100.0)
        self.z_size = self.z_top - relief
        # the xi domain starts left of the illuminated patch (the trajectories drift along the
        # slope while they descend through the transition layer) and ends 250 m past x_max
        self.x_min = -(np.sin(np.radians(slope_deg)) * self.L * 0.6 + 60.0)
        self.xi_span = self.x_max + 250.0 - self.x_min
        self.theta_max = abs(inc_deg) + 2 * slope_deg + 5.0                  # aperture, deg
        # the beam waist 300 m upstream of the domain, the impact point at mid-range
        t_abs = np.tan(np.radians(abs(inc_deg)))
        xs = -50.0 - 300.0 * np.cos(np.radians(inc_deg))
        zs = (self.s + t_abs) * (self.x_max / 2.0) - t_abs * xs
        self.exact = pec_slope_exact(self.K, slope_deg, inc_deg, xs, zs) if self.pec else \
            impedance_slope_exact(self.K, slope_deg, self.eps, self.pol, xs, zs, inc_deg)
        xb = np.linspace(self.x_min - 1600.0, self.x_max + 1600.0, 4001)
        self.tmap = OrthogonalTerrainMap(xb, self.s * xb, x_max_m=self.x_max, transition_m=self.L,
                                         z_ref_m=relief, smoothing_m=0.0, mirror_start=False,
                                         dx_fine_m=0.5, pad_m=1500.0, x_min_m=self.x_min)
        self.lower = {} if self.pec else dict(lower_bc='impedance',
                                              lower_impedance_alpha=impedance_alpha(self.K, self.eps, self.pol),
                                              impedance_closure='compact')

    def mask(self, x, z):
        """Evaluation region of the error: above the slope (2 m margin), below the top layer."""
        return (z >= self.s * x + 2.0) & (z < self.z_top - 50.0)

    def error(self, u, ue, m):
        return float(np.abs(u - ue)[m].max() / np.abs(ue)[m].max())

    def terrain_following(self):
        """The terrain-following solver on the grid of its optimizer: the error and the
        grid ``(beta, dxi, deta)``."""
        med = TFMedium(k2_above=lambda x, z: np.full(np.shape(z), self.K ** 2, dtype=complex))
        kz_max = min(1.15 * self.K * np.sin(np.radians(self.theta_max)), 0.97 * self.K)
        mp = HelmholtzMeshParams2D(x_size_m=self.xi_span, z_size_m=self.z_size,
                                   dx_output_m=self.DX_OUT, dz_output_m=self.DZ_OUT)
        p = TerrainFollowingHelmholtzPropagator.create(self.FREQ, self.tmap, med, kz_max, (self.K, self.K),
                                                       self.PRECISION, mp, rational_approx_order=self.ORDER,
                                                       upper_bc='nlbc', **self.lower)
        x0, z0 = p.initial_points()
        u = np.asarray(p.compute(jnp.asarray(self.exact(x0, z0))))
        x, z = p.output_metrics()
        ue = self.exact(x, z) * np.exp(-1j * float(p.beta) * (np.asarray(p.x_output_grid()) - p.x_min_m)[:, None])
        return self.error(u, ue, self.mask(x, z)), (float(p.beta), float(p.dx_m), float(p.dz_m))

    def staircase(self, beta, dx, dz):
        """The package staircase of ``rwp_jax`` on the Cartesian domain ``[0, x_max] x [0, z_top]``
        with the steps and the reference wavenumber of the terrain-following run, started
        from the exact field on ``x = 0``."""
        terrain = PiecewiseLinearTerrainModel(np.array([0.0, self.x_max]), np.array([0.0, self.s * self.x_max]))
        material = None if self.pec else GroundMaterial(eps=self.eps.real, sigma=self.eps.imag / (60.0 * (self.C0 / self.FREQ)))
        env = TroposphereModel(M0=0.0, slope=0.0, terrain=terrain, ground_material=material)    # homogeneous troposphere
        src = _ExactFieldSourceModel(self.FREQ, self.exact, self.pol, self.theta_max)
        params = RWPComputationalParams(max_range_m=self.x_max, max_height_m=self.z_top, max_angle_deg=self.theta_max,
                                        dx_m=self.DX_OUT, dz_m=self.DZ_OUT, precision=self.PRECISION)
        params.rational_approx_order = self.ORDER
        model = _rwp_model_on_grid(src, env, params, beta, dx, dz)
        f = RWPField(x_grid=model.x_output_grid(), z_grid=model.z_output_grid(), freq_hz=self.FREQ,
                     field=model.compute(src.aperture(model.z_computational_grid())))
        X, Z = np.meshgrid(f.x_grid, f.z_grid, indexing='ij')
        ue = self.exact(X, Z) * np.exp(-1j * float(model.beta) * X)
        return self.error(np.asarray(f.field), ue, self.mask(X, Z))


# the slope cases of the AWPL letter need about seven minutes and up to 10 GB of memory
SLOW = os.environ.get('TEST_SLOW', '').lower() not in ('', '0', 'false', 'no', 'off')


@unittest.skipUnless(SLOW, 'set TEST_SLOW=1: about seven minutes and up to 10 GB of memory')
class TestAwplSlopeCases(unittest.TestCase):
    """The eight slope examples of the AWPL letter (Table I; ``awpl/scripts/slope_cases.py``
    of the ``wave-propagation-papers`` repository).

    A Gaussian beam at 300 MHz in a homogeneous medium meets the plane slope
    ``z = x tan(theta_s)`` at the elevation ``inc`` < 0.  The exact field is a
    complex-source-point beam and its mirror image (perfect conductor) or a superposition
    of plane waves with the Leontovich reflection coefficient (impedance ground).  The
    terrain-following solver runs on the grid of its optimizer for the precision 1e-2,
    with the Pade approximant (7,8) and the NLBC on top; the package staircase runs on
    the same grid (the same steps, reference wavenumber and approximant).  The error is
    ``max |u - u_exact| / max|u_exact|`` above the slope, below the top 50 m of the domain.

    Table I: the terrain-following error is 2.3e-3 or less, up to a reflected beam at 70
    degrees; the staircase error (0.11--0.51) is two to three orders of magnitude larger.
    """

    def _check(self, *case):
        c = _SlopeCase(*case)
        err_tf, (beta, dx, deta) = c.terrain_following()
        err_st = c.staircase(beta, dx, deta)
        self.assertLess(err_tf, 5e-3)
        self.assertLess(10 * err_tf, err_st)

    def test_pec_h_slope_10_beam_10(self):
        self._check('PEC', 'H', 10.0, -10.0, 600.0)

    def test_pec_h_slope_20_beam_10(self):
        self._check('PEC', 'H', 20.0, -10.0, 500.0)

    def test_pec_h_slope_30_beam_10(self):
        self._check('PEC', 'H', 30.0, -10.0, 400.0)

    def test_pec_h_slope_20_beam_25(self):
        self._check('PEC', 'H', 20.0, -25.0, 500.0)

    def test_wet_h_slope_10_beam_10(self):
        self._check('wet', 'H', 10.0, -10.0, 600.0)

    def test_wet_v_slope_10_beam_5(self):
        self._check('wet', 'V', 10.0, -5.0, 600.0)

    def test_dry_v_slope_20_beam_10(self):
        self._check('dry', 'V', 20.0, -10.0, 500.0)

    def test_sea_v_slope_5_beam_5(self):
        self._check('sea', 'V', 5.0, -5.0, 600.0)


class TestFrontEnds(unittest.TestCase):

    def test_rwp_transform(self):
        xs = np.linspace(0, 3000, 61)
        hs = 60 * np.exp(-((xs - 1500) / 300) ** 2) + 20
        env = TroposphereModel(terrain=PiecewiseLinearTerrainModel(xs, hs))
        src = RWPGaussSourceModel(freq_hz=1e8, height_m=60, beam_width_deg=10)
        p = RWPComputationalParams(max_range_m=3000, max_height_m=400, dx_m=50, dz_m=2)
        p.terrain_method = 'transform'
        f = rwp_forward_task(src, env, p)
        self.assertIsInstance(f, TerrainFollowingRWPField)
        self.assertTrue(np.all(np.isfinite(f.field)))
        # the lowest row lies on the (smoothed) terrain, the top row is Cartesian
        np.testing.assert_allclose(f.z_phys[:, 0], np.interp(f.x_phys[:, 0], f.terrain_x, f.terrain_z), atol=1e-6)
        np.testing.assert_allclose(f.x_phys[:, -1], f.x_grid, atol=1e-9)
        pl = f.path_loss()
        self.assertEqual(pl.field.shape, f.field.shape)
        grid = f.on_regular_grid(np.array([1000.0, 2000.0]), np.array([100.0, 200.0, 300.0]))
        self.assertTrue(np.all(np.isfinite(grid)))

    def test_rwp_transform_impedance(self):
        xs = np.linspace(0, 3000, 61)
        hs = 60 * np.exp(-((xs - 1500) / 300) ** 2) + 20
        src = RWPGaussSourceModel(freq_hz=1e8, height_m=60, beam_width_deg=10, polarization='V')
        p = RWPComputationalParams(max_range_m=3000, max_height_m=400, dx_m=50, dz_m=2)
        p.terrain_method = 'transform'
        pec = rwp_forward_task(src, TroposphereModel(terrain=PiecewiseLinearTerrainModel(xs, hs)), p)
        f = rwp_forward_task(src, TroposphereModel(terrain=PiecewiseLinearTerrainModel(xs, hs),
                                                   ground_material=GroundMaterial(eps=15, sigma=0.005)), p)
        self.assertTrue(np.all(np.isfinite(f.field)))
        # a lossy ground absorbs: the field near the ground behind the hill is weaker than over PEC
        self.assertLess(np.abs(f.field[-1, :5]).max(), np.abs(pec.field[-1, :5]).max())

    def test_rwp_transform_range_dependent_ground(self):
        """One material per terrain sample: the Leontovich condition of every column.
        A uniform array is the scalar material.  Where the material changes, the field
        before the change is that of the first material (a one-way march has no wave
        going back) and differs from both uniform fields after it."""
        xs = np.linspace(0, 3000, 61)
        hs = 60 * np.exp(-((xs - 1500) / 300) ** 2) + 20
        terrain = PiecewiseLinearTerrainModel(xs, hs)
        src = RWPGaussSourceModel(freq_hz=1e8, height_m=60, beam_width_deg=10, polarization='V')
        p = RWPComputationalParams(max_range_m=3000, max_height_m=400, dx_m=50, dz_m=2)
        p.terrain_method = 'transform'
        sea, dry = dict(eps=70, sigma=4), dict(eps=4, sigma=0)
        uniform = {name: np.asarray(rwp_forward_task(src, TroposphereModel(terrain=terrain, ground_material=GroundMaterial(**m)), p).field)
                   for name, m in (('sea', sea), ('dry', dry))}
        sea_array = GroundMaterial(eps=np.full(xs.size, sea['eps']), sigma=np.full(xs.size, sea['sigma']))
        f = rwp_forward_task(src, TroposphereModel(terrain=terrain, ground_material=sea_array), p)
        np.testing.assert_allclose(np.asarray(f.field), uniform['sea'], rtol=1e-9, atol=1e-12 * np.abs(uniform['sea']).max())

        n_sea = 31                                    # sea up to the hilltop, dry ground beyond
        land = np.arange(xs.size) >= n_sea
        mixed = rwp_forward_task(src, TroposphereModel(terrain=terrain, ground_material=GroundMaterial(
            eps=np.where(land, dry['eps'], sea['eps']), sigma=np.where(land, dry['sigma'], sea['sigma']))), p)
        mixed = np.asarray(mixed.field)
        before, after = np.asarray(f.x_phys)[:, 0] < xs[n_sea] - 100.0, np.asarray(f.x_phys)[:, 0] > xs[n_sea] + 500.0
        self.assertLess(np.abs(mixed[before] - uniform['sea'][before]).max(), 1e-9 * np.abs(uniform['sea'][before]).max())
        for name in ('sea', 'dry'):
            rel = np.linalg.norm(np.abs(mixed[after]) - np.abs(uniform[name][after])) / np.linalg.norm(np.abs(uniform[name][after]))
            self.assertGreater(rel, 1e-3, f'the mixed ground differs from uniform {name} by {rel:.2e} only')

        # one material per terrain sample, and only for the terrain-following solver
        with self.assertRaises(ValueError):
            rwp_forward_task(src, TroposphereModel(terrain=terrain, ground_material=GroundMaterial(
                eps=np.full(xs.size - 1, sea['eps']), sigma=np.full(xs.size - 1, sea['sigma']))), p)
        p.terrain_method = 'staircase'
        with self.assertRaises(NotImplementedError):
            create_rwp_model(src, TroposphereModel(terrain=terrain, ground_material=sea_array), p)
        with self.assertRaises(NotImplementedError):
            create_rwp_ssf_model(src, TroposphereModel(terrain=terrain, ground_material=sea_array), p)

    def test_rwp_transform_beta_column(self):
        # one reference wavenumber per class of columns, absorbing top: same field as the global
        # beta with the NLBC, on a coarser range grid
        xs = np.linspace(0, 3000, 61)
        hs = 150 * np.exp(-((xs - 1500) / 250) ** 2) + 20
        env = TroposphereModel(terrain=PiecewiseLinearTerrainModel(xs, hs),
                               ground_material=GroundMaterial(eps=15, sigma=0.005))
        src = RWPGaussSourceModel(freq_hz=1e8, height_m=60, beam_width_deg=10, elevation_angle_deg=3,
                                  polarization='V')
        p = RWPComputationalParams(max_range_m=3000, max_height_m=600, max_angle_deg=30, dx_m=25, dz_m=1)
        p.terrain_method = 'transform'
        p.terrain_transition_m = 400
        p.terrain_smoothing_m = 50
        p.terrain_slope_aperture = False
        ref = rwp_forward_task(src, env, p)
        p.terrain_beta_mode = 'column'
        p.terrain_absorb_m = 200.0
        col = rwp_forward_task(src, env, p)
        n = ref.field.shape[1]
        np.testing.assert_allclose(col.z_phys[:, :n], ref.z_phys, atol=1e-6)
        pl_ref, pl_col = ref.path_loss().field, col.path_loss().field[:, :n]
        inside = (ref.z_phys < 500) & (ref.x_phys > 200) & (pl_ref < 130)
        self.assertLess(np.median(np.abs(pl_col - pl_ref)[inside]), 0.05)

    def test_rwp_transform_stretched_nlbc(self):
        # a beam leaving through the top of a strongly stretched grid: the NLBC derived for the
        # stretched exterior gives the solution of a taller domain on the same grid
        xs = np.linspace(0, 2000, 401)
        hs = 60 * np.exp(-0.5 * ((xs - 1000) / 200) ** 2)
        z = np.array([0.0, 500.0])
        env = TroposphereModel(N_profile=PiecewiseLinearNProfileModel.create_from_M_profile(z, 0.118 * z), M0=0.0,
                               slope=0.118, terrain=PiecewiseLinearTerrainModel(xs, hs),
                               ground_material=GroundMaterial(eps=25, sigma=0.02))
        src = RWPGaussSourceModel(freq_hz=1e8, height_m=30, beam_width_deg=10, elevation_angle_deg=15,
                                  polarization='V')

        def run(top):
            p = RWPComputationalParams(max_range_m=2000, max_height_m=top, max_angle_deg=30, dx_m=25, dz_m=1)
            p.terrain_method = 'transform'
            p.terrain_transition_m = 200
            p.terrain_smoothing_m = 50
            p.terrain_slope_aperture = False
            p.terrain_upper_stretch = True
            p.terrain_upper_stretch_start_m = 250.0
            p.terrain_upper_stretch_ramp_m = 600.0
            p.terrain_upper_stretch_s_top = 4.0
            return rwp_forward_task(src, env, p)
        f, tall = run(600.0), run(1000.0)
        n = f.field.shape[1]
        np.testing.assert_allclose(tall.z_phys[:, :n], f.z_phys, atol=1e-6)
        a, b = np.abs(f.field), np.abs(tall.field[:, :n])
        inside = b > 1e-3 * b.max()
        self.assertGreater(a[-1, -20:].max(), 0.1 * a[-1].max())    # the beam reaches the top
        self.assertLess(np.max(np.abs(a - b)[inside] / b[inside]), 1e-5)

    def test_uwa_transform(self):
        x_b = np.array([0.0, 1000.0, 3000.0, 4000.0])
        d_b = np.array([150.0, 150.0, 80.0, 80.0])
        env = UnderwaterEnvironmentModel(
            layers=[UnderwaterLayerModel(height_m=150.0, sound_speed_profile_m_s=LinearSlopeWaveSpeedModel(1500, 0)),
                    UnderwaterLayerModel(height_m=1e3, sound_speed_profile_m_s=LinearSlopeWaveSpeedModel(1700, 0),
                                         density=1.5, attenuation_dm_lambda=0.5)],
            bathymetry=PiecewiseLinearTerrainModel(x_b, d_b))
        src = UWAGaussSourceModel(freq_hz=50.0, depth_m=60.0, beam_width_deg=20)
        p = UWAComputationalParams(max_range_m=4000, dx_m=20, dz_m=1)
        p.terrain_method = 'transform'
        res = uwa_forward_task(src, env, p)
        self.assertTrue(np.all(np.isfinite(res.field)))
        self.assertEqual(res.x_phys.shape, res.field.shape)


if __name__ == '__main__':
    unittest.main()
