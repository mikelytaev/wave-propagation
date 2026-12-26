"""Cartesian rational solver invariants, independent of any previous backend."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pywaveprop.helmholtz_jax import RangeDependentProfile, RobinBC
from pywaveprop.rwp_jax import RangeDependentNProfileModel, TroposphereModel, ProxyWaveSpeedModel
from pywaveprop.uwa_jax import (UnderwaterEnvironmentModel, UnderwaterLayerModel,
                                ProxyWaveSpeedModel as AcousticSpeed, ProxyRhoModel)
from tests.pywaveprop_jax.pe_test_utils import aperture, model


def test_range_columns():
    profile = RangeDependentNProfileModel([0., 2., 19.], [0., 20.],
                                          [[0., 0.], [100., 100.], [0., 0.]])
    prop = model(ProxyWaveSpeedModel(TroposphereModel(N_profile=profile, M0=0., slope=0.)))
    assert np.allclose(prop.het_row(1), prop.het_row(2) / 2)
    assert np.allclose(prop.het_row(2), 1.0001**2-1)
    assert np.allclose(prop.het_row(19), 0.)
    assert not np.allclose(prop.compute(aperture(prop)), model().compute(aperture(prop)))


def test_density_and_speed():
    speed = RangeDependentProfile([0., 19.], [0., 20.], [[3e8]*2, [2.99e8]*2])
    rho = RangeDependentProfile([0., 10.], [0., 20.], [[1., 1.], [1., 2.]])
    env = UnderwaterEnvironmentModel([UnderwaterLayerModel(20., speed, density=rho)])
    prop = model(AcousticSpeed(env), rho=ProxyRhoModel(env))
    assert prop.rho_columns[1][1, 0] == pytest.approx(1 + .125/20)
    assert np.isfinite(prop.compute(aperture(prop))).all()


def test_robin_grid_and_gradient():
    prop = model(lower_bc=RobinBC(a=0., b=1.))
    u = aperture(prop)
    field = prop.compute(u)
    assert field.shape == (len(prop.x_output_grid()), len(prop.z_output_grid()))
    np.testing.assert_allclose(field[1:, 0], field[1:, 1], atol=1e-10)
    assert jax.grad(lambda a: jnp.linalg.norm(prop.compute(a*u)))(1.) == pytest.approx(
        float(jnp.linalg.norm(field)))


def test_second_order_array():
    from pywaveprop.rwp_jax import RWPVerticalArray
    prop = model(z_order=2)
    src = RWPVerticalArray(3e8, (2., 4.), (1., 1j), 20.)
    u = src.aperture(prop.z_computational_grid())
    assert abs(u[0]) < 1e-12
    assert np.isfinite(prop.compute(u)).all()


def test_vertical_pec():
    from pywaveprop.rwp_jax import RWPComputationalParams, RWPGaussSourceModel, create_rwp_model
    src = RWPGaussSourceModel(freq_hz=300e6, height_m=10., beam_width_deg=10., polarization="V")
    params = RWPComputationalParams(max_range_m=100., max_height_m=50., dx_m=5., dz_m=1.)
    params.rational_approx_order = (1, 2)
    prop = create_rwp_model(src, TroposphereModel(slope=0., M0=0.), params)
    assert prop.lower_impedance[0] == 0.
    assert abs(prop.compute(src.aperture(prop.z_computational_grid()))[-1, 0]) > 1e-6


def test_common_layer_knots():
    profile = RangeDependentProfile([0., 19.], [0., 10.], [[3e8]*2, [2.99e8]*2])
    env = UnderwaterEnvironmentModel([UnderwaterLayerModel(10., profile),
                                      UnderwaterLayerModel(10., profile)])
    prop = model(AcousticSpeed(env))
    assert np.isfinite(prop.het_row(19)).all()


def test_unsupported_range_solver():
    from pywaveprop.rwp_jax import RWPComputationalParams, RWPGaussSourceModel, create_rwp_model
    profile = RangeDependentNProfileModel([0., 19.], [0., 20.], [[0., 0.], [1., 1.]])
    params = RWPComputationalParams(max_range_m=19., dx_m=1., dz_m=.25)
    params.approx_method = "ssw"
    src = RWPGaussSourceModel(freq_hz=3e8, height_m=5., beam_width_deg=10.)
    with pytest.raises(NotImplementedError, match="Range-dependent"):
        create_rwp_model(src, TroposphereModel(N_profile=profile), params)
