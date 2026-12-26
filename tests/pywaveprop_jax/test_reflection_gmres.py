"""Matrix-free reflection solve on the Cartesian JAX propagator."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pywaveprop.helmholtz_jax import KnifeEdge
from pywaveprop import rwp_jax
from tests.pywaveprop_jax.pe_test_utils import aperture, model


def test_single_screen_and_empty_path():
    prop = model()
    u = aperture(prop)
    for edges in ([], [KnifeEdge(10., 6.)]):
        actual, residual = prop.compute_with_edges(u, edges, reflection_solver="gmres", return_residual=True)
        expected = prop.compute_with_edges(u, edges, reflections=1)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert residual < 1e-12


def test_gmres_matches_sweeps_and_supports_aperture_gradient():
    prop = model()
    edges = [KnifeEdge(4., 1.), KnifeEdge(12., 1.)]
    u = aperture(prop)

    def solve(initial):
        return prop.compute_with_edges(initial, edges, reflection_solver="gmres",
                                       tolerance=1e-9, return_residual=True)

    field, residual = solve(u)
    assert residual <= 1e-9
    expected = prop.compute_with_edges(u, edges, reflections=12)
    np.testing.assert_allclose(field, expected, atol=1e-8)
    zero, residual = solve(0*u)
    np.testing.assert_array_equal(zero, 0)
    assert residual == 0.
    derivative = jax.grad(lambda scale: jnp.linalg.norm(solve(scale*u)[0]))(1.)
    assert derivative == pytest.approx(float(jnp.linalg.norm(field)))


def test_gmres_failure_and_invalid_settings():
    prop = model()
    u = aperture(prop)
    edges = [KnifeEdge(4., 4.), KnifeEdge(12., 5.)]

    def underresolved(model, initial):
        return model.compute_with_edges(initial, edges, reflection_solver="gmres",
                                        gmres_restart=1, gmres_maxiter=1, return_residual=True)

    with pytest.raises(RuntimeError, match="relative residual"):
        underresolved(prop, u)
    field, residual = jax.jit(underresolved)(prop, u)
    assert residual > 1e-7
    assert jnp.isnan(field).all()
    for options in [dict(reflection_solver="invalid"), dict(return_residual=True),
                    dict(reflection_solver="gmres", reflections=1),
                    dict(reflection_solver="gmres", gmres_restart=0),
                    dict(reflection_solver="gmres", gmres_maxiter=0)]:
        with pytest.raises(ValueError):
            prop.compute_with_edges(u, edges, **options)


def test_rwp_gmres(monkeypatch):
    prop = model()
    monkeypatch.setattr(rwp_jax, "create_rwp_model", lambda *args: prop)
    src = rwp_jax.RWPGaussSourceModel(freq_hz=3e8, height_m=5., beam_width_deg=15.)
    env = rwp_jax.TroposphereModel(M0=0., slope=0., knife_edges=(KnifeEdge(4., 4.), KnifeEdge(12., 5.)))
    params = rwp_jax.RWPComputationalParams(max_range_m=19., dx_m=2., dz_m=.25,
                                             reflection_solver="gmres", reflection_tolerance=1e-8)
    field = rwp_jax.rwp_forward_task(src, env, params)
    u = src.aperture(prop.z_computational_grid())
    expected = prop.compute_with_edges(u, env.knife_edges, reflection_solver="gmres", tolerance=1e-8)
    np.testing.assert_allclose(field.field, expected)
