"""Knife-edge physics, short spectral comparisons and full notebook regressions."""
import jax.numpy as jnp
import numpy as np
import pytest

from pywaveprop.helmholtz_jax import ConstWaveSpeedModel, RationalHelmholtzPropagator, RobinBC
from pywaveprop.kediffraction import KnifeEdgeDiffractionCalculator
from pywaveprop.rwp_jax import (KnifeEdge, RWPComputationalParams, RWPGaussSourceModel,
                                TroposphereModel, create_rwp_model)
from tests.pywaveprop_jax import reporting
from tests.pywaveprop_jax.pe_test_utils import (K0, X, Z, aperture, beam_setup, gaussian_beam,
                                               model, report, sample_field)


def test_reflection_and_shadow():
    prop = model()
    u = aperture(prop)
    edge = KnifeEdge(10., 20.)
    forward = prop.compute_with_edges(u, [edge])
    reflected = prop.compute_with_edges(u, [edge], reflections=1)
    np.testing.assert_allclose(forward[5:], 0., atol=1e-12)
    np.testing.assert_allclose(reflected[5:], 0., atol=1e-12)
    assert np.linalg.norm(reflected[:5] - forward[:5]) > 1.
    np.testing.assert_allclose(prop.compute_with_edges(u, [edge], reflections=2), reflected)
    with pytest.raises(ValueError):
        prop.compute_with_edges(u, [edge, edge])


def test_half_plane_fresnel_limit():
    # A symmetric beam bisected by a half plane has half the on-axis
    # amplitude after propagation, up to the single sample at the edge.
    prop = RationalHelmholtzPropagator(
        order=(2, 3), beta=2*np.pi, dx_m=1., dz_m=.25, x_n=120, z_n=401,
        x_grid_scale=1, z_grid_scale=1, freq_hz=3e8,
        wave_speed=ConstWaveSpeedModel(3e8), upper_bc=RobinBC())
    u = jnp.exp(-((prop.z_computational_grid()-50)/14)**2)
    open_field = prop.compute(u)
    shadow = prop.compute_with_edges(u, [KnifeEdge(40, 50)])
    assert abs(shadow[100, 200]/open_field[100, 200]) == pytest.approx(.5, abs=.02)


@pytest.mark.parametrize("edges", [
    pytest.param((), id="clear"),
    pytest.param((KnifeEdge(40, 10),), id="single"),
    pytest.param((KnifeEdge(40, 10), KnifeEdge(66, 8)), id="double"),
])
def test_thin_screen_amplitude(request, edges):
    scenario = ("clear path", "one screen", "two screens")[len(edges)]
    with report(request, f"JAX PE vs KnifeEdgeDiffractionCalculator — {scenario}",
                "Compare amplitudes against the thin-body integral equation solution. "
                "The plots show all ranges. The checks exclude the near field from 35 to 70 m.") as rep:
        src, prop = gaussian_beam()
        beam_setup(rep, src, prop)
        env = TroposphereModel(M0=0., slope=0., knife_edges=edges)
        calculator = KnifeEdgeDiffractionCalculator(src, env, max_range_m=100, x_grid_m=X, z_grid_m=Z)
        spectrum = calculator.ts.p_computational_grid
        np.testing.assert_allclose([spectrum.min(), spectrum.max()], [-K0, K0])
        rep.params("Screen configuration", screens_range_height_m=[(e.x_m, e.z_max_m) for e in edges],
                   reflection_sweeps=2 if edges else 0, p_grid_size=calculator.ts.params.p_grid_size,
                   max_propagation_angle_deg=90)
        reference = calculator.calculate().field
        result = sample_field(src, prop, edges)
        rep.data(x_grid=X, z_grid=Z, reference=reference, result=result)
        solutions = {"Two sweeps" if edges else "JAX PE": result}
        if len(edges) == 2:
            solutions["GMRES"] = sample_field(src, prop, edges, solver="gmres")
            rep.data(gmres=solutions["GMRES"])

        rep.cuts("Amplitude and difference at the three receiver heights.",
                 {"Thin-body solution": reference, **solutions}, X, Z, heights=Z)
        for solver, field in solutions.items():
            difference = np.abs(field) - np.abs(reference)
            rep.lines(f"{solver} amplitude error at each receiver height.", X,
                      {f"{solver}, {z:g} m": abs(difference[:, i]) for i, z in enumerate(Z)},
                      xlabel="Range (m)", ylabel="Absolute amplitude error")
            for label, region in (("x < 35 m", X < 35.), ("x > 70 m", X > 70.)):
                error = np.linalg.norm(difference[region]) / np.linalg.norm(np.abs(reference[region]))
                rep.check(f"{solver} relative amplitude L2 error at {label}", error, "<", .15 if edges else .01)
        rep.assert_all()


def plot_comparison(rep, x, z, edges, pe, ref):
    if not reporting.ENABLED:
        return
    import matplotlib.pyplot as plt

    peak = ref.max()

    def db(amplitude):
        return 20 * np.log10(np.maximum(amplitude / peak, 1e-5))

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, title, amplitude in zip(axes[:2], ["Converged JAX PE", "Thin-body reference"], [pe, ref]):
        image = ax.pcolormesh(x, z, db(amplitude).T, cmap="jet", vmin=-60, vmax=0, shading="auto")
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label="Relative amplitude (dB)")
    diff = axes[2].pcolormesh(x, z, (100 * (pe - ref) / peak).T, cmap="seismic",
                              vmin=-1, vmax=1, shading="auto")
    axes[2].set(title="JAX PE − reference", xlabel="Range (m)")
    fig.colorbar(diff, ax=axes[2], extend="both", label="% of reference peak")
    for ax in axes:
        ax.set_ylabel("Height (m)")
        for edge in edges:
            ax.vlines(edge.x_m, 0, edge.z_max_m, color="black" if ax is axes[2] else "white")
    rep.figure(fig, "Signed amplitude differences saturate at ±1% of the reference peak.")

    if len(edges) < 5:
        height = 50 if len(edges) == 1 else 51
        j = np.argmin(abs(z - height))
        rep.lines(f"Horizontal cut at {height} m.", x,
                  {"Reference": db(ref[:, j]), "JAX PE": db(pe[:, j])},
                  xlabel="Range (m)", ylabel="Relative amplitude (dB)")
    else:
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5))
        for ax, distance in zip(axes, [175, 700]):
            i = np.argmin(abs(x - distance))
            ax.plot(db(ref[i]), z, label="Reference")
            ax.plot(db(pe[i]), z, "--", label="JAX PE")
            ax.set(title=f"Range {distance} m", xlabel="Relative amplitude (dB)", xlim=(-80, 2))
            ax.legend()
        axes[0].set_ylabel("Height (m)")
        rep.figure(fig, "Vertical cuts in the first and last gaps.")


# Notebook relative L2 errors in percent, ordered by increasing range.
@pytest.mark.slow
@pytest.mark.parametrize("geometry, notebook_pct", [
    pytest.param([(500, 50)], [1.65, 2.78], id="one"),
    pytest.param([(200, 50), (800, 50)], [3.44, 4.64, 4.80], id="two"),
    pytest.param([(100, 25), (200, 50), (300, 75), (600, 50), (800, 125)],
                 [2.56, 2.57, 6.22, 5.67, 5.50, 7.33], id="five"),
])
def test_knife_edges(request, geometry, notebook_pct):
    edges = tuple(KnifeEdge(x, height) for x, height in geometry)
    case = request.node.callspec.id
    with reporting.TestReport(
        "test_knife_edges", suffix=case,
        title=f"JAX PE vs KnifeEdgeDiffractionCalculator — {case} knife edge{'s' if len(edges) > 1 else ''}",
        description="Recompute both fields on the notebook grid. Each interval excludes 5 m at either end "
                    "and includes all sampled heights. The regression limit allows 0.1 percentage points "
                    "above the notebook error. The separate accuracy target is below 3%.",
    ) as rep:
        src = RWPGaussSourceModel(freq_hz=300e6, height_m=50, beam_width_deg=15)
        env = TroposphereModel(M0=0., slope=0., knife_edges=edges)
        params = RWPComputationalParams(max_range_m=1000, max_height_m=150, dx_m=1., dz_m=.5)
        params.rational_approx_order = (5, 6)
        model = create_rwp_model(src, env, params)
        x, z = np.asarray(model.x_output_grid()), np.asarray(model.z_output_grid())
        np.testing.assert_array_equal(x, np.arange(1001))
        np.testing.assert_array_equal(z, np.arange(301) * .5)
        rep.params("Gaussian beam over PEC", frequency_hz=src.freq_hz, height_m=src.height_m,
                   beam_width_deg=src.beam_width_deg, screens_range_height_m=geometry,
                   order=model.order, dx_m=model.dx_m, dz_m=model.dz_m)
        initial = src.aperture(model.z_computational_grid())
        baseline = model.compute_with_edges(initial, edges, reflections=2)
        if len(edges) == 1:
            field = model.compute_with_edges(initial, edges, reflections=1)
            rep.check("Maximum change after second sweep", float(np.max(np.abs(baseline - field))), "<", 1e-10)
        else:
            field, residual = model.compute_with_edges(
                initial, edges, reflection_solver="gmres", tolerance=1e-7, return_residual=True)
            rep.check("GMRES relative reflection residual", float(residual), "<=", 1e-7)

        calculator = KnifeEdgeDiffractionCalculator(src, env, max_range_m=1000, x_grid_m=x, z_grid_m=z)
        rep.params("Spectral reference", max_p_k0=calculator.ts.params.max_p_k0,
                   p_grid_size=calculator.ts.params.p_grid_size)
        rep.check("Full angular spectrum", calculator.ts.params.max_p_k0, "==", 1.)
        ref = np.abs(calculator.calculate().field)
        pe, two_sweeps = np.abs(field), np.abs(baseline)
        assert np.isfinite(ref).all() and np.isfinite(pe).all() and np.isfinite(two_sweeps).all()
        rep.data(x_grid=x, z_grid=z, reference=ref, converged=pe, two_sweeps=two_sweeps)
        plot_comparison(rep, x, z, edges, pe, ref)

        boundaries = [x[0], *(edge.x_m for edge in edges), x[-1]]
        rows = []
        for left, right, expected in zip(boundaries[:-1], boundaries[1:], notebook_pct, strict=True):
            inside = (x > left + 5) & (x < right - 5)
            scale = np.linalg.norm(ref[inside])
            assert scale > 0
            before, error = [100 * np.linalg.norm(a[inside] - ref[inside]) / scale for a in (two_sweeps, pe)]
            interval = f"{left:g}–{right:g} m"
            rows.append([interval, before, error, expected, "yes" if error < 3 else "no"])
            rep.check(f"Relative amplitude L2 error at {interval}", error, "<", expected + .1, "%")
        rep.table("Relative amplitude error", ["Range", "Two sweeps (%)", "Converged (%)",
                                                "Notebook (%)", "Below 3%?"], rows)
        rep.assert_all()
