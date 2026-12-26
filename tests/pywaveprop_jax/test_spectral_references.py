"""WaveNumberIntegrator checks against a Hankel solution and JAX PE."""
import numpy as np
from scipy.special import hankel1

from tests.pywaveprop_jax.pe_test_utils import K0, X, Z, beam_setup, gaussian_beam, report, sample_field
from tests.references import DeltaFunction, WaveNumberIntegrator, WaveNumberIntegratorParams


def comparison(rep, result, reference, label, reference_label):
    rep.data(x_grid=X, z_grid=Z, result=result, reference=reference)
    rep.cuts("Amplitude and difference at the three receiver heights.",
             {reference_label: reference, label: result}, X, Z, heights=Z)
    residual = result - reference
    rep.lines("Error magnitude at each receiver height.", X,
              {f"{z:g} m": abs(residual[:, i]) for i, z in enumerate(Z)},
              xlabel="Range (m)", ylabel="Absolute complex error")


def test_wavenumber_point_source(request):
    with report(request, "WaveNumberIntegrator vs Hankel solution",
                "Check the spectral point-source field against the outgoing free-space Green function. "
                "The tolerance applies at every receiver.") as rep:
        params = WaveNumberIntegratorParams(fcc_tol=1e-5, x_grid_m=X, z_computational_grid_m=np.arange(31.),
                                            z_out_grid_m=Z, max_p_k0=2.)
        rep.params("Point source", source_height_m=4., k0=K0, alpha=params.alpha,
                   fcc_tol=params.fcc_tol, max_p_k0=params.max_p_k0)
        result = WaveNumberIntegrator(K0, DeltaFunction(4.), params).calculate()
        radius = np.hypot(X[:, None], Z-4.)
        k = K0*np.sqrt(1 + 1j*params.alpha)
        expected = -1j*np.sqrt(2*np.pi)/4 * hankel1(0, k*radius)
        comparison(rep, result, expected, "WaveNumberIntegrator", "Hankel")
        rep.check("Maximum pointwise relative error", np.max(abs(result-expected)/abs(expected)), "<=", 1e-5)
        rep.assert_all()


def test_wavenumber_gaussian_beam(request):
    with report(request, "JAX PE vs WaveNumberIntegrator",
                "Compare complex Gaussian beam fields over perfectly conducting ground. "
                "The JAX carrier phase is restored and the spectral Fourier normalization is removed.") as rep:
        src, model = gaussian_beam()
        beam_setup(rep, src, model)
        params = WaveNumberIntegratorParams(
            fcc_tol=1e-5, x_grid_m=X, z_computational_grid_m=np.arange(0., 30., .25),
            z_out_grid_m=Z, max_p_k0=1.5, alpha_compensate=True, lower_refl_coef=lambda angle: -1.)
        rep.params("Wavenumber integration", fcc_tol=params.fcc_tol, max_p_k0=params.max_p_k0,
                   alpha=params.alpha, alpha_compensate=params.alpha_compensate)
        reference = WaveNumberIntegrator(K0, src.aperture, params).calculate() / np.sqrt(2*np.pi)
        result = sample_field(src, model)
        comparison(rep, result, reference, "JAX PE", "WaveNumberIntegrator")
        error = np.linalg.norm(result - reference) / np.linalg.norm(reference)
        rep.check("Relative complex field L2 error", error, "<", .01)
        rep.assert_all()
