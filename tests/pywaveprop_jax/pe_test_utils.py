"""Shared small Cartesian models and receiver sampling for PE tests."""
import jax.numpy as jnp
import numpy as np

from pywaveprop.helmholtz_jax import ConstWaveSpeedModel, RationalHelmholtzPropagator, RobinBC
from pywaveprop.rwp_jax import RWPGaussSourceModel
from tests.pywaveprop_jax.reporting import TestReport


K0 = 2*np.pi
X = np.arange(10.5, 100., 1.5)
Z = np.array([9., 10., 11.])


def model(speed=None, **options):
    return RationalHelmholtzPropagator(
        order=(1, 2), beta=2*np.pi, dx_m=1., dz_m=.25, x_n=20, z_n=60,
        x_grid_scale=2, z_grid_scale=1, freq_hz=3e8,
        wave_speed=speed or ConstWaveSpeedModel(3e8), upper_bc=RobinBC(), **options)


def aperture(prop):
    return jnp.exp(-((prop.z_computational_grid()-5.)/2)**2).astype(complex)


def gaussian_beam():
    src = RWPGaussSourceModel(freq_hz=3e8, height_m=10., beam_width_deg=8.)
    model = RationalHelmholtzPropagator(
        order=(3, 4), beta=K0, dx_m=.5, dz_m=.125, x_n=201, z_n=401,
        x_grid_scale=1, z_grid_scale=1, freq_hz=src.freq_hz,
        wave_speed=ConstWaveSpeedModel(3e8), upper_bc=RobinBC())
    return src, model


def sample_field(src, model, edges=(), solver="sweeps"):
    initial = src.aperture(model.z_computational_grid())
    field = model.compute_with_edges(initial, edges, reflection_solver=solver,
                                     reflections=2 if edges and solver == "sweeps" else 0)
    receivers = np.ix_((X/model.dx_m).astype(int), (Z/model.dz_m).astype(int))
    return np.asarray(field)[receivers] * np.exp(1j*model.beta*X[:, None])


def report(request, title, description):
    name = f"{request.module.__name__.split('.')[-1]}.{request.function.__name__}"
    case = getattr(request.node, "callspec", None)
    return TestReport(name, description, title=title, suffix=case.id if case else None)


def beam_setup(rep, src, model):
    rep.params("Gaussian beam over PEC", frequency_hz=src.freq_hz, height_m=src.height_m,
               beam_width_deg=src.beam_width_deg, polarization=src.polarization)
    rep.params("JAX rational PE", order=model.order, dx_m=model.dx_m, dz_m=model.dz_m,
               range_nodes=model.x_n, height_nodes=model.z_n, beta=model.beta)
