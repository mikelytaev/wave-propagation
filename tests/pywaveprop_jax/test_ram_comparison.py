"""Independent RAM 1.5 comparison. Install pywaveprop[reference] to run."""
import numpy as np
import pytest

from pywaveprop.helmholtz_jax import ConstWaveSpeedModel, PiecewiseLinearTerrainModel
from pywaveprop.uwa_jax import (UWAGaussSourceModel, UnderwaterLayerModel,
                                UnderwaterEnvironmentModel, uwa_forward_task)
from pywaveprop.uwa_utils import UWAComputationalParams


@pytest.mark.parametrize("slope", [False, True], ids=["flat", "upslope"])
def test_shallow_water_isovelocity(slope):
    PyRAM = pytest.importorskip("pyram.PyRAM").PyRAM
    sea = np.array([0., 300.])
    origin = np.array([0.])
    bottom = np.array([[0., 300.], [1500., 300.], [4000., 250. if slope else 300.], [5000., 250. if slope else 300.]])
    ram = PyRAM(100., 50., 50., sea, origin, np.full((2, 1), 1500.),
                origin, origin, np.array([[1700.]]), np.array([[1.5]]),
                np.array([[0.5]]), bottom,
                dr=5., dz=1., rmax=5000.)
    ram.run()
    src = UWAGaussSourceModel(freq_hz=100., depth_m=50., beam_width_deg=30.)
    env = UnderwaterEnvironmentModel(layers=[
        UnderwaterLayerModel(height_m=300., sound_speed_profile_m_s=ConstWaveSpeedModel(1500.)),
        UnderwaterLayerModel(height_m=800., sound_speed_profile_m_s=ConstWaveSpeedModel(1700.),
                             density=1.5, attenuation_dm_lambda=0.5),
    ])
    params = UWAComputationalParams(max_range_m=5000., max_depth_m=800., dx_m=5., dz_m=1.)
    params.rational_approx_order = (7, 8)
    if slope:
        env.bathymetry = PiecewiseLinearTerrainModel(bottom[:, 0], bottom[:, 1])
        params.terrain_method = "transform"
        params.terrain_smoothing_m = 30.
    result = uwa_forward_task(src, env, params)
    receiver = np.argmin(abs(np.asarray(result.z_grid) - 50.))
    amplitude = np.abs(np.asarray(result.field[:, receiver]))
    x = np.asarray(result.x_grid)
    if slope:
        # Interpolate both physical coordinates to a constant-depth track.
        def at_receiver(rows):
            return np.array([np.interp(50., z, row) for z, row in zip(result.z_phys, rows)])
        amplitude = at_receiver(abs(np.asarray(result.field)))
        x = at_receiver(result.x_phys)
    assert len(amplitude) == len(x)
    overlap = (ram.vr >= 1000.) & (ram.vr <= x[-1])
    ranges = ram.vr[overlap]
    assert ranges.size >= 800 and np.all(np.diff(x) > 0)
    # RAM includes cylindrical spreading. Normalize at 1 km to remove
    # source strength (RAM point starter vs JAX Gaussian aperture).
    tl = -20 * np.log10(np.interp(ranges, x, amplitude)) + 10 * np.log10(ranges)
    difference = tl - ram.tll[overlap]
    errors = abs(difference - difference[0])
    assert np.isfinite(errors).all()
    print("RAM median / 90th percentile error (dB)", np.percentile(errors, [50, 90]))
    assert np.median(errors) < 3.0
    assert np.percentile(errors, 90) < 8.0
