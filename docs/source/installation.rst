============
Installation
============

Use Python 3.10 or later. In a checkout of the repository run::

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install .

For CUDA 12 use ``python -m pip install ".[gpu]"``. For terrain, weather
and ocean data install ``".[environment]"``. Run independent underwater
reference tests with ``".[test,reference]"`` and ``python -m pytest``.

Quick start
===========

Tropospheric radio wave propagation::

    from pywaveprop.rwp_jax import (
        RWPGaussSourceModel, RWPComputationalParams,
        TroposphereModel, EvaporationDuctModel, rwp_forward_task,
    )

    src = RWPGaussSourceModel(freq_hz=3e9, height_m=10, beam_width_deg=5)
    env = TroposphereModel(N_profile=EvaporationDuctModel(height_m=20))
    params = RWPComputationalParams(max_range_m=50000, dx_m=100, dz_m=0.5)
    field = rwp_forward_task(src, env, params)

Underwater acoustics::

    from pywaveprop.uwa_jax import (
        UWAGaussSourceModel, UnderwaterLayerModel,
        UnderwaterEnvironmentModel, uwa_forward_task,
    )
    from pywaveprop.uwa_utils import UWAComputationalParams
    from pywaveprop.helmholtz_jax import ConstWaveSpeedModel

    src = UWAGaussSourceModel(freq_hz=500, depth_m=50, beam_width_deg=30)
    env = UnderwaterEnvironmentModel(layers=[
        UnderwaterLayerModel(height_m=200, sound_speed_profile_m_s=ConstWaveSpeedModel(c0=1500)),
        UnderwaterLayerModel(height_m=100, sound_speed_profile_m_s=ConstWaveSpeedModel(c0=1700), density=1.8),
    ])
    params = UWAComputationalParams(max_range_m=10000, dx_m=50, dz_m=1)
    field = uwa_forward_task(src, env, params)
