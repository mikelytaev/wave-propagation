# Migrating to PyWaveProp 3

The NumPy/Cython propagator, its wrappers, extension build options and
experimental import aliases were removed. Follow the [installation guide](installation.md)
to set up a clean environment.

## Updating JAX imports

JAX is the default backend. Remove the `_jax` suffix from module names in
existing imports. The imported classes and functions keep their names.

| Previous module | Current module |
| --- | --- |
| `pywaveprop.helmholtz_jax` | `pywaveprop.helmholtz` |
| `pywaveprop.helmholtz_tf_jax` | `pywaveprop.helmholtz_tf` |
| `pywaveprop.helmholtz_shiftmap_jax` | `pywaveprop.helmholtz_shiftmap` |
| `pywaveprop.helmholtz_ssf_jax` | `pywaveprop.helmholtz_ssf` |
| `pywaveprop.helmholtz_rassf_jax` | `pywaveprop.helmholtz_rassf` |
| `pywaveprop.helmholtz_ssw_jax` | `pywaveprop.helmholtz_ssw` |
| `pywaveprop.rwp_jax` | `pywaveprop.rwp` |
| `pywaveprop.uwa_jax` | `pywaveprop.uwa` |
| `pywaveprop.jax_utils` | `pywaveprop.utils.boundary` |

## Migrating from the NumPy/Cython API

| Previous API | Version 3 |
| --- | --- |
| `HelmholtzPadeSolver.calculate` | `RationalHelmholtzPropagator.create` followed by `compute` on a sampled aperture |
| `HelmholtzPropagatorComputationalParams` | `HelmholtzMeshParams2D` and arguments to `create` |
| `GaussAntenna`, `Troposphere`, `rwp_ss_pade` | `RWPGaussSourceModel`, `TroposphereModel`, `rwp_forward_task` in `pywaveprop.rwp` |
| `GaussSource`, `UnderwaterEnvironment`, `uwa_ss_pade` | `UWAGaussSourceModel`, `UnderwaterEnvironmentModel`, `uwa_forward_task` in `pywaveprop.uwa` |
| `pywaveprop.uwa.field` | `pywaveprop.uwa_field` |
| `pywaveprop.propagators._utils` | `pywaveprop.utils.approximation` and `pywaveprop.utils.reflection` |

Specify output steps in metres or upper bounds on output point counts.
Use the returned coordinates when sampling results. The solver optimizes
its internal grid separately. See [Choosing a propagator](propagators.md) for phase conventions.

Sample range-dependent inputs on increasing range and height or depth
axes. For absolute modified refractivity use
`TroposphereModel(N_profile=RangeDependentNProfileModel(x, z, M), M0=0., slope=0.)`
to avoid adding curvature twice. Weather transects expose `troposphere()`.
For underwater layers pass a `RangeDependentProfile(x, z, values)` from
`pywaveprop.helmholtz` as sound speed or density. Depth is local
to each layer. Supply values with shape (number of ranges, number of depths).

Replace edge lists with [Knife-edge diffraction](knife_edge.md). Import the reference calculator with
`from pywaveprop.kediffraction import KnifeEdgeDiffractionCalculator`.
Pass the same JAX source and homogeneous environment to both solvers.
`WaveNumberIntegrator` remains in `tests.references` in the source checkout.
See [Choosing a propagator](propagators.md) for the regression cases.

3D and urban propagation, MATLAB wrappers,
legacy plotting classes and persistent boundary cache have no direct
replacement. Use Matplotlib as in the example notebooks. Use a sampled
aperture for custom sources. Use the independent PyRAM reference test for RAM.
The legacy parameter switches for high-order discrete Padé and rotated
square roots are absent from automatic grid selection.
