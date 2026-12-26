# Migrating to PyWaveProp 3

The NumPy/Cython propagator, its wrappers, extension build options and
experimental import aliases were removed. The public JAX module names
remain unchanged. Install from a clean environment as in [Installation](installation.md).

| Previous API | Version 3 |
| --- | --- |
| `HelmholtzPadeSolver.calculate` | `RationalHelmholtzPropagator.create` followed by `compute` on a sampled aperture |
| `HelmholtzPropagatorComputationalParams` | `HelmholtzMeshParams2D` and arguments to `create` |
| `GaussAntenna`, `Troposphere`, `rwp_ss_pade` | `RWPGaussSourceModel`, `TroposphereModel`, `rwp_forward_task` in `pywaveprop.rwp_jax` |
| `GaussSource`, `UnderwaterEnvironment`, `uwa_ss_pade` | `UWAGaussSourceModel`, `UnderwaterEnvironmentModel`, `uwa_forward_task` in `pywaveprop.uwa_jax` |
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
`pywaveprop.helmholtz_jax` as sound speed or density. Depth is local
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
