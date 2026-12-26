# Choosing a propagator

## Radio

Set `params.approx_method` to `pade` (default), `ratinterp`, `ssf`,
`rassf` or `ssw`. Padé and rational interpolation use a fourth-order
vertical discretization. SSF uses Fourier transforms, RASSF adapts the
rank of the propagation operator, and SSW uses wavelets. For sampled
range profiles use Cartesian Padé, rational interpolation or SSF.
The rational solver interpolates the squared wavenumber. Its transparent
boundary kernel uses launch conditions, so keep the exterior medium
constant along range. Rough seas require flat terrain without vegetation.

With terrain, the default staircase enforces ground conditions at sampled
heights. For smooth terrain select `params.terrain_method = 'transform'`.
This requires a range-independent atmospheric profile, supports spatially
varying ground materials and returns physical coordinates on a curved grid.

## Underwater acoustics

Use depth increasing downwards. Flat layers allow transmission into the
bottom. With explicit bathymetry the default staircase zeros the field
below the interface. Select `params.terrain_method = 'transform'` for
a penetrable irregular bottom. This requires one water layer and one
bottom layer with range-independent profiles. Plot the resulting field
against `x_phys` and `z_phys`.

## Fields and boundaries

Cartesian rational results are complex envelopes indexed by range then
height or depth. Restore carrier phase with
`field * exp(1j * model.beta * model.x_output_grid()[:, None])`.
For cylindrical spreading divide by the square root of positive range.
Radio `path_loss()` already includes the spreading correction.

Use `RobinBC(a, b, c)` for a flat local boundary satisfying
`a*u + b*du/dz = c`. The derivative follows increasing grid coordinates
at either end and uses a first-order one-sided difference. Defaults are
Dirichlet below and transparent above. Use the dedicated impedance or
reflection options for ground models.

## Performance

Model creation computes grids and coefficients on the host. Reuse a model
for repeated apertures. Differentiate a real scalar objective through
`model.compute` with `jax.grad`. Use fixed grid shapes to reuse JIT
compilations and call `block_until_ready()` before timing a result.

### JAX dataclasses

The propagators and Gaussian sources are registered JAX PyTrees. Pass them
as arguments to a compiled function. For example, with a radio source and
a compatible Cartesian propagator, vary the launch height using
`dataclasses.replace`.

```python
from dataclasses import replace
import jax

@jax.jit
def propagate(model, source):
    return model.compute(source.aperture(model.z_computational_grid()))

field = propagate(model, replace(source, height_m=30.0))
```

Source height, beam width and elevation are dynamic leaves. Frequency,
polarization and grid dimensions are static and changing them can trigger
recompilation. Rebuild the propagator when the physical setup changes so
its precomputed coefficients match the new setup.

## Sources and ensembles

For a single band-limited point element, use
`RWPVerticalArray(freq_hz=3e8, heights_m=(20.,), weights=(1.,), angle_deg=20.)`.
Supply multiple heights and complex weights for a coherent array.
The angular cutoff sets the aperture bandwidth. For arbitrary sources
sample the initial field on `model.z_computational_grid()`.

Use `rwp_ensemble(src, environments, params)` for a collection of
Cartesian runs. Choose identical domain sizes and output steps so the
samples share a grid. Call `path_loss()` on the ensemble before
`mean()` or `sd()` for statistics in decibels.

## Fixed computational grids

The low-level rational constructor accepts `z_order=2` or `z_order=4`,
`inv_z_transform_tau` and `inv_z_transform_rtol`. Automatic grid
selection assumes fourth order. Supply explicit factor pairs as `coefs`
for custom approximants. You can reuse `upper_nlbc_coefs` and
`lower_nlbc_coefs` for the same grid, coefficients, frequency and
exterior medium. For a cached lower reflection kernel also set
`has_lower_nlbc=True`.

## Independent validation

Run `python -m pytest -s tests/propagation/test_ram_comparison.py`
after installing the test and reference extras. PyRAM implements RAM 1.5.
Both tests use 100 Hz, 50 m source and receiver depths, 1500 m/s water
and a 1700 m/s absorbing bottom. One test uses 300 m water depth. In the
other the seabed rises to 250 m between 1.5 and 4 km. The comparison
samples physical receiver coordinates over the common range from 1 km
to 5 km, adds cylindrical spreading to the JAX transmission loss and
normalizes both curves at 1 km. The Gaussian and point starters differ,
so these checks measure relative transmission loss, not absolute source
strength. Median and 90th percentile error limits are 3 and 8 dB.

Radio tests use analytical two-ray fields, Fresnel reflection and the
half-plane diffraction limit. Run the independent spectral comparisons
from the repository root with

```bash
python -m pytest -m "not slow" tests/propagation/test_spectral_references.py tests/propagation/test_knife_edges.py
```

* `tests.references.WaveNumberIntegrator` checks the complex Gaussian beam field over
  perfectly conducting ground. The point-source case checks the integrator
  against the outgoing Hankel solution in free space.
* {class}`pywaveprop.kediffraction.KnifeEdgeDiffractionCalculator` solves
  a thin-body integral equation.
  The tests compare amplitudes upstream and downstream of zero, one and
  two screens. They cover horizontal polarization in a homogeneous medium
  and exclude the near field of the screens. Reflected sweeps remain experimental.

## Further reading

* [Transparent boundary conditions and diffraction over the Earth](https://ieeexplore.ieee.org/abstract/document/8409980)
* [Automatic mesh selection](https://doi.org/10.3390/jmse11030496)
* [Rational interpolation](https://doi.org/10.1016/j.jocs.2021.101536)
* [Numerov discretization](https://doi.org/10.1109/LAWP.2020.3026626)
* [Radio propagation over terrain and vegetation](https://doi.org/10.1109/RTUWO.2018.8587886)
* [Underwater sound propagation](https://doi.org/10.3390/jmse11030496)
