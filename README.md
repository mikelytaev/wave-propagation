![](docs/logo.png)

# PyWaveProp: wave propagation framework for Python 3

PyWaveProp solves two-dimensional Helmholtz propagation problems in the
troposphere and underwater. Version 3 uses JAX for PE propagation. NumPy,
SciPy and mpmath support grid selection and coefficient construction.

## Installation

Install from this checkout with Python 3.10 or later.

```bash
python -m pip install .
# Optional weather, terrain and ocean data
python -m pip install ".[environment]"
```

## Radio propagation

```python
from pywaveprop.rwp_jax import (
    RWPGaussSourceModel, RWPComputationalParams, TroposphereModel, rwp_forward_task,
)

src = RWPGaussSourceModel(freq_hz=300e6, height_m=20, beam_width_deg=10)
params = RWPComputationalParams(max_range_m=2000, dx_m=20, dz_m=1)
field = rwp_forward_task(src, TroposphereModel(), params)
loss = field.path_loss()
```

## Choosing a solver

- The rational finite-difference solver supports Padé and rational interpolation,
  transparent boundaries, layered underwater media, range-dependent profiles,
  irregular terrain, vegetation and rough sea surfaces.
- [Knife-edge diffraction](docs/source/knife_edge.rst) supports multiple screens
  with experimental reflected sweeps or a matrix-free JAX GMRES solve
  (`reflection_solver="gmres"`). Compare JAX PE against the included
  `pywaveprop.kediffraction.KnifeEdgeDiffractionCalculator` reference in the
  [one-, two- and five-screen examples](docs/source/notebooks/knife_edges.ipynb).
- Set `params.terrain_method = "transform"` for terrain-following coordinates
  or a penetrable, variable-depth seabed with one water and one bottom layer.
- Radio propagation also supports split-step Fourier (`ssf`), rank-adaptive
  Fourier (`rassf`) and wavelets (`ssw`) via `params.approx_method`.

See the [migration guide](docs/source/migration.rst), [solver limitations](docs/source/propagators.rst)
and [examples](docs/source/notebooks). Run the independent RAM check with
`python -m pip install ".[test,reference]"` followed by
`python -m pytest -s tests/pywaveprop_jax/test_ram_comparison.py`.

## Environment data

`pywaveprop.environment` turns coordinates into ready-to-propagate media. For
the troposphere it builds a modified-refractivity cube `M(height, lat, lon)`
from NOAA GFS numerical weather prediction, splices in the Monin-Obukhov
evaporation duct that GFS cannot resolve, and hands the parabolic-equation
solver a range-dependent `M(x, z)`:

```python
from pywaveprop.environment import BBox, fetch_refractivity_cube, fetch_surface_bulk
from pywaveprop.environment.nwp import refractivity_transect_from_cube

bbox = BBox(48.0, 57.0, 23.0, 30.5)                 # Persian Gulf
cube = fetch_refractivity_cube(bbox, top_height_m=3000, dz_m=25)
bulk = fetch_surface_bulk(bbox)                     # SST, 2 m T/RH, 10 m wind
tr = refractivity_transect_from_cube(cube, (26.40, 51.90), (25.60, 53.10),
                                     bulk=bulk, z_top=1200.0)

env = tr.troposphere()
```

GFS comes from the NOMADS subsetter for recent cycles and from the AWS Open Data
archive (byte-range `.idx` subsetting) for older ones; downloads are cached
under `~/.cache/pywaveprop/`. `python -m pywaveprop.environment --bbox ... --out
cube.nc` does the same from the command line.

## Acknowledgements

The library is supported by the Russian Science Foundation grants [21-71-00039](https://rscf.ru/en/project/21-71-00039/)
and [23-71-01069](https://rscf.ru/en/project/23-71-01069/).

## Contacts

You are welcome to contact [Dr. Mikhail S. Lytaev](https://github.com/mikelytaev) with any questions, problems or proposals regarding the PyWaveProp.
