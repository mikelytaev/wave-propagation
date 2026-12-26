Knife-edge diffraction
======================

A knife edge represents a thin, opaque screen. A beam passing its tip
spreads into the shadow beyond the screen. With several screens, waves
can also reflect back and forth between them.

Examples
--------

The first notebook uses the one-, two- and five-screen geometries from Vavilov and Lytaev,
`Modeling Equation for Multiple Knife-Edge Diffraction
<https://doi.org/10.1109/TAP.2019.2957085>`_. It compares JAX PE with the spectral
reference using field maps, receiver profiles and relative amplitude errors
between screens. With one screen, a single backward sweep captures all
reflections. With two or five screens, the notebook uses GMRES to solve
for repeated reflections and compare the resulting errors with those
after two sweeps. The reported residual measures convergence on the
chosen PE grid. The interval errors measure agreement with the reference.

The two duct examples use JAX PE alone because the reference assumes a
homogeneous atmosphere.

.. toctree::
   :maxdepth: 1

   notebooks/knife_edges
   notebooks/knife_edge_in_elevated_duct
   notebooks/knife_edges_jax

Setting up a screen
-------------------

Use horizontal polarization and the Cartesian rational solver with
``pade`` or ``ratinterp``. In this example the 10 m tip is level with the
source. The direct ray to a receiver at the same height grazes the tip.

.. code-block:: python

   from pywaveprop.rwp_jax import (
       KnifeEdge, RWPGaussSourceModel, RWPComputationalParams,
       TroposphereModel, rwp_forward_task,
   )

   src = RWPGaussSourceModel(freq_hz=300e6, height_m=10, beam_width_deg=8)
   env = TroposphereModel(
       M0=0., slope=0.,
       knife_edges=(KnifeEdge(x_m=40, z_max_m=10),),
   )
   params = RWPComputationalParams(
       max_range_m=100, max_height_m=50, dx_m=0.5, dz_m=0.25, reflections=1,
   )
   field = rwp_forward_task(src, env, params)
   receiver = field.horizontal(10)

The screen extends from ``z_min_m`` (zero by default) to ``z_max_m``.
Both heights are measured from the vertical grid origin. Each screen
snaps to the nearest computational range node. Choose distinct interior
nodes and a vertical step fine enough to resolve the tips. The output
spacing can be coarser than the computational mesh.

With ``reflections=0`` the solver masks the incident field on each screen
and continues forward. Set ``reflections=1`` to include a backward sweep.
A second sweep adds waves reflected forward again. Reflected sweeps are
experimental. Compare successive orders before interpreting interference
between screens. A positive ``reflection_tolerance`` stops the sweeps when
the incremental field norm falls below that fraction of the total norm.
Leave it at zero for a fixed number of sweeps when differentiating.

Repeated reflections with GMRES
--------------------------------

For several screens, select ``reflection_solver="gmres"`` to solve for
all reflected sources. Leave ``reflections`` at zero in this mode. The
default solver remains ``"sweeps"``.

.. code-block:: python

   env.knife_edges = (KnifeEdge(40, 10), KnifeEdge(66, 8))
   params = RWPComputationalParams(
       max_range_m=100, max_height_m=50, dx_m=0.5, dz_m=0.25,
       reflection_solver="gmres", reflection_tolerance=1e-7,
   )
   field = rwp_forward_task(src, env, params)
   receiver = field.horizontal(10)

Each matrix-vector product uses a backward and a forward JAX march.
The solver checks the relative residual of the reflected source equation.
In GMRES mode a zero tolerance selects the default of ``1e-7``.
The default budget is two cycles (``gmres_maxiter=2``) of up to 80 steps
each (``gmres_restart=80``). A larger restart value stores more vectors.
Failure to reach the tolerance raises ``RuntimeError`` in eager execution.
Under JIT the propagator returns a field of NaNs on failure.

To inspect the residual directly, use the lower-level propagator.

.. code-block:: python

   from pywaveprop.rwp_jax import create_rwp_model

   model = create_rwp_model(src, env, params)
   initial = src.aperture(model.z_computational_grid())
   envelope, residual = model.compute_with_edges(
       initial, env.knife_edges, reflection_solver="gmres",
       tolerance=1e-7, return_residual=True,
   )

Independent spectral calculation
--------------------------------

``KnifeEdgeDiffractionCalculator`` solves a thin-body integral equation.
The reference ships with PyWaveProp and runs on the CPU using NumPy and
SciPy. Run this example after the setup above. Compare amplitudes because
the spectral solution includes the carrier phase and the PE returns the
complex envelope.

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   from pywaveprop.kediffraction import KnifeEdgeDiffractionCalculator

   reference = KnifeEdgeDiffractionCalculator(
       src, env, max_range_m=100, x_grid_m=field.x_grid,
       z_grid_m=np.array([9., 10., 11.]),
   ).calculate()
   plt.plot(field.x_grid, np.abs(receiver), label="JAX PE")
   plt.plot(reference.x_grid, np.abs(reference.horizontal(10)),
            "--", label="Thin-body solution")
   plt.xlabel("Range (m)")
   plt.ylabel("Amplitude at 10 m")
   plt.legend()
   plt.show()

Use a homogeneous medium with ``M0=0.`` and ``slope=0.``, flat perfectly
conducting ground, and screens starting at zero height. The Gaussian
beam must have zero elevation angle. The default angular range covers
−90° to 90°. The calculator selects the spectral grid size from the path
length and wavelength. The dense system has approximately
``(p_grid_size + 1) * number_of_screens`` unknowns. Start with a short
path and increase the spectral resolution to check convergence.

Regression tests
----------------

Run the fast physics, 100 m spectral comparisons and GMRES checks with

.. code-block:: bash

   python -m pytest -m "not slow" tests/pywaveprop_jax/test_knife_edges.py tests/pywaveprop_jax/test_reflection_gmres.py

The two-screen comparison checks two reflected sweeps and GMRES against
a shared spectral reference. To run just the three full-resolution notebook
cases on the 1 km path, use

.. code-block:: bash

   python -m pytest -m slow tests/pywaveprop_jax/test_knife_edges.py

Without a marker filter, pytest runs both groups. The five-screen
reference solves a dense system with 17,505 unknowns and requires
several gigabytes of memory.

Open ``test_reports/index.html`` for field maps, receiver profiles and
interval errors. The full-resolution tests compare the converged PE
amplitude with the spectral reference over all heights, excluding 5 m
at each end of each interval. The relative L2 error must stay below
the notebook value plus 0.1 percentage points. The reports also show
which intervals meet the separate 3% accuracy target.
