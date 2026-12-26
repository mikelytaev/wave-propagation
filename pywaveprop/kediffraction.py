"""Thin-body integral-equation reference for a homogeneous atmosphere over PEC."""
import math

import numpy as np

from pywaveprop.rwp_field import RWPField
from pywaveprop.rwp_jax import EmptyNProfileModel, RWPGaussSourceModel, RWPVerticalArray
from ._thin_scattering import Plate, SpectralIntegrationMethod, ThinScattering, ThinScatteringComputationalParams


class KnifeEdgeDiffractionCalculator:
    """Solving for the 2D Multiple Knife-Edge Diffraction problem using
    one dimensional system of integral equations.

    Use a homogeneous ``TroposphereModel(M0=0., slope=0.)`` with a flat,
    perfectly conducting surface. Screens start at ground level and require
    horizontal polarization. A Gaussian beam must have zero elevation angle.

    Set ``x_grid_m`` and ``z_grid_m`` to the PE output coordinates in metres
    to compare receiver amplitudes. The spectral cutoff is specified by
    ``max_propagation_angle`` in degrees. The dense system has
    ``(p_grid_size + 1) * len(env.knife_edges)`` unknowns. Check convergence
    by increasing the grid size at a fixed cutoff.

    For the integral-equation formulation, see
    `S. A. Vavilov and M. S. Lytaev, “Modeling Equation for Multiple
    Knife-Edge Diffraction,” IEEE Transactions on Antennas and Propagation (2020)
    <https://ieeexplore.ieee.org/abstract/document/8930622/>`_.
    """

    def __init__(self, src, env, max_range_m, min_range_m=0, dx_m=1, max_propagation_angle=90,
                 x_grid_m=None, z_grid_m=None, p_grid_size=None, inverse=False, max_height_m=300):
        if (env.slope or env.M0 or not isinstance(env.N_profile, EmptyNProfileModel)
                or any(item is not None for item in
                       (env.terrain, env.ground_material, env.vegetation, env.sea_roughness))):
            raise ValueError("Use a homogeneous vacuum over flat PEC ground")
        horizontal = src.polarization.upper() == 'H'
        if not horizontal and env.knife_edges:
            raise NotImplementedError("Screen scattering requires horizontal polarization")
        if any(edge.z_min_m != 0 for edge in env.knife_edges):
            raise NotImplementedError("Screens must extend from the ground")
        if not 0 < max_propagation_angle <= 90:
            raise ValueError("max_propagation_angle must be in (0, 90] degrees")
        if p_grid_size is not None and (not isinstance(p_grid_size, (int, np.integer)) or p_grid_size < 2):
            raise ValueError("p_grid_size must be an integer of at least two")
        self.src = src
        wavelength = 3e8 / src.freq_hz
        k0 = 2 * np.pi / wavelength
        max_p_k0 = math.sin(math.radians(max_propagation_angle))
        p_grid_size = p_grid_size or math.ceil(max(abs(min_range_m), abs(max_range_m))
                                               * 3.5 / wavelength * max_p_k0)
        # Thin, high-contrast plates and their mirror images model conducting screens.
        bodies = [Plate(x0_m=e.x_m, z1_m=-e.z_max_m, z2_m=e.z_max_m, width_m=4e-5, eps_r=1e7)
                  for e in env.knife_edges]
        params = ThinScatteringComputationalParams(
            max_p_k0=max_p_k0, p_grid_size=p_grid_size, dx_m=dx_m, x_min_m=min_range_m,
            x_max_m=max_range_m, z_min_m=0, z_max_m=max_height_m, z_grid_size=1000,
            quadrature_points=1, alpha=-1e-5 if inverse else 1e-5,
            spectral_integration_method=SpectralIntegrationMethod.fcc,
            x_grid_m=None if x_grid_m is None else np.asarray(x_grid_m),
            z_grid_m=None if z_grid_m is None else np.asarray(z_grid_m))

        sign = -1 if horizontal else 1

        def point(height):
            return lambda p: (np.exp(-1j*height*p) + sign*np.exp(1j*height*p)) / np.sqrt(2*np.pi)

        if isinstance(src, RWPGaussSourceModel):
            if src.elevation_angle_deg:
                raise NotImplementedError("The reference assumes a horizontal Gaussian beam")
            width = np.sqrt(2*np.log(2)) / (k0*np.sin(np.radians(src.beam_width_deg/2)))

            element = point(src.height_m)

            def spectrum(p):
                return -sign*2*k0*src.multiplier*element(p)*np.exp(-(p*width)**2/4)
        elif isinstance(src, RWPVerticalArray):
            spectrum = [point(height) for height in src.heights_m]
        else:
            spectrum = point(src.height_m)
        self.ts = ThinScattering(wavelength=wavelength, fur_q_func=spectrum, bodies=bodies, params=params)

    def calculate(self):
        """Return the complex field, including carrier phase, as an RWPField.

        An array produces one unit point-source response per element, as a
        list for multiple elements. Apply weights separately when combining
        responses. The point-source angular cutoff is set on the calculator.
        """
        solution = self.ts.calculate()
        keep = self.ts.z_computational_grid >= 0

        def field(values):
            return RWPField(self.ts.x_computational_grid, self.ts.z_computational_grid[keep],
                            self.src.freq_hz, values[:, keep])

        if self.ts.rhs_num() == 1:
            return field(solution)
        return [field(values) for values in solution]
