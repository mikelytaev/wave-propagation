"""Far-field direct and reflected rays for a Gaussian source over a plane."""
import numpy as np

from .reflection import reflection_coef


class TwoRayModel:
    def __init__(self, src, ground_material=None):
        self.src = src
        self.ground = ground_material

    def calculate(self, x_grid_m, z_grid_m):
        x = np.asarray(x_grid_m)[:, None]
        z = np.asarray(z_grid_m)[None, :]
        src = self.src
        k = 2 * np.pi * src.freq_hz / 3e8
        tilt = np.sin(np.radians(src.elevation_angle_deg))
        width = np.sin(np.radians(src.beam_width_deg / 2))

        def ray(dz, sign):
            distance = np.hypot(x, dz)
            pattern = np.exp(-np.log(2) / 2 * ((sign * dz / distance + tilt) / width)**2)
            return pattern * np.exp(1j * k * distance) / distance

        pol = src.polarization.upper()
        reflection = -1 if pol == 'H' else 1
        if self.ground is not None:
            eps = self.ground.complex_permittivity(src.freq_hz)
            angle = np.degrees(np.arctan2(x, z + src.height_m))
            reflection = np.vectorize(reflection_coef)(1, eps, angle, pol)
        return ray(z - src.height_m, 1) + reflection * ray(z + src.height_m, -1)
