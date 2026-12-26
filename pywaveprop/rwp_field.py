"""
JAX-based field classes for tropospheric radio wave propagation results.
"""
from copy import deepcopy
from typing import List, Optional

import jax.numpy as jnp
import numpy as np


class RWPField:
    """Tropospheric radio wave propagation field result from JAX computation."""

    def __init__(self, x_grid, z_grid, freq_hz, field=None):
        self.x_grid = np.asarray(x_grid)
        self.z_grid = np.asarray(z_grid)
        self.freq_hz = freq_hz
        self.wavelength = 3e8 / self.freq_hz
        self.precision = 1e-10
        if field is not None:
            self.field = np.asarray(field)
        else:
            self.field = np.zeros((self.x_grid.size, self.z_grid.size), dtype=complex)

    def argmax(self):
        """Physical coordinates of the maximum absolute field."""
        i, j = np.unravel_index(np.abs(self.field).argmax(), self.field.shape)
        if isinstance(self, TerrainFollowingRWPField):
            return self.x_phys[i, j], self.z_phys[i, j]
        return self.x_grid[i], self.z_grid[j]

    def value(self, x, z):
        """Get field value at point (x, z)."""
        return self.field[abs(self.x_grid - x).argmin(), abs(self.z_grid - z).argmin()]

    def horizontal(self, z):
        """Extract horizontal field slice at height z."""
        return self.field[:, abs(self.z_grid - z).argmin()]

    def horizontal_over_terrain(self, z0, terrain_func):
        """Extract horizontal field slice at height z0 above terrain."""
        f = np.zeros(len(self.x_grid), dtype=complex)
        for i in range(len(self.x_grid)):
            terrain_h = float(terrain_func(self.x_grid[i]))
            f[i] = self.field[i, abs(self.z_grid - terrain_h - z0).argmin()]
        return f

    def path_loss(self, gamma=0):
        """Compute path loss in dB.

        Parameters
        ----------
        gamma : float
            Atmospheric absorption coefficient in dB/km.
        """
        res = deepcopy(self)
        wavelength = 3e8 / self.freq_hz
        res.field = (
            -20 * np.log10(np.abs(self.field) + 2e-16)
            + 20 * np.log10(4 * np.pi)
            + 10 * np.tile(np.log10(self.x_grid + 2e-16), (self.z_grid.shape[0], 1)).transpose()
            - 30 * np.log10(wavelength)
            + gamma * np.tile(self.x_grid, (self.z_grid.shape[0], 1)).transpose() * 1e-3
        )
        return res

    def v_func(self):
        """Compute propagation factor V(x,z)."""
        res = deepcopy(self)
        res.field = (
            10 * np.log10(np.abs(self.field) + 2e-16)
            + 10 * np.tile(np.log10(self.x_grid + 2e-16), (self.z_grid.shape[0], 1)).transpose()
        )
        return res


class TerrainFollowingRWPField(RWPField):
    """Field computed in terrain-following coordinates.

    ``field[i, j]`` is the field at the computational node ``(x_grid[i], z_grid[j])``
    whose physical position is ``(x_phys[i, j], z_phys[i, j])``; the two
    coincide above the transition layer.  ``terrain_x`` / ``terrain_z`` describe
    the (smoothed) ground used by the solver.
    """

    def __init__(self, x_grid, z_grid, freq_hz, field, x_phys, z_phys, terrain_x=None, terrain_z=None):
        super().__init__(x_grid=x_grid, z_grid=z_grid, freq_hz=freq_hz, field=field)
        self.x_phys = np.asarray(x_phys)
        self.z_phys = np.asarray(z_phys)
        self.terrain_x = None if terrain_x is None else np.asarray(terrain_x)
        self.terrain_z = None if terrain_z is None else np.asarray(terrain_z)

    def path_loss(self, gamma=0):
        res = deepcopy(self)
        wavelength = 3e8 / self.freq_hz
        x = np.maximum(self.x_phys, 2e-16)
        res.field = (-20 * np.log10(np.abs(self.field) + 2e-16) + 20 * np.log10(4 * np.pi)
                     + 10 * np.log10(x) - 30 * np.log10(wavelength) + gamma * x * 1e-3)
        return res

    def on_regular_grid(self, x_grid, z_grid, values=None):
        """Resample ``|field|`` (or ``values`` given on the computational nodes)
        onto the Cartesian grid ``x_grid x z_grid``; NaN under the ground.

        Each computational row is interpolated in ``x`` first and each resulting
        column in ``z``: both are monotone because the map is regular.
        """
        v = np.abs(self.field) if values is None else np.asarray(values)
        x_grid = np.asarray(x_grid, dtype=float)
        z_grid = np.asarray(z_grid, dtype=float)
        n_rows = v.shape[1]
        vx = np.empty((x_grid.size, n_rows))
        zx = np.empty((x_grid.size, n_rows))
        for j in range(n_rows):
            vx[:, j] = np.interp(x_grid, self.x_phys[:, j], v[:, j], left=np.nan, right=np.nan)
            zx[:, j] = np.interp(x_grid, self.x_phys[:, j], self.z_phys[:, j], left=np.nan, right=np.nan)
        out = np.full((x_grid.size, z_grid.size), np.nan)
        for i in range(x_grid.size):
            ok = np.isfinite(zx[i]) & np.isfinite(vx[i])
            if ok.sum() < 2:
                continue
            out[i] = np.interp(z_grid, zx[i, ok], vx[i, ok], left=np.nan, right=np.nan)
        return out


class RWPRandomField:
    """Collection of field samples for Monte Carlo simulation."""

    def __init__(self):
        self.samples: List[RWPField] = []

    def add_sample(self, sample: RWPField):
        self.samples.append(sample)

    def path_loss(self, gamma=0):
        res = RWPRandomField()
        for sample in self.samples:
            res.add_sample(sample.path_loss(gamma))
        return res

    def mean(self) -> Optional[RWPField]:
        if len(self.samples) == 0:
            return None
        res = deepcopy(self.samples[0])
        if len(self.samples) == 1:
            return res
        for sample in self.samples[1:]:
            res.field += sample.field
        res.field /= len(self.samples)
        return res

    def sd(self) -> Optional[RWPField]:
        if len(self.samples) == 0:
            return None
        mean = self.mean()
        res = deepcopy(self.samples[0])
        res.field *= 0.0
        for sample in self.samples:
            res.field += np.abs(mean.field - sample.field) ** 2
        res.field = np.sqrt(res.field / len(self.samples))
        return res
