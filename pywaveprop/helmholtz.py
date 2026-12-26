from dataclasses import dataclass
from functools import partial

from jax import tree_util
import jax
jax.config.update("jax_enable_x64", True)
import lineax
from jax import numpy as jnp

from pywaveprop.grid_optimizer import get_optimal_grid, get_last_ratinterp_xi_bounds
from pywaveprop.helmholtz_common import HelmholtzMeshParams2D
from pywaveprop.utils.boundary import bessel_ratio_4th_order, sqr_eq
from pywaveprop.utils.approximation import pade_propagator_coefs, ratinterp_propagator_coefs
from pywaveprop.transforms.fcc_fourier import FCCAdaptiveFourier
import numpy as np
import cmath as cm

import math as fm


@dataclass
class RegularGrid:
    start: float
    dx: float
    n: int

    def interval_indexes(self, a: float, b: float):
        a_i = min(round(max(a - self.start, 0.0) // self.dx), self.n)
        b_i = self.n - min(round(max(self.start + (self.n - 1) * self.dx - b, 0.0) // self.dx), self.n)
        return a_i, b_i

    def array_grid(self, a_i, b_i):
        return self.start + jnp.arange(max(a_i, 0), min(b_i, self.n)) * self.dx

    def __eq__(self, other):
        return isinstance(other, type(self)) and ((self.start, self.dx, self.n) == (other.start, other.dx, other.n))

    def __hash__(self):
        return hash((self.start, self.dx, self.n))

    def _tree_flatten(self):
        dynamic = ()
        static = {
            'start': self.start,
            'dx': self.dx,
            'n': self.n
        }
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(**static)


tree_util.register_pytree_node(RegularGrid,
                               RegularGrid._tree_flatten,
                               RegularGrid._tree_unflatten)


class AbstractWaveSpeedModel:

    def __call__(self, z):
        pass

    def on_regular_grid(self, z_grid: RegularGrid):
        return self(z_grid.array_grid(0, 100000000))

    def support(self):
        pass

    def __add__(self, other):
        if getattr(self, "ranges", None) is not None or getattr(other, "ranges", None) is not None:
            raise NotImplementedError("Combine range-dependent values before constructing a profile")
        return SumWaveSpeedModel(self, other)

    def __mul__(self, other):
        if getattr(self, "ranges", None) is not None:
            raise NotImplementedError("Scale range-dependent values before constructing a profile")
        return MultWaveSpeedModel(self, other)


@dataclass
class SumWaveSpeedModel(AbstractWaveSpeedModel):
    left: AbstractWaveSpeedModel
    right: AbstractWaveSpeedModel

    def __call__(self, z):
        return self.left(z) + self.right(z)

    def support(self):
        l = max(self.left.support()[0], self.right.support()[0])
        r = min(self.left.support()[1], self.right.support()[1])
        if l > r:
            raise ValueError('Support error')
        return l, r

    def _tree_flatten(self):
        dynamic = (self.left, self.right)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(left=dynamic[0], right=dynamic[1])

tree_util.register_pytree_node(SumWaveSpeedModel,
                               SumWaveSpeedModel._tree_flatten,
                               SumWaveSpeedModel._tree_unflatten)


@dataclass
class MultWaveSpeedModel(AbstractWaveSpeedModel):
    profile: AbstractWaveSpeedModel
    scalar: float

    def __call__(self, z):
        return self.scalar*self.profile(z)

    def support(self):
        return self.profile.support()

    def _tree_flatten(self):
        dynamic = (self.profile, self.scalar)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(profile=dynamic[0], scalar=dynamic[1])

tree_util.register_pytree_node(MultWaveSpeedModel,
                               MultWaveSpeedModel._tree_flatten,
                               MultWaveSpeedModel._tree_unflatten)



class AbstractTerrainModel:

    def __call__(self, x):
        pass

    def on_regular_grid(self, x_grid: RegularGrid):
        return self(x_grid.array_grid(0, 100000000))


class PiecewiseLinearTerrainModel(AbstractTerrainModel):

    def __init__(self, x_grid_m: jax.Array, height: jax.Array):
        self.x_grid_m = jnp.array(x_grid_m)
        self.height = jnp.array(height)

    def __call__(self, x):
        return jnp.interp(x, self.x_grid_m, self.height,
                          left='extrapolate', right='extrapolate')

    def _tree_flatten(self):
        dynamic = (self.x_grid_m, self.height)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(x_grid_m=dynamic[0], height=dynamic[1])


tree_util.register_pytree_node(PiecewiseLinearTerrainModel,
                               PiecewiseLinearTerrainModel._tree_flatten,
                               PiecewiseLinearTerrainModel._tree_unflatten)


class LowerLayerModel:
    """Range-dependent slab lying on top of the lower terrain (vegetation canopy,
    snow cover, ...), modelled as a heterogeneity of the wavenumber.

    ``thickness`` is an :class:`AbstractTerrainModel` giving the slab thickness
    in metres as a function of range; ``k2_contrast`` is the wavenumber-squared
    contrast ``k0**2 * (eps_layer - 1)`` (complex; ``Im > 0`` gives a lossy
    layer in the ``exp(-i omega t)`` convention of the propagator). Inside the
    slab the heterogeneity becomes ``het + k2_contrast / beta**2``.
    """

    def __init__(self, thickness: AbstractTerrainModel, k2_contrast: complex):
        self.thickness = thickness
        self.k2_contrast = complex(k2_contrast)

    def _tree_flatten(self):
        return (self.thickness,), {'k2_contrast': self.k2_contrast}

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(thickness=dynamic[0], **static)


tree_util.register_pytree_node(LowerLayerModel,
                               LowerLayerModel._tree_flatten,
                               LowerLayerModel._tree_unflatten)


class ConstWaveSpeedModel(AbstractWaveSpeedModel):

    def __init__(self, c0):
        self.c0 = c0

    def __call__(self, z):
        return z*0.0 + self.c0

    def _tree_flatten(self):
        dynamic = (self.c0,)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(c0=dynamic[0])


tree_util.register_pytree_node(ConstWaveSpeedModel,
                               ConstWaveSpeedModel._tree_flatten,
                               ConstWaveSpeedModel._tree_unflatten)


class LinearSlopeWaveSpeedModel(AbstractWaveSpeedModel):

    def __init__(self, c0: float, slope_degrees: float):
        self.c0 = c0
        self.slope_degrees = slope_degrees

    def __call__(self, z):
        return self.c0 + z * jnp.sin(jnp.radians(self.slope_degrees)) / jnp.cos(jnp.radians(self.slope_degrees))#jnp.tan(jnp.radians(self.slope_degrees))

    def _tree_flatten(self):
        dynamic = (self.c0, self.slope_degrees)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(c0=dynamic[0], slope_degrees=dynamic[1])


class PiecewiseLinearWaveSpeedModel(AbstractWaveSpeedModel):

    def __init__(self, z_grid_m: jax.Array, sound_speed: jax.Array):
        self.z_grid_m = z_grid_m
        self.sound_speed = sound_speed

    def __call__(self, z):
        return jnp.interp(z, self.z_grid_m, self.sound_speed,
                          left='extrapolate', right='extrapolate')

    def support(self):
        return 0.0, self.z_grid_m[-1]

    def _tree_flatten(self):
        dynamic = (self.z_grid_m, self.sound_speed)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(z_grid_m=dynamic[0], sound_speed=dynamic[1])


tree_util.register_pytree_node(PiecewiseLinearWaveSpeedModel,
                               PiecewiseLinearWaveSpeedModel._tree_flatten,
                               PiecewiseLinearWaveSpeedModel._tree_unflatten)


class EOFWaveSpeedModel(AbstractWaveSpeedModel):

    def __init__(self, eof_z_grid_m: jax.Array, mean_profile: jax.Array, eof_modes: jax.Array, coefs: jax.Array=None):
        self.eof_z_grid_m = eof_z_grid_m
        self.mean_profile = mean_profile
        self.eof_modes = eof_modes
        self.coefs = coefs if (coefs != None) else jnp.zeros(eof_modes.shape[1], dtype=complex)

    def __call__(self, z: jax.Array):
        return jnp.interp(z, self.eof_z_grid_m, self.mean_profile + self.eof_modes @ self.coefs)

    def _tree_flatten(self):
        dynamic = (self.coefs,)
        static = {
            "eof_z_grid_m": self.eof_z_grid_m,
            "eof_modes": self.eof_modes,
            "mean_profile": self.mean_profile,
        }
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(coefs=dynamic[0], **static)


tree_util.register_pytree_node(EOFWaveSpeedModel,
                               EOFWaveSpeedModel._tree_flatten,
                               EOFWaveSpeedModel._tree_unflatten)


class AbstractRhoModel(AbstractWaveSpeedModel):

    def __call__(self, z):
        pass


class StaircaseRhoModel(AbstractRhoModel):

    def __init__(self, heights, vals):
        self.heights = jnp.array(heights)
        self.vals = jnp.array(vals)

    def __call__(self, z):
        indexes = jnp.searchsorted(self.heights, z, side='right') - 1
        return self.vals[indexes]

    def _tree_flatten(self):
        dynamic = (self.heights, self.vals)
        static = {}
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        return cls(heights=dynamic[0], vals=dynamic[1])


def interpolate_columns(x, ranges, columns):
    """Interpolate sampled depth profiles in range, holding endpoints constant."""
    if len(ranges) == 1:
        return columns[0]
    k = jnp.clip(jnp.searchsorted(ranges, x, side="right") - 1, 0, len(ranges) - 2)
    # Several layers may contribute the same final knot to the common axis.
    width = ranges[k + 1] - ranges[k]
    fraction = jnp.clip((x - ranges[k]) / jnp.where(width == 0, 1., width), 0., 1.)
    return (1 - fraction) * columns[k] + fraction * columns[k + 1]


@tree_util.register_dataclass
@dataclass
class RangeDependentProfile(AbstractWaveSpeedModel):
    """Speed or density sampled on increasing range and depth axes (metres)."""
    x_grid_m: jax.Array
    z_grid_m: jax.Array
    values: jax.Array

    def __post_init__(self):
        self.x_grid_m = jnp.asarray(self.x_grid_m)
        self.z_grid_m = jnp.asarray(self.z_grid_m)
        self.values = jnp.asarray(self.values)
        if not self.x_grid_m.size or not self.z_grid_m.size:
            raise ValueError("The range and depth axes cannot be empty")
        if self.values.shape != (len(self.x_grid_m), len(self.z_grid_m)):
            raise ValueError("values must have shape (number of ranges, number of depths)")

    @property
    def ranges(self):
        return self.x_grid_m

    def at_range(self, x, z):
        return jnp.interp(z, self.z_grid_m, interpolate_columns(x, self.ranges, self.values))

    def __call__(self, z):
        return self.at_range(0., z)

    def columns_on_regular_grid(self, grid):
        return jax.vmap(lambda x: self.at_range(x, grid.array_grid(0, grid.n)))(self.ranges)


@dataclass(frozen=True)
class RobinBC:
    """Local condition a*u + b*du/dz = c, with z increasing along the grid."""
    a: complex = 1.
    b: complex = 0.
    c: complex = 0.

    def row(self, dz, upper=False):
        if self.a == self.b == 0:
            raise ValueError("a and b cannot both be zero")
        slope = self.b / dz
        if upper:
            return -slope, self.a + slope, self.c
        return self.a - slope, slope, self.c


@dataclass(frozen=True)
class KnifeEdge:
    """Opaque screen at range x_m spanning z_min_m through z_max_m."""
    x_m: float
    z_max_m: float
    z_min_m: float = 0.


class RationalHelmholtzPropagator:
    """Cartesian rational finite differences for the 2-D Helmholtz equation.

    Use create for automatic mesh selection. On a fixed grid choose z_order
    2 or 4, explicit factor pairs (coefs), inverse Z-transform contour
    radius and tolerance, or precomputed boundary coefficient arrays.
    """

    @classmethod
    def create(cls, freq_hz: float, wave_speed, kz_max, k_bounds, precision, mesh_params: HelmholtzMeshParams2D,
               rho=None, lower_terrain=None, upper_terrain=None, lower_refl_coef_func=None,
               rational_approx_order=(7, 8), approx_method='pade', lower_layer=None,
               lower_impedance_alpha=None, impedance_closure='compact', lower_bc=None, upper_bc=None):
        """``lower_impedance_alpha`` imposes the Leontovich condition ``du/dz + alpha u = 0``
        on the ground node of every column (the bottom row without terrain) instead of the
        Dirichlet row; it is the ground condition of the staircase over a finite-permittivity
        ground, where the lower NLBC of ``lower_refl_coef_func`` sits on the bottom row only.
        ``impedance_closure`` closes it through a ghost node: ``'compact'`` (fourth order) or
        ``'mirror'`` (second order)."""
        # Convert to float to avoid issues with JAX arrays in NumPy-based optimizer
        kz_max = float(kz_max)
        k_bounds = (float(k_bounds[0]), float(k_bounds[1]))
        precision = float(precision)

        dx_max = mesh_params.dx_output_m or mesh_params.x_size_m / (round(mesh_params.x_n_upper_bound / 2) - 1)
        dz_max = mesh_params.dz_output_m or mesh_params.z_size_m / (round(mesh_params.z_n_upper_bound / 2) - 1)

        # Constrain dz so that beta*dz < 2 for NLBC stability.
        # The nonlocal BC requires a fine enough z-grid for the discrete
        # Green's function (bessel ratio) to converge properly.
        beta_est = (k_bounds[0] + k_bounds[1]) / 2
        dz_nlbc_max = 2.0 / beta_est
        dz_max = min(dz_max, dz_nlbc_max)

        if rational_approx_order == None:
            orders = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),]
        else:
            orders = [rational_approx_order]

        cur_best = fm.inf
        xi_bounds_best = None
        for order in orders:
            beta_t, dx_computational_m_t, dz_computational_m_t = get_optimal_grid(
                kz_max, k_bounds[0], k_bounds[1], precision / mesh_params.x_size_m,
                dx_max=dx_max,
                dz_max=dz_max,
                propagator_order=order,
                approx_method=approx_method
            )
            if approx_method == 'ratinterp':
                xi_bounds_t = get_last_ratinterp_xi_bounds()
            else:
                xi_bounds_t = None

            if fm.isnan(beta_t):
                continue

            if mesh_params.dx_output_m:
                x_output_step_t = fm.ceil(mesh_params.dx_output_m / dx_computational_m_t)
                dx_computational_m_t = mesh_params.dx_output_m / x_output_step_t
            if mesh_params.dz_output_m:
                z_output_step_t = fm.ceil(mesh_params.dz_output_m / dz_computational_m_t)
                dz_computational_m_t = mesh_params.dz_output_m / z_output_step_t
            if mesh_params.x_n_upper_bound:
                x_output_step_t = fm.floor(dx_max / dx_computational_m_t)
                dx_computational_m_t = dx_max / x_output_step_t
            if mesh_params.z_n_upper_bound:
                z_output_step_t = fm.floor(dz_max / dz_computational_m_t)
                dz_computational_m_t = dz_max / z_output_step_t

            x_n_t = fm.ceil(mesh_params.x_size_m / dx_computational_m_t) + 1
            z_n_t = fm.ceil(mesh_params.z_size_m / dz_computational_m_t) + 1

            if x_n_t*z_n_t*order[1] < cur_best:
                cur_best = x_n_t*z_n_t*order[1]
                x_n = x_n_t
                z_n = z_n_t
                x_output_step = x_output_step_t
                z_output_step = z_output_step_t
                beta = beta_t
                dx_computational_m = dx_computational_m_t
                dz_computational_m = dz_computational_m_t
                rational_approx_order = order
                xi_bounds_best = xi_bounds_t

        if cur_best == fm.inf:
            raise ValueError(
                f"Grid optimization failed: could not find valid grid parameters. "
                f"Check k_bounds ({k_bounds}), kz_max ({kz_max}), and precision ({precision})."
            )

        print(f'rational_approx_order: {rational_approx_order}, '
              f'beta: {beta}, '
              f'dx: {dx_computational_m}, '
              f'dz: {dz_computational_m}')

        return cls(
            order=rational_approx_order,
            beta=beta,
            dx_m=dx_computational_m,
            dz_m=dz_computational_m,
            x_n=x_n,
            z_n=z_n,
            x_grid_scale=x_output_step,
            z_grid_scale=z_output_step,
            freq_hz=freq_hz,
            wave_speed=wave_speed,
            rho=rho,
            lower_terrain=lower_terrain,
            upper_terrain=upper_terrain,
            lower_refl_coef_func=lower_refl_coef_func,
            approx_method=approx_method,
            xi_bounds=xi_bounds_best,
            lower_layer=lower_layer,
            lower_impedance_alpha=lower_impedance_alpha,
            impedance_closure=impedance_closure, lower_bc=lower_bc, upper_bc=upper_bc,
        )

    def __init__(self, order: tuple[int, int], beta: float, dx_m: float, dz_m: float, x_n: int, z_n: int,
                 x_grid_scale: int, z_grid_scale: int, freq_hz: float, wave_speed,
                 rho=None, lower_terrain=None, upper_terrain=None, coefs=None, lower_nlbc_coefs=None, upper_nlbc_coefs=None,
                 lower_refl_coef_func=None, has_lower_nlbc: bool = False,
                 approx_method='pade', xi_bounds=None, lower_layer=None, z_offset_m: float = 0.0,
                 lower_impedance_alpha=None, impedance_closure='compact', lower_bc=None, upper_bc=None,
                 z_order=4, inv_z_transform_tau=None, inv_z_transform_rtol=None):
        if lower_bc is not None and (lower_impedance_alpha is not None or lower_refl_coef_func is not None
                                     or has_lower_nlbc or lower_terrain is not None):
            raise ValueError("local lower_bc requires a flat boundary without reflection or impedance options")
        self.local_lower_bc, self.local_upper_bc = lower_bc, upper_bc
        if lower_impedance_alpha is not None:
            if impedance_closure not in ('compact', 'mirror'):
                raise ValueError("impedance_closure must be 'compact' or 'mirror'")
            if lower_refl_coef_func is not None:
                raise ValueError("lower_impedance_alpha and lower_refl_coef_func are alternative lower boundary "
                                 "conditions")
            if rho is not None:
                raise NotImplementedError("lower_impedance_alpha is implemented for the scheme without density (rho)")
        # None, or (alpha, closure): the Leontovich condition du/dz + alpha u = 0 on the ground
        # node of every column, imposed by _lower_impedance_rows
        self.lower_impedance = None if lower_impedance_alpha is None \
            else (complex(lower_impedance_alpha), impedance_closure)
        self.order = order
        self.beta = beta
        self.dx_m = dx_m
        self.dz_m = dz_m
        self.x_n = x_n
        self.z_n = z_n
        self.x_grid_scale = x_grid_scale
        self.z_grid_scale = z_grid_scale
        self.approx_method = approx_method
        self.xi_bounds = xi_bounds
        if coefs is not None:
            self.coefs_t = coefs
            self.coefs = jnp.array(coefs, dtype=complex)
        elif approx_method == 'ratinterp' and xi_bounds is not None:
            t = ratinterp_propagator_coefs(
                order=self.order, beta=self.beta, dx=self.dx_m,
                xi_a=xi_bounds[0], xi_b=xi_bounds[1]
            )[0]
            a = [list(v) for v in t]
            self.coefs = jnp.array(a, dtype=complex)
            self.coefs_t = a
        else:
            t = pade_propagator_coefs(pade_order=self.order, beta=self.beta, dx=self.dx_m)[0]
            a = [list(v) for v in t]
            self.coefs = jnp.array(a, dtype=complex)
            self.coefs_t = a
        self.freq_hz = freq_hz
        if z_order not in (2, 4):
            raise ValueError("z_order must be 2 or 4")
        if inv_z_transform_tau is not None and inv_z_transform_tau <= 1:
            raise ValueError("inverse Z-transform contour radius must exceed one")
        if inv_z_transform_rtol is not None and inv_z_transform_rtol <= 0:
            raise ValueError("inverse Z-transform tolerance must be positive")
        self.z_order = z_order
        self.alpha = 1 / 12 if z_order == 4 else 0.
        self.inv_z_transform_tau = inv_z_transform_tau or 10 ** (3 / self.x_n)
        self.inv_z_transform_rtol = inv_z_transform_rtol
        self.wave_speed = wave_speed
        self.rho = rho
        self.lower_terrain = lower_terrain
        self.upper_terrain = upper_terrain
        self.lower_layer = lower_layer
        # Physical height of the lowest grid node: the computational domain is
        # [z_offset_m, z_offset_m + (z_n - 1) * dz_m] (used to lift the lower
        # boundary above a rough sea surface, see pywaveprop.rwp.RoughSeaSurface).
        self.z_offset_m = float(z_offset_m)
        if self.z_offset_m != 0.0 and any(v is not None for v in (rho, lower_terrain, upper_terrain, lower_layer)):
            raise ValueError("z_offset_m is only supported without rho, terrain and lower layer")
        self._prepare_het_arrays()
        gamma = (self.het[-1] - self.het[-2]) / self.dz_m
        # beta_param is the exterior het value at the upper boundary, adjusted
        # for the linear slope: beta = het[-1] - gamma*z_max.
        beta_nlbc = self.het[-1] - gamma * (self.z_n - 1) * self.dz_m
        if upper_bc is not None:
            upper_nlbc_coefs = jnp.zeros((1, max(order), max(order)), dtype=complex)
        self.upper_nlbc_coefs = upper_nlbc_coefs if upper_nlbc_coefs is not None else self._calc_upper_nlbc(beta_nlbc, gamma)

        # ``lower_nlbc_coefs`` alone does not switch the lower NLBC on: the pytree
        # round trip passes the zero placeholder below together with the static
        # flag, and a zero kernel would turn the Dirichlet row into u_1 = 0.
        self.has_lower_nlbc = bool(has_lower_nlbc or lower_refl_coef_func is not None)
        if self.has_lower_nlbc:
            if lower_nlbc_coefs is not None:
                self.lower_nlbc_coefs = lower_nlbc_coefs
            else:
                self.lower_nlbc_coefs = self._calc_lower_nlbc(lower_refl_coef_func, float(self.het[0].real))
        else:
            # Placeholder for jit/pytree consistency; never used when has_lower_nlbc is False.
            self.lower_nlbc_coefs = jnp.zeros(
                (self.x_n, max(self.order), max(self.order)), dtype=complex
            )


    def _prepare_het_arrays(self):
        if self.z_offset_m == 0.0:
            c_arr = self.wave_speed.on_regular_grid(RegularGrid(start=0, dx=self.dz_m, n=self.z_n))
        else:
            c_arr = self.wave_speed(self.z_computational_grid())
        k_arr = 2 * jnp.pi * self.freq_hz / c_arr
        self.het = jnp.array(k_arr ** 2 / self.beta ** 2 - 1.0, dtype=complex)

        self.ranges = getattr(self.wave_speed, "ranges", None)
        if self.ranges is not None:
            if self.z_offset_m:
                raise ValueError("range profiles require a zero vertical offset")
            grid = RegularGrid(start=0, dx=self.dz_m, n=self.z_n)
            speeds = self.wave_speed.columns_on_regular_grid(grid)
            self.het_cols = (2 * jnp.pi * self.freq_hz / (speeds * self.beta))**2 - 1
        self.rho_ranges = getattr(self.rho, "ranges", None)
        if self.rho_ranges is not None:
            self.rho_columns = tuple(self.rho.columns_on_regular_grid(RegularGrid(start, self.dz_m, n))
                                     for start, n in [(0., self.z_n), (.5*self.dz_m, self.z_n-2),
                                                      (1.5*self.dz_m, self.z_n-2)])
        if self.rho is not None:
            self.rho_v = self.rho.on_regular_grid(RegularGrid(start=0, dx=self.dz_m, n=self.z_n))
            self.rho_v_min = self.rho.on_regular_grid(RegularGrid(start=self.dz_m / 2, dx=self.dz_m, n=self.z_n - 2))
            self.rho_v_pls = self.rho.on_regular_grid(
                RegularGrid(start=self.dz_m * 3 / 2, dx=self.dz_m, n=self.z_n - 2))
        else:
            self.rho_v = jnp.ones(self.z_n)
            self.rho_v_min = jnp.ones(self.z_n - 2)
            self.rho_v_pls = jnp.ones(self.z_n - 2)

        # Terrain / layer geometry is stored as O(x_n) integer index arrays; the
        # (x_n, z_n) mask rows are generated on the fly at every range step
        # (see terrain_mask_row / het_row), which keeps the memory footprint
        # independent of the range extent.
        x_grid = RegularGrid(start=0, dx=self.dx_m, n=self.x_n)
        self._z_indices = jnp.arange(self.z_n)
        if self.lower_terrain is not None:
            # Zero out z_index < terrain_height (below ground in RWP)
            self.lower_terrain_idx = jnp.round(
                self.lower_terrain.on_regular_grid(x_grid) / self.dz_m).astype(jnp.int64)
        else:
            self.lower_terrain_idx = jnp.zeros(self.x_n, dtype=jnp.int64)
        if self.upper_terrain is not None:
            # Zero out z_index >= terrain_height (below bottom in UWA)
            self.upper_terrain_idx = jnp.round(
                self.upper_terrain.on_regular_grid(x_grid) / self.dz_m).astype(jnp.int64)
        else:
            self.upper_terrain_idx = jnp.full(self.x_n, self.z_n, dtype=jnp.int64)
        if self.lower_layer is not None:
            self.layer_idx = jnp.round(
                self.lower_layer.thickness.on_regular_grid(x_grid) / self.dz_m).astype(jnp.int64)
            self.layer_delta_het = jnp.asarray(self.lower_layer.k2_contrast / self.beta ** 2, dtype=complex)
        else:
            self.layer_idx = jnp.zeros(self.x_n, dtype=jnp.int64)
            self.layer_delta_het = jnp.asarray(0.0, dtype=complex)

    def terrain_mask_row(self, i):
        """Field mask (1 in the medium, 0 inside the terrain) at range step ``i``."""
        z = self._z_indices
        inside = (z >= self.lower_terrain_idx[i]) & (z < self.upper_terrain_idx[i])
        return jnp.where(inside, 1.0 + 0.0j, 0.0 + 0.0j)

    def het_row(self, i):
        """Heterogeneity profile at range step ``i`` (includes the lower layer)."""
        het = (self.het if self.ranges is None else
               interpolate_columns(i * self.dx_m, self.ranges, self.het_cols))
        if self.lower_layer is None:
            return het
        z = self._z_indices
        lo = self.lower_terrain_idx[i]
        inside = (z >= lo) & (z < lo + self.layer_idx[i])
        return het + self.layer_delta_het * inside

    @property
    def lower_terrain_mask(self):
        """Full (x_n, z_n) terrain mask. Diagnostics only: O(x_n * z_n) memory."""
        return jax.vmap(self.terrain_mask_row)(jnp.arange(self.x_n))

    def x_computational_grid(self):
        return jnp.arange(0, self.x_n) * self.dx_m

    def x_output_grid(self):
        return self.x_computational_grid()[::self.x_grid_scale]

    def z_computational_grid(self):
        return self.z_offset_m + jnp.arange(0, self.z_n) * self.dz_m

    def z_output_grid(self):
        return self.z_computational_grid()[::self.z_grid_scale]

    def _tree_flatten(self):
        dynamic = (self.wave_speed, self.rho, self.lower_terrain, self.upper_terrain,
                   self.lower_nlbc_coefs, self.upper_nlbc_coefs, self.lower_layer)
        static = {
            'z_order': self.z_order,
            'inv_z_transform_tau': self.inv_z_transform_tau,
            'inv_z_transform_rtol': self.inv_z_transform_rtol,
            'lower_bc': self.local_lower_bc, 'upper_bc': self.local_upper_bc,
            'order': self.order,
            'beta': self.beta,
            'dx_m': self.dx_m,
            'dz_m': self.dz_m,
            'x_n': self.x_n,
            'z_n': self.z_n,
            'coefs': self.coefs_t,
            'x_grid_scale': self.x_grid_scale,
            'z_grid_scale': self.z_grid_scale,
            'freq_hz': self.freq_hz,
            'has_lower_nlbc': self.has_lower_nlbc,
            'approx_method': self.approx_method,
            'xi_bounds': self.xi_bounds,
            'z_offset_m': self.z_offset_m,
            'lower_impedance_alpha': None if self.lower_impedance is None else self.lower_impedance[0],
            'impedance_closure': 'compact' if self.lower_impedance is None else self.lower_impedance[1],
        }
        return dynamic, static

    @classmethod
    def _tree_unflatten(cls, static, dynamic):
        unf = cls(wave_speed=dynamic[0], rho=dynamic[1], lower_terrain=dynamic[2],
                  upper_terrain=dynamic[3],
                  lower_nlbc_coefs=dynamic[4], upper_nlbc_coefs=dynamic[5],
                  lower_layer=dynamic[6], **static)
        return unf

    def _calc_nlbc(self, diff_eq_solution_ratio, inv_z_transform_rtol, use_jit=True):
        """Generic NLBC computation: convolve a 1D diff-eq solution ratio over the
        z-transform contour using FCC adaptive Fourier quadrature.

        diff_eq_solution_ratio: callable taking a complex spectral parameter ``s``
        and returning the corresponding boundary ratio (a JAX or python complex).
        use_jit: compile the ratio with jax.jit; safe only for jnp-based
        callables, a python-only callable must be evaluated eagerly.
        """
        num_roots, den_roots = self.coefs[:, 0], self.coefs[:, 1]
        m_size = self.coefs.shape[0]
        tau = self.inv_z_transform_tau
        num_roots_np = np.array(num_roots)
        den_roots_np = np.array(den_roots)

        if max(self.order) == 1:
            def nlbc_transformed(f):
                t = tau * np.exp(1j * f)
                s_val = (1 - t) / (-num_roots_np[0] + den_roots_np[0] * t)
                return np.array([complex(diff_eq_solution_ratio(jnp.asarray(s_val)))], dtype=complex)
        else:
            # Use scipy.linalg.funm for robust matrix function evaluation.
            # This avoids eigenvector discontinuity issues that cause FCC
            # adaptive integration to fail.
            from scipy import linalg as sla

            # compiled once per boundary: the coefficients of the ratio are otherwise
            # dispatched op by op for every eigenvalue (only possible when the
            # ratio itself is jnp-based; a python-only one cannot be traced)
            ratio_compiled = jax.jit(diff_eq_solution_ratio) if use_jit else diff_eq_solution_ratio

            def _scalar_diff_eq(s):
                s = np.asarray(s, dtype=complex)
                if s.ndim == 0:
                    return complex(ratio_compiled(jnp.asarray(s)))
                return np.array([complex(ratio_compiled(jnp.asarray(si))) for si in s])

            def nlbc_transformed(f):
                t = tau * np.exp(1j * f)
                matrix_a = np.diag(den_roots_np, 0) - np.diag(num_roots_np[1:], -1)
                matrix_a[0, -1] += -num_roots_np[0]
                matrix_a[0, 0] *= t
                matrix_b = np.diag(-np.ones(m_size)) + np.diag(np.ones(m_size - 1), -1) + 0j
                matrix_b[0, -1] = 1.0
                matrix_b[0, 0] *= t
                M = np.linalg.solve(matrix_a, matrix_b)
                res = sla.funm(M, _scalar_diff_eq)
                return res.reshape(m_size ** 2)

        fcca = FCCAdaptiveFourier(2 * cm.pi, -np.arange(0, self.x_n), rtol=inv_z_transform_rtol)

        coefs = (tau ** np.repeat(np.arange(0, self.x_n)[:, np.newaxis], m_size ** 2, axis=1) / (2 * cm.pi) *
                 fcca.forward(lambda t: np.array(nlbc_transformed(t), dtype=complex), 0, 2 * cm.pi)).reshape((self.x_n, m_size, m_size))

        return jnp.array(coefs)

    def _calc_upper_nlbc(self, beta, gamma=0.0):
        """Upper transparent NLBC, optionally with linear refractive-index slope."""
        if abs(gamma) < 10 * jnp.finfo(complex).eps:
            inv_z_transform_rtol = self.inv_z_transform_rtol or 1e-7

            def diff_eq_solution_ratio(s):
                a_m1 = 1 - self.alpha * (self.beta * self.dz_m) ** 2 * (s - beta)
                a_1 = 1 - self.alpha * (self.beta * self.dz_m) ** 2 * (s - beta)
                c = -2 + (2 * self.alpha - 1) * (self.beta * self.dz_m) ** 2 * (s - beta)
                mu = sqr_eq(a_1, c, a_m1)
                return 1 / mu
        else:
            inv_z_transform_rtol = self.inv_z_transform_rtol or 1e-11
            b = self.alpha * gamma * self.dz_m * (self.beta * self.dz_m) ** 2
            d = gamma * self.dz_m * (self.beta * self.dz_m) ** 2 - 2 * b

            def diff_eq_solution_ratio(s):
                a_m1 = 1 - self.alpha * (self.beta * self.dz_m) ** 2 * (s - beta) - b
                a_1 = 1 - self.alpha * (self.beta * self.dz_m) ** 2 * (s - beta) + b
                c = -2 + (2 * self.alpha - 1) * (self.beta * self.dz_m) ** 2 * (s - beta)
                return bessel_ratio_4th_order(a_m1, a_1, b, c, d, self.z_n - 1, inv_z_transform_rtol)

        return self._calc_nlbc(diff_eq_solution_ratio, inv_z_transform_rtol)

    def _lower_mu(self, s, beta_het):
        """Decaying root ``mu`` (``|mu| < 1``) of the discrete (4th-order) vertical
        equation in the homogeneous half-space above the lower boundary
        (NumPy, vectorised over ``s``)."""
        s = np.asarray(s, dtype=complex)
        a = 1 - self.alpha * (self.beta * self.dz_m) ** 2 * (s - beta_het)
        c = -2 + (2 * self.alpha - 1) * (self.beta * self.dz_m) ** 2 * (s - beta_het)
        # a mu^2 + c mu + a = 0: the roots are mu and 1/mu
        sq = np.sqrt(c ** 2 - 4 * a * a + 0j)
        mu1, mu2 = (-c + sq) / (2 * a), (-c - sq) / (2 * a)
        return np.where(np.abs(mu1) > np.abs(mu2), mu2, mu1)

    def lower_nlbc_contour_kz(self, n_phi: int = 4096):
        """Vertical wavenumbers ``k_z = log(mu) / (i dz)`` at the lower boundary
        sampled along the inverse z-transform contour ``|xi| = tau``.

        The samples trace a closed loop in the first quadrant of the ``k_z``
        plane whose interior is the image of ``|xi| > tau``: the lower reflection
        coefficient has to be analytic there, and ``1 + R`` zero-free, for the
        nonlocal BC to be causal and stable.
        """
        num = np.array(self.coefs[:, 0])
        den = np.array(self.coefs[:, 1])
        m_size = len(num)
        # denser sampling near xi = tau, which maps onto small k_z
        phi = np.concatenate([np.linspace(0, 2 * np.pi, n_phi, endpoint=False),
                              np.logspace(-7, -1, 200), 2 * np.pi - np.logspace(-7, -1, 200)])
        s_vals = []
        for f in phi:
            t = self.inv_z_transform_tau * np.exp(1j * f)
            if m_size == 1:
                s_vals.append(np.array([(1 - t) / (-num[0] + den[0] * t)]))
                continue
            matrix_a = np.diag(den, 0) - np.diag(num[1:], -1)
            matrix_a[0, -1] += -num[0]
            matrix_a[0, 0] *= t
            matrix_b = np.diag(-np.ones(m_size)) + np.diag(np.ones(m_size - 1), -1) + 0j
            matrix_b[0, -1] = 1.0
            matrix_b[0, 0] *= t
            s_vals.append(np.linalg.eigvals(np.linalg.solve(matrix_a, matrix_b)))
        mu = self._lower_mu(np.concatenate(s_vals), complex(self.het[0]))
        return np.log(mu) / (1j * self.dz_m)

    # relative tolerance of the adaptive inverse z-transform quadrature of the
    # lower NLBC; its error is amplified by up to tau**x_n = 1000 at the last step
    lower_nlbc_rtol = 1e-7

    def _calc_lower_nlbc(self, refl_coef_func, beta_het=0.0):
        """Lower NLBC for an angle-dependent reflection coefficient.

        ``refl_coef_func`` maps grazing angle (in degrees, complex) to the
        reflection coefficient. The discrete Green's-function ratio is constructed
        from the homogeneous half-space solution and adjusted for the boundary
        impedance via ``(1/mu + R*mu) / (1 + R)``.

        The grazing angle is complex along the inverse z-transform contour, so
        ``refl_coef_func`` must be the analytic continuation of the physical
        reflection coefficient, with ``1 + R`` free of zeros inside the contour
        loop (see :meth:`lower_nlbc_contour_kz`).

        ``beta_het`` is the exterior heterogeneity value at the lower boundary,
        i.e. ``het[0] = k[0]**2 / beta**2 - 1``.
        """
        # The ratio below is python-only (cmath plus an arbitrary reflection
        # coefficient function) and cannot be traced through jax.jit.
        inv_z_transform_rtol = self.inv_z_transform_rtol or self.lower_nlbc_rtol
        # Physical wavenumber at the boundary: k[0] = beta_ref * sqrt(1 + het[0]).
        # The Fresnel reflection coefficient requires the physical grazing angle,
        # not the angle in the beta-parameterized reference medium.
        k_boundary = self.beta * cm.sqrt(1 + beta_het)

        def diff_eq_solution_ratio(s):
            mu_c = complex(self._lower_mu(complex(s), beta_het))
            theta = cm.asin(1 / (1j * k_boundary * self.dz_m) * cm.log(mu_c)) / cm.pi * 180
            refl_coef = complex(refl_coef_func(theta))
            if abs(refl_coef) <= 1:
                return (1 / mu_c + refl_coef * mu_c) / (1 + refl_coef)
            # same ratio divided through by R: stays finite for large |R|
            refl_coef_inv = 1 / refl_coef
            return (refl_coef_inv / mu_c + mu_c) / (refl_coef_inv + 1)

        return self._calc_nlbc(diff_eq_solution_ratio, inv_z_transform_rtol, use_jit=False)

    @jax.jit
    def _Crank_Nikolson_propagate_no_rho_4th_order(self, a, b, initial, het, lower_bound=(1, 0, 0), upper_bound=(0, 1, 0),
                                                   ground_idx=None):
        alpha = self.alpha
        c_a = alpha * (self.beta * self.dz_m) ** 2 + a + alpha * a * (self.beta * self.dz_m) ** 2 * het
        c_b = alpha * (self.beta * self.dz_m) ** 2 + b + alpha * b * (self.beta * self.dz_m) ** 2 * het
        d_a = (self.beta * self.dz_m) ** 2 * (1 - 2 * alpha) - 2 * a + (a * (self.beta * self.dz_m) ** 2 - 2 * a * alpha * (self.beta * self.dz_m) ** 2) * het
        d_b = (self.beta * self.dz_m) ** 2 * (1 - 2 * alpha) - 2 * b + (b * (self.beta * self.dz_m) ** 2 - 2 * b * alpha * (self.beta * self.dz_m) ** 2) * het

        rhs = d_a * initial
        rhs = rhs.at[1::].set(rhs[1::] + c_a[:-1:] * initial[:-1:])
        rhs = rhs.at[:-1:].set(rhs[:-1:] + c_a[1::] * initial[1::])
        d_b = d_b.at[0].set(lower_bound[0])
        d_b = d_b.at[-1].set(upper_bound[1])
        diag_1 = c_b[1::]
        diag_1 = diag_1.at[0].set(lower_bound[1])
        diag_m1 = c_b[:-1:]
        diag_m1 = diag_m1.at[-1].set(upper_bound[0])
        rhs = rhs.at[0].set(lower_bound[2])
        rhs = rhs.at[-1].set(upper_bound[2])
        if ground_idx is not None:
            d_b, diag_1, diag_m1, rhs = self._lower_impedance_rows(a, b, initial, het, d_b, diag_1, diag_m1, rhs,
                                                                   ground_idx)
        tridiag_op = lineax.TridiagonalLinearOperator(d_b, diag_m1, diag_1)
        res = lineax.linear_solve(tridiag_op, rhs)
        return res.value

    def _lower_impedance_rows(self, a, b, initial, het, diag, upper, lower, rhs, g):
        """The rows of one Padé substep under the staircase with ``lower_impedance``: the
        nodes below the ground node ``g`` of the column carry the identity (the field is zero
        there), and row ``g`` the Leontovich condition ``du/dz + alpha u = 0`` closed through
        the ghost node ``g - 1 = p0 u_g + q0 u_(g+1)``, ``w = alpha dz``.  'mirror':
        ``(p0, q0) = (2 w, 1)``, a central difference, second order.  'compact': the fourth-order
        closure of the terrain-following propagator, ``(u_1 - u_-1) + w (u_-1 + 4 u_0 + u_1) / 3 = 0``.
        The coefficients of row ``g`` are those of the interior scheme; the ghost node has the
        heterogeneity of the node below the ground, extrapolated quadratically under the bottom row."""
        alpha = self.alpha
        tau2 = (self.beta * self.dz_m) ** 2
        n = initial.shape[0]
        j = jnp.arange(n)
        below, at = j < g, j == g
        gp = jnp.minimum(g + 1, n - 1)                 # the first node above the ground
        het_gh = jnp.where(g > 0, het[jnp.maximum(g - 1, 0)], 3 * het[0] - 3 * het[1] + het[2])
        impedance, closure = self.lower_impedance
        w = impedance * self.dz_m
        if closure == 'mirror':
            p0, q0 = 2 * w, 1.0 + 0j
        else:
            p0, q0 = (4 * w / 3) / (1 - w / 3), (1 + w / 3) / (1 - w / 3)

        def off(c, h):                                 # coefficient of the neighbour with heterogeneity h
            return alpha * tau2 + c + alpha * c * tau2 * h

        def dgn(c, h):                                 # coefficient of the node itself
            return tau2 * (1 - 2 * alpha) - 2 * c + (c * tau2 - 2 * c * alpha * tau2) * h

        u_g, u_p = initial[g], initial[gp]
        rhs_g = dgn(a, het[g]) * u_g + off(a, het[gp]) * u_p + off(a, het_gh) * (p0 * u_g + q0 * u_p)
        zero = jnp.zeros((), dtype=diag.dtype)
        diag = jnp.where(below, 1.0 + 0j, jnp.where(at, dgn(b, het[g]) + off(b, het_gh) * p0, diag))
        upper = jnp.where(j[:-1] < g, zero, jnp.where(j[:-1] == g, off(b, het[gp]) + off(b, het_gh) * q0, upper))
        lower = jnp.where(j[:-1] < g, zero, lower)
        rhs = jnp.where(below, zero, jnp.where(at, rhs_g, rhs))
        return diag, upper, lower, rhs

    @jax.jit
    def _Crank_Nikolson_propagate_rho_4th_order(self, a, b, initial, het, lower_bound=(1, 0, 0), upper_bound=(0, 1, 0), density=None):
        rho_v, rho_v_min, rho_v_pls = density
        alpha_m = self.alpha * rho_v[1:-1]
        tau2 = (self.beta * self.dz_m) ** 2

        c_a_left = 1 / rho_v_min * (alpha_m * tau2 + a * rho_v[1:-1:] + a * alpha_m * tau2 * het[:-2:])
        c_a_right = 1 / rho_v_pls * (alpha_m * tau2 + a * rho_v[1:-1:] + a * alpha_m * tau2 * het[2::])
        c_b_left = 1 / rho_v_min * (alpha_m * tau2 + b * rho_v[1:-1:] + b * alpha_m * tau2 * het[:-2:])
        c_b_right = 1 / rho_v_pls * (alpha_m * tau2 + b * rho_v[1:-1:] + b * alpha_m * tau2 * het[2::])

        het_mid2 = 1 / rho_v_pls + 1 / rho_v_min

        d_a = tau2 * (1 - alpha_m * het_mid2) - a * het_mid2 * \
              rho_v[1:-1:] + a * tau2 * het[1:-1:] - a * alpha_m * tau2 * het[1:-1:] * het_mid2

        d_b = tau2 * (1 - alpha_m * het_mid2) - b * het_mid2 * \
              rho_v[1:-1:] + b * tau2 * het[1:-1:] - b * alpha_m * tau2 * het[1:-1:] * het_mid2

        rhs = jnp.concatenate((jnp.array([0.0]), d_a, jnp.array([0.0]))) * initial
        rhs = rhs.at[1::].add(jnp.concatenate((c_a_left, jnp.array([0.0]))) * initial[:-1:])
        rhs = rhs.at[:-1:].add(jnp.concatenate((jnp.array([0.0]), c_a_right)) * initial[1::])
        rhs = rhs.at[0].set(lower_bound[2])
        rhs = rhs.at[-1].set(upper_bound[2])

        d_b = jnp.concatenate((jnp.array([lower_bound[0]]), d_b, jnp.array([upper_bound[1]])))
        c_b_left = jnp.concatenate((c_b_left, jnp.array([upper_bound[0]])))
        c_b_right = jnp.concatenate((jnp.array([lower_bound[1]]), c_b_right))

        tridiag_op = lineax.TridiagonalLinearOperator(d_b, c_b_left, c_b_right)
        res = lineax.linear_solve(tridiag_op, rhs)
        return res.value

    @jax.jit
    def _Crank_Nikolson_propagate(self, a, b, initial, het, lower_bound=(1, 0, 0), upper_bound=(0, 1, 0), ground_idx=None, density=None):
        if self.local_upper_bc is not None:
            upper_bound = self.local_upper_bc.row(self.dz_m, upper=True)
        if self.local_lower_bc is not None:
            lower_bound = self.local_lower_bc.row(self.dz_m)
        if self.rho is None:
            return self._Crank_Nikolson_propagate_no_rho_4th_order(
                a, b, initial, het, lower_bound, upper_bound, ground_idx)
        return self._Crank_Nikolson_propagate_rho_4th_order(
            a, b, initial, het, lower_bound, upper_bound, density)

    @jax.jit
    def _step(self, initial, upper_convolution, lower_convolution, het, ground_idx=None, density=None):
        upper_field = jnp.zeros(len(self.coefs), dtype=complex)
        lower_field = jnp.zeros(len(self.coefs), dtype=complex)

        if self.has_lower_nlbc:
            def substep(i, val):
                y0, lower_field, upper_field = val
                upper_bound = (1,
                               -self.upper_nlbc_coefs[0, i, i],
                               upper_convolution[i] + self.upper_nlbc_coefs[0, i] @ upper_field)
                lower_bound = (-self.lower_nlbc_coefs[0, i, i],
                               1,
                               lower_convolution[i] + self.lower_nlbc_coefs[0, i] @ lower_field)
                y1 = self._Crank_Nikolson_propagate(self.coefs[i][0], self.coefs[i][1], y0, het,
                                                    lower_bound=lower_bound, upper_bound=upper_bound,
                                                    ground_idx=ground_idx, density=density)
                lower_field = lower_field.at[i].set(y1[0])
                upper_field = upper_field.at[i].set(y1[-1])
                return y1, lower_field, upper_field
        else:
            def substep(i, val):
                y0, lower_field, upper_field = val
                upper_bound = (1,
                               -self.upper_nlbc_coefs[0, i, i],
                               upper_convolution[i] + self.upper_nlbc_coefs[0, i] @ upper_field)
                y1 = self._Crank_Nikolson_propagate(self.coefs[i][0], self.coefs[i][1], y0, het,
                                                    upper_bound=upper_bound, ground_idx=ground_idx, density=density)
                upper_field = upper_field.at[i].set(y1[-1])
                return y1, lower_field, upper_field

        return jax.lax.fori_loop(0, len(self.coefs), substep, (initial, lower_field, upper_field))

    def _convolution(self, a, b, i):
        """sum_{ind=1}^{i-1} a[ind] @ b[i-ind], vectorised over ``ind``.

        ``a`` has shape (x_n, p, p) and ``b`` (x_n, p).  The gather of the
        reversed history plus one einsum replaces a sequential loop of x_n tiny
        matrix-vector products per range step, whose dispatch overhead used to
        dominate long-range runs (O(x_n^2) loop iterations).
        """
        n = a.shape[0]
        ind = jnp.arange(n)
        hist = b[jnp.clip(i - ind, 0, n - 1)]
        mask = ((ind >= 1) & (ind < i)).astype(b.dtype)
        return jnp.einsum('njk,nk->j', a, hist * mask[:, None])

    @jax.jit
    def compute(self, initial):
        """Forward complex envelope. Multiply by exp(i*beta*x) for carrier phase."""
        self._prepare_het_arrays()
        return self._march(initial)[0]

    def compute_with_edges(self, initial, edges, *, reflections=0, tolerance=0.,
                           reflection_solver="sweeps", gmres_restart=80, gmres_maxiter=2,
                           return_residual=False):
        """March through thin screens snapped to the nearest computational range.

        With reflection_solver="sweeps", each sweep adds one reflection.
        A positive tolerance stops at this relative incremental field norm.
        Use fixed sweeps (tolerance zero) for automatic differentiation.

        With reflection_solver="gmres", leave reflections at zero. Solve
        for all reflected sources to relative residual tolerance (default
        1e-7). Each of gmres_maxiter cycles uses up to gmres_restart steps.
        Set return_residual to get (field, relative residual). Failure raises
        RuntimeError in eager execution and produces a NaN field under JIT.
        """
        if reflection_solver not in ("sweeps", "gmres"):
            raise ValueError("reflection_solver must be 'sweeps' or 'gmres'")
        if reflections < 0 or tolerance < 0 or not fm.isfinite(tolerance):
            raise ValueError("reflections and tolerance must be nonnegative and finite")
        if reflection_solver == "gmres":
            if reflections:
                raise ValueError("Leave reflections at zero when using GMRES")
            if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (gmres_restart, gmres_maxiter)):
                raise ValueError("gmres_restart and gmres_maxiter must be positive integers")
        elif return_residual:
            raise ValueError("return_residual requires GMRES")
        if not edges:
            field = self.compute(initial)
            return (field, jnp.asarray(0.)) if return_residual else field
        if any(bc is not None and bc.c != 0 for bc in (self.local_lower_bc, self.local_upper_bc)):
            raise ValueError("Screen propagation requires homogeneous boundaries")
        rows = [round(edge.x_m / self.dx_m) for edge in edges]
        if len(set(rows)) != len(rows) or not all(0 < i < self.x_n - 1 for i in rows):
            raise ValueError("Screens require distinct interior range nodes")
        z = self.z_computational_grid()
        masks = jnp.stack([(z >= e.z_min_m) & (z <= e.z_max_m) for e in edges])
        if any(e.z_min_m > e.z_max_m for e in edges):
            raise ValueError("Invalid screen height interval")
        screens = (jnp.asarray(rows), masks)
        sources = jnp.zeros(masks.shape, dtype=complex)
        self._prepare_het_arrays()
        total, sources = self._march(initial, screens, sources)
        if reflection_solver == "gmres":
            tol = tolerance or 1e-7
            reflected, residual = self._gmres_reflections(screens, sources, tol, gmres_restart, gmres_maxiter)
            converged = residual <= tol
            if not isinstance(converged, jax.core.Tracer) and not converged:
                raise RuntimeError(f"GMRES reflection solve failed: relative residual {residual:.3g}, "
                                   f"target {tol:.3g}")
            field = jnp.where(converged, total + reflected, jnp.nan)
            return (field, residual) if return_residual else field

        for bounce in range(reflections):
            field, sources = self._march(jnp.zeros_like(initial), screens, sources,
                                          reverse=bounce % 2 == 0)
            total = total + field
            if tolerance and jnp.linalg.norm(field) <= tolerance * jnp.linalg.norm(total):
                break
        return total

    @partial(jax.jit, static_argnames=("restart", "maxiter"))
    def _gmres_reflections(self, screens, first, tol, restart, maxiter):
        # T maps backward screen sources to the next backward sources.
        # Only the final round trip needs to retain the two output fields.
        zero = jnp.zeros(self.z_n, dtype=complex)

        def round_trip(sources):
            backward, forward_sources = self._march(zero, screens, sources, reverse=True)
            forward, returned = self._march(zero, screens, forward_sources)
            return backward + forward, returned

        def system(sources):
            return sources - round_trip(sources)[1]

        sources, _ = jax.scipy.sparse.linalg.gmres(
            system, first, tol=tol, restart=restart, maxiter=maxiter, solve_method="incremental")
        field, returned = round_trip(sources)
        # Reuse the final march to check the true residual of (I - T)s = b.
        norm = jnp.linalg.norm(first)
        residual = jnp.linalg.norm(sources - returned - first) / jnp.where(norm > 0, norm, 1.)
        return field, residual

    def _march(self, initial, screens=None, sources=None, reverse=False):
        initial = jnp.asarray(initial, dtype=complex)
        if initial.shape != (self.z_n,):
            raise ValueError("Sample the initial aperture on z_computational_grid()")
        start = self.x_n - 1 if reverse else 0
        scattered = None if screens is None else jnp.zeros_like(sources)

        results = jnp.zeros((len(self.x_output_grid()), len(self.z_output_grid())), dtype=complex)
        results = results.at[0, :].set(initial[::self.z_grid_scale])

        def body_fun(step, val):
            i = start - step if reverse else step
            y0, res, lower_field, upper_field, reflected = val
            upper_convolution = (self._convolution(self.upper_nlbc_coefs, upper_field, step)
                                 if self.local_upper_bc is None else jnp.zeros(max(self.order), complex))
            if self.has_lower_nlbc:
                lower_convolution = self._convolution(self.lower_nlbc_coefs, lower_field, step)
            else:
                lower_convolution = jnp.zeros(max(self.order), dtype=complex)
            # the staircase over an impedance ground: its condition sits on the ground node of the column
            ground_idx = self.lower_terrain_idx[i] if self.lower_impedance is not None else None
            density = None
            if self.rho is not None:
                density = (self.rho_v, self.rho_v_min, self.rho_v_pls)
                if self.rho_ranges is not None:
                    density = tuple(interpolate_columns(i * self.dx_m, self.rho_ranges, cols)
                                    for cols in self.rho_columns)
            y1, lower_field_i, upper_field_i = self._step(y0, upper_convolution, lower_convolution,
                                                          self.het_row(i), ground_idx, density)
            y1 = y1 * self.terrain_mask_row(i)
            output = y1
            if screens is not None:
                rows, masks = screens
                active = (rows[:, None] == i) & masks
                # Convert incident amplitudes between exp(+i beta x) and
                # exp(-i beta x) frames at the screen, with PEC reflection -1.
                phase = jnp.exp((-2j if reverse else 2j) * self.beta * self.dx_m * i)
                reflected = jnp.where(active, -phase * y1, reflected)
                blocked = jnp.any(active, axis=0)
                output = jnp.where(blocked, 0., y1)
                y1 = output + jnp.sum(jnp.where(active, sources, 0.), axis=0)
                if reverse:
                    output = phase * output
            res = jax.lax.cond(i % self.x_grid_scale == 0, lambda: res.at[i // self.x_grid_scale, :].set(output[::self.z_grid_scale]), lambda: res)
            upper_field = upper_field.at[step].set(upper_field_i)
            lower_field = lower_field.at[step].set(lower_field_i)
            return y1, res, lower_field, upper_field, reflected

        zeros_field = jnp.zeros(shape=(round(self.x_n), max(self.order)), dtype=complex)
        _, results, _, _, scattered = jax.lax.fori_loop(
            1, self.x_n, body_fun,
            (initial, results, zeros_field, zeros_field, scattered),
        )

        return results, scattered


tree_util.register_pytree_node(RationalHelmholtzPropagator,
                               RationalHelmholtzPropagator._tree_flatten,
                               RationalHelmholtzPropagator._tree_unflatten)
tree_util.register_pytree_node(LinearSlopeWaveSpeedModel,
                               LinearSlopeWaveSpeedModel._tree_flatten,
                               LinearSlopeWaveSpeedModel._tree_unflatten)
tree_util.register_pytree_node(StaircaseRhoModel,
                               StaircaseRhoModel._tree_flatten,
                               StaircaseRhoModel._tree_unflatten)
