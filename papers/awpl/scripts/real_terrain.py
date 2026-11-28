"""Real-terrain runs of the letter: the terrain-following (TF) solver and the package
staircase on a great-circle terrain profile (shared by the two real-terrain figures).

Both solvers start from the same Gaussian aperture, built relative to the ground at the
transmitter, and march in the same standard troposphere (``dM/dz = 0.118`` M-units/m,
which includes the Earth flattening).  The package convention is kept: a negative
elevation angle tilts the beam up.
"""
import os
import sys
from copy import deepcopy

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cw  # noqa: E402

GRAD = 0.118


def tf_params(x_max, z_top, aperture, dx_out, dz_out, smooth, transition, precision=1e-2):
    """Parameters of the TF front-end: the domain top is at ``z_top`` (m ASL), the
    aperture is given explicitly (no widening by the terrain slope)."""
    from pywaveprop.rwp_jax import RWPComputationalParams
    p = RWPComputationalParams(max_range_m=float(x_max), max_height_m=float(z_top), max_angle_deg=float(aperture),
                               dx_m=float(dx_out), dz_m=float(dz_out))
    p.precision = precision
    p.terrain_method = 'transform'
    p.terrain_smoothing_m = float(smooth)
    p.terrain_transition_m = float(transition)
    p.terrain_slope_aperture = False
    return p


def create_model(src, env, params):
    """The TF propagator with its grid (optimizer), coordinate tables and, unless an
    absorbing layer replaces it, the kernels of the upper NLBC."""
    from pywaveprop.rwp_jax import create_rwp_tf_model
    return create_rwp_tf_model(src, env, params)


def output_nodes(model):
    """Physical coordinates ``(x, z)`` of the output nodes of a TF model, as
    ``output_metrics()`` of the model; the map is evaluated on the output levels only,
    which keeps it cheap when the output has a column at every range step."""
    eta = model.eta_computational_grid()[::model.z_grid_scale]
    mt = model.terrain_map.metrics(np.asarray(model.x_output_grid()), eta)
    return np.asarray(mt.x), np.asarray(mt.z)


def march_tf(model, src, time_compiled=True):
    import jax.numpy as jnp
    from pywaveprop.rwp_field import TerrainFollowingRWPField
    x0, z0 = model.initial_points()
    h0 = float(model.terrain_map.boundary(np.zeros(1))[0])
    src_local = deepcopy(src)
    src_local.height_m = src.height_m - h0
    init = src_local.aperture(jnp.asarray(z0 - h0))
    if time_compiled:
        model.compute(init)
    with cw.Timer() as t:
        f = model.compute(init)
    x_phys, z_phys = output_nodes(model)
    field = TerrainFollowingRWPField(
        x_grid=model.x_output_grid(), z_grid=model._z_identity(model.eta_computational_grid()[::model.z_grid_scale]),
        freq_hz=src.freq_hz, field=f, x_phys=x_phys, z_phys=z_phys,
        terrain_x=model.terrain_map.x_fine, terrain_z=model.terrain_map.boundary_fine)
    return field, model, t.seconds


def every_step_output(model):
    """Copy of a TF model or of a staircase model that stores the field at every range
    step instead of every ``x_grid_scale`` steps: the computational grid, the tables,
    the reference wavenumber and the NLBC kernels are those of ``model``."""
    from pywaveprop.helmholtz_jax import RationalHelmholtzPropagator
    from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator
    if isinstance(model, TerrainFollowingHelmholtzPropagator):
        return TerrainFollowingHelmholtzPropagator(
            order=model.order, beta=model.beta, dx_m=model.dx_m, dz_m=model.dz_m, x_n=model.x_n, z_n=model.z_n,
            x_grid_scale=1, z_grid_scale=model.z_grid_scale, freq_hz=model.freq_hz, coefs=model.coefs_t,
            tables=model.tables, terrain_map=model.terrain_map, lower_bc=model.lower_bc, upper_bc=model.upper_bc,
            flux_order=model.flux_order, lower_impedance_alpha=model.lower_impedance_alpha,
            impedance_closure=model.impedance_closure, x_min_m=model.x_min_m, approx_method=model.approx_method,
            xi_bounds=model.xi_bounds, upper_nlbc_coefs=model.upper_nlbc_coefs)
    impedance = model.lower_impedance
    return RationalHelmholtzPropagator(
        order=model.order, beta=model.beta, dx_m=model.dx_m, dz_m=model.dz_m, x_n=model.x_n, z_n=model.z_n,
        x_grid_scale=1, z_grid_scale=model.z_grid_scale, freq_hz=model.freq_hz, wave_speed=model.wave_speed,
        rho=model.rho, lower_terrain=model.lower_terrain, upper_terrain=model.upper_terrain, coefs=model.coefs_t,
        lower_nlbc_coefs=model.lower_nlbc_coefs if model.has_lower_nlbc else None,
        upper_nlbc_coefs=model.upper_nlbc_coefs, has_lower_nlbc=model.has_lower_nlbc,
        approx_method=model.approx_method, xi_bounds=model.xi_bounds, lower_layer=model.lower_layer,
        z_offset_m=model.z_offset_m, lower_impedance_alpha=None if impedance is None else impedance[0],
        impedance_closure='compact' if impedance is None else impedance[1])


def tf_twin(model, upper_bc):
    """Copy of a TF model with another condition on the top (same grid, tables and
    ground condition): ``'dirichlet'`` puts ``u = 0`` on the top node."""
    from pywaveprop.helmholtz_tf_jax import TerrainFollowingHelmholtzPropagator
    return TerrainFollowingHelmholtzPropagator(
        order=model.order, beta=model.beta, dx_m=model.dx_m, dz_m=model.dz_m, x_n=model.x_n, z_n=model.z_n,
        x_grid_scale=model.x_grid_scale, z_grid_scale=model.z_grid_scale, freq_hz=model.freq_hz,
        tables=model.tables, terrain_map=model.terrain_map, lower_bc=model.lower_bc, upper_bc=upper_bc,
        flux_order=model.flux_order, lower_impedance_alpha=model.lower_impedance_alpha,
        impedance_closure=model.impedance_closure, x_min_m=model.x_min_m, approx_method=model.approx_method,
        xi_bounds=model.xi_bounds)


def model_info(model, x_max):
    """Grid and map data of a TF model; the ranges of the metric coefficients are
    evaluated on a fine sampling of the (xi, eta) domain."""
    tm = model.terrain_map
    mp = tm.metrics(np.linspace(0.0, x_max, 512), np.linspace(0.0, tm.eta_lab, 256))
    r = mp.h_eta / mp.h_xi
    return dict(dx=float(model.dx_m), deta=float(model.dz_m), beta=float(model.beta), x_n=int(model.x_n), z_n=int(model.z_n),
                nodes=int(model.x_n * model.z_n), order=[int(v) for v in model.order], slope_deg=float(tm.max_slope_deg()),
                transition_m=float(tm.L), smoothing_m=float(tm.smoothing_m), z_ref_m=float(tm.z_off),
                h_xi_range=[float(mp.h_xi.min()), float(mp.h_xi.max())], r_range=[float(r.min()), float(r.max())],
                z_top_m=float(model._z_identity(np.array([(model.z_n - 1) * model.dz_m]))[0]),
                x_grid_scale=int(model.x_grid_scale), z_grid_scale=int(model.z_grid_scale))


def staircase_model(src, env, params):
    """Package staircase model on the grid of its optimizer."""
    from pywaveprop.rwp_jax import create_rwp_model
    return create_rwp_model(src, env, params)


def staircase_forward(src, env, params, h0, time_compiled=True):
    """Package staircase (its own optimizer grid) started from the same aperture as
    the TF solver: relative to the ground ``h0`` at the transmitter."""
    model = staircase_model(src, env, params)
    if time_compiled:
        cw.march(model, src, h0)
    with cw.Timer() as t:
        f = cw.march(model, src, h0)
    return f, model, t.seconds


def to_cartesian(field_tf, field_st, x_step, z_step, z_top):
    """Path loss of both fields on a common Cartesian grid (m ASL): ``(x, z, pl_tf,
    pl_st, terrain)``; NaN where a field is not defined (below the ground)."""
    x = np.arange(0.0, np.asarray(field_tf.x_phys)[-1].mean() + 1e-6, x_step)
    z = np.arange(0.0, z_top + 1e-6, z_step)
    pl_tf = field_tf.on_regular_grid(x, z, cw.path_loss(np.asarray(field_tf.field), field_tf.x_phys, field_tf.freq_hz))
    xs, zs = np.asarray(field_st.x_grid), np.asarray(field_st.z_grid)
    fi = np.asarray(field_st.field)
    xi = np.clip(np.round(x / (xs[1] - xs[0])).astype(int), 0, xs.size - 1)
    zi = np.clip(np.round(z / (zs[1] - zs[0])).astype(int), 0, zs.size - 1)
    X = x[:, None]
    pl_st = cw.path_loss(fi[np.ix_(xi, zi)], np.broadcast_to(X, (x.size, z.size)), field_st.freq_hz)
    terrain = np.interp(x, np.asarray(field_tf.terrain_x), np.asarray(field_tf.terrain_z))
    return x, z, pl_tf, pl_st, terrain


def height_agl(pl, z, terrain, h):
    """Path loss ``h`` metres above the ground along the path (NaN where undefined)."""
    out = np.full(pl.shape[0], np.nan)
    for i in range(pl.shape[0]):
        col = pl[i]
        ok = np.isfinite(col)
        if ok.sum() > 1:
            out[i] = np.interp(terrain[i] + h, z[ok], col[ok], left=np.nan, right=np.nan)
    return out


def difference_stats(diff, mask):
    d = diff[mask & np.isfinite(diff)]
    if d.size == 0:
        return dict(n=0)
    return dict(n=int(d.size), median_abs_db=float(np.median(np.abs(d))), p90_abs_db=float(np.percentile(np.abs(d), 90)),
                mean_db=float(d.mean()), max_abs_db=float(np.abs(d).max()))
