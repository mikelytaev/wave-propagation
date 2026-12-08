"""Fig. 3: short-range real terrain (18.5 km): terrain-following (TF) solver against
the package staircase.

A 100 MHz antenna stands 30 m above the ground on a mountain flank in the Wuyi
Mountains (Fujian, China, 27.568 N 118.261 E) and radiates a 10-degree beam tilted
3 degrees up along the great circle to 27.686 N 118.129 E.  The ground rises in
front of the antenna to a crest (about 800 m at 1.1 km), falls to a valley (about
215 m at 8 km) and rises again to a ridge (about 715 m at 15.8 km).  Both solvers
use the same terrain, smoothed with a Gaussian of 100 m, and the same antenna
pattern, 30 m above the smoothed ground.  The relief (606 m) sets the transition
layer of the TF coordinates (1.2 km), so the top of the domain is at 2 km.  The
ground is wet (eps = 25, sigma = 0.02 S/m); the troposphere is standard
(``dM/dz = 0.118`` M-units/m).  H and V polarization.

* TF: aperture beam + tilt + maximum slope (near the ground the coordinate lines follow
  the terrain), on the raw samples (its map smooths them); staircase: aperture beam +
  tilt + twice the maximum slope (rays reflected by the slopes), on the smoothed terrain
  sampled every 5 m.  Each on the grid of its optimizer.
* Both at the precision 1e-2 on the grid of their optimizer (the compiled march is timed,
  on one CPU core).
* The TF solver also at the precision 1e-3 (convergence check; the maps of the figure use
  this run).
* Phase comparison: TF (1e-3), staircase (1e-2) and TF (1e-2), V polarization, with the
  field stored at every range step (same computational grids and NLBC kernels).  The
  solvers store envelopes with the fast phase removed: psi = u exp(i beta x) for the
  staircase and psi = u exp(i beta xi) for the TF solver, where xi is the coordinate of
  the trajectory (it differs from the range x in the terrain-following layer) and beta
  differs between the two.  The phases of the full fields are therefore compared on the
  grid of the staircase, the TF envelope and its reference xi being interpolated
  linearly (the real and the imaginary parts separately: a wrapped phase cannot be
  interpolated).

    .venv/bin/python papers/awpl/scripts/fig3_terrain_short.py [--rerun] [--worker POL_SOLVER_DIGIT[_fine]]

Writes ``figs/fig3_terrain_short.pdf`` and ``figs/fig3_terrain_short.json``.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import real_terrain as rt  # noqa: E402

NAME = 'wuyi'
P1, P2 = (27.56818, 118.26141), (27.68576, 118.12855)
FREQ = 100e6
BEAM, TILT = 10.0, -3.0            # tilt: 3 degrees up (package convention: negative = up)
ANT_AGL = 30.0                     # the antenna above the smoothed ground (m)
Z_TOP = 2000.0                     # m ASL: above the transition layer (1.2 km) of the 606 m relief
SMOOTH = 100.0                     # Gaussian smoothing of the terrain (m)
DX_OUT, DZ_OUT = 25.0, 1.0         # output steps (m)
PL_RANGE = (80.0, 180.0)           # colour range of the path-loss map (dB)
PL_SHOWN = 160.0                   # panels (b) and (c) show where the TF path loss is below this (dB): the region of the statistics
NEAR_X = 4000.0                    # the rays that the slope in front of the antenna reflects stay within this range of it (m)
LARGE_DB = 10.0                    # a path-loss difference of the two solvers above this (dB) is large
POLS = ('V', 'H')
RUNS = [(pol, 'tf', 3) for pol in POLS] + [(pol, solver, 2) for pol in POLS for solver in ('tf', 'st')]
PHASE_RUNS = [('V', 'tf', 3), ('V', 'st', 2), ('V', 'tf', 2)]   # the third: TF against itself (reference)
PHASE_CELL = (5, 5)                # cell of the phase map in nodes of the staircase grid (25 m x 5 m)
PHASE_COHERENCE = 0.8              # a cell is fully coloured from this coherence on; below, it turns grey
PHASE_RANGE = 30.0                 # colour range of the phase difference (deg); saturated beyond


def setup():
    """The raw profile ``(x, h)`` and the terrain map of the TF solver ``tm`` (its smoothed
    boundary is also the terrain of the staircase)."""
    x, h = cw.profile(NAME, P1, P2, n_points=1500)
    relief = float(h.max() - h.min())
    transition = max(2.0 * relief, 30.0 * cw.C0 / FREQ, 4.0 * SMOOTH)
    from pywaveprop.terrain_transform import OrthogonalTerrainMap
    tm = OrthogonalTerrainMap(x, h, x_max_m=float(x[-1]), kind='half_space', transition_m=transition,
                              z_ref_m=float(np.mean(h)), smoothing_m=SMOOTH)
    return x, h, transition, tm


def smoothed_terrain(x, tm, step=5.0):
    """The smoothed boundary of the map on a regular grid, as a terrain model."""
    from pywaveprop.helmholtz_jax import PiecewiseLinearTerrainModel
    xs = np.arange(0.0, float(x[-1]) + 1e-6, step)
    return PiecewiseLinearTerrainModel(xs, np.asarray(tm.boundary(xs)))


def run_file(pol, solver, digit, fine=False):
    """Cache file of a run; the name includes the path, so that a run is never reused
    for another terrain."""
    return os.path.join(cw.CACHE, f'fig3_short_{NAME}_{pol}_{solver}_{digit}{"_fine" if fine else ""}.npz')


def worker(pol, solver, digit, fine=False):
    if digit == 2 and not fine:                   # the timed runs: a worker started by hand; the launched ones start on the core
        cw.pin_to_one_cpu()
    from pywaveprop.rwp_jax import RWPGaussSourceModel
    x, h, transition, tm = setup()
    slope = float(tm.max_slope_deg())
    h0 = float(tm.boundary(np.zeros(1))[0])               # the smoothed ground under the antenna
    ground = cw.ground_material(cw.GROUNDS['wet'], FREQ)
    env = dict(tf=cw.terrain_env(x, h, ground=ground, grad=rt.GRAD, z_top=Z_TOP),       # raw samples: its map smooths them
               st=cw.terrain_env(x, h, ground=ground, grad=rt.GRAD, z_top=Z_TOP,      # the smoothed terrain
                                terrain=smoothed_terrain(x, tm)))
    # both solvers build the aperture relative to the ground at the antenna: the same pattern, ANT_AGL above it
    src = RWPGaussSourceModel(freq_hz=FREQ, height_m=h0 + ANT_AGL, beam_width_deg=BEAM, elevation_angle_deg=TILT,
                              polarization=pol)
    aperture = BEAM + abs(TILT) + (slope if solver == 'tf' else 2.0 * slope)
    timed = digit == 2 and not fine                 # the compiled march is timed at the production precision
    params = rt.tf_params(x[-1], Z_TOP, aperture, DX_OUT, DZ_OUT, SMOOTH, transition, precision=10.0 ** (-digit))
    if solver == 'tf':
        model = rt.create_model(src, env['tf'], params)
        if fine:
            model = rt.every_step_output(model)
        field, _, seconds = rt.march_tf(model, src, time_compiled=timed)
        info = rt.model_info(model, x[-1])
    else:
        params.terrain_method = 'staircase'
        if fine:
            model = rt.every_step_output(rt.staircase_model(src, env['st'], params))
            field = cw.march(model, src, h0)
            seconds = float('nan')
        else:
            field, model, seconds = rt.staircase_forward(src, env['st'], params, h0, time_compiled=timed)
        info = dict(dx=float(model.dx_m), deta=float(model.dz_m), beta=float(model.beta), x_n=int(model.x_n),
                    z_n=int(model.z_n), nodes=int(model.x_n * model.z_n), order=[int(v) for v in model.order])
    info.update(aperture_deg=aperture, precision=10.0 ** (-digit), solver=solver, pol=pol, timed=timed, fine=fine,
                output_dx_m=float(model.dx_m / model.x_grid_scale), antenna_asl_m=h0 + ANT_AGL,
                terrain='raw samples, smoothed by the map' if solver == 'tf' else 'smoothed boundary, 5 m samples')
    cw.ensure_dirs()
    extra = (dict(tx=np.asarray(field.terrain_x), tz=np.asarray(field.terrain_z),               # TF: also the
                  xi=np.asarray(field.x_grid)) if solver == 'tf' else {})                         # trajectory label
    np.savez_compressed(run_file(pol, solver, digit, fine),
                        x=np.asarray(field.x_phys if solver == 'tf' else field.x_grid).astype(np.float32),
                        z=np.asarray(field.z_phys if solver == 'tf' else field.z_grid).astype(np.float32),
                        field=np.asarray(field.field).astype(np.complex64), info=json.dumps(info), time=seconds, **extra)
    print(f'[{pol} {solver} 1e-{digit}{" fine" if fine else ""}] {seconds:.1f} s; {info}', flush=True)


def load(pol, solver, digit):
    from pywaveprop.rwp_field import TerrainFollowingRWPField
    d = np.load(run_file(pol, solver, digit))
    info = json.loads(str(d['info']))
    f = np.asarray(d['field']).astype(complex)
    x, z = d['x'], d['z']
    if solver == 'tf':
        field = TerrainFollowingRWPField(np.arange(f.shape[0]), np.arange(f.shape[1]), FREQ, f, x, z)
        pl = field.on_regular_grid(np.arange(0.0, float(x[-1].mean()) + 1e-6, DX_OUT), np.arange(0.0, Z_TOP + 1e-6, DZ_OUT),
                                   cw.path_loss(f, x, FREQ))
    else:
        xs, zs = (x, z) if x.ndim == 1 else (x[0], z[0])
        xc = np.arange(0.0, float(xs[-1]) + 1e-6, DX_OUT)
        zc = np.arange(0.0, Z_TOP + 1e-6, DZ_OUT)
        xi = np.clip(np.round(xc / (xs[1] - xs[0])).astype(int), 0, xs.size - 1)
        zi = np.clip(np.round(zc / (zs[1] - zs[0])).astype(int), 0, zs.size - 1)
        X = np.broadcast_to(xc[:, None], (xc.size, zc.size))
        pl = cw.path_loss(f[np.ix_(xi, zi)], X, FREQ)
    return dict(pl=pl, info=info, time=float(d['time']))


# --------------------------------------------------------------------- phase
def load_fine(run):
    d = np.load(run_file(*run, fine=True))
    x, field = d['x'], np.asarray(d['field']).astype(complex)
    if x.ndim == 1:                       # the staircase keeps one more, never written, row than it has abscissas
        field = field[:x.size]
    return dict(run=run, x=x, z=d['z'], field=field, info=json.loads(str(d['info'])),
                xi=d['xi'].astype(float) if 'xi' in d.files else None)


def tf_on_grid(d, xs, zs):
    """The TF envelope and its phase reference on the Cartesian grid ``(xs, zs)``: the
    envelope is interpolated in its real and its imaginary part (a wrapped phase cannot be
    interpolated) and the trajectory label ``xi`` of the nodes with it."""
    from pywaveprop.rwp_field import TerrainFollowingRWPField
    f = d['field']
    if d['xi'] is None:
        raise ValueError(f'{run_file(*d["run"], fine=True)} has no trajectory labels: run the script with --rerun')
    tf = TerrainFollowingRWPField(np.arange(f.shape[0]), np.arange(f.shape[1]), FREQ, f, d['x'], d['z'])
    u = tf.on_regular_grid(xs, zs, f.real) + 1j * tf.on_regular_grid(xs, zs, f.imag)
    return u, tf.on_regular_grid(xs, zs, np.broadcast_to(d['xi'][:, None], f.shape))


def full_phase(u, beta, x):
    """Phase of the full field ``psi = u exp(i beta x)``; ``x`` is the range of the
    staircase or the trajectory label of the TF solver."""
    return np.angle(u) + beta * x


def blocks(a, cell):
    """``a`` as cells of ``cell = (nx, nz)`` nodes (an incomplete last row or column of
    cells is dropped)."""
    nx, nz = (np.asarray(a.shape) // cell) * cell
    return a[:nx, :nz].reshape(nx // cell[0], cell[0], nz // cell[1], cell[1])


def block_phase(dphi, w, cell):
    """Phase difference and coherence of the cells: the weighted mean of
    ``exp(i dphi)`` over a cell gives both (nodes with the weight 0 do not count)."""
    e = blocks(np.where(w > 0, w * np.exp(1j * np.nan_to_num(dphi)), 0.0), cell)
    m = e.sum(axis=(1, 3)) / np.maximum(blocks(w, cell).sum(axis=(1, 3)), 1e-300)
    return np.angle(m), np.abs(m)


def phase_stats(dphi, mask):
    d = np.degrees(np.abs(dphi[mask & np.isfinite(dphi)]))
    if d.size == 0:
        return dict(n=0)
    signed = np.degrees(dphi[mask & np.isfinite(dphi)])
    return dict(n=int(d.size), median_deg=float(np.median(d)), p90_deg=float(np.percentile(d, 90)),
                within_10deg=float(np.mean(d < 10.0)), within_30deg=float(np.mean(d < 30.0)),
                signed_p10_deg=float(np.percentile(signed, 10)), signed_median_deg=float(np.median(signed)),
                signed_p90_deg=float(np.percentile(signed, 90)))


def phase_comparison(g):
    """Phase of the TF field (1e-3) minus the phase of the staircase field (1e-2) on the
    grid of the staircase, averaged over the cells; ``g``: the smoothed terrain on that
    grid.  The TF field at 1e-2 gives the phase difference of the two TF precisions."""
    tf3, st, tf2 = (load_fine(r) for r in PHASE_RUNS)
    xs, zs, u_st = st['x'], st['z'], st['field']
    u_tf3, xi3 = tf_on_grid(tf3, xs, zs)
    u_tf2, xi2 = tf_on_grid(tf2, xs, zs)
    ph_tf3, ph_tf2 = full_phase(u_tf3, tf3['info']['beta'], xi3), full_phase(u_tf2, tf2['info']['beta'], xi2)
    ph_st = full_phase(u_st, st['info']['beta'], xs[:, None])
    dphi = np.angle(np.exp(1j * (ph_tf3 - ph_st)))
    dref = np.angle(np.exp(1j * (ph_tf3 - ph_tf2)))
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    pl = cw.path_loss(u_tf3, X, FREQ)
    shown = (Z > g[:, None] + 3.0) & (pl < PL_SHOWN) & (np.abs(u_st) > 0)       # the region of panel (b)
    reg = shown & (X > 250.0) & (Z < Z_TOP - 50.0)                               # the region of the path-loss statistics
    cell_dphi, coherence = block_phase(dphi, np.where(shown, np.abs(u_tf3 * u_st), 0.0), PHASE_CELL)
    cell_shown = blocks(shown, PHASE_CELL).any(axis=(1, 3))
    stats = {'cell_m': [float(PHASE_CELL[0] * (xs[1] - xs[0])), float(PHASE_CELL[1] * (zs[1] - zs[0]))],
             'coherence_of_full_colour': PHASE_COHERENCE, 'colour_range_deg': [-PHASE_RANGE, PHASE_RANGE],
             'shown_where_tf_path_loss_below_db': PL_SHOWN,
             'tf_minus_staircase': phase_stats(dphi, reg), 'tf_1e-2_minus_1e-3': phase_stats(dref, reg),
             'fraction_of_cells_with_full_coherence': float(np.mean(coherence[cell_shown] >= PHASE_COHERENCE)),
             'grids': {f'{r[1]}_1e-{r[2]}': {k: d['info'][k] for k in ('dx', 'deta', 'beta', 'x_n', 'z_n', 'output_dx_m')}
                       for r, d in zip(PHASE_RUNS, (tf3, st, tf2))}}
    return dict(xs=xs, zs=zs, cell_dphi=cell_dphi, coherence=coherence, cell_shown=cell_shown, stats=stats)


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        pol, solver, digit, *fine = args[1].split('_')
        worker(pol, solver, int(digit), bool(fine))
        return
    cw.ensure_dirs()

    def compute(run, fine):                           # one at a time: the run times must not overlap
        # the timed runs are on one CPU core (``common.pin_to_one_cpu``), as the run times of Table I
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--worker', '_'.join(map(str, run)) + ('_fine' if fine else '')],
                       check=True, preexec_fn=cw.pin_to_one_cpu if (run[2] == 2 and not fine) else None)
    rerun = '--rerun' in args
    for r in [r for r in RUNS if rerun or not os.path.exists(run_file(*r))]:
        compute(r, False)
    for r in [r for r in PHASE_RUNS if rerun or not os.path.exists(run_file(*r, fine=True))]:
        compute(r, True)
    res = {r: load(*r) for r in RUNS}
    ref_tf, ref_st = lambda pol: (pol, 'tf', 3), lambda pol: (pol, 'st', 2)     # runs of the maps and of the differences
    x, h, transition, tm = setup()
    slope = float(tm.max_slope_deg())
    hb = np.asarray(tm.boundary(np.arange(0.0, float(x[-1]) + 1e-6, 5.0)))     # the smoothed terrain along the path
    xc = np.arange(0.0, res[('V', 'tf', 2)]['pl'].shape[0] * DX_OUT - 1e-6, DX_OUT)
    zc = np.arange(0.0, Z_TOP + 1e-6, DZ_OUT)
    X, Z = np.meshgrid(xc, zc, indexing='ij')
    d0 = np.load(run_file('V', 'tf', 2))              # smoothed terrain of the terrain-following run
    g = np.interp(xc, d0['tx'], d0['tz'])
    above = Z > g[:, None] + 3.0
    agl = Z - g[:, None]
    pl = {r: res[r]['pl'] for r in RUNS}
    stats = dict(freq_hz=FREQ, beam_deg=BEAM, tilt_up_deg=abs(TILT), z_top_m=Z_TOP, smoothing_m=SMOOTH, slope_deg=slope,
                 transition_m=transition, range_km=float(x[-1] / 1e3), antenna_agl_m=ANT_AGL,
                 antenna_asl_m=float(tm.boundary(np.zeros(1))[0]) + ANT_AGL, raw_ground_at_antenna_m=float(h[0]),
                 smoothed_ground_at_antenna_m=float(tm.boundary(np.zeros(1))[0]),
                 smoothed_terrain_at_m=[float(tm.boundary(np.array([v]))[0]) for v in
                                        (0.0, 250.0, 500.0, 750.0, 1000.0, 1140.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0, 5000.0,
                                         6000.0, 7000.0, 8000.0, 8325.0, 9000.0, 10000.0, 11000.0, 12000.0, 13000.0, 14000.0, 15000.0,
                                         15500.0, 15825.0, 17000.0, 18000.0, 18500.0)],
                 raw_terrain_min_max_m=[float(h.min()), float(h.max())],
                 smoothed_terrain_min_max_m=[float(hb.min()), float(hb.max())],
                 end_points=[P1, P2],
                 path_profile_spacing_m=float(np.median(np.diff(x))))
    for pol in POLS:
        stats[f'{pol}_tf_grid'] = res[(pol, 'tf', 2)]['info']
        stats[f'{pol}_tf_time_s'] = res[(pol, 'tf', 2)]['time']
        stats[f'{pol}_tf_grid_1e-3'] = res[(pol, 'tf', 3)]['info']
        stats[f'{pol}_st_grid'] = res[(pol, 'st', 2)]['info']
        stats[f'{pol}_st_time_s'] = res[(pol, 'st', 2)]['time']
        # where the TF field is not weak and the staircase field is defined (masked nodes give 10^30 dB)
        reg = (above & (X > 250.0) & (Z < Z_TOP - 50.0) & (pl[ref_tf(pol)] < PL_SHOWN)
               & (pl[ref_st(pol)] < 230.0))
        stats[f'{pol}_tf_convergence_1e-2_vs_1e-3'] = rt.difference_stats(pl[(pol, 'tf', 2)] - pl[ref_tf(pol)], reg)
        for lo, hi in ((0.0, 100.0), (100.0, 500.0), (500.0, Z_TOP), (0.0, Z_TOP)):
            m = reg & (agl >= lo) & (agl < hi)
            stats[f'{pol}_staircase_minus_tf_agl_{lo:.0f}_{hi:.0f}m'] = rt.difference_stats(
                pl[ref_st(pol)] - pl[ref_tf(pol)], m)
        # the rays that the slope in front of the antenna reflects (the large differences) and the rest of the path
        dst = pl[ref_st(pol)] - pl[ref_tf(pol)]
        big = reg & (np.abs(dst) > LARGE_DB)
        stats[f'{pol}_large_difference'] = dict(threshold_db=LARGE_DB, n=int(big.sum()), fraction_of_region=float(big.sum() / reg.sum()),
                                                x_max_km=float(X[big].max() / 1e3) if big.any() else 0.0,
                                                x_of_max_km=float(X[reg][np.argmax(np.abs(dst[reg]))] / 1e3))
        far = reg & (X > NEAR_X)
        stats[f'{pol}_staircase_minus_tf_beyond_{NEAR_X / 1e3:.0f}km'] = rt.difference_stats(dst, far)
        stats[f'{pol}_staircase_minus_tf_beyond_{NEAR_X / 1e3:.0f}km_agl_0_100m'] = rt.difference_stats(dst, far & (agl < 100.0))
    ph = phase_comparison(np.interp(load_fine(PHASE_RUNS[1])['x'], d0['tx'], d0['tz']))
    stats['phase'] = ph['stats']

    # ------------------------------------------------------------------ figure
    fig = plt.figure(figsize=(3.5, 4.5))
    left, width, height = 0.15, 0.68, 0.25
    bottoms = (0.72, 0.40, 0.08)
    axm = [fig.add_axes([left, b, width, height]) for b in bottoms]
    cax = [fig.add_axes([0.85, b, 0.03, height]) for b in bottoms]
    ref = pl[ref_tf('V')]
    pc = axm[0].pcolormesh(X / 1e3, Z / 1e3, np.where(above, ref, np.nan), cmap='turbo', vmin=PL_RANGE[0], vmax=PL_RANGE[1],
                           shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[0])
    cb.set_label('path loss, dB')
    axm[0].set_title('(a) TF, V: path loss', loc='left')
    pc = axm[1].pcolormesh(X / 1e3, Z / 1e3, np.where(above & (ref < PL_SHOWN), pl[ref_st('V')] - ref, np.nan),
                           cmap='RdBu_r', vmin=-20, vmax=20, shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[1], extend='both')
    cb.set_label('difference, dB')
    axm[1].set_title('(b) staircase $-$ TF, V', loc='left')

    # (c): the phase of the cell on a diverging colour scale (red: the TF phase is the larger one), saturated
    # beyond +-PHASE_RANGE; blended towards grey where the phase is not uniform in the cell; white outside
    # the region of panel (b)
    cmap = plt.get_cmap('RdBu_r')
    norm = Normalize(-PHASE_RANGE, PHASE_RANGE)
    rgb = cmap(norm(np.clip(np.degrees(ph['cell_dphi']), -PHASE_RANGE, PHASE_RANGE)))[..., :3]
    coloured = np.clip(ph['coherence'] / PHASE_COHERENCE, 0.0, 1.0)[..., None]
    rgb = coloured * rgb + (1 - coloured) * np.array([0.6, 0.6, 0.6])
    rgb = np.where(ph['cell_shown'][..., None], rgb, 1.0)
    extent_km = (0.0, ph['cell_dphi'].shape[0] * ph['stats']['cell_m'][0] / 1e3,
                 0.0, ph['cell_dphi'].shape[1] * ph['stats']['cell_m'][1] / 1e3)
    # imshow takes the rows as height and the columns as range; the cells are stored [range, height, RGB]
    axm[2].imshow(rgb.transpose(1, 0, 2), extent=extent_km, origin='lower', aspect='auto', interpolation='nearest',
                  rasterized=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax[2], extend='both')
    cb.set_label('phase difference, deg')
    cb.set_ticks([-PHASE_RANGE, 0.0, PHASE_RANGE])
    axm[2].set_title('(c) TF $-$ staircase: phase, V', loc='left')
    for ax in axm:
        ax.fill_between(xc / 1e3, 0.0, g / 1e3, color='0.15', lw=0)
        ax.set_xlim(0.0, x[-1] / 1e3)
        ax.set_ylim(0.0, Z_TOP / 1e3)
        ax.set_yticks(np.arange(0.0, Z_TOP / 1e3, 0.5))
        ax.set_ylabel('height, km')
    axm[0].tick_params(labelbottom=False)
    axm[1].tick_params(labelbottom=False)
    axm[2].set_xlabel('range, km')
    stats['path_loss_range_db'] = list(PL_RANGE)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig3_terrain_short.{ext}'))
    cw.save_json('fig3_terrain_short.json', stats)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
