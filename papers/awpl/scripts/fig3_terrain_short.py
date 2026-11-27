"""Fig. 4: short-range real terrain (18.9 km): terrain-following (TF) solver against the
package staircase.

A 100 MHz antenna on a 30 m mast on a mountain flank in Glen Shiel (Scottish Highlands,
57.100 N 5.350 W, 657 m ASL) radiates a 10-degree beam tilted 3 degrees up along
the great circle to 57.150 N 5.050 W.  The path crosses the glen and the opposite ridge
(948 m).  The terrain is smoothed with a Gaussian of 100 m; the ground is wet
(eps = 25, sigma = 0.02 S/m); the troposphere is standard (``dM/dz = 0.118`` M-units/m).
H and V polarization.

* TF: aperture beam + tilt + maximum slope (near the ground the coordinate lines follow
  the terrain); staircase: aperture beam + tilt + twice the maximum slope (rays
  reflected by the slopes).  Each on the grid of its optimizer.
* Both at the precision 1e-2 on the grid of their optimizer (the compiled march is timed).
* The TF solver also at the precision 1e-3 (convergence check; the maps and the cuts of the
  figure use this run).

    .venv/bin/python papers/awpl/scripts/fig3_terrain_short.py [--rerun] [--worker POL_SOLVER_DIGIT]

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

NAME = 'glenshiel'
P1, P2 = (57.10, -5.35), (57.15, -5.05)
FREQ = 100e6
BEAM, TILT = 10.0, -3.0            # tilt: 3 degrees up (package convention: negative = up)
Z_TOP = 2500.0                     # m ASL
SMOOTH = 100.0                     # Gaussian smoothing of the terrain (m)
DX_OUT, DZ_OUT = 25.0, 1.0         # output steps (m)
CUTS = (30.0, 1000.0)                # heights above the ground of the cuts (m)
PL_LO, PL_HI = 70.0, 200.0            # limits of the path-loss axis of the cuts (dB)
PL_RANGE = (80.0, 180.0)             # colour range of the path-loss map (dB)
POLS = ('V', 'H')
RUNS = [(pol, 'tf', 3) for pol in POLS] + [(pol, solver, 2) for pol in POLS for solver in ('tf', 'st')]


def setup():
    x, h = cw.profile(NAME, P1, P2, n_points=1500)
    relief = float(h.max() - h.min())
    transition = max(2.0 * relief, 30.0 * cw.C0 / FREQ, 4.0 * SMOOTH)
    from pywaveprop.terrain_transform import OrthogonalTerrainMap
    tm = OrthogonalTerrainMap(x, h, x_max_m=float(x[-1]), kind='half_space', transition_m=transition,
                              z_ref_m=float(np.mean(h)), smoothing_m=SMOOTH)
    return x, h, transition, float(tm.max_slope_deg())


def run_file(pol, solver, digit):
    return os.path.join(cw.CACHE, f'fig3_short_{pol}_{solver}_{digit}.npz')


def worker(pol, solver, digit):
    from pywaveprop.rwp_jax import RWPGaussSourceModel
    x, h, transition, slope = setup()
    env = cw.terrain_env(x, h, ground=cw.ground_material(cw.GROUNDS['wet'], FREQ), grad=rt.GRAD, z_top=Z_TOP)
    src = RWPGaussSourceModel(freq_hz=FREQ, height_m=float(h[0]) + 30.0, beam_width_deg=BEAM, elevation_angle_deg=TILT,
                              polarization=pol)
    aperture = BEAM + abs(TILT) + (slope if solver == 'tf' else 2.0 * slope)
    timed = digit == 2                                 # the compiled march is timed at the production precision
    params = rt.tf_params(x[-1], Z_TOP, aperture, DX_OUT, DZ_OUT, SMOOTH, transition, precision=10.0 ** (-digit))
    if solver == 'tf':
        model = rt.create_model(src, env, params)
        field, _, seconds = rt.march_tf(model, src, time_compiled=timed)
        info = rt.model_info(model, x[-1])
    else:
        params.terrain_method = 'staircase'
        field, model, seconds = rt.staircase_forward(src, env, params, float(h[0]), time_compiled=timed)
        info = dict(dx=float(model.dx_m), deta=float(model.dz_m), beta=float(model.beta), x_n=int(model.x_n),
                    z_n=int(model.z_n), nodes=int(model.x_n * model.z_n), order=[int(v) for v in model.order])
    info.update(aperture_deg=aperture, precision=10.0 ** (-digit), solver=solver, pol=pol, timed=timed)
    cw.ensure_dirs()
    extra = dict(tx=np.asarray(field.terrain_x), tz=np.asarray(field.terrain_z)) if solver == 'tf' else {}
    np.savez_compressed(run_file(pol, solver, digit), x=np.asarray(field.x_phys if solver == 'tf' else field.x_grid).astype(np.float32),
                        z=np.asarray(field.z_phys if solver == 'tf' else field.z_grid).astype(np.float32),
                        field=np.asarray(field.field).astype(np.complex64), info=json.dumps(info), time=seconds, **extra)
    print(f'[{pol} {solver} 1e-{digit}] {seconds:.1f} s; {info}', flush=True)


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


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        pol, solver, digit = args[1].split('_')
        worker(pol, solver, int(digit))
        return
    cw.ensure_dirs()
    todo = [r for r in RUNS if '--rerun' in args or not os.path.exists(run_file(*r))]
    for r in todo:                                     # one at a time: the run times must not overlap
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--worker', '_'.join(map(str, r))], check=True)
    res = {r: load(*r) for r in RUNS}
    ref_tf, ref_st = lambda pol: (pol, 'tf', 3), lambda pol: (pol, 'st', 2)     # runs of the maps, cuts and differences
    x, h, transition, slope = setup()
    xc = np.arange(0.0, res[('V', 'tf', 2)]['pl'].shape[0] * DX_OUT - 1e-6, DX_OUT)
    zc = np.arange(0.0, Z_TOP + 1e-6, DZ_OUT)
    X, Z = np.meshgrid(xc, zc, indexing='ij')
    d0 = np.load(run_file('V', 'tf', 2))              # smoothed terrain of the terrain-following run
    g = np.interp(xc, d0['tx'], d0['tz'])
    above = Z > g[:, None] + 3.0
    agl = Z - g[:, None]
    pl = {r: res[r]['pl'] for r in RUNS}
    stats = dict(freq_hz=FREQ, beam_deg=BEAM, tilt_up_deg=abs(TILT), z_top_m=Z_TOP, smoothing_m=SMOOTH, slope_deg=slope,
                 transition_m=transition, range_km=float(x[-1] / 1e3), mast_m=30.0,
                 terrain_start_m=float(h[0]), terrain_min_max_m=[float(h.min()), float(h.max())], end_points=[P1, P2],
                 cuts_m=list(CUTS), path_profile_spacing_m=float(np.median(np.diff(x))))
    for pol in POLS:
        stats[f'{pol}_tf_grid'] = res[(pol, 'tf', 2)]['info']
        stats[f'{pol}_tf_time_s'] = res[(pol, 'tf', 2)]['time']
        stats[f'{pol}_tf_grid_1e-3'] = res[(pol, 'tf', 3)]['info']
        stats[f'{pol}_st_grid'] = res[(pol, 'st', 2)]['info']
        stats[f'{pol}_st_time_s'] = res[(pol, 'st', 2)]['time']
        # where the TF field is not weak and the staircase field is defined (masked nodes give 10^30 dB)
        reg = (above & (X > 250.0) & (Z < Z_TOP - 50.0) & (pl[ref_tf(pol)] < 160.0)
               & (pl[ref_st(pol)] < 230.0))
        stats[f'{pol}_tf_convergence_1e-2_vs_1e-3'] = rt.difference_stats(pl[(pol, 'tf', 2)] - pl[ref_tf(pol)], reg)
        for lo, hi in ((0.0, 100.0), (100.0, 500.0), (500.0, 2500.0), (0.0, 2500.0)):
            m = reg & (agl >= lo) & (agl < hi)
            stats[f'{pol}_staircase_minus_tf_agl_{lo:.0f}_{hi:.0f}m'] = rt.difference_stats(
                pl[ref_st(pol)] - pl[ref_tf(pol)], m)
        for c in CUTS:
            a, b = rt.height_agl(pl[ref_tf(pol)], zc, g, c), rt.height_agl(pl[ref_st(pol)], zc, g, c)
            m = (xc > 250.0) & np.isfinite(a) & np.isfinite(b) & (a < 160.0) & (b < 230.0)
            stats[f'{pol}_cut_{c:.0f}m'] = rt.difference_stats(b - a, m)

    # ------------------------------------------------------------------ figure
    fig = plt.figure(figsize=(3.5, 4.7))
    axm = [fig.add_axes([0.15, 0.85, 0.68, 0.115]), fig.add_axes([0.15, 0.67, 0.68, 0.115])]
    cax = [fig.add_axes([0.85, 0.85, 0.03, 0.115]), fig.add_axes([0.85, 0.67, 0.03, 0.115])]
    ref = pl[ref_tf('V')]
    finite = np.where(ref < PL_RANGE[1] + 1.0, ref, np.nan)
    vmin, vmax = PL_RANGE
    pc = axm[0].pcolormesh(X / 1e3, Z / 1e3, np.where(above, finite, np.nan), cmap='turbo', vmin=vmin, vmax=vmax, shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[0])
    cb.set_label('path loss, dB')
    axm[0].set_title('(a) TF, V: path loss', loc='left')
    d = pl[ref_st('V')] - ref
    pc = axm[1].pcolormesh(X / 1e3, Z / 1e3, np.where(above & (ref < 180.0), d, np.nan), cmap='RdBu_r', vmin=-20, vmax=20,
                           shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[1], extend='both')
    cb.set_label('difference, dB')
    axm[1].set_title('(b) staircase $-$ TF, V', loc='left')
    for ax in axm:
        ax.fill_between(xc / 1e3, 0.0, g / 1e3, color='0.15', lw=0)
        ax.set_xlim(0.0, x[-1] / 1e3)
        ax.set_ylim(0.0, 2.5)
        ax.set_yticks([0.0, 1.0, 2.0])
        ax.set_ylabel('height, km')
    axm[0].tick_params(labelbottom=False)
    axm[1].set_xlabel('range, km')
    stats['path_loss_range_db'] = list(PL_RANGE)
    for k, c in enumerate(CUTS):
        ax = fig.add_axes([0.15, (0.40, 0.125)[k], 0.72, 0.15])
        for pol, col in (('V', 'C3'), ('H', 'C0')):
            for solver, ls, lw, lab in (('tf', '-', 1.0, 'TF'), ('st', '--', 0.7, 'staircase')):
                ax.plot(xc / 1e3, rt.height_agl(pl[(pol, solver, 3 if solver == 'tf' else 2)], zc, g, c), ls, color=col,
                        lw=lw, label=f'{lab}, {pol}')
        ax.set_title(f'({"cd"[k]}) path loss {c:.0f} m above the ground', loc='left')
        ax.set_xlim(0.0, x[-1] / 1e3)
        ax.set_ylim(PL_LO, PL_HI)
        ax.set_xlabel('range, km')
        ax.set_ylabel('path loss, dB')
        ax.grid(alpha=0.3, lw=0.4)
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=6.5, frameon=False, handlelength=2.2,
               columnspacing=1.0, handletextpad=0.5, borderaxespad=0.0)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig3_terrain_short.{ext}'))
    cw.save_json('fig3_terrain_short.json', stats)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
