"""Fig. 5: long-range example (298 km): spurious reflections from the upper boundary.

A 100 MHz antenna with a 10-degree beam stands on a 30 m mast at Inverness (Scotland)
and radiates along the great circle to Carlisle.  The terrain-following (TF) solver runs
three times on the same grid and in the same medium below 3000 m ASL; only the upper
boundary changes:

* ``nlbc``: discrete nonlocal boundary condition at 3000 m (reference);
* ``dirichlet``: ``u = 0`` at 3000 m (a hard wall, no transparent condition);
* ``absorber_300`` and ``absorber_1000``: absorbing layer of 300 m or of 1000 m above
  3000 m (quadratic ramp of the imaginary part of ``k^2`` up to 0.02``k^2`` on a
  stretched grid, as the package builds it) and ``u = 0`` on top of the layer.

    .venv/bin/python papers/awpl/scripts/fig4_terrain_long.py [--rerun] [--worker NAME]

Writes ``figs/fig4_terrain_long.pdf`` and ``figs/fig4_terrain_long.json``.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import real_terrain as rt  # noqa: E402

NAME = 'inverness_carlisle'
P1, P2 = (57.48, -4.22), (54.90, -2.94)
FREQ = 100e6
BEAM, TILT = 10.0, 0.0
Z_TOP = 3000.0                        # top of the region of interest (m ASL)
SMOOTH = 500.0                        # Gaussian smoothing of the terrain (m)
ABSORB_M = {'absorber_300': 300.0, 'absorber_1000': 1000.0}   # thicknesses of the absorbing layers (m)
DX_OUT, DZ_OUT = 500.0, 2.0           # output steps (m)
CUT_H = 30.0                         # height above the ground of the cut (m)
PL_LO, PL_HI = 80.0, 200.0            # limits of the path-loss axis of the cut (dB)
PL_RANGE = (90.0, 180.0)             # colour range of the path-loss map (dB)
VARIANTS = ('nlbc', 'dirichlet', 'absorber_300', 'absorber_1000')
DIFF_VARIANTS = VARIANTS[1:]         # compared with the reference in the statistics
MAP_VARIANTS = ('dirichlet', 'absorber_300')   # difference maps of the figure
STYLE = dict(nlbc=dict(color='k', ls='-', lw=1.3, label='NLBC', zorder=5), dirichlet=dict(color='C3', ls='-', lw=0.8, label='$u=0$ at 3 km'),
             absorber_300=dict(color='C0', ls='--', lw=0.9, label='absorbing layer, 300 m'),
             absorber_1000=dict(color='C0', ls='-', lw=0.9, label='absorbing layer, 1000 m'))
TITLE = dict(dirichlet='(b) $u=0$ at 3 km', absorber_300='(c) absorbing layer, 300 m')


def setup():
    """The raw profile ``(x, h)`` and the terrain map of the TF solver ``tm``."""
    x, h = cw.profile(NAME, P1, P2, n_points=1500)
    relief = float(h.max() - h.min())
    transition = max(2.0 * relief, 30.0 * cw.C0 / FREQ, 4.0 * SMOOTH)
    from pywaveprop.terrain_transform import OrthogonalTerrainMap
    tm = OrthogonalTerrainMap(x, h, x_max_m=float(x[-1]), kind='half_space', transition_m=transition,
                              z_ref_m=float(np.mean(h)), smoothing_m=SMOOTH)
    return x, h, transition, tm


def worker(variant):
    import json
    from pywaveprop.rwp_jax import RWPGaussSourceModel
    x, h, transition, tm = setup()
    slope = float(tm.max_slope_deg())
    env = cw.terrain_env(x, h, ground=None, grad=rt.GRAD, z_top=Z_TOP)          # PEC ground, H polarization
    src = RWPGaussSourceModel(freq_hz=FREQ, height_m=float(h[0]) + 30.0, beam_width_deg=BEAM, elevation_angle_deg=TILT,
                              polarization='H')
    params = rt.tf_params(x[-1], Z_TOP, BEAM + slope, DX_OUT, DZ_OUT, SMOOTH, transition)
    model = rt.create_model(src, env, params)
    if variant in ABSORB_M:
        params.terrain_absorb_m = ABSORB_M[variant]
        model = rt.create_model(src, env, params)
    elif variant == 'dirichlet':
        model = rt.tf_twin(model, 'dirichlet')
    field, _, seconds = rt.march_tf(model, src, time_compiled=(variant == 'nlbc'))
    info = rt.model_info(model, x[-1])
    cw.ensure_dirs()
    np.savez_compressed(os.path.join(cw.CACHE, f'fig4_long_{variant}.npz'), x=np.asarray(field.x_phys).astype(np.float32),
                        z=np.asarray(field.z_phys).astype(np.float32), field=np.asarray(field.field).astype(np.complex64),
                        tx=np.asarray(field.terrain_x), tz=np.asarray(field.terrain_z), info=json.dumps(info), time=seconds)
    print(f'[{variant}] {seconds:.0f} s; {info}', flush=True)


def load(variant):
    import json
    d = np.load(os.path.join(cw.CACHE, f'fig4_long_{variant}.npz'))
    return dict(x=d['x'], z=d['z'], field=d['field'].astype(complex), tx=d['tx'], tz=d['tz'], time=float(d['time']),
                info=json.loads(str(d['info'])))


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    from pywaveprop.rwp_field import TerrainFollowingRWPField
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        worker(args[1])
        return
    cw.ensure_dirs()
    missing = [v for v in VARIANTS if '--rerun' in args or not os.path.exists(os.path.join(cw.CACHE, f'fig4_long_{v}.npz'))]
    for v in missing:                                  # one at a time: each run uses all cores
        subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', v], check=True)
    res = {v: load(v) for v in VARIANTS}
    x_max = float(res['nlbc']['x'][-1].mean())

    # common Cartesian grid below the top of the region of interest
    xc = np.arange(0.0, x_max + 1e-6, DX_OUT)
    zc = np.arange(0.0, Z_TOP - 10.0 + 1e-6, DZ_OUT)
    pl = {}
    for v, r in res.items():
        f = TerrainFollowingRWPField(x_grid=np.arange(r['field'].shape[0]), z_grid=np.arange(r['field'].shape[1]),
                                     freq_hz=FREQ, field=r['field'], x_phys=r['x'], z_phys=r['z'])
        pl[v] = f.on_regular_grid(xc, zc, cw.path_loss(r['field'], r['x'], FREQ))
    X, Z = np.meshgrid(xc, zc, indexing='ij')
    g = np.interp(xc, res['nlbc']['tx'], res['nlbc']['tz'])
    above = Z > g[:, None] + 5.0
    agl = Z - g[:, None]
    stats = dict(freq_hz=FREQ, beam_deg=BEAM, tilt_deg=TILT, z_top_m=Z_TOP, smoothing_m=SMOOTH, absorb_m=ABSORB_M,
                 range_km=x_max / 1e3, terrain_min_max_m=[float(res['nlbc']['tz'].min()), float(res['nlbc']['tz'].max())],
                 slope_deg=res['nlbc']['info']['slope_deg'], transition_m=res['nlbc']['info']['transition_m'],
                 tf_grid=res['nlbc']['info'], time_nlbc_s=res['nlbc']['time'], mast_m=30.0,
                 nodes={v: int(res[v]['info']['x_n'] * res[v]['info']['z_n']) for v in VARIANTS},
                 z_range_m=[float(res['nlbc']['tz'].min()), float(res['nlbc']['tz'].max())],
                 h_xi_range=res['nlbc']['info']['h_xi_range'], r_range=res['nlbc']['info']['r_range'])
    for v in DIFF_VARIANTS:
        d = pl[v] - pl['nlbc']
        stats[f'{v}_z_top_m'] = res[v]['info']['z_top_m']
        for lim in (140.0, 160.0, 180.0):
            m = above & (pl['nlbc'] < lim)
            stats[f'{v}_vs_nlbc_pl_below_{lim:.0f}dB'] = rt.difference_stats(d, m)
        for lo, hi in ((0.0, 300.0), (300.0, 3000.0)):
            m = above & (agl >= lo) & (agl < hi) & (pl['nlbc'] < 180.0)
            stats[f'{v}_vs_nlbc_agl_{lo:.0f}_{hi:.0f}m'] = rt.difference_stats(d, m)
        a_, b_ = rt.height_agl(pl['nlbc'], zc, g, CUT_H), rt.height_agl(pl[v], zc, g, CUT_H)
        stats[f'{v}_cut_{CUT_H:.0f}m'] = rt.difference_stats(b_ - a_, np.isfinite(a_) & np.isfinite(b_))

    # ------------------------------------------------------------------ figure (single column)
    fig = plt.figure(figsize=(3.5, 4.6))
    bottom, height = [0.805, 0.625, 0.445], 0.13
    axm = [fig.add_axes([0.15, b, 0.69, height]) for b in bottom]
    cax = [fig.add_axes([0.865, bottom[0], 0.025, height]),                                 # path loss: panel (a)
           fig.add_axes([0.865, bottom[2], 0.025, bottom[1] + height - bottom[2]])]              # difference: panels (b), (c)
    ref = pl['nlbc']
    pc = axm[0].pcolormesh(X / 1e3, Z / 1e3, np.where(above & (ref < PL_RANGE[1] + 1.0), ref, np.nan), cmap='turbo',
                           vmin=PL_RANGE[0], vmax=PL_RANGE[1], shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[0], ticks=[100, 150])
    cb.ax.set_title('path loss, dB', fontsize=6.5, pad=3)
    axm[0].set_title('(a) NLBC at 3 km: path loss', loc='left')
    for ax, v in zip(axm[1:], MAP_VARIANTS):
        d = np.where(above, pl[v] - pl['nlbc'], np.nan)
        pc = ax.pcolormesh(X / 1e3, Z / 1e3, d, cmap='RdBu_r', vmin=-30, vmax=30, shading='nearest', rasterized=True)
        ax.set_title(TITLE[v], loc='left')
    cb = fig.colorbar(pc, cax=cax[1], extend='both')
    cb.set_label('path loss difference to the NLBC, dB')
    for ax in axm:
        ax.fill_between(xc / 1e3, 0.0, g / 1e3, color='0.15', lw=0)
        ax.set_ylim(0.0, 3.0)
        ax.set_xlim(0.0, x_max / 1e3)
        ax.set_yticks([0.0, 1.0, 2.0, 3.0])
        ax.set_ylabel('height, km')
        ax.tick_params(labelbottom=False)
    axm[2].tick_params(labelbottom=True)
    axm[2].set_xlabel('range, km')
    ax = fig.add_axes([0.15, 0.07, 0.70, 0.235])
    for v in VARIANTS:
        ax.plot(xc / 1e3, rt.height_agl(pl[v], zc, g, CUT_H), **STYLE[v])
    ax.set_title(f'(d) path loss {CUT_H:.0f} m above the ground', loc='left')
    ax.set_xlim(0.0, x_max / 1e3)
    ax.set_ylim(PL_LO, PL_HI)
    ax.set_xlabel('range, km')
    ax.set_ylabel('path loss, dB')
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(loc='lower center', ncol=2, fontsize=6.3, framealpha=0.95, handlelength=2.0, columnspacing=1.0, handletextpad=0.4)
    stats['path_loss_range_db'] = list(PL_RANGE)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig4_terrain_long.{ext}'))
    cw.save_json('fig4_terrain_long.json', stats)
    print(stats)


if __name__ == '__main__':
    main()
