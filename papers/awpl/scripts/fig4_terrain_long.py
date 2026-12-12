"""Fig. 4: long-range example (180 km): reflections from the upper boundary.

A 300 MHz antenna with a 10-degree beam stands 30 m above the ground on the summit of Mount
Tiantai (1112 m, Zhejiang; 29.1575 N 121.1505 E) and radiates to the north-east, over the
mountains for 40 km, the coastal plain, a bay and the islands of Zhoushan, to Sijiao island
(30.44 N 122.28 E).  The antenna is 1 km above the sea; the line of sight reaches the sea
surface up to 131 km.  The top of the domain is at 2 km.  The transition layer of the
coordinates is 1.8 km thick (``TRANSITION``); the coordinates are Cartesian in the upper
69 m, where the NLBC acts.  The path loss of the reference field is below 160 dB in 99 % of
the domain, thus the false reflections of an upper boundary that is not transparent fall on a
feasible path loss.  The ground is wet ground on land and salt water at sea (one material per
terrain sample, V polarization).

The grid of the terrain-following (TF) solver is prescribed: ``DX_STEP`` by ``DETA_STEP`` (25
wavelengths by one wavelength) and the Pade order ``ORDER``.  The march has 13.4 million nodes
and takes 15 s on one CPU core (8 s with the absorbing layer).  The optimizer of the package
does not go coarser than 6.25 m by lambda/8 on this path (429 million nodes); at the precision
1e-2 it selects 4.5 m by 0.036 m (2.0 billion nodes).  With an absorbing layer of 300 m, the
two grids give the statistics of the whole domain to 0.004 dB.  With the order (7, 8), a range
step of 25 m changes the field near the ground by tens of dB (12.5 m is sufficient): the metric
coefficient h_xi reaches 1.1 on this path, and the argument of the Pade approximation reaches
+0.3 there.

The TF solver runs twice on the same grid and in the same medium below the top of the domain;
only the upper boundary changes:

* ``nlbc``: discrete nonlocal boundary condition at the top of the domain (reference);
* ``absorber``: absorbing layer of 100 m (100 wavelengths) above the domain (quadratic ramp of
  the imaginary part of ``k^2`` up to 0.02 ``k^2`` on a stretched grid, as the package builds
  it) and ``u = 0`` on top of the layer.

The figure shows the path loss of the reference and the difference of the absorbing layer to
it.  The layer is not transparent: the difference grows with the range.  From 40--60 km to
160--180 km, its median grows from 0.014 dB to 1.8 dB and its 90th percentile from 0.2 dB to
4.1 dB.  The difference is in the JSON: in the whole domain, where the reference path loss is
feasible, and along the line 30 m above the ground.

    .venv/bin/python papers/awpl/scripts/fig4_terrain_long.py [--rerun] [--worker NAME...]

The variants run in one process each, at the same time.  Writes ``figs/fig4_terrain_long.pdf``
and ``figs/fig4_terrain_long.json``.
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import real_terrain as rt  # noqa: E402

NAME = 'tiantai_sijiao'
P1, P2 = (29.1575, 121.1505), (30.44, 122.28)     # summit of Mount Tiantai; Sijiao island (Zhoushan)
FREQ = 300e6
POL = 'V'
BEAM, TILT = 10.0, 0.0
ANT_AGL = 30.0                       # the antenna above the smoothed ground (m)
Z_TOP = 2000.0                       # top of the domain (m ASL)
TRANSITION = 1800.0                  # transition layer of the coordinates (m): its top is 69 m below the top of the
                                     # domain.  The rule of the package (4 sigma = 3 km) does not fit under this top, and
                                     # the map is singular when the layer is thinner than about 1.5 km: the summit is
                                     # 845 m above the reference level of the coordinates
SMOOTH = 750.0                       # Gaussian smoothing of the terrain (m)
ABSORB_M = {'absorber': 100.0}       # thickness of the absorbing layers (m): 100 wavelengths
DX_OUT, DZ_OUT = 50.0, 2.0           # output steps (m): near the ground, the fringes of the false reflections have periods
                                     # of 100 m and more in range and of 8 m and more in height (beyond 20 km)
DX_STEP, DETA_STEP = 25.0, 1.0       # computational steps of the TF solver (m): 25 wavelengths by one wavelength
ORDER = (9, 10)                      # Pade order of the range step: the order (7, 8) needs a range step of 12.5 m or less
CUT_H = 30.0                         # height above the ground of the line of the statistics (m)
ONWARD_X = 20e3                      # the line is evaluated from this range on (m)
PL_FEASIBLE = 160.0                  # path loss up to which a link is possible (dB)
LARGE_DB = 3.0                       # from this difference on the false reflections are large (dB)
PL_RANGE = (80.0, 160.0)             # colour range of the path-loss map (dB)
DIFF_RANGE = 5.0                     # colour range of the difference map (dB)
CELL = 5                             # output steps per display cell (250 m x 10 m)
DPI = 300                            # resolution of the rasterized panels in the PDF
VARIANTS = ('nlbc',) + tuple(ABSORB_M)
DIFF_VARIANTS = tuple(ABSORB_M)      # compared with the reference in the statistics
GROUPS = tuple((v,) for v in VARIANTS)   # the runs of one process: one variant each
MAP_VARIANT = 'absorber'             # the difference map of the figure
TITLE = '(b) absorbing layer $-$ NLBC'


def setup():
    """The raw profile ``(x, h)`` and the terrain map of the TF solver ``tm``."""
    x, h = cw.profile(NAME, P1, P2, n_points=1500)
    from pywaveprop.terrain_transform import OrthogonalTerrainMap
    tm = OrthogonalTerrainMap(x, h, x_max_m=float(x[-1]), kind='half_space', transition_m=TRANSITION,
                              z_ref_m=float(np.mean(h)), smoothing_m=SMOOTH)
    return x, h, TRANSITION, tm


def run_file(variant):
    """Cache file of a variant of the path ``NAME``."""
    return os.path.join(cw.CACHE, f'fig4_long_{NAME}_{variant}.npz')


def worker(names):
    """Marches of the variants ``names`` (their models are built one after the other)."""
    from pywaveprop.rwp_jax import RWPGaussSourceModel
    x, h, transition, tm = setup()
    slope = float(tm.max_slope_deg())
    env = cw.terrain_env(x, h, ground=rt.land_sea_material(x, h, 'wet', 'sea'), grad=rt.GRAD, z_top=Z_TOP)
    h0 = float(tm.boundary(np.zeros(1))[0])                                      # the smoothed ground under the antenna
    src = RWPGaussSourceModel(freq_hz=FREQ, height_m=h0 + ANT_AGL, beam_width_deg=BEAM, elevation_angle_deg=TILT,
                              polarization=POL)
    for v in names:
        params = rt.tf_params(x[-1], Z_TOP, BEAM + abs(TILT) + slope, DX_OUT, DZ_OUT, SMOOTH, transition, order=ORDER)
        if v in ABSORB_M:
            params.terrain_absorb_m = ABSORB_M[v]
        t0 = time.time()
        model = rt.create_model_on_grid(src, env, params, DX_STEP, DETA_STEP)
        build_s = time.time() - t0                                    # the tables and the NLBC kernels
        field, _, seconds = rt.march_tf(model, src, time_compiled=False)
        info = rt.model_info(model, x[-1])
        info.update(upper_boundary='NLBC' if v not in ABSORB_M else f'absorbing layer of {ABSORB_M[v]:g} m, u = 0 on top',
                    antenna_asl_m=h0 + ANT_AGL, raw_ground_at_antenna_m=float(h[0]), smoothed_ground_at_antenna_m=h0,
                    ground='wet ground on land, salt water at sea (one material per terrain sample)', polarization=POL,
                    prescribed_grid=dict(dx_m=DX_STEP, deta_m=DETA_STEP, order=list(ORDER)), build_s=build_s)
        cw.ensure_dirs()
        np.savez_compressed(run_file(v), x=np.asarray(field.x_phys).astype(np.float32),
                            z=np.asarray(field.z_phys).astype(np.float32), field=np.asarray(field.field).astype(np.complex64),
                            tx=np.asarray(field.terrain_x), tz=np.asarray(field.terrain_z), info=json.dumps(info), time=seconds)
        print(f'[{v}] build {build_s:.0f} s, march {seconds:.1f} s; {info}', flush=True)


def block_mean(a, nb=CELL):
    """Mean over cells of ``nb`` output steps in range and height (the display; NaN where
    undefined).  Beyond 20 km, the fringes of the false reflections are 8 m or more apart in
    height: a cell of five steps (10 m) is about one fringe at 20 km and less further on."""
    nx, nz = (a.shape[0] // nb) * nb, (a.shape[1] // nb) * nb
    v = a[:nx, :nz].reshape(nx // nb, nb, nz // nb, nb)
    with np.errstate(invalid='ignore'):
        return np.nanmean(v, axis=(1, 3))


def load(variant):
    d = np.load(run_file(variant))
    return dict(x=d['x'], z=d['z'], field=d['field'].astype(complex), tx=d['tx'], tz=d['tz'], time=float(d['time']),
                info=json.loads(str(d['info'])))


def compare(res):
    """Statistics of the differences of the variants ``DIFF_VARIANTS`` to the reference
    ``nlbc`` in ``res``, and the maps they come from: path loss on the common Cartesian grid
    below the top of the domain, the mask ``above`` of the points above the ground and the
    smoothed ground ``g``."""
    from pywaveprop.rwp_field import TerrainFollowingRWPField
    x, h, transition, tm = setup()
    x_max = float(res['nlbc']['x'][-1].mean())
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
    ref = pl['nlbc']
    above &= np.isfinite(ref)                    # a few points next to the ground are outside the field
    info = res['nlbc']['info']
    stats = dict(freq_hz=FREQ, polarization=POL, beam_deg=BEAM, tilt_deg=TILT, z_top_m=Z_TOP, smoothing_m=SMOOTH,
                 absorb_m=ABSORB_M, range_km=x_max / 1e3, terrain_min_max_m=[float(res['nlbc']['tz'].min()), float(res['nlbc']['tz'].max())],
                 raw_terrain_min_max_m=[float(h.min()), float(h.max())], slope_deg=info['slope_deg'],
                 sea_fraction_of_the_range=float(np.mean(h <= 0.0)), transition_m=transition, tf_grid=info,
                 time_nlbc_s=res['nlbc']['time'],          # the march of the NLBC run, with its compilation
                 antenna_agl_m=ANT_AGL, antenna_asl_m=info['antenna_asl_m'],
                 raw_ground_at_antenna_m=info['raw_ground_at_antenna_m'],
                 smoothed_ground_at_antenna_m=info['smoothed_ground_at_antenna_m'], end_points=[P1, P2],
                 nodes={v: int(res[v]['info']['x_n'] * res[v]['info']['z_n']) for v in res},
                 h_xi_range=info['h_xi_range'], r_range=info['r_range'],
                 nlbc_path_loss_db=dict(p1=float(np.percentile(ref[above], 1)), p50=float(np.percentile(ref[above], 50)),
                                        p95=float(np.percentile(ref[above], 95)), p99=float(np.percentile(ref[above], 99)),
                                        fraction_below_feasible=float(np.mean(ref[above] < PL_FEASIBLE))))
    a_ = rt.height_agl(ref, zc, g, CUT_H)
    on = np.isfinite(a_) & (a_ > 0.0) & (xc >= ONWARD_X)                              # (the first column is not defined)
    stats[f'nlbc_line_{CUT_H:.0f}m_from_{ONWARD_X / 1e3:.0f}km'] = dict(
        n=int(on.sum()), min_db=float(a_[on].min()), max_db=float(a_[on].max()))
    for v in DIFF_VARIANTS:
        d = pl[v] - ref
        stats[f'{v}_vs_nlbc'] = rt.difference_stats(d, above)                         # the whole domain
        for lim in (140.0, PL_FEASIBLE):
            stats[f'{v}_vs_nlbc_pl_below_{lim:.0f}dB'] = rt.difference_stats(d, above & (ref < lim))
        for lo, hi in ((0.0, 300.0), (300.0, Z_TOP)):
            stats[f'{v}_vs_nlbc_agl_{lo:.0f}_{hi:.0f}m'] = rt.difference_stats(d, above & (agl >= lo) & (agl < hi))
        high = above & (np.abs(d) > LARGE_DB)                           # where the false reflections are large
        stats[f'{v}_vs_nlbc_larger_than_{LARGE_DB:.0f}dB'] = dict(
            n=int(high.sum()), x_min_km=float(X[high].min() / 1e3) if high.any() else 0.0)
        for x0 in range(0, int(x_max / 1e3), 20):                         # the difference grows with the range
            m = above & (X >= x0 * 1e3) & (X < (x0 + 20) * 1e3)
            stats[f'{v}_vs_nlbc_range_{x0}_{x0 + 20}km'] = rt.difference_stats(d, m)
        b_ = rt.height_agl(pl[v], zc, g, CUT_H)
        ok = on & np.isfinite(b_) & (b_ > 0.0)
        stats[f'{v}_line_{CUT_H:.0f}m_from_{ONWARD_X / 1e3:.0f}km'] = rt.difference_stats(b_ - a_, ok)
    return stats, dict(x=xc, z=zc, path_loss=pl, above=above, ground=g, x_max=x_max)


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        worker(args[1:])
        return
    cw.ensure_dirs()
    todo = [g for g in GROUPS if any('--rerun' in args or not os.path.exists(run_file(v)) for v in g)]
    procs = [subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), '--worker', *g]) for g in todo]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f'workers failed with codes {codes}')
    res = {v: load(v) for v in VARIANTS}
    stats, maps = compare(res)
    pl, above, g, xc, x_max = maps['path_loss'], maps['above'], maps['ground'], maps['x'], maps['x_max']

    # ------------------------------------------------------------------ figure (single column)
    # two panels of the height of those of Fig. 3 (a quarter of its 4.5 in), with the margins of Fig. 3
    W, H = 3.5, 3.06
    fig = plt.figure(figsize=(W, H))
    height, gap, margin = 1.125 / H, 0.315 / H, 0.36 / H
    bottoms = (margin + height + gap, margin)
    axm = [fig.add_axes([0.15, b, 0.69, height]) for b in bottoms]
    cax = [fig.add_axes([0.865, b, 0.025, height]) for b in bottoms]
    X, Z = np.meshgrid(xc, maps['z'], indexing='ij')
    Xd, Zd = block_mean(X) / 1e3, block_mean(Z) / 1e3
    ref = pl['nlbc']
    shown_a = np.where(above & (ref < PL_FEASIBLE), ref, np.nan)
    shown_b = np.where(above & (ref < PL_FEASIBLE), pl[MAP_VARIANT] - ref, np.nan)
    pc = axm[0].pcolormesh(Xd, Zd, block_mean(shown_a), cmap='turbo', vmin=PL_RANGE[0], vmax=PL_RANGE[1],
                           shading='nearest', rasterized=True)
    cb = fig.colorbar(pc, cax=cax[0], ticks=[90, 110, 130, 150])
    cb.ax.set_title('path loss, dB', fontsize=6.5, pad=3)
    axm[0].set_title(f'(a) NLBC at {Z_TOP / 1e3:g} km', loc='left')
    pc = axm[1].pcolormesh(Xd, Zd, block_mean(shown_b), cmap='RdBu_r', vmin=-DIFF_RANGE, vmax=DIFF_RANGE, shading='nearest',
                           rasterized=True)
    cb = fig.colorbar(pc, cax=cax[1], extend='both')
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '\u2212')))   # 0, not 0.0
    cb.set_label('difference to the NLBC, dB')
    stats['display_cell_m'] = [DX_OUT * CELL, DZ_OUT * CELL]
    axm[1].set_title(TITLE, loc='left')
    for ax in axm:
        ax.fill_between(xc / 1e3, 0.0, g / 1e3, color='0.15', lw=0)
        ax.set_ylim(0.0, Z_TOP / 1e3)
        ax.set_xlim(0.0, x_max / 1e3)
        ax.set_yticks(np.arange(0.0, Z_TOP / 1e3 + 1e-6, 1.0))
        ax.set_ylabel('height, km')
        ax.tick_params(labelbottom=False)
    axm[1].tick_params(labelbottom=True)
    axm[1].set_xlabel('range, km')
    stats['path_loss_range_db'] = list(PL_RANGE)
    stats['difference_range_db'] = [-DIFF_RANGE, DIFF_RANGE]
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig4_terrain_long.{ext}'), dpi=DPI)
    cw.save_json('fig4_terrain_long.json', stats)
    print(stats)


if __name__ == '__main__':
    main()
