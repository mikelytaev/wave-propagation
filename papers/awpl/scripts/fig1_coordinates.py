"""Fig. 1: orthogonal terrain-following coordinates on the examples of the letter.

Level curves ``eta = const`` (black), orthogonal trajectories ``xi = const`` (grey) and
the top of the transition layer ``eta = L`` (dashed), above which the coordinates are
Cartesian.  (a) The 20-degree slope of the slope examples (true aspect).  (b) Detail of
the Wuyi Mountains path.  (c) The Wuyi Mountains path (18.5 km).  (d) The first 50 km of the
Mount Tiantai--Zhoushan path (180 km).  The real-terrain panels are vertically exaggerated.

    .venv/bin/python papers/awpl/scripts/fig1_coordinates.py

Writes ``figs/fig1_coordinates.pdf`` and ``figs/fig1_coordinates.json``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import fig3_terrain_short as short  # noqa: E402
import fig4_terrain_long as longr  # noqa: E402
import slope_cases as sc  # noqa: E402


def lines(tm, xi, eta):
    """Physical coordinates of the level curves (columns of ``x``, ``z``) and of the
    trajectories (rows)."""
    mp = tm.metrics(xi, eta)
    return mp.x, mp.z


def draw(ax, x, z, terrain_x, terrain_z, lw_level=0.6, lw_traj=0.45):
    for j in range(x.shape[1]):
        ax.plot(x[:, j] / 1e3, z[:, j] / 1e3, 'k', lw=lw_level)
    for i in range(x.shape[0]):
        ax.plot(x[i, :] / 1e3, z[i, :] / 1e3, color='0.45', lw=lw_traj)
    ax.fill_between(terrain_x / 1e3, terrain_z.min() / 1e3 - 1.0, terrain_z / 1e3, color='0.82', lw=0, zorder=0)
    ax.plot(terrain_x / 1e3, terrain_z / 1e3, '0.3', lw=0.6, zorder=3)


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    W, H = 3.5, 3.4
    fig = plt.figure(figsize=(W, H))
    # (left, bottom, width, height) in figure units; the top row is taller
    boxes = dict(a=(0.135, 0.60, 0.348, 0.38), b=(0.625, 0.60, 0.365, 0.38), c=(0.135, 0.09, 0.42, 0.30), d=(0.70, 0.09, 0.29, 0.30))

    def panel(key, x_range, z_range, **kw):
        """Axes in the box ``key``; returns the vertical exaggeration of the panel."""
        left, bottom, width, height = boxes[key]
        ax = fig.add_axes([left, bottom, width, height])
        ax.set_xlim(x_range[0] / 1e3, x_range[1] / 1e3)
        ax.set_ylim(z_range[0] / 1e3, z_range[1] / 1e3)
        return ax, ((x_range[1] - x_range[0]) / (width * W)) / ((z_range[1] - z_range[0]) / (height * H))

    info = {}

    # (a) the slope example, true aspect
    c = sc.SlopeCase(sc.CASES[1])
    tm = c.tmap
    x, z = lines(tm, np.linspace(c.x_min, c.x_max, 27), np.arange(0.0, c.z_size + 1e-6, 40.0))
    ax, ex = panel('a', (c.x_min, c.x_max), (0.0, c.z_top))
    draw(ax, x, z, tm.x_fine, tm.boundary_fine, lw_level=0.5, lw_traj=0.45)
    ax.axhline((tm.eta_lab + tm.z_off) / 1e3, color='C3', lw=0.7, ls=(0, (3, 1.5)))
    ax.set_title(r'(a) slope $20^\circ$', loc='left', fontsize=7, pad=3)
    ax.set_xlabel('$x$, km')
    ax.set_ylabel('$z$, km')
    info['slope'] = dict(slope_deg=c.cfg['slope'], transition_m=tm.L, z_ref_m=tm.z_off, x_min_m=c.x_min, x_max_m=c.x_max,
                         z_top_m=c.z_top, exaggeration=ex, eta_step_m=40.0, xi_step_m=float(x[1, 0] - x[0, 0]))

    # (b), (c) Wuyi Mountains: the detail shows the crest in front of the antenna and the descent to the valley
    xh, hh, tr_s, tm_s = short.setup()
    slope_s = float(tm_s.max_slope_deg())
    lo, hi = 0.0, 5.0e3
    x, z = lines(tm_s, np.arange(lo, hi + 1e-6, 250.0), np.arange(0.0, 1.0e3 + 1e-6, 100.0))
    ax, ex = panel('b', (lo, hi), (0.15e3, 1.0e3))
    m = (tm_s.x_fine >= lo) & (tm_s.x_fine <= hi)
    draw(ax, x, z, tm_s.x_fine[m], tm_s.boundary_fine[m], lw_level=0.5, lw_traj=0.45)
    ax.set_title(f'(b) detail of (c), $\\times{ex:.1f}$', loc='left', fontsize=7, pad=3)
    ax.set_xlabel('range, km')
    ax.set_ylabel('height, km')
    info['short_detail'] = dict(x_range_m=[lo, hi], z_range_m=[0.15e3, 1.0e3], eta_step_m=100.0, xi_step_m=250.0, exaggeration=ex)

    x, z = lines(tm_s, np.arange(0.0, xh[-1] + 1e-6, 1000.0), np.arange(0.0, short.Z_TOP - 100.0 + 1e-6, 200.0))
    ax, ex = panel('c', (0.0, xh[-1]), (0.0, short.Z_TOP))
    draw(ax, x, z, tm_s.x_fine, tm_s.boundary_fine, lw_level=0.5, lw_traj=0.4)
    ax.axhline((tm_s.eta_lab + tm_s.z_off) / 1e3, color='C3', lw=0.7, ls=(0, (3, 1.5)))
    ax.set_title(f'(c) {xh[-1] / 1e3:.1f}-km path, $\\times{ex:.0f}$', loc='left', fontsize=7, pad=3)
    ax.set_xlabel('range, km')
    ax.set_ylabel('height, km')
    info['short'] = dict(range_m=float(xh[-1]), transition_m=tr_s, smoothing_m=short.SMOOTH, z_ref_m=float(tm_s.z_off),
                         slope_deg=slope_s, eta_step_m=200.0, xi_step_m=1000.0, exaggeration=ex)

    # (d) Mount Tiantai - Zhoushan: the first 50 km, the mountains under the beam, up to the transition layer
    xl, hl, tr_l, tm_l = longr.setup()
    slope_l = float(tm_l.max_slope_deg())
    hi = 50e3
    x, z = lines(tm_l, np.arange(0.0, hi + 1e-6, 4e3), np.arange(0.0, longr.Z_TOP - 200.0 + 1e-6, 250.0))
    ax, ex = panel('d', (0.0, hi), (0.0, longr.Z_TOP))
    m = (tm_l.x_fine >= 0.0) & (tm_l.x_fine <= hi)
    draw(ax, x, z, tm_l.x_fine[m], tm_l.boundary_fine[m], lw_level=0.5, lw_traj=0.4)
    ax.axhline((tm_l.eta_lab + tm_l.z_off) / 1e3, color='C3', lw=0.7, ls=(0, (3, 1.5)))
    ax.set_title(f'(d) {round(float(xl[-1]) / 5e3) * 5:.0f}-km path, first {hi / 1e3:.0f} km, $\\times{ex:.0f}$', loc='left', fontsize=7,
                 pad=3)
    ax.set_xlabel('range, km')
    ax.set_ylabel('height, km')
    info['long'] = dict(range_m=float(xl[-1]), shown_range_m=[0.0, hi], transition_m=tr_l, smoothing_m=longr.SMOOTH,
                        z_ref_m=float(tm_l.z_off), slope_deg=slope_l, eta_step_m=250.0, xi_step_m=4e3, exaggeration=ex)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig1_coordinates.{ext}'))
    cw.save_json('fig1_coordinates.json', info)
    print({k: (v.get('exaggeration'), v.get('slope_deg')) for k, v in info.items()})


if __name__ == '__main__':
    main()
