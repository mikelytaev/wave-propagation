"""Fig. 1: orthogonal terrain-following coordinates.

Level curves ``eta = const`` (black), orthogonal trajectories ``xi = const`` (grey) and
the top of the transition layer ``eta = L`` (dashed), above which the coordinates are
Cartesian.  The level curve that would lie under the dashed line is not drawn.  (a) The
20-degree slope of the slope examples.  (b) A Gaussian hill of
``HILL`` m with the width ``SIGMA`` m on the flat ground: the transition layer is twice
as high as the hill, and the level curves relax to ``z = eta + HILL``.  Both panels have
a true aspect.

    .venv/bin/python papers/awpl/scripts/fig1_coordinates.py

Writes ``figs/fig1_coordinates.pdf`` and ``figs/fig1_coordinates.json``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import slope_cases as sc  # noqa: E402

HILL = 500.0                             # height of the Gaussian hill (m)
SIGMA = 750.0                            # width of the Gaussian hill (m): T = HILL * exp(-x^2 / (2 SIGMA^2))
TRANSITION = 2.0 * HILL                  # height of the transition layer (m)
Z_TOP = 2000.0                           # top of the domain of panel (b) (m)
X_HALF = 1500.0                          # the hill is at the centre of the domain [-X_HALF, X_HALF] (m)


def lines(tm, xi, eta):
    """Physical coordinates of the level curves (columns of ``x``, ``z``) and of the
    trajectories (rows)."""
    mp = tm.metrics(xi, eta)
    return mp.x, mp.z


def level_etas(tm, stop, step):
    """Heights of the drawn level curves: ``step`` apart, up to ``stop``, without the one within
    half a step of the top of the transition layer: it would lie under the dashed line."""
    eta = np.arange(0.0, stop + 1e-6, step)
    return eta[np.abs(eta - tm.L) > 0.5 * step]


def transition_line(ax, tm):
    """Dashed line at the top of the transition layer, on top of the grid."""
    ax.axhline((tm.eta_lab + tm.z_off) / 1e3, color='C3', lw=1.0, ls=(0, (3.2, 1.6)), zorder=4)


def hill_map(height, sigma, transition, half_width):
    """Orthogonal map of the Gaussian hill ``T(x) = height * exp(-x^2 / (2 sigma^2))`` on the
    ground ``z = 0``, on the domain ``[-half_width, half_width]``.  Without ``z_ref_m`` the
    package takes the top of the hill as the reference height."""
    from pywaveprop.terrain_transform import OrthogonalTerrainMap
    pad = 2.0 * transition                      # the default padding of the map: the boundary is known there too
    xb = np.arange(-half_width - pad, half_width + pad + 1e-6, 2.0)
    return OrthogonalTerrainMap(xb, height * np.exp(-0.5 * (xb / sigma) ** 2), x_max_m=2.0 * half_width,
                                transition_m=transition, smoothing_m=0.0, dx_fine_m=5.0, x_min_m=-half_width,
                                mirror_start=False)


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
    # one row of two panels with a true aspect: the boxes (the axes without their labels) are
    # ``HA`` inches high; (a) shows 642 m x 682 m and (b) 3000 m x 2000 m
    W, HA, WA, WB = 3.5, 1.020, 0.960, 1.530
    left, gap, bottom = 0.4725, 0.50, 0.306        # room for the tick labels and the axis labels (inches)
    H = bottom + HA + 0.07
    fig = plt.figure(figsize=(W, H))
    # (left, bottom, width, height) in figure units
    boxes = dict(a=(left / W, bottom / H, WA / W, HA / H), b=((left + WA + gap) / W, bottom / H, WB / W, HA / H))

    def panel(key, x_range, z_range, x_ticks, z_ticks):
        """Axes in the box ``key``; returns the vertical exaggeration of the panel."""
        left, bottom, width, height = boxes[key]
        ax = fig.add_axes([left, bottom, width, height])
        ax.set_xlim(x_range[0] / 1e3, x_range[1] / 1e3)
        ax.set_ylim(z_range[0] / 1e3, z_range[1] / 1e3)
        ax.set_xticks(np.asarray(x_ticks) / 1e3)
        ax.set_yticks(np.asarray(z_ticks) / 1e3)
        return ax, ((x_range[1] - x_range[0]) / (width * W)) / ((z_range[1] - z_range[0]) / (height * H))

    info = {}

    # (a) the slope example, true aspect
    c = sc.SlopeCase(sc.CASES[1])
    tm = c.tmap
    x, z = lines(tm, np.linspace(c.x_min, c.x_max, 14), level_etas(tm, c.z_size, 40.0))
    ax, ex = panel('a', (c.x_min, c.x_max), (0.0, c.z_top), [0.0, 0.2e3, 0.4e3], [0.0, 0.2e3, 0.4e3, 0.6e3])
    draw(ax, x, z, tm.x_fine, tm.boundary_fine, lw_level=0.5, lw_traj=0.45)
    transition_line(ax, tm)
    ax.set_title(r'(a) slope $20^\circ$', loc='left', fontsize=7, pad=3)
    ax.set_xlabel('$x$, km')
    ax.set_ylabel('$z$, km')
    info['slope'] = dict(slope_deg=c.cfg['slope'], transition_m=tm.L, z_ref_m=tm.z_off, x_min_m=c.x_min, x_max_m=c.x_max,
                         z_top_m=c.z_top, exaggeration=ex, eta_step_m=40.0, xi_step_m=float(x[1, 0] - x[0, 0]))

    # (b) Gaussian hill
    tm = hill_map(HILL, SIGMA, TRANSITION, X_HALF)
    x, z = lines(tm, np.arange(-X_HALF, X_HALF + 1e-6, 250.0), level_etas(tm, Z_TOP - HILL, 125.0))
    ax, ex = panel('b', (-X_HALF, X_HALF), (0.0, Z_TOP), [-1e3, 0.0, 1e3], [0.0, 0.5e3, 1.0e3, 1.5e3, 2.0e3])
    m = (tm.x_fine >= -X_HALF) & (tm.x_fine <= X_HALF)
    draw(ax, x, z, tm.x_fine[m], tm.boundary_fine[m], lw_level=0.5, lw_traj=0.45)
    transition_line(ax, tm)
    ax.set_title('(b) Gaussian hill', loc='left', fontsize=7, pad=3)
    ax.set_xlabel('$x$, km')
    ax.set_ylabel('$z$, km')
    info['hill'] = dict(height_m=HILL, sigma_m=SIGMA, transition_m=float(tm.L), z_ref_m=float(tm.z_off), z_top_m=Z_TOP,
                        x_range_m=[-X_HALF, X_HALF], slope_deg=float(tm.max_slope_deg()), eta_step_m=125.0, xi_step_m=250.0,
                        exaggeration=ex)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig1_coordinates.{ext}'))
    cw.save_json('fig1_coordinates.json', info)
    print({k: (v.get('exaggeration'), v.get('slope_deg')) for k, v in info.items()})


if __name__ == '__main__':
    main()
