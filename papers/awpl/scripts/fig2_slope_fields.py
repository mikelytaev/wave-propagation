"""Fig. 2: slope examples: exact field, terrain-following field and staircase field.

Top row: perfectly conducting slope of 20 degrees, beam at $-10^\\circ$ (reflected at
$50^\\circ$).  Bottom row: wet ground (V polarization), slope of 10 degrees, beam at
$-5^\\circ$ (reflected at $25^\\circ$), with the height axis up to 300 m.  The staircase
uses the grid (steps, reference wavenumber, Pade approximant) of the terrain-following
run.  The panels carry no letter labels; the caption of the letter refers to the rows
and the columns.  The colour bar stands on the right of the panels.

    .venv/bin/python papers/awpl/scripts/fig2_slope_fields.py [--rerun]

Writes ``figs/fig2_slope_fields.pdf`` and ``figs/fig2_slope_fields.json``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common as cw  # noqa: E402
import slope_cases as sc  # noqa: E402

PANELS = [dict(title='PEC, $\\theta_s=20^\\circ$, beam $-10^\\circ$', **{'ground': 'PEC', 'slope': 20.0, 'inc': -10.0}),
          dict(title='wet ground, V, $\\theta_s=10^\\circ$, beam $-5^\\circ$', **{'ground': 'wet', 'pol': 'V', 'slope': 10.0, 'inc': -5.0})]
Z_MAX_BOTTOM = 300.0      # height axis of the second row (m); the first row shows the whole evaluated region


def fields(i):
    """Both solvers of case ``i`` (cached in ``scripts/cache``)."""
    cw.ensure_dirs()
    path = os.path.join(cw.CACHE, f'fig2_case_{i}.npz')
    if os.path.exists(path) and '--rerun' not in sys.argv:
        with np.load(path) as d:
            return {k: d[k] for k in d.files}
    c = sc.SlopeCase(sc.CASES[i])
    tf, st = c.run()
    d = dict(x_min=c.x_min, x_max=c.x_max, z_top=c.z_top, slope=c.cfg['slope'], s=c.s,
             tf_x=tf['x'], tf_z=tf['z'], tf_u=tf['u'].astype(np.complex64), tf_ue=tf['ue'].astype(np.complex64),
             st_x=st['x'], st_z=st['z'], st_u=st['u'].astype(np.complex64), st_ue=st['ue'].astype(np.complex64),
             tf_err=tf['err'], st_err=st['err'], tf_grid=np.array([tf['grid']['dx'], tf['grid']['deta']]),
             st_grid=np.array([st['grid']['dx'], st['grid']['dz']]))
    np.savez_compressed(path, **d)
    return d


def main():
    cw.ieee_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    res = [fields(sc.find_case(**{k: v for k, v in p.items() if k != 'title'})) for p in PANELS]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 2.5), sharey='row')
    norm = Normalize(-40.0, 0.0)
    stats = []
    for row, (r, p) in enumerate(zip(res, PANELS)):
        vmax = float(np.abs(r['tf_ue']).max())
        db = lambda u: 20 * np.log10(np.abs(np.asarray(u, complex)) / vmax + 1e-9)
        s, xm = float(r['slope']), float(r['x_max'])
        tan = np.tan(np.radians(s))
        panels = [(r['tf_x'], r['tf_z'], db(r['tf_ue']), 'exact', None),
                  (r['tf_x'], r['tf_z'], db(r['tf_u']), 'terrain-following', float(r['tf_err'])),
                  (r['st_x'], r['st_z'], db(r['st_u']), 'staircase', float(r['st_err']))]
        for col, (x, z, f, title, err) in enumerate(panels):
            ax = axes[row, col]
            if x.ndim == 1:
                x, z = np.meshgrid(x, z, indexing='ij')
            # the terrain-following nodes form a curvilinear grid: interpolate in the quads
            pc = ax.pcolormesh(x, z, np.where(z >= tan * x, f, np.nan), cmap='turbo', norm=norm,
                               shading='gouraud' if col < 2 else 'nearest', rasterized=True)
            ax.fill_between([0.0, xm], [0.0, 0.0], [0.0, tan * xm], color='0.25', lw=0)
            ax.plot([0.0, xm], [0.0, tan * xm], color='0.25', lw=0.8)
            ax.set_xlim(0.0, xm)
            ax.set_xticks([0, 200, 400])
            ax.set_ylim(0.0, Z_MAX_BOTTOM if row else float(r['z_top']) - 50.0)
            if row:                                     # the second row has its own height scale
                ax.set_yticks([0, 100, 200, 300])
            else:
                ax.set_title(title)                     # column titles on the first row only
            if err is not None:
                ax.text(0.03, 0.93, f'error {cw.sci_math(err)}' if err < 0.01 else f'error {err:.2f}',
                        transform=ax.transAxes, ha='left', va='top', fontsize=7, color='w')
            if col == 0:
                ax.set_ylabel('$z$, m')
            if row == 1:
                ax.set_xlabel('$x$, m')
            else:
                ax.tick_params(labelbottom=False)
        stats.append(dict(title=p['title'], tf_err=float(r['tf_err']), st_err=float(r['st_err']),
                          tf_grid_dx_dz=r['tf_grid'].tolist(), st_grid_dx_dz=r['st_grid'].tolist()))
    # one colour bar on the right of the six panels; the panels carry no letter labels: the
    # caption of the letter refers to the rows and the columns
    left, right, top, bottom = 0.062, 0.905, 0.92, 0.15
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=0.07, hspace=0.22)
    cax = fig.add_axes([0.925, bottom, 0.011, top - bottom])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label('$|u|$ relative to the maximum\nof the exact field, dB', fontsize=8, labelpad=3)
    cb.ax.tick_params(labelsize=7, pad=2, length=2)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(cw.FIGS, f'fig2_slope_fields.{ext}'))
    cw.save_json('fig2_slope_fields.json', stats)
    for s_ in stats:
        print(s_)


if __name__ == '__main__':
    main()
