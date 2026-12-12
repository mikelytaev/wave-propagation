"""Table II: grid refinement of the two solvers on slope examples.

Starting from the grid that the optimizer selects for the terrain-following (TF) solver
at the precision 1e-2 (the steps of Table I), both steps are halved (level 1) and halved
again (level 2); at level 3 the vertical step is halved once more for the staircase.  The TF solver is also
run on the grid of its optimizer for the precision 1e-3.  The reference wavenumber and
the Pade (7,8) approximant are those of the base grid (except for the last row).

The column of the nodes gives the number of nodes of the TF grid of every row (the TF
solver is not run on the grid of the fourth row, but its grid has these steps).

    .venv/bin/python papers/awpl/scripts/tab2_grid_refinement.py [--rerun] [--jobs 4]

Every (case, level) pair is computed by a worker process; the results are cached in
``scripts/cache``.  Writes ``figs/tab2_grid_refinement.tex`` and ``.json``.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as cw  # noqa: E402
import slope_cases as sc  # noqa: E402

LEVELS = [          # (divisor of the base steps; 'precision': the TF optimizer at that precision)
    dict(name='base grid', div_x=1, div_z=1),
    dict(name='$\\Delta\\xi/2$, $\\Delta\\eta/2$', div_x=2, div_z=2),
    dict(name='$\\Delta\\xi/4$, $\\Delta\\eta/4$', div_x=4, div_z=4),
    dict(name='$\\Delta\\xi/4$, $\\Delta\\eta/8$', div_x=4, div_z=8),
    dict(name='TF grid, $10^{-3}$', precision=1e-3),
]


def item_file(ci, li):
    return os.path.join(wc(), f'tab2_c{ci}_l{li}.json')


def wc():
    cw.ensure_dirs()
    return cw.CACHE


def worker(ci, li):
    c = sc.SlopeCase(sc.CASES[ci])
    lev = LEVELS[li]
    out = dict(case=ci, level=li, cfg=c.cfg)
    if 'precision' in lev:
        tf = c.tf(precision=lev['precision'])
        out.update(tf=dict(err=tf['err'], grid=tf['grid']))
    else:
        base = c.tf()['grid']
        dx, deta = base['dx'] / lev['div_x'], base['deta'] / lev['div_z']
        out['staircase'] = st = c.staircase(base['beta'], dx, deta)
        out['staircase'] = dict(err=st['err'], time=st['time'], grid=st['grid'])
        if li <= 2:
            tf = c.tf(grid=(base['beta'], dx, deta))
            out['tf'] = dict(err=tf['err'], time=tf['time'], grid=tf['grid'])
        else:                                 # the TF solver is not run here: the size of its grid only
            x_n, z_n = c.tf_grid_size(dx, deta)
            out['tf_grid'] = dict(dx=dx, deta=deta, x_n=x_n, z_n=z_n, nodes=x_n * z_n)
    with open(item_file(ci, li), 'w') as f:
        cw.json_dump(out, f)
    tf_s = f"TF {out['tf']['err']:.3g} ({out['tf']['grid']['nodes'] / 1e6:.0f} M)" if 'tf' in out else \
        f"TF grid {out['tf_grid']['nodes'] / 1e6:.0f} M nodes" if 'tf_grid' in out else 'TF -'
    st_s = f"staircase {out['staircase']['err']:.3g} ({out['staircase']['grid']['nodes'] / 1e6:.0f} M)" if 'staircase' in out else ''
    print(f'[case {ci}, level {li}] {tf_s} | {st_s}', flush=True)


def sci(v):
    return f'{v:.2f}' if v >= 0.01 else cw.sci_math(v)


def table(results):
    lines = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r'& \multicolumn{3}{c}{PEC, $\theta_s=20^\circ$, beam $10^\circ$} & \multicolumn{3}{c}{wet ground, V, $\theta_s=10^\circ$}\\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
             r'grid & nodes, $10^6$ & TF & stair. & nodes, $10^6$ & TF & stair.\\', r'\midrule']
    for li, lev in enumerate(LEVELS):
        cells = []
        for ci in sc.REFINE_CASES:
            r = results[(ci, li)]
            nodes = (r['tf']['grid'] if 'tf' in r else r['tf_grid'])['nodes'] / 1e6   # the TF grid of the row
            cells += [f'{nodes:.0f}', sci(r['tf']['err']) if 'tf' in r else '--', sci(r['staircase']['err']) if 'staircase' in r else '--']
        lines.append(f"{lev['name']} & " + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main():
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        worker(int(args[1]), int(args[2]))
        return
    wc()
    rerun = '--rerun' in args
    jobs = int(args[args.index('--jobs') + 1]) if '--jobs' in args else 4
    todo = [(ci, li) for ci in sc.REFINE_CASES for li in range(len(LEVELS))
            if rerun or not os.path.exists(item_file(ci, li))]

    def run(item):
        ci, li = item
        subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', str(ci), str(li)], check=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, todo))
    results = {}
    for ci in sc.REFINE_CASES:
        for li in range(len(LEVELS)):
            with open(item_file(ci, li)) as f:
                import json
                results[(ci, li)] = json.load(f)
    path = os.path.join(cw.FIGS, 'tab2_grid_refinement.tex')
    with open(path, 'w') as f:
        f.write(table(results))
    cw.save_json('tab2_grid_refinement.json', {f'case{ci}_level{li}': r for (ci, li), r in results.items()})
    print('wrote', path)


if __name__ == '__main__':
    main()
