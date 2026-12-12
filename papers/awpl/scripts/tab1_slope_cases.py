"""Table I: beams reflected by plane slopes over a conducting or an impedance ground.

For every case (ground, polarization, slope, beam elevation) the terrain-following (TF)
solver runs on the grid that its optimizer selects for the precision 1e-2 (Pade (7,8)),
and the package staircase runs on the same grid (the same steps: dx = dxi and dz = deta;
the same reference wavenumber and approximant).  The table lists the steps, the number
of nodes, the run time and the relative maximum error of both solvers.

The number of nodes is the product of the numbers of columns and rows of the solver, in
millions.  Both solvers have the same steps, but not the same domain: the domain of the TF
solver starts to the left of x = 0 and ends 250 m past the end of the range, and its height
is the height above ``z_ref``; the domain of the staircase is ``[0, x_max] x [0, z_top]``.

Run times are those of the compiled march (the second call), one case at a time, with
the worker on one CPU core (``common.pin_to_one_cpu``): the march of JAX on a CPU uses a
thread pool, and its run time on several cores changes from one session to the other::

    .venv/bin/python papers/awpl/scripts/tab1_slope_cases.py [--rerun] [--only 0,5]

Writes ``figs/tab1_slope_cases.tex`` and ``figs/tab1_slope_cases.json``.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as cw  # noqa: E402
import slope_cases as sc  # noqa: E402


def case_file(i):
    return os.path.join(cw.CACHE, f'tab1_case_{i}.json')


def worker(i):
    cw.pin_to_one_cpu()                         # a worker started by hand; the launched ones start on the core
    c = sc.SlopeCase(sc.CASES[i])
    tf, st = c.run()
    brief = lambda d: dict(err=d['err'], time=d['time'], grid=d['grid'])
    out = dict(index=i, cfg=c.cfg, theta_max=c.theta_max, x_min=c.x_min, reflected_deg=2.0 * c.cfg['slope'] + abs(c.cfg['inc']),
               grazing_deg=c.cfg['slope'] + abs(c.cfg['inc']), tf=brief(tf), staircase=brief(st))
    cw.ensure_dirs()
    with open(case_file(i), 'w') as f:
        cw.json_dump(out, f)
    print(f'[{i}] TF err {tf["err"]:.3g} (dx {tf["grid"]["dx"]:.3g}, deta {tf["grid"]["deta"]:.3g}, {tf["grid"]["nodes"] / 1e6:.1f} M nodes, '
          f'{tf["time"]:.1f} s) | staircase err {st["err"]:.3g} ({st["grid"]["nodes"] / 1e6:.1f} M nodes, {st["time"]:.1f} s)', flush=True)


def load(i):
    with open(case_file(i)) as f:
        return json.load(f)


def num(v, digits=3):
    return f'{v:.{digits}g}'


def sci(v):
    return f'{v:.2f}' if v >= 0.01 else cw.sci_math(v)


def table(rows):
    # the steps are those of both solvers: dxi and deta in the terrain-following coordinates of
    # the TF solver, dx and dz in the Cartesian coordinates of the staircase that runs on them;
    # each solver has its own nodes, run time and error
    lines = [r'\begin{tabular}{lrrrccrrrrrr}', r'\toprule',
             r'& & & & & & \multicolumn{3}{c}{terrain-following} & \multicolumn{3}{c}{staircase (same grid)}\\',
             r'\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
             r'ground, polarization & $\theta_s$ & beam & refl. & $\Delta x=\Delta\xi$, m & $\Delta z=\Delta\eta$, m & nodes, $10^6$ & $t$, s & error & nodes, $10^6$ & $t$, s & error\\',
             r'\midrule']
    for r in rows:
        cfg, tf, st = r['cfg'], r['tf'], r['staircase']
        name = {'PEC': 'PEC', 'wet': 'wet', 'dry': 'dry', 'sea': 'sea'}[cfg['ground']]
        lines.append(
            f"{name}, {cfg['pol']} & {cfg['slope']:g}$^\\circ$ & {abs(cfg['inc']):g}$^\\circ$ & {r['reflected_deg']:g}$^\\circ$ & "
            f"{num(tf['grid']['dx'])} & {num(tf['grid']['deta'])} & {tf['grid']['nodes'] / 1e6:.1f} & {tf['time']:.1f} & {sci(tf['err'])} & "
            f"{st['grid']['nodes'] / 1e6:.1f} & {st['time']:.1f} & {sci(st['err'])}\\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main():
    cw.ensure_dirs()
    args = sys.argv[1:]
    if args and args[0] == '--worker':
        worker(int(args[1]))
        return
    rerun = '--rerun' in args
    only = None
    if '--only' in args:
        only = [int(v) for v in args[args.index('--only') + 1].split(',')]
    todo = [i for i in range(len(sc.CASES)) if (only is None or i in only) and (rerun or not os.path.exists(case_file(i)))]
    for i in todo:                                   # one at a time: the run times must not overlap
        subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', str(i)], check=True, preexec_fn=cw.pin_to_one_cpu)
    if not all(os.path.exists(case_file(i)) for i in range(len(sc.CASES))):
        print('not all cases are computed; no table written')
        return
    rows = [load(i) for i in range(len(sc.CASES))]
    path = os.path.join(cw.FIGS, 'tab1_slope_cases.tex')
    with open(path, 'w') as f:
        f.write(table(rows))
    cw.save_json('tab1_slope_cases.json', rows)
    print('wrote', path)
    for r in rows:
        print(f"{r['cfg']['ground']:4s} {r['cfg']['pol']} slope {r['cfg']['slope']:g} beam {abs(r['cfg']['inc']):g} refl {r['reflected_deg']:g}: "
              f"TF {r['tf']['err']:.3g} ({r['tf']['time']:.1f} s) | staircase {r['staircase']['err']:.3g} ({r['staircase']['time']:.1f} s)")


if __name__ == '__main__':
    main()
