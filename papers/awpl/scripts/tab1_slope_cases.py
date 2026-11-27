"""Table I: beams reflected by plane slopes over a conducting or an impedance ground.

For every case (ground, polarization, slope, beam elevation) the terrain-following (TF)
solver runs on the grid that its optimizer selects for the precision 1e-2 (Pade (7,8)),
and the package staircase runs on the same grid (same steps, reference wavenumber and
approximant).  The table lists the grid steps, the number of nodes, the run time and the
relative maximum error of both solvers.

Run times are those of the compiled march (the second call), one case at a time::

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
    lines = [r'\begin{tabular}{lrrrccrrrrrrr}', r'\toprule',
             r'& & & & & \multicolumn{5}{c}{terrain-following} & \multicolumn{3}{c}{staircase (same grid)}\\',
             r'\cmidrule(lr){6-10}\cmidrule(lr){11-13}',
             r'ground, pol. & $\theta_s$ & beam & refl. & $\Delta x$, m & $\Delta\eta$, m & M nodes & $t$, s & error & M nodes & $t$, s & error\\',
             r'\midrule']
    for r in rows:
        cfg, tf, st = r['cfg'], r['tf'], r['staircase']
        name = {'PEC': 'PEC', 'wet': 'wet g.', 'dry': 'dry g.', 'sea': 'sea w.'}[cfg['ground']]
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
        subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', str(i)], check=True)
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
