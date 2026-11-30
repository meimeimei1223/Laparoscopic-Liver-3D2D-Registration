"""Registration rows with zlreg row (the same commands the GUI runs).

For every row: "zlreg row ag" once per frame group (the group scale a_g = median of the a0 of the group frames), then "zlreg row reg" once
per frame. Rows are defined in configs/rows.json; the C++ settings of the arms (S1, V) are in <work>/config/paths.json (written from
configs/paths.json). S1 rows run on the CPU, V rows use the GPU for the line visibility (the results equal the CPU path).
usage: python python/register.py --rows raw_Vdom_raw hand_Vdom_raw [--patients echoPt1]
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import GROUPS, PATIENTS, REPO, Log, Work, frames, load_settings, run_zlreg


def write_config(W):
    dst = W.abs(W.config())
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(REPO, 'configs', 'paths.json'), dst)
    return W.config()


def run_row(row, W, exe, cfg, patients, log):
    out = W.reg(row['id'])
    os.makedirs(W.abs(out), exist_ok=True)
    base = ['--paths', cfg, '--input', row['input'], '--init', row['init'], '--depth', row['depth']]
    for g, pt, f0, f1 in GROUPS:
        if pt not in patients:
            continue
        rc, sec, tail = run_zlreg(exe, ['row', 'ag'] + base + ['--group', g, '--out', out, '--jobs', '4', '--reuse'], W.root,
                                  log_file=W.abs(out + '/zlreg_output.txt'))
        log('%s ag %s rc %s %.0f s %s' % (row['id'], g, rc, sec, tail[:120]))
        if rc != 0:
            return False
    extra = ['--seed', str(row['seed'])]
    if row.get('cma_seed_offset'):
        extra += ['--cma-seed-offset', str(row['cma_seed_offset'])]
    if row.get('agn'):
        extra += ['--agn']
    if row.get('domcloud'):
        extra += ['--domcloud']
    arm = 'S1' if row['arm'] == 'S1' else 'V'
    if arm == 'V':
        extra += ['--layers', row.get('layers') or 'dom']
    if row.get('sil'):
        extra += ['--sil']
    ok = True
    for key in frames(patients):
        pt, f6 = key.split('/')
        if os.path.exists(W.abs('%s/frame_%s_%s.json' % (out, pt, f6))):
            continue
        rc, sec, tail = run_zlreg(exe, ['row', 'reg'] + base + ['--arm', arm, '--frame', key, '--out', out] + extra, W.root,
                                  log_file=W.abs(out + '/zlreg_output.txt'))
        log('%s %s rc %s %.0f s' % (row['id'], key, rc, sec))
        ok = ok and rc == 0
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', nargs='+', required=True)
    ap.add_argument('--patients', nargs='*', default=PATIENTS)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, exe = Work(S['work_root']), S['zlreg_exe']
    rows = {r['id']: r for r in json.load(open(os.path.join(REPO, 'configs', 'rows.json'), encoding='utf-8'))['rows']}
    cfg = write_config(W)
    log = Log(W.abs('reg/register_log.txt'))
    bad = []
    for rid in a.rows:
        r = rows[rid]
        if r['arm'] == 'init':
            log('%s: initial-pose row (nothing to register)' % rid)
            continue
        if r['arm'] == 'FEM':
            log('%s: FEM row -> python python/fem_rows.py (needs the optional FEM module)' % rid)
            continue
        if not run_row(r, W, exe, cfg, a.patients, log):
            bad.append(rid)
    if bad:
        sys.exit('rows with a failed frame: %s' % ', '.join(bad))


if __name__ == '__main__':
    main()
