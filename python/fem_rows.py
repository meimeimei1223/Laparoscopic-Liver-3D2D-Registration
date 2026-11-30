"""FEM rows (optional module): BCF-FEM deformation of the liver after a V row, then the tumour STL of the deformed state.

Per frame of the source row: p2reg bcfprep prepare (visible faces, target points; the frame needs at least 200 target points),
p2reg bcf-fem (200 steps, the state after 200 steps is the result; tau 1.0, beta 0.1,
nu 0.49), p2reg bcfprep follow (tumour vertices in the deformed state), p2reg stl --deformed. A frame whose preparation fails keeps
the registration STL (no FEM) and is marked in FEM_LIST.tsv. Output: <work>/fem/<row>/<patient>_<frame>/ and <work>/stl/<row>/.
Needs p2reg built with the FEM module (external/fem, see docs/FEM.md) and the liver tet meshes <work>/fem/mesh/<patient>/liver_geo.vtu.
usage: python python/fem_rows.py --rows bcf_raw bcf_rawauto_raw [--patients echoPt1]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, REPO, Log, Work, frames, load_settings, run_p2reg

ITERS, SAVE, MAIN = 200, '200', 200
FEM_ARGS = ['--tau', '1.0', '--beta', '0.1', '--nu', '0.49', '--threads', '8']


def has_fem(exe):
    r = subprocess.run([exe], capture_output=True, text=True, errors='replace')
    return 'bcf-fem' in r.stdout + r.stderr


def run_frame(W, exe, row, key, cfg, stem, log):
    pt, f6 = key.split('/')
    inp, src = row['input'], row['source_row']
    rec = json.load(open(W.abs('%s/frame_%s_%s.json' % (W.reg(src), pt, f6)), encoding='utf-8'))
    pose, run_json = rec['pose_json'].replace(os.sep, '/'), rec['run_json'].replace(os.sep, '/')
    fd = 'fem/%s/%s_%s' % (row['id'], pt, f6)
    prep, tum = fd + '/prep', W.tumor(pt)
    for d in ('', '/follow', '/stl'):
        os.makedirs(W.abs(fd + d), exist_ok=True)
    out_log = W.abs(fd + '/p2reg_output.txt')
    rc, _, _ = run_p2reg(exe, ['bcfprep', 'prepare', '--json', run_json, '--pose', pose, '--mesh', 'fem/mesh/%s/liver_geo.vtu' % pt,
                               '--liver', '%s/%s/model/liver.obj' % (cfg['inputs'][inp], pt), '--conv-rule', 'r5', '--threads', '8',
                               '--vis-faces', '1', '--gate-min', '200', '--out', prep], W.root, log_file=out_log)
    ok = rc == 0 and os.path.exists(W.abs(prep + '/prepare.json')) and os.path.exists(W.abs(prep + '/volume_surf_vis.off'))
    if ok:
        pr = json.load(open(W.abs(prep + '/prepare.json'), encoding='utf-8'))
        ok = str(pr.get('make_bcf_inputs_rc')) == '0' and not pr.get('r6', {}).get('gate_fail')
    if ok:
        rc, sec, _ = run_p2reg(exe, ['bcf-fem', '--vol', prep + '/volume.off', '--force', prep + '/volume_surf.off', '--vis', prep + '/volume_surf_vis.off',
                                     '--intra', prep + '/tgt_pts.off', '--iters', str(ITERS), '--save-iters', SAVE] + FEM_ARGS + ['--out', fd + '/fem/'],
                               W.root, log_file=out_log)
        state = '%s/fem/iter_%04d/deformed_liver_volumetric.off' % (fd, MAIN)
        ok = rc == 0 and os.path.exists(W.abs(state))
    if ok:
        follow = '%s/follow/tumor_%04d.txt' % (fd, MAIN)
        rc, _, _ = run_p2reg(exe, ['bcfprep', 'follow', '--volume', prep + '/volume.off', '--deformed', state, '--tumor', tum, '--out', follow], W.root, log_file=out_log)
        result = '%s/stl/fem_%04d.stl' % (fd, MAIN)
        rc2, _, _ = run_p2reg(exe, ['stl', '--pose', pose, '--frame', f6, '--tumor', tum, '--deformed', follow, '--out', result], W.root, log_file=out_log)
        if rc != 0 or rc2 != 0:
            sys.exit('%s %s: follow / STL failed' % (row['id'], key))
    else:
        result = '%s/Patient%s/%s.stl' % (W.stl(src), pt[-1], stem)
        log('%s %s: FEM not applied (preparation or target gate); the registration STL is kept' % (row['id'], key))
    dst = '%s/Patient%s/%s.stl' % (W.stl(row['id']), pt[-1], stem)
    os.makedirs(os.path.dirname(W.abs(dst)), exist_ok=True)
    shutil.copyfile(W.abs(result), W.abs(dst))
    return '\t'.join((key, stem, 'FEM %d steps' % MAIN if ok else 'registration (no FEM)', result))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', nargs='+', required=True)
    ap.add_argument('--patients', nargs='*', default=PATIENTS)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, exe = Work(S['work_root']), S['p2reg_exe']
    if not has_fem(exe):
        print('the FEM module is not built into %s: FEM rows skipped (docs/FEM.md)' % exe)
        return
    rows = {r['id']: r for r in json.load(open(os.path.join(REPO, 'configs', 'rows.json'), encoding='utf-8'))['rows']}
    cfg = json.load(open(W.abs(W.config()), encoding='utf-8'))
    log = Log(W.abs('fem/fem_log.txt'))
    for rid in a.rows:
        row = rows[rid]
        if row['arm'] != 'FEM':
            sys.exit('%s is not a FEM row' % rid)
        if os.path.exists(W.abs(W.stl(rid))):
            sys.exit('exists: ' + W.abs(W.stl(rid)))
        lines = ['frame\tstem\tresult\tstl']
        for pt in a.patients:
            stems = dict(l.split()[:2] for l in open(W.abs(W.stems(pt)), encoding='utf-8') if len(l.split()) >= 2)
            for key in frames([pt]):
                lines.append(run_frame(W, exe, row, key, cfg, stems[key.split('/')[1]], log))
                log('%s %s done' % (rid, key))
        with open(W.abs(W.stl(rid) + '/FEM_LIST.tsv'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')
        print('%s: %d frames -> %s' % (rid, len(lines) - 1, W.abs(W.stl(rid))))


if __name__ == '__main__':
    main()
