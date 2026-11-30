"""Tumour STL files in the layout of the official evaluation: <work>/stl/<row>/Patient<N>/<stem>.stl.

Registration rows: the final pose of every frame (reg/<row>/<arm>/s<seed>/<patient>/<frame>_pose.json). Initial-pose rows: the initial pose
of the row's input. The tumour model is <work>/tumor/<patient>/tumor.obj; the file name is the dataset frame stem (<work>/stems/...).
usage: python python/stl_export.py --rows raw_init raw_Vdom_raw [--patients echoPt1]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, REPO, Work, frames, load_settings, run_zlreg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', nargs='+', required=True)
    ap.add_argument('--patients', nargs='*', default=PATIENTS)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, exe = Work(S['work_root']), S['zlreg_exe']
    rows = {r['id']: r for r in json.load(open(os.path.join(REPO, 'configs', 'rows.json'), encoding='utf-8'))['rows']}
    stems = {}
    for pt in a.patients:
        stems[pt] = dict(l.split()[:2] for l in open(W.abs(W.stems(pt)), encoding='utf-8') if len(l.split()) >= 2)
    for rid in a.rows:
        r = rows[rid]
        out = W.stl(rid)
        lines = ['frame\tstem\tsource\tpose_file']
        for key in frames(a.patients):
            pt, f6 = key.split('/')
            if r['arm'] == 'init':
                pose, src = '%s/refinecand_%s_outline_poses.json' % (W.init_poses(r['input']), pt), 'initial pose'
            else:
                found = glob.glob(W.abs('%s/*/s%d/%s/%s_pose.json' % (W.reg(rid), r['seed'], pt, f6)))
                if len(found) != 1:
                    sys.exit('%s %s: expected one pose file, found %d' % (rid, key, len(found)))
                pose, src = os.path.relpath(found[0], W.root).replace(os.sep, '/'), 'pose'
            stl = '%s/Patient%s/%s.stl' % (out, pt[-1], stems[pt][f6])
            os.makedirs(W.abs(os.path.dirname(stl)), exist_ok=True)
            rc, sec, tail = run_zlreg(exe, ['stl', '--pose', pose, '--frame', f6, '--tumor', W.tumor(pt), '--out', stl], W.root)
            if rc != 0:
                sys.exit('%s %s: zlreg stl failed (rc %s): %s' % (rid, key, rc, tail))
            lines.append('\t'.join((key, stems[pt][f6], src, pose)))
        with open(W.abs(out + '/STL_LIST.tsv'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')
        print('%s: %d STL files -> %s' % (rid, len(lines) - 1, W.abs(out)))


if __name__ == '__main__':
    main()
