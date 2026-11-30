"""Initial poses with p2reg init.

Steps: models (model file per patient from model/liver.obj + labels.json), templates (14,742 rendered templates per patient; OpenGL 4.5),
score (every template against every frame), place (one template per frame group, placed per frame by
the scoring-crop square), poses (one initial-pose file per patient: <work>/init/poses/<input>/refinecand_<patient>_outline_poses.json).
usage: python python/init_poses.py --inputs raw hand [--steps models,templates,score,place,poses] [--patients echoPt1 ...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import GROUPS, PATIENTS, Log, Work, dump_json, load_settings, run_p2reg

ALL = 'models,templates,score,place,poses'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', nargs='+', required=True, help='input sets under <work>/inputs (the first one gives the model files)')
    ap.add_argument('--steps', default=ALL)
    ap.add_argument('--patients', nargs='*', default=PATIENTS)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, exe, steps = Work(S['work_root']), S['p2reg_exe'], a.steps.split(',')
    os.makedirs(W.abs('init'), exist_ok=True)
    log = Log(W.abs('init/init_log.txt'))

    def run(args):
        rc, sec, tail = run_p2reg(exe, args, W.root, log_file=W.abs('init/p2reg_output.txt'))
        if rc != 0:
            sys.exit('p2reg %s failed (rc %s): %s' % (' '.join(args[:2]), rc, tail))
        log('%s (%.0f s)' % (tail[:160], sec))

    groups = [g for g in GROUPS if g[1] in a.patients]
    for d in ('init/model', 'init/tpl'):
        os.makedirs(W.abs(d), exist_ok=True)
    for pt in a.patients:
        if 'models' in steps:
            run(['init', 'model', '--ds', W.ds(a.inputs[0]), '--pt', pt, '--out', W.model(pt)])
        if 'templates' in steps:
            run(['init', 'render', '--model', W.model(pt), '--out', W.tpl(pt)])
    for inp in a.inputs:
        for pt in a.patients:
            if 'score' in steps:
                run(['init', 'score', '--model', W.model(pt), '--tpl', W.tpl(pt), '--ds', W.ds(inp), '--lines', W.lines(inp), '--set', inp,
                     '--pt', pt, '--frames', 'all', '--out', W.score(inp), '--threads', str(a.threads)])
        if 'place' in steps:
            for g, pt, f0, f1 in groups:
                run(['init', 'select', '--model', W.model(pt), '--tpl', W.tpl(pt), '--scores', W.score(inp), '--set', inp,
                     '--group', g, '--frames', ','.join('%06d' % i for i in range(f0, f1)), '--ds', W.ds(inp), '--out', W.place(inp)])
        if 'poses' in steps:
            for pt in a.patients:
                fr = {}
                for g, p2, f0, f1 in groups:
                    if p2 == pt:
                        J = json.load(open(W.abs('%s/init_%s_%s.json' % (W.place(inp), inp, g)), encoding='utf-8'))
                        fr.update({'%06d' % i: J['frames']['%06d' % i] for i in range(f0, f1)})
                dump_json({'format': 'classmatch-candidates', 'version': 1, 'patient': pt, 'set': inp,
                           'note': 'initial poses: one template per frame group, square size and centre per frame; p_cam = R p_model + t (mm)',
                           'frames': {k: fr[k] for k in sorted(fr)}}, W.abs('%s/refinecand_%s_outline_poses.json' % (W.init_poses(inp), pt)))
                log('initial poses %s %s: %d frames' % (inp, pt, len(fr)))


if __name__ == '__main__':
    main()
