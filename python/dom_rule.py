"""Dominant-zone rule of an input set: the zone with the most label pixels among zones 0-4 decides the line layers of the V arm.

aR / pR / pC (anterior right, posterior right, posterior middle) -> RF, aL / pL -> LF; the caudate lobe (zone 5) is not counted.
The posterior middle zone counts as right: in the 3D models of all four patients it borders the right ridge and hardly the left one.
Output: <work>/rules/dom_<input>.json.   usage: python python/dom_rule.py --input raw [--settings configs/settings.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import Work, dump_json, frames, load_settings

NAMES = ['aR', 'aL', 'pR', 'pC', 'pL']


def rule(ds_dir, keys):
    out = {}
    for key in keys:
        lab = np.asarray(Image.open('%s/%s/label_gt.png' % (ds_dir, key)))
        c = [int((lab == k).sum()) for k in range(5)]
        d = 0
        for k in range(1, 5):
            if c[k] > c[d]:
                d = k
        out[key] = {'dominant': NAMES[d], 'counts': c, 'layers': 'RF' if d in (0, 2, 3) else 'LF'}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--settings')
    a = ap.parse_args()
    W = Work(load_settings(a.settings)['work_root'])
    keys = sorted(json.load(open(W.abs(W.lines(a.input)), encoding='utf-8'))['frames'])
    out = W.abs(W.dom(a.input))
    if os.path.exists(out):
        raise SystemExit('exists: ' + out)
    root = {'note': 'dominant-zone rule: argmax of the label_gt pixel counts of zones 0-4 (aR, aL, pR, pC, pL); aR/pR/pC -> RF, aL/pL -> LF',
            'frames': rule(W.abs(W.ds(a.input)), keys)}
    dump_json(root, out)
    print('%s: %d frames -> %s' % (a.input, len(keys), out))


if __name__ == '__main__':
    main()
