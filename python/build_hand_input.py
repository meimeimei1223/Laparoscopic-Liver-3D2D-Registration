"""Builds the hand input set from the hand annotation of the data package, undistorted by python/undistort_zones_lines.py.

The hand annotation (data_package/hand/<patient>__<frame>.json) was drawn on the distorted frames; python/undistort_zones_lines.py
--json data_package/hand --out <folder> gives per frame <patient>/<frame>_zone.png (liver zones 0-5 on the undistorted frame, 255 =
not liver) and lines.json (layers sil_R, sil_L, lig, rim_R, rim_L: {"absent", "lines"}, points in undistorted pixels).
label_gt.png = the zone image as it is; mask.png = 255 where the label is <= 5, else 0; lines.json = the lines of every frame
(points as given, none clipped or dropped), with the gallbladder layer empty. rgb.png, K.txt, the models and frame_stems.txt come
from a base input set (python/prepare_dataset.py).
usage: python python/build_hand_input.py --undistorted <output of python/undistort_zones_lines.py --json data_package/hand> --set hand [--base frames]
"""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, Work, frames, load_settings

LAYERS = ['sil_R', 'sil_L', 'lig', 'gb', 'rim_R', 'rim_L']
DESCRIPTION = {'sil_R': 'silhouette, right', 'sil_L': 'silhouette, left', 'lig': 'falciform ligament', 'gb': 'gallbladder (absent)',
               'rim_R': 'rim, right', 'rim_L': 'rim, left'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--undistorted', required=True, help='output folder of python/undistort_zones_lines.py --json data_package/hand')
    ap.add_argument('--set', required=True)
    ap.add_argument('--base', default='frames')
    ap.add_argument('--settings')
    a = ap.parse_args()
    W = Work(load_settings(a.settings)['work_root'])
    out, base = W.abs(W.ds(a.set)), W.abs(W.ds(a.base))
    if os.path.exists(W.abs('inputs/' + a.set)):
        sys.exit('exists: ' + W.abs('inputs/' + a.set))
    for pt in PATIENTS:
        os.makedirs('%s/%s/model' % (out, pt))
        for f in ('model/liver.obj', 'model/labels.json', 'frame_stems.txt'):
            shutil.copyfile('%s/%s/%s' % (base, pt, f), '%s/%s/%s' % (out, pt, f))
    doc = {'format': 'echoliver-rgb-lines', 'version': 4,
           'coords': 'undistorted image pixels (x right, y down), 1920x1080; K = the K of the camera file x 1920 / width, new camera matrix = K',
           'layers': DESCRIPTION, 'source': 'hand annotation (<package>/hand), python/undistort_zones_lines.py, python/build_hand_input.py',
           'frames': {}}
    src = json.load(open('%s/lines.json' % a.undistorted, encoding='utf-8'))['frames']
    for key in frames():
        pt, f6 = key.split('/')
        od = '%s/%s' % (out, key)
        os.makedirs(od)
        for f in ('rgb.png', 'K.txt'):
            shutil.copyfile('%s/%s/%s' % (base, key, f), '%s/%s' % (od, f))
        lab = '%s/%s/%s_zone.png' % (a.undistorted, pt, f6)
        shutil.copyfile(lab, od + '/label_gt.png')
        L = cv2.imread(od + '/label_gt.png', cv2.IMREAD_UNCHANGED)
        if L is None or L.shape != (1080, 1920) or not set(np.unique(L).tolist()) <= set(range(6)) | {255}:
            sys.exit('label values or size: ' + lab)
        mk = np.where(L <= 5, 255, 0).astype(np.uint8)
        if not cv2.imwrite(od + '/mask.png', mk) or not np.array_equal(cv2.imread(od + '/mask.png', cv2.IMREAD_UNCHANGED), mk):
            sys.exit('cannot write ' + od + '/mask.png')
        lf = src[key]
        if set(lf) - set(LAYERS):
            sys.exit('unexpected layers %s in %s' % (sorted(set(lf) - set(LAYERS)), key))
        doc['frames'][key] = {k: ({'absent': True, 'lines': []} if k == 'gb' else
                                  {'absent': bool(lf[k].get('absent', False)), 'lines': lf[k].get('lines', [])}) for k in LAYERS}
    with open(W.abs(W.lines(a.set)), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    print('input set %s: %d frames -> %s' % (a.set, len(doc['frames']), W.abs('inputs/' + a.set)))


if __name__ == '__main__':
    main()
