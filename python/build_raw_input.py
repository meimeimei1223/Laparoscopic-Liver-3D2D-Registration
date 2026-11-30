"""Builds an automatic input set from the zones and lines of the models, undistorted by python/undistort_zones_lines.py.

The paper's automatic inputs (raw: the models trained on L3D-2K; auto: the models fine-tuned on P2I-LReg) are made in three steps:
1. python/export_frames.py: the frame list of the official distorted frames (patient 3 halved with INTER_AREA).
2. models/export_zones_lines.py on those frames.
3. python/undistort_zones_lines.py: the line bands are traced on the distorted image (to_polylines below), then the zones and the
   line points are undistorted.
This script then makes the input set: for every frame label_gt.png = <frame>_zone.png and mask.png = <frame>_mask.png of step 3,
and the lines of its lines.json; rgb.png and K.txt, and per patient model/ and frame_stems.txt, are copied from a base input set
(the frames and the liver model are the same for every input set).
Line tracing (to_polylines, used by step 3): band > 127, Gaussian smoothing (sigma 2 px, > 0.5), skeleton (scikit-image), longest
geodesic paths (the first path of a connected part needs 30 px, further paths 60 px), cv2.approxPolyDP (1 px), polylines shorter
than 30 px dropped. The gallbladder layer is left empty.
Output: <work>/inputs/<set>/DatasetEchoLiver/... and <work>/inputs/<set>/lines.json.
usage: python python/build_raw_input.py --undistorted <output of python/undistort_zones_lines.py> --set raw --base hand
"""
import argparse
import heapq
import json
import os
import shutil
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, Work, frames, load_settings

MIN_LEN, SPUR_MIN, SIMPLIFY, SMOOTH = 30.0, 60.0, 1.0, 2.0
LAYERS = ['sil_R', 'sil_L', 'lig', 'gb', 'rim_R', 'rim_L']
BANDS = ['sil_R', 'sil_L', 'lig', 'rim_R', 'rim_L']
DESCRIPTION = {'sil_R': 'silhouette, right', 'sil_L': 'silhouette, left', 'lig': 'falciform ligament', 'gb': 'gallbladder (polygon)',
               'rim_R': 'rim, right', 'rim_L': 'rim, left'}


def read_gray(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if a is None:
        sys.exit('cannot read ' + p)
    return a if a.ndim == 2 else a[..., 0]


def trace_paths(sk):
    """Skeleton (bool) -> ordered pixel paths [(x, y), ...]: the longest geodesic path of each connected part, repeated."""
    out = []
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndi.find_objects(lab)):
        sub = lab[sl] == i + 1
        y0, x0 = sl[0].start, sl[1].start
        remaining = set(zip(*np.nonzero(sub)))
        npaths = 0
        while len(remaining) >= 2:
            pts = remaining

            def neighbours(p):
                y, x = p
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if (dy or dx) and (y + dy, x + dx) in pts:
                            yield (y + dy, x + dx), (1.41421356 if dy and dx else 1.0)

            def farthest(s):
                dist, prev, h = {s: 0.0}, {s: None}, [(0.0, s)]
                while h:
                    dd, p = heapq.heappop(h)
                    if dd > dist[p]:
                        continue
                    for q, w in neighbours(p):
                        nd = dd + w
                        if nd < dist.get(q, 1e18):
                            dist[q] = nd
                            prev[q] = p
                            heapq.heappush(h, (nd, q))
                e = max(dist, key=dist.get)
                return e, dist[e], prev, dist

            a, _, _, comp = farthest(next(iter(pts)))
            b, length, prev, _ = farthest(a)
            if length < (MIN_LEN if npaths == 0 else SPUR_MIN):
                remaining = remaining - set(comp)
                continue
            path, p = [], b
            while p is not None:
                path.append(p)
                p = prev[p]
            out.append([(x + x0, y + y0) for y, x in path])
            npaths += 1
            near = set()
            for y, x in path:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        near.add((y + dy, x + dx))
            remaining = remaining - near
    return out


def polylength(lines):
    t = 0.0
    for line in lines:
        a = np.asarray(line, float)
        if len(a) >= 2:
            t += float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())
    return t


def to_polylines(mask):
    if not mask.any():
        return []
    sk = skeletonize(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), SMOOTH) > 0.5)
    res = []
    for path in trace_paths(sk):
        s = cv2.approxPolyDP(np.array(path, np.float32).reshape(-1, 1, 2), SIMPLIFY, False).reshape(-1, 2)
        if len(s) >= 2 and polylength([s.tolist()]) >= MIN_LEN:
            res.append([[float(x), float(y)] for x, y in s])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--undistorted', required=True, help='output folder of python/undistort_zones_lines.py')
    ap.add_argument('--set', required=True, help='name of the new input set')
    ap.add_argument('--base', required=True, help='input set that gives rgb.png, K.txt, the liver model and frame_stems.txt')
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W = Work(S['work_root'])
    out, base = W.abs(W.ds(a.set)), W.abs(W.ds(a.base))
    if os.path.exists(W.abs('inputs/' + a.set)):
        sys.exit('exists: ' + W.abs('inputs/' + a.set))
    src = json.load(open('%s/lines.json' % a.undistorted, encoding='utf-8'))
    for pt in PATIENTS:
        os.makedirs('%s/%s/model' % (out, pt))
        for f in ('model/liver.obj', 'model/labels.json', 'frame_stems.txt'):
            shutil.copyfile('%s/%s/%s' % (base, pt, f), '%s/%s/%s' % (out, pt, f))
    doc = {'format': 'echoliver-rgb-lines', 'version': 4, 'coords': src['coords'], 'layers': DESCRIPTION,
           'source': src['source'] + ', python/build_raw_input.py', 'frames': {}}
    for key in frames():
        pt, f6 = key.split('/')
        od = '%s/%s' % (out, key)
        os.makedirs(od)
        for f in ('rgb.png', 'K.txt'):
            shutil.copyfile('%s/%s/%s' % (base, key, f), '%s/%s' % (od, f))
        shutil.copyfile('%s/%s/%s_zone.png' % (a.undistorted, pt, f6), od + '/label_gt.png')
        shutil.copyfile('%s/%s/%s_mask.png' % (a.undistorted, pt, f6), od + '/mask.png')
        fr = src['frames'][key]
        if sorted(fr) != sorted(LAYERS):
            sys.exit('%s: layers %s' % (key, sorted(fr)))
        doc['frames'][key] = {name: fr[name] for name in LAYERS}
        print(key, ' '.join('%s:%d' % (n, len(fr[n]['lines'])) for n in BANDS), flush=True)
    with open(W.abs(W.lines(a.set)), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    print('input set %s: %d frames -> %s' % (a.set, len(doc['frames']), W.abs('inputs/' + a.set)))


if __name__ == '__main__':
    main()
