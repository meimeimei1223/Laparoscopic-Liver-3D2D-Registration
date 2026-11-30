"""Undistorts the zone and line output of models/export_zones_lines.py when it was made on the distorted frames.

The paper's automatic inputs are made this way:
1. models/export_zones_lines.py runs on the official distorted 1920 x 1080 frames. For patient 3, the official 3840 x 2160
   image is first halved with cv2.resize(..., (1920, 1080), interpolation=cv2.INTER_AREA).
2. This script traces the line bands on the distorted image and then undistorts the zones and the line points.

Camera of a patient: K = the K of the dataset camera file x 1920 / its image width; dist = k1 k2 p1 p2 k3 of that file.
- Zones: cv2.remap with the maps of cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_32FC1), nearest
  neighbour, outside = 255. mask.png = 255 where the undistorted zone is <= 5, else 0. The band outside the frame is dropped;
  K and the image size do not change.
- Lines: each band file (<frame>_sil_R, _sil_L, _lig, _rim_R, _rim_L) > 127 becomes polylines with to_polylines of
  build_raw_input.py, on the distorted image. Every point is then mapped with cv2.undistortPoints(P, K, dist, P=K) and rounded
  to 3 decimals. Points that fall outside the frame are kept and counted. The gallbladder layer is left empty.
Output in <out>: <patient>/<frame>_zone.png and <frame>_mask.png (undistorted), lines.json (undistorted points),
lines_distorted.json (the same polylines before undistortion) and report.json (counts per frame).
usage: python python/undistort_zones_lines.py --export <export folder made on the distorted frames> --out <folder>
"""
import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro and build_raw_input, also under python -I
from p2repro.common import PATIENTS, frames, load_settings
from build_raw_input import BANDS, DESCRIPTION, LAYERS, read_gray, to_polylines

W, H = 1920, 1080


def camera(camera_file):
    """K scaled to a width of 1920, and the distortion (k1, k2, p1, p2, k3), from a dataset camera file."""
    t = open(camera_file, encoding='utf-8').read()
    v = {k: float(re.search(r'<%s>([^<]+)</%s>' % (k, k), t).group(1))
         for k in ('width', 'fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3')}
    s = W / v['width']
    K = np.array([[v['fx'] * s, 0, v['cx'] * s], [0, v['fy'] * s, v['cy'] * s], [0, 0, 1]])
    return K, np.array([v['k1'], v['k2'], v['p1'], v['p2'], v['k3']])


def undistort_points(points, K, dist):
    p = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, K, dist, P=K).reshape(-1, 2)


def inside(u):
    return (u[:, 0] >= -0.5) & (u[:, 0] < W - 0.5) & (u[:, 1] >= -0.5) & (u[:, 1] < H - 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', required=True, help='output of models/export_zones_lines.py made on the distorted frames')
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    if os.path.exists(a.out):
        sys.exit('exists: ' + a.out)
    cams = {}
    for pt in PATIENTS:
        K, dist = camera('%s/Dataset_v1p0/Dataset/Patient%s/Lap Images/CameraParameters' % (S['dataset_dir'], pt[-1]))
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
        cams[pt] = (K, dist, m1, m2)
        os.makedirs('%s/%s' % (a.out, pt))
    head = {'format': 'echoliver-rgb-lines', 'version': 4, 'layers': DESCRIPTION,
            'source': 'zones and lines of models/export_zones_lines.py on the distorted frames, python/undistort_zones_lines.py'}
    doc_d = dict(head, coords='distorted image pixels (x right, y down), 1920x1080', frames={})
    doc_u = dict(head, coords='undistorted image pixels (x right, y down), 1920x1080; K of the camera file x 1920 / width',
                 frames={})
    report = {}
    for key in frames():
        pt, f6 = key.split('/')
        K, dist, m1, m2 = cams[pt]
        zone = read_gray('%s/%s/%s_zone.png' % (a.export, pt, f6))
        if zone.shape != (H, W):
            sys.exit('%s: zone map is %s, not %dx%d' % (key, zone.shape, W, H))
        zu = cv2.remap(zone, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        mu = np.where(zu <= 5, 255, 0).astype(np.uint8)
        if not (cv2.imwrite('%s/%s/%s_zone.png' % (a.out, pt, f6), zu) and cv2.imwrite('%s/%s/%s_mask.png' % (a.out, pt, f6), mu)):
            sys.exit('cannot write ' + key)
        ys, xs = np.nonzero(zone <= 5)
        lost = int((~inside(undistort_points(np.stack([xs, ys], 1).astype(np.float32), K, dist))).sum()) if len(xs) else 0
        dl, ul, out_pts = {}, {}, 0
        for name in BANDS:
            p = '%s/%s/%s_%s.png' % (a.export, pt, f6, name)
            lines = to_polylines(read_gray(p) > 127) if os.path.exists(p) else []
            und = [undistort_points(line, K, dist).round(3).tolist() for line in lines]
            out_pts += sum(int((~inside(np.array(u))).sum()) for u in und)
            dl[name] = {'absent': len(lines) == 0, 'lines': lines}
            ul[name] = {'absent': len(und) == 0, 'lines': und}
        empty = {'absent': True, 'lines': []}
        doc_d['frames'][key] = {n: dl.get(n, empty) for n in LAYERS}
        doc_u['frames'][key] = {n: ul.get(n, empty) for n in LAYERS}
        report[key] = {'liver_px_distorted': int(len(xs)), 'liver_px_undistorted': int((zu <= 5).sum()),
                       'liver_px_outside_frame': lost, 'line_points_outside_frame': out_pts,
                       'polylines': {n: len(dl[n]['lines']) for n in BANDS}}
        print(key, 'liver %d -> %d, outside %d px, line points outside %d' % (
            len(xs), report[key]['liver_px_undistorted'], lost, out_pts), flush=True)
    for doc, name in ((doc_u, 'lines.json'), (doc_d, 'lines_distorted.json')):
        with open('%s/%s' % (a.out, name), 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
    with open('%s/report.json' % a.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(report, fh, indent=1)
    print('%d frames -> %s' % (len(report), a.out))


if __name__ == '__main__':
    main()
