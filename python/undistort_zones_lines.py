"""Undistorts zones and lines drawn or predicted on the distorted frames: the 2D files of the data package, or the output of
models/export_zones_lines.py.

All 2D inputs of the paper are made on the official distorted 1920 x 1080 frames. For patient 3, the official 3840 x 2160 image is
first halved with cv2.resize(..., (1920, 1080), interpolation=cv2.INTER_AREA).
- --json data_package/hand, or the model outputs raw/ and auto/ (available on request): one file <patient>__<frame>.json per
  frame with the zones and lines on the distorted frame: zone_rle (run-length code of the 1920 x 1080 zone map in row order,
  [value, count, value, count, ...]; zones 0-5, 255 = not liver), mask_rle (the same for the liver mask, 1 = liver; not read
  here) and lines ({layer: {"absent", "lines"}}, polylines in distorted pixels). The hand files are the annotation tool's own
  files; the model outputs are written in the same form by --save-json below. Polylines with fewer than 2 points are dropped;
  "absent" is kept as it is.
- --export <folder>: the output of models/export_zones_lines.py. The line bands are traced on the distorted image first (below);
  --save-json <folder> also writes every frame in the form of the data package.

Camera of a patient: K = the K of the dataset camera file x 1920 / its image width; dist = k1 k2 p1 p2 k3 of that file.
- Zones: cv2.remap with the maps of cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_32FC1), nearest
  neighbour, outside = 255. mask.png = 255 where the undistorted zone is <= 5, else 0. The band outside the frame is dropped;
  K and the image size do not change.
- Lines: with --export, each band file (<frame>_sil_R, _sil_L, _lig, _rim_R, _rim_L) > 127 becomes polylines with to_polylines
  of build_raw_input.py, on the distorted image. Every point is then mapped with cv2.undistortPoints(P, K, dist, P=K) and rounded
  to 3 decimals. Points that fall outside the frame are kept and counted. The gallbladder layer is left empty.
Output in <out>: <patient>/<frame>_zone.png and <frame>_mask.png (undistorted), lines.json (undistorted points),
lines_distorted.json (the same polylines before undistortion) and report.json (counts per frame).
usage: python python/undistort_zones_lines.py --json data_package/hand --out <folder>
       python python/undistort_zones_lines.py --export <export folder made on the distorted frames> --out <folder> [--save-json <folder>]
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


def unrle(r):
    """Run-length code [value, count, ...] in row order -> 1080 x 1920 uint8 map."""
    if sum(r[1::2]) != W * H:
        sys.exit('run-length code does not cover %d x %d pixels' % (W, H))
    return np.repeat(np.asarray(r[0::2], np.uint8), np.asarray(r[1::2], np.int64)).reshape(H, W)


def rle(a):
    f = a.ravel()
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    return np.stack([f[start].astype(np.int64), np.diff(np.r_[start, f.size])], 1).ravel().tolist()


def inside(u):
    return (u[:, 0] >= -0.5) & (u[:, 0] < W - 0.5) & (u[:, 1] >= -0.5) & (u[:, 1] < H - 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', help='folder with <patient>__<frame>.json (the 2D files of the data package)')
    ap.add_argument('--export', help='output of models/export_zones_lines.py made on the distorted frames')
    ap.add_argument('--save-json', help='with --export: also write <patient>__<frame>.json of every frame into this folder')
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    if bool(a.json) == bool(a.export) or (a.save_json and not a.export):
        sys.exit('give --json or --export (--save-json only with --export)')
    for d in (a.out, a.save_json):
        if d and os.path.exists(d):
            sys.exit('exists: ' + d)
    if a.save_json:
        os.makedirs(a.save_json)
    cams = {}
    for pt in PATIENTS:
        K, dist = camera('%s/Dataset_v1p0/Dataset/Patient%s/Lap Images/CameraParameters' % (S['dataset_dir'], pt[-1]))
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
        cams[pt] = (K, dist, m1, m2)
        os.makedirs('%s/%s' % (a.out, pt))
    head = {'format': 'echoliver-rgb-lines', 'version': 4, 'layers': DESCRIPTION,
            'source': ('zones and lines of %s on the distorted frames, python/undistort_zones_lines.py' %
                       ('the 2D files <patient>__<frame>.json' if a.json else 'models/export_zones_lines.py'))}
    doc_d = dict(head, coords='distorted image pixels (x right, y down), 1920x1080', frames={})
    doc_u = dict(head, coords='undistorted image pixels (x right, y down), 1920x1080; K of the camera file x 1920 / width',
                 frames={})
    report = {}
    for key in frames():
        pt, f6 = key.split('/')
        K, dist, m1, m2 = cams[pt]
        if a.json:
            d = json.load(open('%s/%s__%s.json' % (a.json, pt, f6), encoding='utf-8'))
            zone = unrle(d['zone_rle'])
        else:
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
            if a.json:
                st = (d.get('lines') or {}).get(name) or {'absent': True, 'lines': []}
                lines = [[[float(q[0]), float(q[1])] for q in line] for line in st.get('lines', []) if len(line) >= 2]
                absent = bool(st.get('absent', len(lines) == 0))
            else:
                p = '%s/%s/%s_%s.png' % (a.export, pt, f6, name)
                lines = to_polylines(read_gray(p) > 127) if os.path.exists(p) else []
                absent = len(lines) == 0
            und = [undistort_points(line, K, dist).round(3).tolist() for line in lines]
            out_pts += sum(int((~inside(np.array(u))).sum()) for u in und)
            dl[name] = {'absent': absent, 'lines': lines}
            ul[name] = {'absent': absent, 'lines': und}
        if a.save_json:
            pkg = {'geometry': 'official distorted image 1920x1080 (patient 3: the 3840x2160 image halved with cv2.INTER_AREA)',
                   'source': 'models/export_zones_lines.py; lines traced by python/undistort_zones_lines.py',
                   'zone_rle': rle(zone), 'mask_rle': rle((zone <= 5).astype(np.uint8)), 'lines': dl}
            with open('%s/%s__%s.json' % (a.save_json, pt, f6), 'w', encoding='utf-8', newline='\n') as fh:
                json.dump(pkg, fh, separators=(',', ':'))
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
