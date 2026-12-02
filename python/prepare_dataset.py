"""Frames, intrinsics and models of the paper from the official DatasetEchoLiver download.

Frames (configs/frames.json): rgb.png = the laparoscopic image Lap Images/<name>.png undistorted with the camera parameters of the
dataset (Lap Images/CameraParameters: cv2.initUndistortRectifyMap with the same matrix as new matrix, bilinear remap); K.txt =
'fx fy cx cy W H'. The paper's files were made with OpenCV 4.13.0 for patients 1-3 and, when patient 4 was re-undistorted, with
OpenCV 5.0.0: run the script once per OpenCV version (--patients); other versions
change a few pixels of the remap. Patient 3 is 3840 x 2160 in the dataset; its image is halved to 1920 x 1080 with
cv2.resize(..., interpolation=cv2.INTER_AREA), as for the model inputs (python/export_frames.py), and undistorted with fx, fy, cx,
cy scaled by 0.5 and the distortion coefficients of the file as they are. (The paper's patient-3 rgb.png came from halved copies
made with a tool that was not recorded. The registration reads rgb.png only for overlay images and for two silhouette options
that the paper's rows do not use, the view border (--sil3d-fov) and the mask outline as input, so the results do not change.)
Models: the dataset's Liver.stl and Tumour.stl become OBJ files (vertices merged when equal at 6 decimals, no coordinate change):
<work>/models/<patient>/Liver.obj and <work>/tumor/<patient>/tumor.obj. The registration model is the liver reduced to 20,000
triangles; patient 2 has fewer triangles and its OBJ is only re-written by Open3D. Open3D's quadric decimation gives other vertices
on other platforms and the 3D annotation belongs to the paper's vertices, so the reduced meshes of patients 1, 3 and 4 are rebuilt
byte for byte from the official Liver.stl and the rebuild files of the data package (python/rebuild_meshes.py,
--meshes <folder>/<patient>/rebuild.json); the 3D annotation labels.json of every patient comes from the data package as well.
Output: <work>/inputs/<set>/DatasetEchoLiver/<patient>/{<frame>/rgb.png, <frame>/K.txt, model/liver.obj, model/labels.json,
frame_stems.txt}, <work>/stems/<patient>/frame_stems.txt, <work>/tumor/<patient>/tumor.obj, <work>/models/<patient>/.
usage: python python/prepare_dataset.py --meshes data_package/meshes --patients echoPt1 echoPt2 echoPt3   (OpenCV 4.13.0, open3d 0.19.0)
       python python/prepare_dataset.py --meshes data_package/meshes --patients echoPt4                     (OpenCV 5.0.0)
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, REPO, Work, load_settings
from rebuild_meshes import rebuild


def camera(path, scale=1.0):
    t = open(path, encoding='utf-8').read()
    v = {k: float(re.search(r'<%s>([^<]+)</%s>' % (k, k), t).group(1)) for k in ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'p1', 'p2')}
    K = np.array([[v['fx'] * scale, 0, v['cx'] * scale], [0, v['fy'] * scale, v['cy'] * scale], [0, 0, 1]], float)
    return K, np.array([v['k1'], v['k2'], v['p1'], v['p2'], v['k3']], float)


def stl_to_obj(stl, obj):
    """Binary STL -> OBJ: corners merged when their coordinates are equal at 6 decimals, in the order of first appearance."""
    with open(stl, 'rb') as f:
        f.read(80)
        n = struct.unpack('<I', f.read(4))[0]
        corners = []
        for _ in range(n):
            d = struct.unpack('<12fH', f.read(50))
            corners += [d[3:6], d[6:9], d[9:12]]
    index, order, faces = {}, [], []
    for c in corners:
        key = tuple('{:.6f}'.format(x) for x in c)
        if key not in index:
            index[key] = len(order)
            order.append(c)
        faces.append(index[key] + 1)
    os.makedirs(os.path.dirname(obj), exist_ok=True)
    with open(obj, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('# Converted from STL by stl_to_obj.py (no coordinate change)\n# Vertices: %d  Faces: %d\n' % (len(order), n))
        fh.writelines('v %.6f %.6f %.6f\n' % tuple(c) for c in order)
        fh.writelines('f %d %d %d\n' % tuple(faces[3 * i:3 * i + 3]) for i in range(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--meshes', required=True, help='folder with <patient>/rebuild.json (patients 1, 3, 4) and <patient>/labels.json')
    ap.add_argument('--set', default='frames', help='name of the input set that gets the frames and models')
    ap.add_argument('--patients', nargs='+', default=PATIENTS)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, ds = Work(S['work_root']), S['dataset_dir'] + '/Dataset_v1p0/Dataset'
    names = json.load(open(os.path.join(REPO, 'configs', 'frames.json'), encoding='utf-8'))['patients']
    out = W.abs(W.ds(a.set))
    for pt in a.patients:
        if os.path.exists('%s/%s' % (out, pt)):
            sys.exit('exists: %s/%s' % (out, pt))
    for pt in a.patients:
        N = int(pt[-1]); pdir = '%s/Patient%d' % (ds, N)
        K, dist = camera(pdir + '/Lap Images/CameraParameters', 0.5 if N == 3 else 1.0)
        mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), cv2.CV_32FC1)
        kline = '%.6f %.6f %.6f %.6f %d %d' % (K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1920, 1080)
        for i, name in enumerate(names[pt]):
            src = '%s/Lap Images/%s.png' % (pdir, name)
            raw = cv2.imread(src)
            if raw is not None and N == 3 and raw.shape[:2] == (2160, 3840):
                raw = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_AREA)
            if raw is None or raw.shape[:2] != (1080, 1920):
                sys.exit('missing or not 1920 x 1080: ' + src)
            fd = '%s/%s/%06d' % (out, pt, i)
            os.makedirs(fd)
            if not cv2.imwrite(fd + '/rgb.png', cv2.remap(raw, mx, my, cv2.INTER_LINEAR)):
                sys.exit('cannot write ' + fd)
            with open(fd + '/K.txt', 'w', encoding='utf-8', newline='\n') as fh:
                fh.write(kline + '\n')
        with open('%s/%s/frame_stems.txt' % (out, pt), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(''.join('%06d\n' % i for i in range(len(names[pt]))))
        os.makedirs(os.path.dirname(W.abs(W.stems(pt))), exist_ok=True)
        with open(W.abs(W.stems(pt)), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(''.join('%06d %s\n' % (i, s) for i, s in enumerate(names[pt])))
        md = W.abs('models/' + pt)
        stl_to_obj(pdir + '/Preoperative Model/Liver.stl', md + '/Liver.obj')
        stl_to_obj(pdir + '/Preoperative Model/Tumour.stl', W.abs(W.tumor(pt)))
        os.makedirs('%s/%s/model' % (out, pt))
        spec = '%s/%s/rebuild.json' % (a.meshes, pt)
        if os.path.exists(spec):
            with open('%s/%s/model/liver.obj' % (out, pt), 'wb') as fh:
                fh.write(rebuild(pdir + '/Preoperative Model/Liver.stl', json.load(open(spec, encoding='utf-8'))))
        else:
            import open3d as o3d
            mesh = o3d.io.read_triangle_mesh(md + '/Liver.obj')
            if len(mesh.triangles) > 20000:
                sys.exit('%s: the reduced mesh of the paper is rebuilt from the data package (%s)' % (pt, spec))
            reduced = md + '/Liver_decimated.obj'
            o3d.io.write_triangle_mesh(reduced, mesh, write_ascii=False)
            shutil.copyfile(reduced, '%s/%s/model/liver.obj' % (out, pt))
        shutil.copyfile('%s/%s/labels.json' % (a.meshes, pt), '%s/%s/model/labels.json' % (out, pt))
        print('%s: %d frames, models -> %s' % (pt, len(names[pt]), out), flush=True)


if __name__ == '__main__':
    main()
