"""Writes the frame list for models/export_zones_lines.py: <work>/export/frames.csv (case, frame, image).

The images are the official distorted frames of the dataset (Dataset_v1p0/Dataset/Patient<N>/Lap Images/<name>.png). Patient 3
(3840 x 2160) is first halved to 1920 x 1080 with cv2.resize(..., cv2.INTER_AREA), written as
<work>/export/inputs/echoPt3/<frame>_rgb_halved.png (the same image the depth model reads, python/depth_export.py).
The output of the models is then undistorted by python/undistort_zones_lines.py.
usage: python python/export_frames.py
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import REPO, Work, frames, load_settings

W0, H0 = 1920, 1080


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W = Work(S['work_root'])
    names = json.load(open(os.path.join(REPO, 'configs', 'frames.json'), encoding='utf-8'))['patients']
    out = W.abs('export/frames.csv')
    if os.path.exists(out):
        sys.exit('exists: ' + out)
    rows = ['case,frame,image']
    for key in frames():
        pt, f6 = key.split('/')
        img = '%s/Dataset_v1p0/Dataset/Patient%s/Lap Images/%s.png' % (S['dataset_dir'], pt[-1], names[pt][int(f6)])
        bgr = cv2.imread(img, cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit('missing: ' + img)
        if pt == 'echoPt3':
            if bgr.shape[:2] != (2 * H0, 2 * W0):
                sys.exit('not 3840 x 2160: ' + img)
            half = cv2.resize(bgr, (W0, H0), interpolation=cv2.INTER_AREA)
            img = W.abs('export/inputs/%s/%s_rgb_halved.png' % (pt, f6))
            os.makedirs(os.path.dirname(img), exist_ok=True)
            if os.path.exists(img):
                sys.exit('exists: ' + img)
            if not cv2.imwrite(img, half) or not np.array_equal(cv2.imread(img, cv2.IMREAD_COLOR), half):
                sys.exit('cannot write ' + img)
        elif bgr.shape[:2] != (H0, W0):
            sys.exit('not 1920 x 1080: ' + img)
        rows.append('%s,%s,%s' % (pt, f6, img))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(rows) + '\n')
    print('%d frames -> %s' % (len(rows) - 1, out))


if __name__ == '__main__':
    main()
