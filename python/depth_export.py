"""Monocular metric depth of every frame with Depth Anything 3 (depth-anything/DA3METRIC-LARGE), original weights or with LoRA weights.

The depth is predicted on the official distorted image and then undistorted, with the code of models/predict_depth_lora.py:
1. Model input: Dataset_v1p0/Dataset/Patient<N>/Lap Images/<name>.png of every frame of configs/frames.json. Patient 3 (3840 x 2160) is
   first halved to 1920 x 1080 with cv2.resize(..., cv2.INTER_AREA) (written as <work>/depth/distorted/<tag>/inputs/echoPt3/<frame>_rgb_halved.png).
2. Depth: the longer side resized to 504 px (each side rounded to the nearest multiple of 14), ImageNet normalisation, the backbone
   (with the LoRA weights if --lora is given) and the original depth head, float32; the depth map is resized back to 1920 x 1080
   (bilinear) and clamped to >= 1e-6 -> <work>/depth/distorted/<tag>/<patient>/<frame>/depth_metric.bin.
3. Undistortion: K = the K of Lap Images/CameraParameters x 1920 / its width, dist = k1 k2 p1 p2 k3,
   cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_32FC1), cv2.remap(..., cv2.INTER_NEAREST, BORDER_CONSTANT 0)
   -> <work>/depth/export/<tag>/<patient>/<frame>/depth_metric.bin (0 = no depth). The registration reads these files.
Depth files: 'DEPT', width, height, 0 as four little-endian uint32, then width x height float32. <work>/depth/export/<tag>/manifest.json.
Then every input set gets a byte copy (<work>/depth/<input>/<tag>/..., checked by md5), because p2reg writes a depth-mesh cache next
to the depth files it reads.
The paper: --tag raw_metric (original weights) and --tag p2v5_s0 --lora ft_p2v5_s0_fold0_lora.pt (models/finetune_depth_lora.py).
Needs: torch, torchvision, opencv-python, numpy, pillow and the depth_anything_3 package (environment A of models/requirements.txt);
the weights are downloaded from Hugging Face on first use (pinned to the commit of the paper, see --revision).
usage: python python/depth_export.py --export --tag raw_metric --copy-to hand raw auto
       python python/depth_export.py --export --tag p2v5_s0 --lora <lora.pt> --copy-to hand raw auto
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import REPO, Work, frames, load_settings, md5


def export(W, dataset, tag, lora, revision):
    import cv2
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(REPO, 'models'))
    from finetune_depth_lora import LORA_ALPHA, LORA_RANK, MODEL_ID, RES, REVISION, backbone_feats, head_depth, inject_lora, preprocess
    from predict_depth_lora import camera, model_inputs, write_dept
    from depth_anything_3.api import DepthAnything3
    out, dis = W.abs(W.depth_export(tag)), W.abs('depth/distorted/' + tag)
    for d in (out, dis):
        if os.path.exists(d):
            sys.exit('exists: ' + d)
    jobs = model_inputs(dataset, dis)   # (patient, frame, the image the model reads, md5 of its RGB pixels); patient 3 halved here
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rev = revision or REVISION
    m = DepthAnything3.from_pretrained(MODEL_ID, revision=rev).to(dev).eval()
    n_lora = 0
    if lora:
        inject_lora(m.model.backbone, r=LORA_RANK, alpha=LORA_ALPHA, dev=dev)
        sd = torch.load(lora, map_location=dev, weights_only=True)
        miss = m.model.backbone.load_state_dict(sd, strict=False)
        if miss.unexpected_keys or [k for k in miss.missing_keys if 'lora' in k] or not sd:
            sys.exit('the LoRA file does not match the backbone: ' + lora)
        n_lora = len(sd)
        m.eval()
    maps, rows = {}, []
    for pt, f6, img, px in jobs:
        x = preprocess(img, RES).to(dev)[None, None]
        h_, w_ = x.shape[-2], x.shape[-1]
        with torch.no_grad():
            z = head_depth(m.model.head, backbone_feats(m, x), h_, w_)[0, 0].float().cpu().numpy()
        h, w = cv2.imread(img, 0).shape
        zd = np.ascontiguousarray(np.maximum(cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR), 1e-6), np.float32)
        pd = '%s/%s/%s/depth_metric.bin' % (dis, pt, f6)
        write_dept(pd, zd)
        k = int(pt[-1])
        if k not in maps:
            K, dist = camera(dataset, k)
            maps[k] = cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), cv2.CV_32FC1)
        zu = cv2.remap(zd, maps[k][0], maps[k][1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        pu = '%s/%s/%s/depth_metric.bin' % (out, pt, f6)
        write_dept(pu, zu)
        rows.append({'frame': '%s/%s' % (pt, f6), 'input_px_md5': px, 'distorted_md5': md5(pd), 'depth_md5': md5(pu)})
        print(rows[-1]['frame'], rows[-1]['depth_md5'], flush=True)
    if sorted(r['frame'] for r in rows) != sorted(frames()):
        sys.exit('the frames of configs/frames.json differ from the frame groups')
    info = {'model': MODEL_ID, 'revision': rev, 'lora': os.path.basename(lora) if lora else None, 'lora_md5': md5(lora) if lora else None,
            'lora_tensors': n_lora, 'head': 'original', 'device': str(dev), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'cv2': cv2.__version__,
            'steps': 'distorted input (patient 3 halved, INTER_AREA); longer side %d px, multiples of 14, ImageNet normalisation; bilinear to '
                     '1920 x 1080, >= 1e-6; undistortion INTER_NEAREST, border 0' % RES,
            'frames': rows}
    with open(out + '/manifest.json', 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(info, fh, indent=1)
    print('%d depth files -> %s' % (len(rows), out))


def copy_to(W, tag, inp):
    src, dst = W.abs(W.depth_export(tag)), W.abs(W.depth(inp, tag))
    if os.path.exists(dst):
        sys.exit('exists: ' + dst)
    lines = []
    for key in frames():
        a, b = '%s/%s/depth_metric.bin' % (src, key), '%s/%s/depth_metric.bin' % (dst, key)
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b)
        if md5(a) != md5(b):
            sys.exit('copy differs: ' + b)
        lines.append('%s  %s/%s/depth_metric.bin' % (md5(b), tag, key))
    with open(os.path.dirname(dst) + '/MD5SUMS.txt', 'a', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('%s: %d depth files copied -> %s' % (inp, len(lines), dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', action='store_true', help='predict the depth of every frame (on the GPU if there is one)')
    ap.add_argument('--tag', default='raw_metric')
    ap.add_argument('--lora', help='LoRA weights of models/finetune_depth_lora.py (without it: the original weights)')
    ap.add_argument('--copy-to', nargs='*', default=[], help='input sets that get a byte copy of the depth files')
    ap.add_argument('--revision', default=None, help='Hugging Face commit of the weights (default: the commit of the paper)')
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W = Work(S['work_root'])
    if a.export:
        export(W, S['dataset_dir'], a.tag, a.lora, a.revision)
    for inp in a.copy_to:
        copy_to(W, a.tag, inp)


if __name__ == '__main__':
    main()
