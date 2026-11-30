"""Depth of the 46 frames of the paper with the fine-tuned depth model (p2v5): Depth Anything 3 (DA3METRIC-LARGE) with the
LoRA weights of finetune_depth_lora.py and the original depth head.

This is the step that made the p2v5 depth of the paper, in three parts:
1. Model input: the official distorted image Dataset_v1p0/Dataset/Patient<N>/Lap Images/<name>.png of every frame of
   configs/frames.json. Patient 3 (3840 x 2160) is first halved to 1920 x 1080 with cv2.resize(..., cv2.INTER_AREA) and
   written as <out>/inputs/echoPt3/<frame>_rgb_halved.png, which is the image the model reads.
2. Depth: the longer side resized to 504 px (each side rounded to the nearest multiple of 14), ImageNet normalisation, the
   backbone with LoRA (rank 8, alpha 16) and the original head, float32, no autocast; the depth map is resized back to
   1920 x 1080 (bilinear) and clamped to >= 1e-6 -> <out>/distorted/<patient>/<frame>/depth_metric.bin.
3. Undistortion of the depth: K = the K of Lap Images/CameraParameters x 1920 / its width, dist = k1 k2 p1 p2 k3,
   cv2.initUndistortRectifyMap(K, dist, None, K, (1920, 1080), CV_32FC1), cv2.remap(..., cv2.INTER_NEAREST,
   BORDER_CONSTANT 0) -> <out>/undistorted/<patient>/<frame>/depth_metric.bin. 0 = no depth (outside the image after the
   undistortion). The registration reads these files.
Depth files: 'DEPT', width, height, 0 as four little-endian uint32, then width x height float32 (as python/depth_export.py).
<out>/manifest.json: model, revision, md5 of the LoRA file, device, versions, and per frame the md5 of the input pixels and
of both depth files.
Needs: torch, torchvision, opencv-python, numpy, pillow and the depth_anything_3 package (environment A, as
finetune_depth_lora.py); the weights of depth-anything/DA3METRIC-LARGE (commit 4010e39f, --revision) are downloaded from
Hugging Face on first use. The LoRA weights are not distributed; they are available from the authors on request.

    python models/predict_depth_lora.py --dataset /path/to/DatasetEchoLiver --lora ft_p2v5_s0_fold0_lora.pt --out out_p2v5_s0
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

import cv2
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # finetune_depth_lora, also under python -I
from finetune_depth_lora import (LORA_ALPHA, LORA_RANK, MODEL_ID, RES, REVISION, backbone_feats, head_depth,  # noqa: E402
                                 inject_lora, preprocess)

REPO = os.path.dirname(HERE)
FRAMES = os.path.join(REPO, "configs", "frames.json")
W, H = 1920, 1080


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def frame_list(dataset):
    """(patient, frame, official image) of the 46 frames, in the order of configs/frames.json."""
    names = json.load(open(FRAMES, encoding="utf-8"))["patients"]
    return [(pt, "%06d" % i, "%s/Dataset_v1p0/Dataset/Patient%d/Lap Images/%s.png" % (dataset, int(pt[-1]), nn))
            for pt in sorted(names) for i, nn in enumerate(names[pt])]


def camera(dataset, k):
    """K scaled to 1920 px width and the distortion coefficients k1 k2 p1 p2 k3 of Lap Images/CameraParameters."""
    s = open("%s/Dataset_v1p0/Dataset/Patient%d/Lap Images/CameraParameters" % (dataset, k), encoding="utf-8").read()
    g = lambda t: float(re.search("<%s>([^<]+)</%s>" % (t, t), s).group(1))
    sc = W / g("width")
    return (np.array([[g("fx") * sc, 0, g("cx") * sc], [0, g("fy") * sc, g("cy") * sc], [0, 0, 1]]),
            np.array([g("k1"), g("k2"), g("p1"), g("p2"), g("k3")]))


def write_dept(path, z):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", 0x44455054, z.shape[1], z.shape[0], 0))
        f.write(np.ascontiguousarray(z, np.float32).tobytes())


def model_inputs(dataset, out):
    """Part 1: the image the model reads for every frame, and the md5 of its RGB pixels."""
    jobs = []
    for pt, f6, src in frame_list(dataset):
        bgr = cv2.imread(src, cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit("missing: " + src)
        if pt == "echoPt3":
            if bgr.shape[:2] != (2 * H, 2 * W):
                sys.exit("not 3840 x 2160: " + src)
            bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
            img = "%s/inputs/%s/%s_rgb_halved.png" % (out, pt, f6)
            os.makedirs(os.path.dirname(img), exist_ok=True)
            cv2.imwrite(img, bgr)
            if not np.array_equal(cv2.imread(img, cv2.IMREAD_COLOR), bgr):
                sys.exit("PNG round trip differs: " + img)
        else:
            img = src
            if bgr.shape[:2] != (H, W):
                sys.exit("not 1920 x 1080: " + src)
        px = hashlib.md5(np.ascontiguousarray(np.asarray(Image.open(img).convert("RGB"))).tobytes()).hexdigest()
        jobs.append((pt, f6, img, px))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="DatasetEchoLiver folder (with Dataset_v1p0)")
    ap.add_argument("--lora", required=True,
                    help="LoRA weights of finetune_depth_lora.py (lora.pt; the paper's: ft_p2v5_s0_fold0_lora.pt)")
    ap.add_argument("--out", required=True, help="output folder (must not exist)")
    ap.add_argument("--revision", default=REVISION,
                    help="Hugging Face commit of the weights (default: the commit of the paper)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists: " + a.out)
    os.makedirs(a.out)
    jobs = model_inputs(a.dataset, a.out)
    print("inputs: %d frames" % len(jobs), flush=True)

    from depth_anything_3.api import DepthAnything3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"revision": a.revision} if a.revision else {}
    m = DepthAnything3.from_pretrained(MODEL_ID, **kw).to(dev).eval()
    inject_lora(m.model.backbone, r=LORA_RANK, alpha=LORA_ALPHA, dev=dev)
    sd = torch.load(a.lora, map_location=dev, weights_only=True)
    miss = m.model.backbone.load_state_dict(sd, strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys
    lora_missing = [k for k in miss.missing_keys if "lora" in k]
    assert not lora_missing, f"LoRA weights missing from {a.lora}: {lora_missing[:5]} ... ({len(lora_missing)})"
    assert len(sd) > 0, "LoRA file is empty"
    print(f"loaded {len(sd)} LoRA tensors, 0 LoRA keys missing", flush=True)
    m.eval()

    maps, rows = {}, []
    for pt, f6, img, px in jobs:
        x = preprocess(img, RES).to(dev)[None, None]; h_, w_ = x.shape[-2], x.shape[-1]
        with torch.no_grad():
            z = head_depth(m.model.head, backbone_feats(m, x), h_, w_)[0, 0].float().cpu().numpy()
        h, w = cv2.imread(img, 0).shape
        zd = np.ascontiguousarray(np.maximum(cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR), 1e-6), np.float32)
        pd = "%s/distorted/%s/%s/depth_metric.bin" % (a.out, pt, f6)
        write_dept(pd, zd)
        k = int(pt[-1])
        if k not in maps:
            K, dist = camera(a.dataset, k)
            maps[k] = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
        zu = cv2.remap(zd, maps[k][0], maps[k][1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        pu = "%s/undistorted/%s/%s/depth_metric.bin" % (a.out, pt, f6)
        write_dept(pu, zu)
        rows.append({"frame": "%s/%s" % (pt, f6), "input_px_md5": px, "distorted_md5": md5(pd), "undistorted_md5": md5(pu)})
        print(rows[-1]["frame"], rows[-1]["undistorted_md5"], flush=True)
    info = {"model": MODEL_ID, "revision": a.revision, "lora": os.path.basename(a.lora), "lora_md5": md5(a.lora),
            "lora_tensors": len(sd), "head": "original", "device": str(dev), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cv2": cv2.__version__,
            "steps": "distorted input (patient 3 halved, INTER_AREA); longer side %d px, multiples of 14, ImageNet "
                     "normalisation; bilinear to 1920 x 1080, >= 1e-6; undistortion INTER_NEAREST, border 0" % RES,
            "frames": rows}
    with open(a.out + "/manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, indent=1)
    print("%d frames -> %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
