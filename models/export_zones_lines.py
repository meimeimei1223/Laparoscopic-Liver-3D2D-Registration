"""Predict zone and line maps for laparoscopic frames.

Input: a CSV file with the columns case, frame, image (path to an RGB image).
Output, per frame in <out>/<case>/, 8-bit PNG files at the input resolution:
  <frame>_zone.png    0 ventral right, 1 ventral left, 2 dorsal right, 3 dorsal central,
                      4 dorsal left, 255 background
  <frame>_mask.png    255 where the zone map is not background
  <frame>_ridge.png, <frame>_sil.png, <frame>_lig.png
                      255 where the line probability is above 0.5
  <frame>_rim_R.png, <frame>_rim_L.png, <frame>_sil_R.png, <frame>_sil_L.png
                      the ridge and the silhouette split into right and left: each pixel takes the side
                      of the zone at that pixel, or of the nearest zone pixel when it is background
                      (right = ventral right, dorsal right, dorsal central); not written when
                      the zone map is empty
plus manifest.json and SHA256SUMS.txt.

    python export_zones_lines.py --zone-weights zone.pt --line-weights line.pt --frames frames.csv --out out
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from zoneline.common import read_rgb
from zoneline.models import LINE_LABELS, build_line_model, build_zone_model, load_weights
from zoneline.transforms import INPUT_SIZE, line_eval_aug, normalize

THRESHOLD = 0.5
TO_EXPORT = np.array([255, 0, 2, 3, 1, 4], np.uint8)  # model classes 0 bg, 1 vR, 2 dR, 3 dC, 4 vL, 5 dL
RIGHT, LEFT = (1, 2, 3), (4, 5)
RIM_R, RIM_L = 6, 7


class Geometry:
    """The 512 x 896 letterbox of an image size and its inverse."""

    def __init__(self, height: int, width: int):
        self.size = (height, width)
        self.aug = A.Compose(line_eval_aug(*INPUT_SIZE))
        inside = self.aug(image=np.zeros((height, width, 3), np.uint8), mask=np.ones((height, width), np.uint8))["mask"] == 1
        ys, xs = np.where(inside)
        self.t, self.l, self.b, self.r = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
        assert inside[self.t:self.b, self.l:self.r].all() and inside.sum() == (self.b - self.t) * (self.r - self.l)
        self.inside = inside

    def input(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(normalize(self.aug(image=rgb)["image"])).float()

    def back(self, a: np.ndarray) -> np.ndarray:
        """512 x 896 uint8 -> input size, nearest."""
        h, w = self.size
        return np.array(Image.fromarray(a[self.t:self.b, self.l:self.r]).resize((w, h), Image.NEAREST))


def split_sides(zone: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, bool]:
    """Line pixels -> RIM_R / RIM_L by the class of the nearest non-background zone pixel."""
    out = np.zeros(zone.shape, np.uint8)
    fg = zone > 0
    if not fg.any():
        return out, False
    _, (iy, ix) = ndimage.distance_transform_edt(~fg, return_indices=True)
    near = zone[iy, ix]
    out[line & np.isin(near, RIGHT)] = RIM_R
    out[line & np.isin(near, LEFT)] = RIM_L
    return out, True


@torch.no_grad()
def predict(zone_model, line_model, geo: Geometry, rgb: np.ndarray, device) -> dict:
    x = geo.input(rgb)[None].to(device)
    zone = zone_model(x).float().argmax(1)[0].cpu().numpy().astype(np.uint8)
    zone[~geo.inside] = 0
    prob = torch.sigmoid(line_model(x).float())[0].cpu().numpy()
    line = {n: (prob[i] > THRESHOLD) & geo.inside for i, n in enumerate(LINE_LABELS)}
    rim, has_zone = split_sides(zone, line["ridge"])
    sil, _ = split_sides(zone, line["silhouette"])
    b = lambda m: geo.back((m * 255).astype(np.uint8))
    out = {"zone": geo.back(TO_EXPORT[zone]), "mask": b(zone > 0), "ridge": b(line["ridge"]),
           "sil": b(line["silhouette"]), "lig": b(line["ligament"])}
    if has_zone:
        out.update(rim_R=b(rim == RIM_R), rim_L=b(rim == RIM_L), sil_R=b(sil == RIM_R), sil_L=b(sil == RIM_L))
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone-weights", required=True, type=Path)
    ap.add_argument("--line-weights", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path, help="CSV with the columns case, frame, image")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    torch.set_grad_enabled(False)
    device = torch.device(a.device)
    zone_model, line_model = build_zone_model(), build_line_model()
    load_weights(zone_model, a.zone_weights, device)
    st = load_weights(line_model, a.line_weights, device)
    if list(st.get("labels", LINE_LABELS)) != list(LINE_LABELS):
        raise SystemExit(f"line weights have labels {st.get('labels')}, expected {list(LINE_LABELS)}")
    with open(a.frames, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    a.out.mkdir(parents=True)
    geos, frames = {}, {}
    for r in rows:
        p = Path(r["image"])
        rgb = read_rgb(p)
        geo = geos.setdefault(rgb.shape[:2], Geometry(*rgb.shape[:2]))
        res = predict(zone_model, line_model, geo, rgb, device)
        d = a.out / r["case"]
        d.mkdir(exist_ok=True)
        for k, v in res.items():
            Image.fromarray(v, "L").save(d / f"{r['frame']}_{k}.png")
        frames[f"{r['case']}/{r['frame']}"] = {
            "image_sha256": sha256(p), "zone_empty": "rim_R" not in res,
            **{f"{k}_px": int((v > 0).sum()) for k, v in res.items() if k != "zone"}}
        print(f"{r['case']}/{r['frame']}", "zone empty" if "rim_R" not in res else "ok", flush=True)
    man = {"zone_weights_sha256": sha256(a.zone_weights), "line_weights_sha256": sha256(a.line_weights),
           "threshold": THRESHOLD, "device": a.device, "torch": torch.__version__, "frames": frames}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    files = sorted(q for q in a.out.rglob("*") if q.is_file())
    (a.out / "SHA256SUMS.txt").write_text("".join(f"{sha256(q)}  {q.relative_to(a.out).as_posix()}\n" for q in files),
                                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
