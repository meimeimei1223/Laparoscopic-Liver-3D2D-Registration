"""Train the line model on the official L3D-2K lines.

Three sigmoid channels (silhouette, ligament, ridge; "rigde" in the label files is read as ridge).
The target of each line is its polyline drawn open as a 13 px band in the 512 x 896 frame.
DINOv3 ViT-S/16 (last 8 blocks trained) + pyramid decoder, 50 epochs, batch 4, AdamW (lr 3e-4,
encoder 3e-5, weight decay 1e-4), cosine schedule, BCE with pos_weight 50, gradient clipping 1.0,
mixed precision on CUDA. The weights after the last epoch are used; the validation scores
(R@10, P@10 against a 5 px band) are only logged.

    python train_line.py --l3d /path/to/L3D-2K --out runs/line_s0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from zoneline.common import image_path, read_rgb, seed_worker, set_seed
from zoneline.models import LINE_LABELS, build_line_model
from zoneline.transforms import INPUT_SIZE, line_eval_aug, line_train_aug, normalize

ALIASES = {"rigde": "ridge"}
BAND, GT_BAND = 13, 5
TAU, THR = 10, 0.5
POS_WEIGHT = 50.0
EPOCHS, BATCH, WORKERS, LR, WEIGHT_DECAY, GRAD_CLIP = 50, 4, 8, 3e-4, 1e-4, 1.0


def list_frames(l3d: Path, split: str) -> list[dict]:
    return [{"stem": p.stem, "split": split} for p in sorted((l3d / split / "labels").glob("*.json"))]


def line_bands(label_json: Path, hw: tuple[int, int], band_px: int) -> np.ndarray:
    """[H, W, 3] float {0, 1}: the polylines drawn open, band_px wide in the 512 x 896 frame."""
    h, w = hw
    th = max(int(round(band_px * w / INPUT_SIZE[1])), 1)
    out = np.zeros((len(LINE_LABELS), h, w), np.uint8)
    d = json.loads(label_json.read_text(encoding="utf-8"))
    for s in d.get("shapes", []):
        lab = (s.get("label") or "").lower()
        lab = ALIASES.get(lab, lab)
        if lab not in LINE_LABELS or len(s.get("points") or []) < 2:
            continue
        pts = np.rint(np.asarray(s["points"], float)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out[LINE_LABELS.index(lab)], [pts], isClosed=False, color=1, thickness=th, lineType=cv2.LINE_8)
    return out.transpose(1, 2, 0).astype(np.float32)


class LineSet(Dataset):
    def __init__(self, l3d: Path, frames: list[dict], train: bool, seed: int | None = None, band_px: int = BAND):
        self.l3d, self.frames, self.band_px = Path(l3d), list(frames), band_px
        h, w = INPUT_SIZE
        self.aug = A.Compose(line_train_aug(h, w) if train else line_eval_aug(h, w),
                             additional_targets={"lines": "mask"}, seed=seed)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict:
        e = self.frames[i]
        rgb = read_rgb(image_path(self.l3d, e["split"], e["stem"]))
        lines = line_bands(self.l3d / e["split"] / "labels" / f"{e['stem']}.json", rgb.shape[:2], self.band_px)
        out = self.aug(image=rgb, lines=lines)
        y = (out["lines"] > 0.5).astype(np.float32).transpose(2, 0, 1)
        return {"image": torch.from_numpy(normalize(out["image"])).float(),
                "lines": torch.from_numpy(np.ascontiguousarray(y)).float(), "stem": e["stem"]}


class EvalSet(Dataset):
    """The training band (IoU) and the 5 px band (R@10, P@10) of the same frame."""

    def __init__(self, l3d: Path, frames: list[dict]):
        self.a = LineSet(l3d, frames, train=False, band_px=BAND)
        self.b = LineSet(l3d, frames, train=False, band_px=GT_BAND)

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, i: int) -> dict:
        x, y = self.a[i], self.b[i]
        return {"image": x["image"], "lines": x["lines"], "gt5": y["lines"], "stem": x["stem"]}


def line_iou(prob: np.ndarray, gt: np.ndarray, thr: float = THR):
    p, g = prob > thr, gt > 0.5
    if not g.any():
        return None
    return int((p & g).sum()) / max(int((p | g).sum()), 1)


def pr_at_tau(prob: np.ndarray, gt: np.ndarray, thr: float = THR):
    """Recall and precision of the skeletons within TAU px; None when the frame has no line."""
    g = gt > 0.5
    if not g.any():
        return None
    g_sk, p_sk = skeletonize(g), skeletonize(prob > thr)
    if not p_sk.any():
        return {"R": 0.0, "P": 0.0}
    d_g = ndimage.distance_transform_edt(~g_sk)[p_sk]
    d_p = ndimage.distance_transform_edt(~p_sk)[g_sk]
    return {"R": float((d_p <= TAU).mean()), "P": float((d_g <= TAU).mean())}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    acc = {l: {"iou": [], "R": [], "P": []} for l in LINE_LABELS}
    for b in loader:
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            pr = torch.sigmoid(model(b["image"].to(device, non_blocking=True)).float()).cpu().numpy()
        gt, g5 = b["lines"].numpy(), b["gt5"].numpy()
        for i in range(len(pr)):
            for c, l in enumerate(LINE_LABELS):
                v = line_iou(pr[i, c], gt[i, c])
                if v is not None:
                    acc[l]["iou"].append(v)
                r = pr_at_tau(pr[i, c], g5[i, c])
                if r is not None:
                    acc[l]["R"].append(r["R"])
                    acc[l]["P"].append(r["P"])
    m = lambda a: float(np.mean(a)) if a else float("nan")
    out = {}
    for l in LINE_LABELS:
        r, p = m(acc[l]["R"]), m(acc[l]["P"])
        out.update({f"R10_{l}": r, f"P10_{l}": p, f"F1_{l}": 2 * p * r / (p + r) if (p + r) > 0 else 0.0,
                    f"iou_{l}": m(acc[l]["iou"])})
    for k in ("R10", "P10", "F1", "iou"):
        out[f"{k}_mean"] = float(np.nanmean([out[f"{k}_{l}"] for l in LINE_LABELS]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l3d", required=True, type=Path, help="L3D-2K root with train/val/test")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    set_seed(args.seed)
    frames = {k: list_frames(args.l3d, k) for k in ("train", "val")}
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(LineSet(args.l3d, frames["train"], train=True, seed=args.seed), batch_size=BATCH,
                              shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0, generator=gen, worker_init_fn=seed_worker)
    val_loader = DataLoader(EvalSet(args.l3d, frames["val"]), batch_size=BATCH, shuffle=False,
                            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)

    model = build_line_model().to(device)
    config = {"seed": args.seed, "epochs": args.epochs, "batch": BATCH, "lr": LR, "lr_encoder": LR / 10,
              "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "pos_weight": POS_WEIGHT, "band_px": BAND,
              "labels": list(LINE_LABELS), "n_frames": {k: len(v) for k, v in frames.items()}, "device": str(device)}
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    enc = model.encoder.trainable_parameters()
    enc_ids = {id(p) for p in enc}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": head, "lr": LR}, {"params": enc, "lr": LR / 10}], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp = device.type == "cuda"
    scaler = GradScaler(enabled=amp)
    pw = torch.tensor(POS_WEIGHT, device=device)

    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        losses, t0 = [], time.time()
        for step, b in enumerate(train_loader):
            y = b["lines"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(b["image"].to(device, non_blocking=True)), y,
                                                          pos_weight=pw)
            if not torch.isfinite(loss):
                raise SystemExit(f"epoch {ep} step {step}: loss {float(loss)}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        sched.step()
        val = evaluate(model, val_loader, device)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "lr": [g["lr"] for g in opt.param_groups], **val,
                        "time_s": time.time() - t0})
        (args.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {ep}/{args.epochs} loss {np.mean(losses):.4f} val F1 {val['F1_mean']:.4f}", flush=True)
    torch.save({"epoch": args.epochs, "model": model.state_dict(), "labels": list(LINE_LABELS), "val": history[-1]},
               args.out / "last.pt")


if __name__ == "__main__":
    main()
