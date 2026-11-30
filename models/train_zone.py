"""Train the zone model: background + 5 surface zones (1 ventral right, 2 dorsal right,
3 dorsal central, 4 ventral left, 5 dorsal left) on L3D-2K images.

Labels: one PNG per frame, <labels>/<split>/<stem>.png, values 0-6. The caudate (6), the letterbox
padding and pixels moved in from outside the image are ignored by the loss and the scores.
DINOv3 ViT-S/16 (last 8 blocks trained) + pyramid decoder, 50 epochs, batch 4, AdamW (lr 3e-4,
encoder 3e-5, weight decay 1e-4), cosine schedule, 0.5 CE + 0.5 soft Dice, gradient clipping 1.0,
mixed precision on CUDA. best.pt is the epoch with the highest validation macro IoU (zones 1-5,
image mean, then patient mean); last.pt is the last epoch.

    python train_zone.py --l3d /path/to/L3D-2K --labels /path/to/zone_labels --out runs/zone_s0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from zoneline.common import image_path, list_stems, patient_of, read_rgb, seed_worker, set_seed
from zoneline.models import NUM_ZONE_CLASSES, build_zone_model
from zoneline.transforms import IGNORE, INPUT_SIZE, normalize, zone_eval_aug, zone_train_aug

ZONES = (1, 2, 3, 4, 5)
CAUDATE = 6
EPOCHS, BATCH, WORKERS, LR, ENC_LR, WEIGHT_DECAY, GRAD_CLIP = 50, 4, 2, 3e-4, 3e-5, 1e-4, 1.0


def read_label(p: Path) -> np.ndarray:
    a = np.array(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.int64)


class ZoneSet(Dataset):
    def __init__(self, l3d: Path, labels: Path, split: str, stems: list[str], train: bool, seed: int | None = None):
        self.l3d, self.labels, self.split, self.stems = Path(l3d), Path(labels), split, list(stems)
        h, w = INPUT_SIZE
        self.aug = A.Compose(zone_train_aug(h, w) if train else zone_eval_aug(h, w), seed=seed)

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, i: int) -> dict:
        stem = self.stems[i]
        rgb = read_rgb(image_path(self.l3d, self.split, stem))
        label = read_label(self.labels / self.split / f"{stem}.png")
        assert label.min() >= 0 and label.max() <= CAUDATE and label.shape == rgb.shape[:2], stem
        label[label == CAUDATE] = IGNORE
        out = self.aug(image=rgb, mask=label)
        return {"image": torch.from_numpy(normalize(out["image"])).float(),
                "mask": torch.from_numpy(np.ascontiguousarray(out["mask"].astype(np.int64))), "stem": stem}


class CEDiceIgnore(nn.Module):
    """0.5 cross-entropy + 0.5 soft Dice over the foreground zones, both without ignored pixels."""

    def __init__(self, num_classes: int = NUM_ZONE_CLASSES, ce_w: float = 0.5, dice_w: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.n, self.ce_w, self.dice_w, self.eps = num_classes, ce_w, dice_w, eps

    def forward(self, logits: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        valid = t != IGNORE
        ce = F.cross_entropy(logits, t, ignore_index=IGNORE)
        probs = F.softmax(logits, dim=1)
        oh = F.one_hot(torch.where(valid, t, torch.zeros_like(t)), self.n).permute(0, 3, 1, 2).to(probs.dtype)
        v = valid.unsqueeze(1).to(probs.dtype)
        p_fg, g_fg = probs[:, 1:] * v, oh[:, 1:] * v
        dims = (0, 2, 3)
        inter = (p_fg * g_fg).sum(dims)
        denom = p_fg.sum(dims) + g_fg.sum(dims)
        dl = 1.0 - ((2 * inter + self.eps) / (denom + self.eps)).mean()
        return self.ce_w * ce + self.dice_w * dl


def image_cms(pred: torch.Tensor, gt: torch.Tensor, n: int = NUM_ZONE_CLASSES) -> torch.Tensor:
    """Per-image confusion matrices [B, n, n] (rows = label), without ignored pixels."""
    b = pred.shape[0]
    valid = gt != IGNORE
    idx = (gt.clamp(0, n - 1) * n + pred.clamp(0, n - 1)).long()
    off = torch.arange(b, device=pred.device).view(b, 1, 1) * (n * n)
    return torch.bincount((idx + off)[valid], minlength=b * n * n).view(b, n, n)


def summarize(cms: np.ndarray, stems: list[str]) -> dict:
    """Zone IoU per image (zones absent from both label and prediction are skipped), mean over the
    zones of an image, mean over the images of a patient, mean over the patients."""
    c = cms.astype(np.float64)
    tp = np.einsum("nii->ni", c)[:, list(ZONES)]
    g, p = c.sum(2)[:, list(ZONES)], c.sum(1)[:, list(ZONES)]
    union = g + p - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    pats = sorted({patient_of(s) for s in stems})
    pid = np.array([pats.index(patient_of(s)) for s in stems])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        img_macro = np.nanmean(iou, axis=1)
        pat_macro = np.array([np.nanmean(img_macro[pid == k]) for k in range(len(pats))])
        zone_iou = np.nanmean(np.stack([np.nanmean(iou[pid == k], axis=0) for k in range(len(pats))]), axis=0)
    return {"val_macro_iou": float(np.nanmean(pat_macro)), "zone_iou": dict(zip(map(str, ZONES), zone_iou.tolist())),
            "n_images": len(stems), "n_patients": len(pats)}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    cms, stems = [], []
    for b in loader:
        img, msk = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(img)
        cms.append(image_cms(logits.argmax(1), msk).cpu())
        stems += list(b["stem"])
    return summarize(torch.cat(cms).numpy(), stems)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l3d", required=True, type=Path, help="L3D-2K root with train/val/test")
    ap.add_argument("--labels", required=True, type=Path, help="zone labels, <split>/<stem>.png")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device)
    stems = {k: list_stems(args.l3d, k) for k in ("train", "val")}
    ds_train = ZoneSet(args.l3d, args.labels, "train", stems["train"], train=True, seed=args.seed)
    ds_val = ZoneSet(args.l3d, args.labels, "val", stems["val"], train=False)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0, generator=gen,
                              worker_init_fn=seed_worker)
    val_loader = DataLoader(ds_val, batch_size=BATCH, shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    model = build_zone_model().to(device)
    enc = model.encoder.trainable_parameters()
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    optim = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": enc, "lr": ENC_LR}], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    amp = device.type == "cuda"
    scaler = GradScaler(enabled=amp)
    crit = CEDiceIgnore()
    config = {"seed": args.seed, "epochs": args.epochs, "batch": BATCH, "lr": LR, "lr_encoder": ENC_LR,
              "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "n_frames": {k: len(v) for k, v in stems.items()},
              "device": str(device)}
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    history, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for b in train_loader:
            img, msk = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp):
                loss = crit(model(img), msk)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optim)
            scaler.update()
            losses.append(float(loss.detach()))
        sched.step()
        val = evaluate(model, val_loader, device)
        history.append({"epoch": ep, "lr": [g["lr"] for g in optim.param_groups], "train_loss": float(np.mean(losses)),
                        **val, "time_s": time.time() - t0})
        (args.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {ep}/{args.epochs} loss {np.mean(losses):.4f} val_macro_iou {val['val_macro_iou']:.4f}", flush=True)
        ckpt = {"epoch": ep, "val": val, "model": model.state_dict()}
        if val["val_macro_iou"] > best:
            best = val["val_macro_iou"]
            torch.save(ckpt, args.out / "best.pt")
        if ep == args.epochs:
            torch.save(ckpt, args.out / "last.pt")


if __name__ == "__main__":
    main()
