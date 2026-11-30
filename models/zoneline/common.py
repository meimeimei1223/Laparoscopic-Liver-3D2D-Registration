"""L3D-2K layout, image reading and worker seeding."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SPLITS = ("train", "val", "test")


def list_stems(l3d: Path, split: str) -> list[str]:
    """Frame names of an official L3D-2K split: <l3d>/<split>/images/<stem>.jpg, sorted."""
    return sorted(p.stem for p in (Path(l3d) / split / "images").iterdir() if p.suffix.lower() in (".jpg", ".png"))


def image_path(l3d: Path, split: str, stem: str) -> Path:
    d = Path(l3d) / split / "images"
    p = d / f"{stem}.jpg"
    return p if p.exists() else d / f"{stem}.png"


def read_rgb(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))


def patient_of(stem: str) -> str:
    return "_".join(stem.split("_")[:2])


def seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker from the loader's generator. albumentations draws from
    a generator held by each Compose, so that one is reseeded too."""
    base = torch.initial_seed() % (2 ** 31)
    random.seed(base)
    np.random.seed(base % (2 ** 32))
    torch.manual_seed(base)
    info = torch.utils.data.get_worker_info()
    aug = getattr(info.dataset, "aug", None) if info else None
    if aug is not None and hasattr(aug, "set_random_seed"):
        aug.set_random_seed(base)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
