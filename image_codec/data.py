import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from .model import TILE_SIZE


def tiny_image_splits(root, classes, seed):
    root = Path(root)
    class_ids = sorted((root / "wnids.txt").read_text().split())
    if not 1 <= classes <= len(class_ids):
        raise ValueError(f"classes must be between 1 and {len(class_ids)}")
    rng = random.Random(seed)
    selected = sorted(rng.sample(class_ids, classes))
    splits = {"train": [], "validation": [], "test": []}
    for class_id in selected:
        paths = sorted((root / "train" / class_id / "images").glob("*.JPEG"))
        if len(paths) < 2:
            raise ValueError(f"Too few images for {class_id}")
        rng.shuffle(paths)
        count = max(1, len(paths) // 10)
        splits["validation"].extend(paths[:count])
        splits["train"].extend(paths[count:])
    selected = set(selected)
    for line in (root / "val" / "val_annotations.txt").read_text().splitlines():
        name, class_id, *_ = line.split()
        if class_id in selected:
            splits["test"].append(root / "val" / "images" / name)
    if not splits["test"]:
        raise ValueError("No matching images in the Tiny ImageNet test split")
    return splits


class TileDataset(Dataset):
    def __init__(self, paths, augment=False):
        self.images = []
        self.augment = augment
        for path in paths:
            with Image.open(path) as image:
                if image.size != (TILE_SIZE, TILE_SIZE):
                    raise ValueError(f"Expected a {TILE_SIZE}×{TILE_SIZE} image: {path}")
                self.images.append(pil_to_tensor(image.convert("RGB")))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augment and torch.rand(()) < 0.5:
            image = image.flip(-1)
        return image.float().div(255)
