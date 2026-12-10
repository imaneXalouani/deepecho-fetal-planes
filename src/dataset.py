"""Image cache, augmentations and the PyTorch Dataset.

Decoding about 12,400 full-size PNG files every epoch would make the 2 CPU
cores of a Colab machine the bottleneck. Every image is therefore decoded and
letterboxed to 256 x 256 once, stored as one uint8 array (about 0.8 GB), and
saved to disk so later runs reuse it.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from common import CACHE_SIZE, CLASS_TO_IDX, load_letterboxed, resize_to_input, resolve_image_path


def build_cache(df: pd.DataFrame, image_dir: Path, cache_path: Path, workers: int = 8) -> np.ndarray:
    """Return an N x 256 x 256 uint8 array aligned with the rows of df.

    Loaded from cache_path if it exists and matches df, otherwise built and saved.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        cache = np.load(cache_path, mmap_mode="r")
        if cache.shape[0] == len(df):
            print(f"Using image cache {cache_path} {cache.shape}")
            return np.asarray(cache)
        print("Cache size does not match the split file; rebuilding it.")

    paths = [resolve_image_path(Path(image_dir), name) for name in df["Image_name"].astype(str)]
    cache = np.zeros((len(paths), CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)

    # Threads are enough here: PNG decoding in Pillow releases the GIL.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, arr in enumerate(tqdm(pool.map(load_letterboxed, paths), total=len(paths), desc="Caching images")):
            cache[i] = arr

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, cache)
    print(f"Saved image cache {cache_path} {cache.shape}")
    return cache


def build_train_augment(hflip: bool) -> v2.Compose:
    """Augmentations that mimic real variation between ultrasound scans."""
    steps = [
        # Probe angle and position vary; zoom/depth settings vary.
        v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        # Gain settings differ between machines and operators.
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        # Image sharpness and speckle vary.
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
    ]
    if hflip:
        # Optional: the fetus lies left or right, but screen conventions exist.
        steps.append(v2.RandomHorizontalFlip(p=0.5))
    # No vertical flip: the probe is always at the top of the image.
    return v2.Compose(steps)


class PlanesDataset(Dataset):
    """Serves (image, label) pairs from the cache for a subset of rows."""

    def __init__(self, cache: np.ndarray, labels: np.ndarray, indices: np.ndarray, augment=None):
        self.cache = cache
        self.labels = labels
        self.indices = np.asarray(indices)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        row = self.indices[i]
        x = torch.from_numpy(np.array(self.cache[row]))[None]   # 1 x 256 x 256 uint8
        if self.augment is not None:
            x = self.augment(x)
        x = resize_to_input(x.float().div(255.0)[None])[0]       # 1 x 224 x 224 float
        return x, int(self.labels[row])


def encode_labels(df: pd.DataFrame) -> np.ndarray:
    """Map class names to integer indices 0..5 (the order of common.CLASSES)."""
    unknown = set(df["Plane"]) - set(CLASS_TO_IDX)
    if unknown:
        raise ValueError(f"Unknown class names in the CSV: {unknown}")
    return df["Plane"].map(CLASS_TO_IDX).to_numpy()
