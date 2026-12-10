"""Shared constants and helpers used by every script.

Preprocessing lives here and only here, so training, evaluation, ONNX export,
TensorRT and inference all see exactly the same input tensor.
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CLASSES = [
    "Fetal abdomen",
    "Fetal brain",
    "Fetal femur",
    "Fetal thorax",
    "Maternal cervix",
    "Other",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

CACHE_SIZE = 256   # images are letterboxed to 256 x 256 once and cached
IMG_SIZE = 224     # network input size
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Make Python, NumPy and PyTorch random numbers reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_image_path(image_dir: Path, name: str) -> Path:
    """Return the image file for a CSV name, with or without the .png suffix."""
    path = image_dir / name
    if path.suffix.lower() != ".png":
        path = path.with_name(path.name + ".png")
    return path


def letterbox(img: Image.Image, size: int) -> Image.Image:
    """Resize keeping the aspect ratio, then pad with black to size x size.

    Stretching would distort anatomy (a femur would change length), and black
    padding matches the black background around the ultrasound fan.
    """
    img = img.convert("L")
    scale = size / max(img.width, img.height)
    new_w = max(1, round(img.width * scale))
    new_h = max(1, round(img.height * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def load_letterboxed(path: Path, size: int = CACHE_SIZE) -> np.ndarray:
    """Load one image from disk as a size x size uint8 grayscale array."""
    with Image.open(path) as img:
        return np.asarray(letterbox(img, size), dtype=np.uint8)


def normalize_batch(gray: torch.Tensor) -> torch.Tensor:
    """Turn a float batch N x 1 x H x W in [0, 1] into N x 3 x H x W, ImageNet-normalized.

    Pretrained weights expect 3 channels, so the gray channel is repeated.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=gray.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=gray.device).view(1, 3, 1, 1)
    return (gray.repeat(1, 3, 1, 1) - mean) / std


def resize_to_input(gray: torch.Tensor) -> torch.Tensor:
    """Resize a float batch N x 1 x 256 x 256 to the network size 224 x 224."""
    return torch.nn.functional.interpolate(
        gray, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True
    )


def preprocess_batch(gray_256: np.ndarray) -> np.ndarray:
    """Deterministic preprocessing for evaluation, export and inference.

    Input: N x 256 x 256 uint8 letterboxed images.
    Output: N x 3 x 224 x 224 float32, ready for PyTorch, ONNX Runtime or TensorRT.
    """
    x = torch.from_numpy(np.array(gray_256, dtype=np.uint8)).float().div(255.0)[:, None]
    return normalize_batch(resize_to_input(x)).numpy().astype(np.float32)


def preprocess_array(gray_256: np.ndarray) -> np.ndarray:
    """Same as preprocess_batch for a single 256 x 256 image; returns 1 x 3 x 224 x 224."""
    return preprocess_batch(gray_256[None])


def preprocess_file(path: Path) -> np.ndarray:
    """Preprocess one image file from disk (used by infer.py)."""
    return preprocess_array(load_letterboxed(Path(path)))


def build_model(arch: str, pretrained: bool) -> torch.nn.Module:
    """Create a timm model with a new 6-class head."""
    import timm

    return timm.create_model(arch, pretrained=pretrained, num_classes=len(CLASSES))


def load_checkpoint(path: Path, device: str = "cpu"):
    """Load a checkpoint saved by train.py; returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["args"]["arch"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt
