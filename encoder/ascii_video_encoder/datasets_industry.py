"""Industry dataset loaders -> ASCII float grids.

Bridges: torchvision / HF datasets -> ASCIICodec luminance quantization -> (H,W) float [0,1]

Conversion is deterministic and matches industry BT.601 canon:
  L = 0.299R + 0.587G + 0.114B
  v in [0,1] -> idx = round(v*(N-1)) -> ramp[idx] (N=10 or 20)
  dequantize idx/(N-1)

All loaders work offline if data is cached in ./data; otherwise they attempt
download. No dataset is required for audit/encode to pass; this module is
opt-in for local training.

Usage:
  python -m ascii_video_encoder.cli industry-fetch --name cifar10
  from ascii_video_encoder.datasets_industry import load_industry_batch
  batch = load_industry_batch("cifar10", n=32, H=48, W=120)  # (B,1,H,W) tensor or (B,H,W) numpy
"""
from __future__ import annotations
import pathlib
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

# Try torchvision; fallback to pure numpy/PIL synthetic if missing
try:
    import torchvision  # type: ignore
    TORCHVISION_AVAILABLE = True
except Exception:
    TORCHVISION_AVAILABLE = False

try:
    import numpy as np  # type: ignore
    NUMPY_AVAILABLE = True
except Exception:
    np = None  # type: ignore
    NUMPY_AVAILABLE = False

from .ascii_codec import ASCIICodec, CHARSET_DENSITY, CHARSET_EXTENDED


def luminance_BT601(rgb: "list[list[tuple[int,int,int]]]") -> "list[list[float]]":
    """RGB nested -> grayscale [0,1] via BT.601 (ITU-R BT.601). Pure python."""
    out = []
    for row in rgb:
        out_row = []
        for (r, g, b) in row:
            l = 0.299 * float(r) + 0.587 * float(g) + 0.114 * float(b)
            out_row.append(max(0.0, min(1.0, l / 255.0)))
        out.append(out_row)
    return out


def resize_bilinear(mat: "list[list[float]]", H: int = 48, W: int = 120) -> "list[list[float]]":
    """Bilinear resize HxW via pure python (no cv2 needed). If source is larger, downscale; if smaller, upscale."""
    h0 = len(mat)
    w0 = len(mat[0]) if h0 else 0
    if h0 == 0 or w0 == 0:
        return [[0.0] * W for _ in range(H)]
    out = [[0.0] * W for _ in range(H)]
    for y in range(H):
        # map to source coords
        sy = (y + 0.5) * (h0 / H) - 0.5
        sy = max(0.0, min(h0 - 1, sy))
        y0 = int(sy); y1 = min(h0 - 1, y0 + 1); wy = sy - y0
        for x in range(W):
            sx = (x + 0.5) * (w0 / W) - 0.5
            sx = max(0.0, min(w0 - 1, sx))
            x0 = int(sx); x1 = min(w0 - 1, x0 + 1); wx = sx - x0
            v00 = mat[y0][x0]; v01 = mat[y0][x1]; v10 = mat[y1][x0]; v11 = mat[y1][x1]
            v = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11)
            out[y][x] = max(0.0, min(1.0, v))
    return out


def rgb_to_ascii_mat(rgb: "list[list[tuple[int,int,int]]]", H: int = 48, W: int = 120, charset: str = CHARSET_DENSITY) -> "list[list[float]]":
    """Full pipeline: RGB -> BT.601 luma -> resize -> [0,1] grid.

    Equivalent to ASCIICodec path but avoids intermediate string quantize/dequantize error;
    caller can compare quantized vs float to measure ramp loss.
    """
    gray = luminance_BT601(rgb)
    return resize_bilinear(gray, H, W)


def quantize_mat(mat: "list[list[float]]", charset: str = CHARSET_DENSITY) -> "list[list[float]]":
    """Simulate ASCII quantize then dequantize: v -> idx/(N-1).

    Pure + deterministic. Useful to measure FP32 vs quantized fidelity.
    """
    n = len(charset)
    if n <= 1:
        return mat
    out = []
    for row in mat:
        out.append([round(float(v) * (n - 1)) / (n - 1) for v in row])
    return out


# --- Industry fetch helpers (thin wrappers; real download lives in torchvision/HF) ---

INDUSTRY_FETCHERS = {
    "cifar10": {
        "desc": "60k x 32x32, 10 classes, 170MB",
        "code": "from torchvision.datasets import CIFAR10; CIFAR10('./data', download=True)",
        "url": "https://www.cs.toronto.edu/~kriz/cifar.html",
    },
    "cifar100": {
        "desc": "60k x 32x32, 100 classes, 171MB",
        "code": "from torchvision.datasets import CIFAR100; CIFAR100('./data', download=True)",
        "url": "https://www.cs.toronto.edu/~kriz/cifar.html",
    },
    "mnist": {
        "desc": "70k x 28x28 gray, 11MB",
        "code": "from torchvision.datasets import MNIST; MNIST('./data', download=True)",
        "url": "https://yann.lecun.com/exdb/mnist/",
    },
    "fashionmnist": {
        "desc": "70k x 28x28, 26MB",
        "code": "from torchvision.datasets import FashionMNIST; FashionMNIST('./data', download=True)",
        "url": "http://ufldl.stanford.edu/hub/faire/fashion-mnist/",
    },
    "stl10": {
        "desc": "100k x 96x96, 5k labeled, 2.6GB",
        "code": "from torchvision.datasets import STL10; STL10('./data', split='unlabeled', download=True)",
        "url": "https://cs.stanford.edu/~acoates/stl10/",
    },
    "imagenet1k_sub50k": {
        "desc": "Stratified 50k subset of ImageNet-1k (~5GB), 1000 classes",
        "code": "# HF streaming or official tar; see docs/INDUSTRY_DATASETS.md",
        "url": "https://www.image-net.org/",
    },
    "coco_val": {
        "desc": "COCO 2017 val 5k images + annotations, 1GB",
        "code": "from torchvision.datasets import CocoDetection; CocoDetection('./data/coco', 'val2017', download=True)",
        "url": "https://cocodataset.org/",
    },
    "kinetics400_sub10k": {
        "desc": "10k subset Kinetics-400 (~4GB), 400 classes",
        "code": "# HF: DeepMind/kinetics400 (needs YouTube fetch); alternative UCF101/HMDB51 for quick local",
        "url": "https://deepmind.com/research/open-source/kinetics",
    },
    "hmdb51": {
        "desc": "6766 clips, 51 classes, 4GB",
        "code": "from torchvision.datasets import HMDB51; HMDB51('./data', download=True)",
        "url": "https://serre-lab.clps.brown.edu/resource/hmdb/",
    },
    "ucf101": {
        "desc": "13320 clips, 101 classes, 7GB",
        "code": "from torchvision.datasets import UCF101; UCF101('./data', download=True)",
        "url": "https://www.crcv.ucf.edu/data/UCF101.php",
    },
    "flickr30k": {
        "desc": "31k images + captions, 2GB, SigLIP pairs",
        "code": "from datasets import load_dataset; load_dataset('nlphuji/flickr30k', split='train[:10000]')",
        "url": "https://github.com/facebookresearch/CLIP",
    },
    "screenspot": {
        "desc": "ScreenSpot-Pro/V2 + OSWorld-G, <1GB, GUI grounding",
        "code": "from datasets import load_dataset; load_dataset('Skywalker0410/Grounding-EvalData')",
        "url": "https://huggingface.co/datasets/Skywalker0410/Grounding-EvalData",
    },
}


def get_fetcher(name: str) -> Optional[dict]:
    return INDUSTRY_FETCHERS.get(name)


def fetch_industry_dataset(name: str, root: str = "./data") -> dict:
    """Attempt to download a named industry dataset. Returns status dict; never raises."""
    info = INDUSTRY_FETCHERS.get(name)
    if not info:
        return {"name": name, "status": "unknown", "known": list(INDUSTRY_FETCHERS.keys())}
    if not TORCHVISION_AVAILABLE and name in ("cifar10", "cifar100", "mnist", "fashionmnist", "stl10", "coco_val", "hmdb51", "ucf101"):
        return {"name": name, "status": "needs_torchvision", "url": info["url"], "code": info["code"]}
    try:
        if name == "cifar10":
            from torchvision.datasets import CIFAR10  # type: ignore
            CIFAR10(root, download=True)  # type: ignore
            return {"name": name, "status": "downloaded", "root": root}
        elif name == "cifar100":
            from torchvision.datasets import CIFAR100  # type: ignore
            CIFAR100(root, download=True)  # type: ignore
            return {"name": name, "status": "downloaded", "root": root}
        elif name == "mnist":
            from torchvision.datasets import MNIST  # type: ignore
            MNIST(root, download=True)  # type: ignore
            return {"name": name, "status": "downloaded", "root": root}
        elif name == "fashionmnist":
            from torchvision.datasets import FashionMNIST  # type: ignore
            FashionMNIST(root, download=True)  # type: ignore
            return {"name": name, "status": "downloaded", "root": root}
        elif name in ("hmdb51", "ucf101", "coco_val"):
            return {"name": name, "status": "manual_needed", "code": info["code"], "url": info["url"]}
        else:
            return {"name": name, "status": "streaming_or_manual", "code": info["code"], "url": info["url"]}
    except Exception as e:
        return {"name": name, "status": f"failed: {e}", "code": info["code"], "url": info["url"]}


def synthetic_cifar_batch(n: int = 32, H: int = 48, W: int = 120, seed: int = 0) -> List["list[list[list[float]]]]"]:
    """Deterministic synthetic batch that mimics CIFAR distribution when dataset not cached.

    Pattern: random smooth fields + structured shapes (cathedral/vault/wave) — not pretending to be CIFAR.
    For true CIFAR, call fetch_industry_dataset('cifar10') first.
    """
    from .train import synthetic_video_pair
    batches = []
    styles = ["cathedral", "vault", "wave", "random"]
    for i in range(n):
        frames, mats = synthetic_video_pair(seed=seed + i * 7, H=H, W=W, T=1, style=styles[i % 4])
        batches.append(mats[0])
    return batches


def load_industry_batch(name: str = "cifar10", n: int = 32, H: int = 48, W: int = 120, root: str = "./data", seed: int = 0) -> dict:
    """Load n ASCII grids from an industry dataset, or synthetic fallback.

    Returns dict with mats (list of HxW floats), and status.
    If torchvision dataset is cached, converts real pixels via BT.601 -> HxW.
    Otherwise returns synthetic fallback with status='synthetic_fallback' so training
    pipeline never hard-fails offline.
    """
    codec = ASCIICodec(height=H, width=W, charset=CHARSET_DENSITY)
    # Try real path if torchvision available and dataset cached
    if TORCHVISION_AVAILABLE and name in ("cifar10", "cifar100", "mnist", "fashionmnist"):
        try:
            dataset = None
            if name == "cifar10":
                from torchvision.datasets import CIFAR10  # type: ignore
                dataset = CIFAR10(root, train=True, download=False)  # type: ignore
                # CIFAR10 item: (PIL.Image, label)
                mats = []
                labels = []
                for i in range(min(n, len(dataset))):
                    pil_img, label = dataset[i]
                    # PIL -> RGB nested
                    w, h = pil_img.size
                    rgb = [[pil_img.getpixel((x, y)) for x in range(w)] for y in range(h)]
                    # ensure 3-tuple
                    rgb_t = []
                    for row in rgb:
                        rrow = []
                        for px in row:
                            if isinstance(px, int):
                                rrow.append((px, px, px))
                            else:
                                rrow.append(px[:3])
                        rgb_t.append(rrow)
                    mat = rgb_to_ascii_mat(rgb_t, H=H, W=W)
                    mats.append(mat)
                    labels.append(int(label))
                return {"name": name, "mats": mats, "labels": labels, "status": "real_data", "H": H, "W": W}
            elif name == "mnist":
                from torchvision.datasets import MNIST  # type: ignore
                dataset = MNIST(root, train=True, download=False)  # type: ignore
                mats = []
                labels = []
                for i in range(min(n, len(dataset))):
                    pil_img, label = dataset[i]
                    w, h = pil_img.size
                    # MNIST is grayscale PIL 'L'
                    vals = [[float(pil_img.getpixel((x, y))) / 255.0 for x in range(w)] for y in range(h)]
                    mat = resize_bilinear(vals, H, W)
                    mats.append(mat)
                    labels.append(int(label))
                return {"name": name, "mats": mats, "labels": labels, "status": "real_data", "H": H, "W": W}
        except Exception as e:
            # fall through to synthetic
            pass

    # Synthetic fallback (deterministic, documented)
    mats = synthetic_cifar_batch(n=n, H=H, W=W, seed=seed)
    return {"name": name, "mats": mats, "labels": [0] * len(mats), "status": "synthetic_fallback", "note": "Run fetch_industry_dataset('cifar10') with network to get real pixels", "H": H, "W": W}


def industry_catalog_summary() -> dict:
    return {
        "count": len(INDUSTRY_FETCHERS),
        "fetchers": INDUSTRY_FETCHERS,
        "torchvision": TORCHVISION_AVAILABLE,
        "conversion": "BT.601 L=0.299R+0.587G+0.114B -> bilinear HxW -> [0,1] -> round(v*(N-1))/(N-1)",
    }
