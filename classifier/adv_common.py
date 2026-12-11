"""
Script Name : adv_common.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    How images, labels and models are handled when attack sets are generated,
    trained on and evaluated: the 224 view, [0,1] attacks on a NormalisedModel,
    rounding to uint8 inside the L∞ ball.

Usage:
    Imported by Attack_Scripts/, elytra/ and the classifier scripts.
"""

import csv
import hashlib
import json
import os
import platform
import shutil
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
VIEW_NAME = "resize224"
MARKER_NAME = "_generation.json"
FIELDNAMES = ["image_path", "source", "original_class", "unified_class", "original_split"]


def get_normalization(model_type: str):
    return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def pixel_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])


def model_transform(model_type: str):
    mean, std = get_normalization(model_type)
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_class_mapping(model_path_or_dir: str) -> Dict[str, int]:
    d = model_path_or_dir if os.path.isdir(model_path_or_dir) else os.path.dirname(model_path_or_dir)
    path = os.path.join(d, "class_mappings.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"class_mappings.txt not found next to the model: {path}")
    c2i: Dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, name = line.split(": ", 1)
            c2i[name.strip()] = int(idx)
    if sorted(c2i.values()) != list(range(len(c2i))):
        raise ValueError(f"class_mappings.txt indices are not 0..N-1: {path}")
    return c2i


def _resolve(img_path: str, meta_dir: str, root_dir: Optional[str]) -> Optional[str]:
    cands = [img_path, os.path.join(meta_dir, img_path)]
    if root_dir:
        cands.append(os.path.join(root_dir, img_path))
    for c in cands:
        if os.path.exists(c):
            return os.path.normpath(c)
    return None


class MetaImageDataset(Dataset):
    def __init__(self, meta_path: str, class_to_idx: Dict[str, int], transform,
                 root_dir: Optional[str] = None, source: Optional[str] = None,
                 allow_missing: bool = False):
        self.transform = transform
        self.rows: List[dict] = []
        self.paths: List[str] = []
        self.labels: List[int] = []
        meta_dir = os.path.dirname(os.path.abspath(meta_path))
        missing = []
        with open(meta_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if source is not None and "source" in row and row["source"] != source:
                    continue
                cls = row["unified_class"]
                if cls not in class_to_idx:
                    raise ValueError(f"Class '{cls}' in {meta_path} is not in class_mappings.txt")
                p = _resolve(row["image_path"], meta_dir, root_dir)
                if p is None:
                    missing.append(row["image_path"])
                    continue
                self.rows.append(row)
                self.paths.append(p)
                self.labels.append(class_to_idx[cls])
        if missing and not allow_missing:
            raise FileNotFoundError(f"{len(missing)} images listed in {meta_path} were not found, "
                                    f"e.g. {missing[:3]}")
        if missing:
            print(f"  Warning: skipped {len(missing)} missing images from {meta_path}")
        self.n_not_224 = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if img.size != (IMG_SIZE, IMG_SIZE):
            self.n_not_224 += 1
        return self.transform(img), self.labels[i], i


def load_base_model(model_path: str, model_type: str, num_classes: int,
                    device) -> nn.Module:
    from Utils import HF_MODELS, create_model
    # HF models need from_pretrained for their config; timm / torchvision models are built empty
    model = create_model(model_type, num_classes, pretrained=model_type in HF_MODELS)
    ckpt = torch.load(model_path, map_location="cpu")
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


class NormalisedModel(nn.Module):
    # Takes [0,1] images, normalises internally, returns logits.
    def __init__(self, model: nn.Module, model_type: str):
        super().__init__()
        self.model = model
        mean, std = get_normalization(model_type)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        # HF models take pixel_values first, torchvision CNNs take x
        out = self.model((x - self.mean) / self.std)
        return out.logits if hasattr(out, "logits") else out


def quantize(adv01: torch.Tensor, clean01: Optional[torch.Tensor] = None,
             eps: Optional[float] = None) -> torch.Tensor:
    adv_u8 = torch.round(adv01.clamp(0, 1) * 255.0)
    if clean01 is not None and eps is not None:
        clean_u8 = torch.round(clean01 * 255.0)
        e = float(np.floor(eps * 255.0 + 1e-6))
        adv_u8 = torch.max(torch.min(adv_u8, clean_u8 + e), clean_u8 - e)
    return adv_u8.clamp(0, 255).to(torch.uint8)


def save_png(u8_chw: torch.Tensor, path: str) -> None:
    Image.fromarray(u8_chw.permute(1, 2, 0).cpu().numpy()).save(path)


def unique_name(fname: str, used: set) -> str:
    if fname not in used:
        used.add(fname)
        return fname
    stem, ext = os.path.splitext(fname)
    k = 1
    while f"{stem}__dup{k}{ext}" in used:
        k += 1
    new = f"{stem}__dup{k}{ext}"
    used.add(new)
    return new


def file_fingerprint(path: str, nbytes: int = 1 << 20) -> str:
    h = hashlib.sha1()
    h.update(str(os.path.getsize(path)).encode())
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def prepare_output_dir(out_dir: str, overwrite: bool) -> None:
    meta = os.path.join(out_dir, "metadata.csv")
    marker = os.path.join(out_dir, MARKER_NAME)
    if os.path.isdir(out_dir) and (os.path.isfile(meta) or os.path.isdir(os.path.join(out_dir, "images"))):
        if not overwrite:
            what = "a marker from this script" if os.path.isfile(marker) else "NO provenance marker (an interrupted run?)"
            raise FileExistsError(
                f"{out_dir} already contains data with {what}. "
                f"Re-run with --overwrite to replace it, or write to a different folder "
                f"(--suffix / --attack_name).")
        print(f"  [overwrite] removing {out_dir}")
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)


def write_metadata(out_dir: str, rows: List[dict]) -> str:
    path = os.path.join(out_dir, "metadata.csv")
    extra = []
    for r in rows:
        for k in r:
            if k not in FIELDNAMES and k not in extra:
                extra.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES + extra, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def write_marker(out_dir: str, info: dict) -> None:
    info = dict(info)
    info.setdefault("view", VIEW_NAME)
    info.setdefault("written_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    info.setdefault("torch", torch.__version__)
    info.setdefault("python", platform.python_version())
    with open(os.path.join(out_dir, MARKER_NAME), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
