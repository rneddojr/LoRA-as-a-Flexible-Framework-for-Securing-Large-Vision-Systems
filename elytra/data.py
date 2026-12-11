"""
Script Name : data.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Clean and stored-attack datasets and their loaders.

Usage:
    Imported by the patch_library scripts.
"""

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import PROJECT_ROOT
from adv_common import MetaImageDataset, load_class_mapping, model_transform

__all__ = ["load_class_mapping", "clean_dataset", "attack_dataset", "attack_dir", "make_loader",
           "AttackData", "attack_data", "attack_generation_info"]

SPLITS = ("train", "val", "test")


def attack_dir(adv_root: str, model_type: str, source: str, split: str, attack: str) -> str:
    return os.path.join(adv_root, model_type, source, split, attack)


def clean_dataset(data_root: str, split: str, c2i: Dict[str, int], model_type: str, source: str):
    meta = os.path.join(data_root, split, "metadata.csv")
    if not os.path.isfile(meta):
        raise FileNotFoundError(f"clean metadata not found: {meta}")
    return MetaImageDataset(meta, c2i, model_transform(model_type), root_dir=data_root, source=source)


def attack_dataset(adv_root: str, model_type: str, source: str, attack: str, split: str,
                   c2i: Dict[str, int], required: bool = True):
    d = attack_dir(adv_root, model_type, source, split, attack)
    meta = os.path.join(d, "metadata.csv")
    if not os.path.isfile(meta):
        if required:
            raise FileNotFoundError(f"no {split} split for attack '{attack}': {meta}")
        return None
    return MetaImageDataset(meta, c2i, model_transform(model_type), root_dir=d, source=source)


def attack_generation_info(adv_root, model_type, source, attack, split="test") -> Optional[dict]:
    p = os.path.join(attack_dir(adv_root, model_type, source, split, attack), "_generation.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size: int, shuffle: bool, seed: int = 0, num_workers: int = 2) -> DataLoader:
    kw = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
              pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init)
    if shuffle:
        kw["generator"] = torch.Generator().manual_seed(seed)
    if num_workers > 0:
        kw["persistent_workers"] = False
    return DataLoader(ds, **kw)


@dataclass
class AttackData:
    attack: str
    train: DataLoader
    val: Optional[DataLoader]
    test: Optional[DataLoader]


def attack_data(cfg, attack: str, c2i, seed: int) -> AttackData:
    a = cfg
    tr = attack_dataset(a.adv_root, a.model_type, a.source, attack, "train", c2i)
    va = attack_dataset(a.adv_root, a.model_type, a.source, attack, "val", c2i, required=False)
    te = attack_dataset(a.adv_root, a.model_type, a.source, attack, "test", c2i, required=False)
    mk = lambda ds, sh: make_loader(ds, a.batch_size, sh, seed, a.num_workers) if ds is not None else None
    return AttackData(attack, mk(tr, True), mk(va, False), mk(te, False))
