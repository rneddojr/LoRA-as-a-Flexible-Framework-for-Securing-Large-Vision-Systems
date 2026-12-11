"""
Script Name : base.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The Attack registry and the pieces every attack shares. An attack maps clean
    [0,1] images to adversarial [0,1] images; runner.py does the rest.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import json
import os
import sys
import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "classifier")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adv_common import (MetaImageDataset, NormalisedModel, file_fingerprint, # noqa: F401
                        load_base_model, load_class_mapping, pixel_transform, quantize,
                        save_png)

SCRIPT_VERSION = "make_attacks-2026-11-22"   # per-batch seeding (resumable splits)
SPLIT_ID = {"train": 1, "val": 2, "test": 3}


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


@dataclass
class Attack:
    name: str
    family: str                             # gradient | autoattack | patch | uap | rp2 | corruption
    description: str
    perturb: Callable                       # (ctx, attack, x01, y, idx, split) -> adv01 in [0,1]
    needs_model: bool = True
    linf: Optional[Callable] = None         # args -> eps (saved PNGs projected onto this L∞ ball)
    prepare: Optional[Callable] = None      # (ctx, attack) -> None, e.g. learn a universal patch
    params: Callable = lambda a: {}         # args -> dict written to _generation.json
    batch_size: Optional[Callable] = None   # args -> int (overrides --batch_size)
    targeted: bool = False


REGISTRY: Dict[str, Attack] = {}
GROUPS: Dict[str, list] = {}


def register(attack: Attack, *groups: str) -> Attack:
    if attack.name in REGISTRY:
        raise ValueError(f"duplicate attack name {attack.name}")
    REGISTRY[attack.name] = attack
    for g in groups:
        GROUPS.setdefault(g, []).append(attack.name)
    return attack


@dataclass
class Context:
    args: object
    device: torch.device
    c2i: Dict[str, int]
    model: Optional[torch.nn.Module] = None      # NormalisedModel: [0,1] in, logits out
    model_path: Optional[str] = None
    state: dict = field(default_factory=dict)    # per-attack caches (learned patches, ...)

    @property
    def num_classes(self) -> int:
        return len(self.c2i)

    def artifact_dir(self) -> str:
        a = self.args
        d = os.path.join(a.adv_root, a.model_type, a.source, "_artifacts")
        os.makedirs(d, exist_ok=True)
        return d

    def train_dataset(self):
        a = self.args
        return MetaImageDataset(os.path.join(a.data_root, "train", "metadata.csv"), self.c2i,
                                pixel_transform(), root_dir=a.data_root, source=a.source)

    def resolve_target(self) -> Optional[int]:
        t = getattr(self.args, "target_class", None)
        if t is None:
            return None
        if str(t).isdigit():
            t = int(t)
            if not 0 <= t < self.num_classes:
                raise ValueError(f"--target_class {t} out of range 0..{self.num_classes - 1}")
            return t
        if t not in self.c2i:
            raise ValueError(f"--target_class '{t}' is not in class_mappings.txt")
        return self.c2i[t]


def load_artifact(path: str, ctx: Context, params: dict):
    side = path + ".json"
    if not os.path.isfile(path):
        return None
    if ctx.args.relearn:
        return None
    meta = {}
    if os.path.isfile(side):
        with open(side, encoding="utf-8") as f:
            meta = json.load(f)
    if meta.get("model_fingerprint") != file_fingerprint(ctx.model_path):
        raise FileExistsError(f"{path} was learned against a different (or unknown) checkpoint. "
                              f"Pass --relearn to learn it again.")
    if meta.get("params") != json.loads(json.dumps(params)):
        raise FileExistsError(f"{path} was learned with different parameters "
                              f"({meta.get('params')} vs {params}). Pass --relearn.")
    print(f"  reusing {os.path.basename(path)} (same checkpoint and parameters)")
    return torch.load(path, map_location=ctx.device)


def save_artifact(obj, path: str, ctx: Context, params: dict, extra: Optional[dict] = None):
    torch.save(obj.detach().cpu() if torch.is_tensor(obj) else obj, path)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump({"model_path": os.path.abspath(ctx.model_path),
                   "model_fingerprint": file_fingerprint(ctx.model_path),
                   "script_version": SCRIPT_VERSION, "params": params, **(extra or {})},
                  f, indent=2)


def split_generator(ctx: Context, attack: Attack, split: str) -> torch.Generator:
    key = ("gen", attack.name, split)
    if key not in ctx.state:
        ctx.state[key] = torch.Generator().manual_seed(stable_seed(ctx.args.seed, attack.name, split))
    return ctx.state[key]
