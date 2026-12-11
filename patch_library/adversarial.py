"""
Script Name : adversarial.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Threat models (L∞, l2, patch and presets), on-the-fly adversarial training,
    and fresh-attack evaluation against the model itself.

Usage:
    Imported by the patch_library scripts.
"""

import math
import os
import random
import time
import zlib
from dataclasses import asdict, dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from elytra.engine import TrainConfig, _freeze_frozen_bn, amp, amp_enabled
from elytra.models import count_params, logits


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


@dataclass(frozen=True)
class Threat:
    name: str
    kind: str                    # linf | l2 | patch
    eps: float                   # L∞ / L2 radius; unused for patch
    alpha: float                 # training step size
    steps: int                   # training steps
    eval_alpha: float
    eval_steps: int
    random_start: bool = True
    scale: Tuple[float, float] = (0.10, 0.25)   # patch side / image side

    def to_dict(self):
        return asdict(self)


THREATS: Dict[str, Threat] = {
    "linf": Threat("linf", "linf", 8 / 255, 2 / 255, 5, 2 / 255, 10),
    "linf_fast": Threat("linf_fast", "linf", 8 / 255, 10 / 255, 1, 2 / 255, 10),
    "l2": Threat("l2", "l2", 1.0, 0.25, 5, 0.2, 10),
    "patch": Threat("patch", "patch", 1.0, 0.1, 5, 0.05, 20),
    # harder settings with names of their own, so they sit next to the standard ones in one library
    # and one report (--linf_eps / --l2_eps / --patch_scale)
    "linf_16": Threat("linf_16", "linf", 16 / 255, 4 / 255, 5, 4 / 255, 10),
    "l2_3": Threat("l2_3", "l2", 3.0, 0.75, 5, 0.6, 10),
    "patch_large": Threat("patch_large", "patch", 1.0, 0.1, 5, 0.05, 20, scale=(0.25, 0.40)),
}
FIXED_PRESETS = ("linf_16", "l2_3", "patch_large")


def add_at_args(p, default_threats=("linf", "patch")):
    g = p.add_argument_group("on-the-fly adversarial training")
    g.add_argument("--threats", nargs="+", default=list(default_threats), choices=list(THREATS),
                   help="threat models (presets: " + ", ".join(THREATS) + ")")
    g.add_argument("--at_steps", type=int, default=None, help="attack steps while training (default: preset)")
    g.add_argument("--eval_steps", type=int, default=None, help="attack steps for val / test (default: preset)")
    g.add_argument("--linf_eps", type=float, default=8 / 255)
    g.add_argument("--l2_eps", type=float, default=1.0)
    g.add_argument("--patch_scale", type=float, nargs=2, default=[0.10, 0.25], metavar=("MIN", "MAX"),
                   help="patch side as a fraction of the image side")
    g.add_argument("--clean_weight", type=float, default=0.5,
                   help="loss = (1-w)·CE(adv) + w·CE(clean); 0 = adversarial examples only")
    g.add_argument("--max_train", type=int, default=None,
                   help="train on a fixed random subset of this many clean training images")
    g.add_argument("--val_max", type=int, default=1000, help="val images for the per-epoch robust check")
    g.add_argument("--eval_max", type=int, default=1000, help="test images for the robust evaluation")


def make_threats(a, names: Optional[Sequence[str]] = None) -> List[Threat]:
    out = []
    for n in names or a.threats:
        t = THREATS[n]
        if n in FIXED_PRESETS:
            pass
        elif t.kind == "linf":
            t = replace(t, eps=a.linf_eps)
        elif t.kind == "l2":
            t = replace(t, eps=a.l2_eps)
        else:
            t = replace(t, scale=(float(a.patch_scale[0]), float(a.patch_scale[1])))
        if a.at_steps is not None:
            t = replace(t, steps=a.at_steps)
        if a.eval_steps is not None:
            t = replace(t, eval_steps=a.eval_steps)
        out.append(t)
    return out


class Pixels:
    def __init__(self, model_type: str, device):
        from Utils import get_normalization
        mean, std = get_normalization(model_type)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def to01(self, x):
        return (x * self.std + self.mean).clamp(0, 1)

    def norm(self, x01):
        return (x01 - self.mean) / self.std


def _patch_mask(x: torch.Tensor, scale: Tuple[float, float]) -> torch.Tensor:
    b, _, h, w = x.shape
    dev = x.device
    side = (torch.empty(b).uniform_(scale[0], scale[1]) * min(h, w)).round().clamp(min=2)
    top = (torch.rand(b) * (h - side + 1)).floor()
    left = (torch.rand(b) * (w - side + 1)).floor()
    circle = torch.rand(b) < 0.5
    yy = torch.arange(h, device=dev).view(1, h, 1).float()
    xx = torch.arange(w, device=dev).view(1, 1, w).float()
    side, top, left, circle = side.to(dev).view(b, 1, 1), top.to(dev).view(b, 1, 1), \
        left.to(dev).view(b, 1, 1), circle.to(dev).view(b, 1, 1)
    sq = (yy >= top) & (yy < top + side) & (xx >= left) & (xx < left + side)
    cy, cx, r = top + side / 2 - 0.5, left + side / 2 - 0.5, side / 2
    ci = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    return torch.where(circle, ci, sq).unsqueeze(1).float()


def perturb(f: Callable, x: torch.Tensor, y: torch.Tensor, t: Threat, train: bool = True) -> torch.Tensor:
    """Untargeted attack on f (pixels in [0,1] → logits). Returns adversarial pixels."""
    steps, alpha = (t.steps, t.alpha) if train else (t.eval_steps, t.eval_alpha)
    x = x.detach()
    if t.kind == "patch":
        m = _patch_mask(x, t.scale)
        adv = x * (1 - m) + torch.rand_like(x) * m
        for _ in range(steps):
            adv.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(f(adv), y), adv)
            adv = (adv.detach() + alpha * g.sign() * m).clamp(0, 1)
        return adv.detach()
    if t.kind == "linf":
        delta = torch.empty_like(x).uniform_(-t.eps, t.eps) if t.random_start else torch.zeros_like(x)
        delta = (x + delta).clamp(0, 1) - x
        for _ in range(steps):
            delta.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(f(x + delta), y), delta)
            delta = (delta.detach() + alpha * g.sign()).clamp(-t.eps, t.eps)
            delta = (x + delta).clamp(0, 1) - x
        return (x + delta).detach()
    if t.kind == "l2":
        def proj(d):
            n = d.flatten(1).norm(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
            return d * torch.clamp(t.eps / n, max=1.0)
        if t.random_start:
            d = torch.randn_like(x)
            d = d / d.flatten(1).norm(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
            delta = d * t.eps * torch.rand(x.size(0), 1, 1, 1, device=x.device)
        else:
            delta = torch.zeros_like(x)
        delta = (x + proj(delta)).clamp(0, 1) - x
        for _ in range(steps):
            delta.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(f(x + delta), y), delta)
            g = g / g.flatten(1).norm(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
            delta = proj(delta.detach() + alpha * g)
            delta = (x + delta).clamp(0, 1) - x
        return (x + delta).detach()
    raise ValueError(f"unknown threat kind {t.kind}")


def subset(ds, n: Optional[int], seed: int):
    if n is None or n >= len(ds):
        return ds
    g = torch.Generator().manual_seed(seed)
    idx = sorted(torch.randperm(len(ds), generator=g)[:n].tolist())
    return Subset(ds, idx)


def loader(ds, batch_size, shuffle, seed, num_workers) -> DataLoader:
    from elytra.data import make_loader
    return make_loader(ds, batch_size, shuffle, seed, num_workers)


def robust_eval(model: nn.Module, ld, threats: Sequence[Threat], px: Pixels, device, seed: int = 0,
                desc: str = "robust") -> Dict[str, float]:
    # Clean accuracy and accuracy under each threat.
    model.eval()
    f = lambda z: logits(model, px.norm(z))
    correct = {"clean": 0, **{t.name: 0 for t in threats}}
    n = 0
    for b, (x, y, _) in enumerate(tqdm(ld, desc=f"    {desc}", leave=False)):
        x, y = x.to(device), y.to(device)
        x01 = px.to01(x)
        with torch.no_grad():
            correct["clean"] += int((f(x01).argmax(1) == y).sum())
        for t in threats:
            torch.manual_seed(stable_seed(seed, t.name, b))
            adv = perturb(f, x01, y, t, train=False)
            with torch.no_grad():
                correct[t.name] += int((f(adv).argmax(1) == y).sum())
        n += y.numel()
    if n == 0:
        raise RuntimeError(f"{desc}: empty loader")
    out = {k: v / n for k, v in correct.items()}
    out["n"] = n
    return out


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if st.get("cuda") is not None and torch.cuda.is_available():
        cs = [s.cpu() for s in st["cuda"]]
        if len(cs) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cs)


def _atomic_save(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    for i in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 4:
                raise
            time.sleep(0.5)


def _trainable(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def _load_trainable(model, state):
    named = dict(model.named_parameters())
    missing = [k for k in state if k not in named]
    if missing:
        raise RuntimeError(f"checkpoint has parameters the model lacks: {missing[:3]}")
    with torch.no_grad():
        for k, v in state.items():
            named[k].copy_(v.to(named[k].device))


def fit(model: nn.Module, train_loader, cfg: TrainConfig, device, *, px: Optional[Pixels] = None,
        threats: Sequence[Threat] = (), clean_weight: float = 0.5,
        val_fn: Optional[Callable[[nn.Module], Tuple[float, dict]]] = None, seed: int = 42,
        ckpt_path: Optional[str] = None, resume: bool = False, run_key: Optional[dict] = None,
        post_step: Optional[Callable] = None, extra_loss: Optional[Callable] = None) -> Dict:
    trainable, total = count_params(model)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("model has no trainable parameters")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    key = {"train_config": cfg.to_dict(), "threats": [t.to_dict() for t in threats],
           "clean_weight": clean_weight if threats else None, "seed": seed, **(run_key or {}),
           **({"amp": True} if amp_enabled() else {})}
    hist = {"train_loss": [], "train_acc": [], "val_score": [], "val": [], "epoch_seconds": [],
            "skipped_nonfinite_batches": 0}
    best_score, best_epoch, best_state, start, resumes = -math.inf, 0, None, 0, 0
    use_best = cfg.select == "best" and val_fn is not None

    if ckpt_path and os.path.isfile(ckpt_path):
        if not resume:
            raise FileExistsError(f"found an unfinished run ({ckpt_path}); use --resume to continue it "
                                  f"or --overwrite to start over")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["key"] != key:
            diff = [k for k in set(ck["key"]) | set(key) if ck["key"].get(k) != key.get(k)]
            raise SystemExit(f"{ckpt_path} was made with different settings ({', '.join(sorted(diff))}); "
                             f"use the same settings or --overwrite")
        _load_trainable(model, ck["trainable"])
        opt.load_state_dict(ck["optimizer"])
        hist, best_score, best_epoch, best_state = ck["hist"], ck["best_score"], ck["best_epoch"], ck["best_state"]
        start, resumes = ck["epoch"], ck.get("resumes", 0) + 1
        _set_rng_state(ck["rng"])
        if ck.get("done"):
            print(f"    [resume] training already finished ({ckpt_path})")
            return {"trainable_params": trainable, "total_params": total, "history": hist,
                    "selected_epoch": ck["selected_epoch"], "seconds": sum(hist["epoch_seconds"]),
                    "resumes": resumes, "key": key}
        print(f"    [resume] {start}/{cfg.epochs} epochs done ({ckpt_path})")

    for ep in range(start, cfg.epochs):
        torch.manual_seed(stable_seed(seed, "epoch", ep))
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(stable_seed(seed, "shuffle", ep))
        t0 = time.time()
        model.train()
        _freeze_frozen_bn(model)
        loss_sum = correct = n = 0
        f = (lambda z: logits(model, px.norm(z))) if threats else None
        for b, (x, y, _) in enumerate(tqdm(train_loader, desc=f"    epoch {ep + 1}/{cfg.epochs}", leave=False)):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp():                           # --amp: bfloat16 for the step and its attack
                if threats:
                    t = threats[b % len(threats)]
                    model.eval()                  # attack without dropout; frozen BN is in eval anyway
                    adv = px.norm(perturb(f, px.to01(x), y, t, train=True).float())
                    model.train()
                    _freeze_frozen_bn(model)
                    out = logits(model, adv)
                    loss = F.cross_entropy(out, y)
                    if clean_weight > 0:
                        loss = (1 - clean_weight) * loss + clean_weight * F.cross_entropy(logits(model, x), y)
                else:
                    out = logits(model, x)
                    loss = F.cross_entropy(out, y)
                if extra_loss is not None:
                    extra = extra_loss(model)
                    if extra is not None:
                        loss = loss + extra
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                hist["skipped_nonfinite_batches"] += 1
                continue
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            if post_step is not None:
                post_step(model)
            loss_sum += float(loss) * y.numel()
            correct += int((out.argmax(1) == y).sum())
            n += y.numel()
        hist["train_loss"].append(loss_sum / max(n, 1))
        hist["train_acc"].append(correct / max(n, 1))      # on the attacked images when threats are used
        msg = f"    epoch {ep + 1}: train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.4f}"
        if val_fn is not None:
            score, metrics = val_fn(model)
            hist["val_score"].append(score)
            hist["val"].append(metrics)
            msg += f" | val score {score:.4f} " + " ".join(
                f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, float))
            if use_best and score > best_score:
                best_score, best_epoch, best_state = score, ep + 1, _trainable(model)
        hist["epoch_seconds"].append(round(time.time() - t0, 1))
        print(msg)
        if ckpt_path:
            _atomic_save({"epoch": ep + 1, "trainable": _trainable(model), "optimizer": opt.state_dict(),
                          "hist": hist, "best_score": best_score, "best_epoch": best_epoch,
                          "best_state": best_state, "rng": _rng_state(), "key": key, "resumes": resumes,
                          "done": False}, ckpt_path)

    if use_best and best_state is not None:
        _load_trainable(model, best_state)
    selected = best_epoch if use_best and best_state is not None else cfg.epochs
    if ckpt_path:      # the caller deletes it once its outputs are written
        _atomic_save({"epoch": cfg.epochs, "trainable": _trainable(model), "optimizer": opt.state_dict(),
                      "hist": hist, "best_score": best_score, "best_epoch": best_epoch, "best_state": None,
                      "rng": _rng_state(), "key": key, "resumes": resumes, "done": True,
                      "selected_epoch": selected}, ckpt_path)
    if hist["skipped_nonfinite_batches"]:
        print(f"    WARNING: {hist['skipped_nonfinite_batches']} batches had a non-finite loss and were skipped")
    return {"trainable_params": trainable, "total_params": total, "history": hist, "selected_epoch": selected,
            "selection": "best val score" if use_best else "last epoch",
            "seconds": round(sum(hist["epoch_seconds"]), 1), "resumes": resumes, "key": key}
