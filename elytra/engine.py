"""
Script Name : engine.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The one training loop and the one evaluation function. Frozen BatchNorm
    layers stay in eval mode, so a patch changes only the weights it trains.

Usage:
    Imported by the patch_library scripts.
"""

import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from .models import count_params, logits


@dataclass
class TrainConfig:
    epochs: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    select: str = "best"

    def to_dict(self):
        return asdict(self)


def add_train_args(p, epochs=4, lr=1e-4):
    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=epochs)
    g.add_argument("--lr", type=float, default=lr)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--grad_clip", type=float, default=1.0, help="0 disables clipping")
    g.add_argument("--select", choices=["best", "last"], default="best",
                   help="restore the best-val-macro-F1 epoch, or keep the last one")
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_workers", type=int, default=2)
    g.add_argument("--rank", type=int, default=16)
    g.add_argument("--lora_alpha_mult", type=float, default=2.0, help="lora_alpha = mult × rank")
    g.add_argument("--lora_dropout", type=float, default=0.1)
    g.add_argument("--amp", action="store_true",
                   help="mixed precision (bfloat16) for the training steps, including attacks made while "
                        "training. Validation, test and every reported attack stay in full precision. "
                        "Use it for all runs that are compared with one another, or for none")


_AMP = {"on": False}


def set_amp(on: bool) -> bool:
    # Switch mixed-precision training on or off for this process.
    ok = bool(on) and torch.cuda.is_available()
    if ok and not torch.cuda.is_bf16_supported():
        print("  NOTE: --amp ignored: this GPU does not support bfloat16")
        ok = False
    if on and not torch.cuda.is_available():
        print("  NOTE: --amp ignored: no GPU")
    _AMP["on"] = ok
    return ok


def amp_enabled() -> bool:
    return _AMP["on"]


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=_AMP["on"])


def train_config(args) -> TrainConfig:
    return TrainConfig(epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                       grad_clip=args.grad_clip, select=args.select)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, num_classes: int, desc: str = "eval") -> Dict[str, float]:
    model.eval()
    preds, labels, loss_sum, n = [], [], 0.0, 0
    for x, y, _ in tqdm(loader, desc=f"    {desc}", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = logits(model, x)
        if out.shape[1] != num_classes:
            raise RuntimeError(f"logits have {out.shape[1]} classes, expected {num_classes}")
        loss_sum += float(nn.functional.cross_entropy(out, y, reduction="sum"))
        preds.append(out.argmax(1).cpu())
        labels.append(y.cpu())
        n += y.numel()
    if n == 0:
        raise RuntimeError(f"{desc}: empty loader")
    p, t = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    lab = list(range(num_classes))
    return {"acc": float((p == t).mean()),
            "macro_f1": float(f1_score(t, p, labels=lab, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(t, p, labels=lab, average="weighted", zero_division=0)),
            "loss": loss_sum / n, "n": n}


def _freeze_frozen_bn(model: nn.Module) -> int:
    """Put BatchNorm layers with no trainable parameters in eval mode.
    Returns how many were frozen."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
            n += 1
    return n


def _trainable_state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def train(model: nn.Module, train_loader, val_loader, cfg: TrainConfig, device,
          num_classes: int, post_step=None, extra_loss=None) -> Dict:
    """post_step(model)   called after every optimizer step (e.g. a projection or a norm cap)
    extra_loss(model)  a tensor added to the loss (e.g. a regulariser), or None"""
    trainable, total = count_params(model)
    hist = {"train_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": [], "val_loss": [],
            "skipped_nonfinite_batches": 0}
    info = {"trainable_params": trainable, "total_params": total,
            "trainable_pct": 100.0 * trainable / max(total, 1), "train_config": cfg.to_dict()}
    t0 = time.time()
    if cfg.epochs == 0 or trainable == 0:
        info.update(history=hist, selected_epoch=0, seconds=0.0)
        return info
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_score, best_epoch, best_state = -math.inf, cfg.epochs, None
    use_best = cfg.select == "best" and val_loader is not None
    for ep in range(cfg.epochs):
        model.train()
        info["frozen_batchnorm_layers"] = _freeze_frozen_bn(model)
        loss_sum = correct = n = 0
        for x, y, _ in tqdm(train_loader, desc=f"    epoch {ep + 1}/{cfg.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp():
                out = logits(model, x)
                loss = nn.functional.cross_entropy(out, y)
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
        hist["train_acc"].append(correct / max(n, 1))
        msg = f"    epoch {ep + 1}: train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.4f}"
        if val_loader is not None:
            v = evaluate(model, val_loader, device, num_classes, "val")
            hist["val_acc"].append(v["acc"])
            hist["val_macro_f1"].append(v["macro_f1"])
            hist["val_loss"].append(v["loss"])
            msg += f" | val acc {v['acc']:.4f} macro-F1 {v['macro_f1']:.4f}"
            if use_best and v["macro_f1"] > best_score:
                best_score, best_epoch, best_state = v["macro_f1"], ep + 1, _trainable_state(model)
        print(msg)
    if hist["skipped_nonfinite_batches"]:
        print(f"    WARNING: {hist['skipped_nonfinite_batches']} batches had a non-finite loss and were skipped")
    if use_best and best_state is not None and best_epoch != cfg.epochs:
        named = dict(model.named_parameters())
        with torch.no_grad():
            for k, v in best_state.items():
                named[k].copy_(v)
    info.update(history=hist, selected_epoch=best_epoch if use_best else cfg.epochs,
                selection="best val macro-F1" if use_best else "last epoch",
                seconds=round(time.time() - t0, 1))
    return info
