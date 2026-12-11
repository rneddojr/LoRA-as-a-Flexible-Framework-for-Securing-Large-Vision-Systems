"""
Script Name : uap.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Universal adversarial perturbation: learned once on the train split and
    added to every image.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import Attack, load_artifact, register, save_artifact, stable_seed


def add_args(p):
    g = p.add_argument_group("uap")
    g.add_argument("--uap_eps", type=float, default=8 / 255, help="L∞ budget of δ (default 8/255)")
    g.add_argument("--uap_epochs", type=int, default=10)
    g.add_argument("--uap_target_fooling", type=float, default=0.8)
    g.add_argument("--uap_step_frac", type=float, default=0.01,
                   help="step size per batch as a fraction of --uap_eps")


def _cfg(a):
    return {"eps": a.uap_eps, "epochs": a.uap_epochs, "target_fooling": a.uap_target_fooling,
            "step_frac": a.uap_step_frac, "seed": a.seed}


def prepare(ctx, atk):
    a, dev, model = ctx.args, ctx.device, ctx.model
    cfg = _cfg(a)
    path = os.path.join(ctx.artifact_dir(), f"{atk.name}{a.suffix}.pt")
    delta = load_artifact(path, ctx, cfg)
    if delta is None:
        g = torch.Generator().manual_seed(stable_seed(a.seed, atk.name, "learn"))
        loader = DataLoader(ctx.train_dataset(), batch_size=a.batch_size, shuffle=True, generator=g,
                            num_workers=a.num_workers, pin_memory=dev.type == "cuda")
        eps, alpha = a.uap_eps, a.uap_eps * a.uap_step_frac
        delta = torch.zeros(1, 3, 224, 224, device=dev)
        best_fr, best = -1.0, delta.clone()
        for ep in range(a.uap_epochs):
            fooled = correct = 0
            for x, y, _ in tqdm(loader, desc=f"    learn uap {ep + 1}/{a.uap_epochs}", leave=False):
                x, y = x.to(dev), y.to(dev)
                with torch.no_grad():
                    ok = model(x).argmax(1) == y
                if not ok.any():
                    continue
                correct += int(ok.sum())
                d = delta.clone().requires_grad_(True)
                logits = model((x[ok] + d).clamp(0, 1))
                grad, = torch.autograd.grad(F.cross_entropy(logits, y[ok]), d)
                with torch.no_grad():
                    fooled += int((logits.argmax(1) != y[ok]).sum())
                    delta = (delta + alpha * grad.sign()).clamp(-eps, eps)
            fr = fooled / max(correct, 1)
            print(f"    uap epoch {ep + 1}: train fooling rate {fr:.4f}")
            if fr > best_fr:
                best_fr, best = fr, delta.clone()
            if fr >= a.uap_target_fooling:
                break
        delta = best
        save_artifact(delta, path, ctx, cfg, {"train_fooling_rate": best_fr})
        print(f"  saved {path}")
    if float(delta.abs().max()) > a.uap_eps + 1e-6:
        raise ValueError(f"{path}: |δ| exceeds --uap_eps; pass --relearn")
    ctx.state[("uap", atk.name)] = delta.to(dev)


def perturb(ctx, atk, x, y, idx, split):
    return (x + ctx.state[("uap", atk.name)]).clamp(0, 1)


register(Attack("uap", "uap", "universal perturbation, L∞ --uap_eps, learned on train", perturb,
                prepare=prepare, linf=lambda a: a.uap_eps,
                params=lambda a: {**_cfg(a), "artifact": f"_artifacts/uap{a.suffix}.pt",
                                  "learned_on": "train"}),
         "universal")
