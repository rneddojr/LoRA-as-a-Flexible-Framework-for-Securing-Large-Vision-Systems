"""
Script Name : patch.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Universal adversarial patches with EOT: learned once on the train split,
    then applied to every split with a seeded placement.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import (Attack, load_artifact, quantize, register, save_artifact, save_png,
                   split_generator, stable_seed)


def add_args(p):
    g = p.add_argument_group("patch_circle / patch_square")
    g.add_argument("--patch_res", type=int, default=64, help="patch parameter resolution (px)")
    g.add_argument("--patch_scale", type=float, nargs=2, default=[0.10, 0.50], metavar=("MIN", "MAX"),
                   help="patch side / image side")
    g.add_argument("--patch_rot", type=float, default=22.5, help="max rotation (deg)")
    g.add_argument("--patch_epochs", type=int, default=5)
    g.add_argument("--patch_lr", type=float, default=0.05)
    g.add_argument("--patch_max_batches", type=int, default=400)
    g = p.add_argument_group("adv_patch / adv_patch_targeted (Brown et al. preset)")
    g.add_argument("--adv_patch_size", type=int, default=60,
                   help="nominal patch side in px on the 224 image (scaled 0.8-1.2x)")
    g.add_argument("--adv_patch_rot", type=float, default=30.0)
    g.add_argument("--adv_patch_epochs", type=int, default=20)
    g.add_argument("--adv_patch_lr", type=float, default=0.05)
    g.add_argument("--adv_patch_max_batches", type=int, default=200)
    g.add_argument("--target_class", default=None,
                   help="class name or index for *_targeted attacks (rp2_*_targeted: "
                        "least-likely class if omitted)")


def _cfg(atk, a):
    if atk.name.startswith("patch_"):
        return {"shape": atk.name.split("_")[1], "res": a.patch_res,
                "scale": [a.patch_scale[0], a.patch_scale[1]], "rot": a.patch_rot,
                "epochs": a.patch_epochs, "lr": a.patch_lr, "max_batches": a.patch_max_batches,
                "seed": a.seed}
    s = a.adv_patch_size / 224.0
    return {"shape": "square", "res": a.adv_patch_size, "scale": [0.8 * s, 1.2 * s],
            "rot": a.adv_patch_rot, "epochs": a.adv_patch_epochs, "lr": a.adv_patch_lr,
            "max_batches": a.adv_patch_max_batches, "seed": a.seed,
            "target_class": a.target_class if atk.targeted else None}


def make_mask(shape, p, device):
    if shape == "square":
        return torch.ones(1, 1, p, p, device=device)
    yy, xx = torch.meshgrid(torch.arange(p, device=device), torch.arange(p, device=device), indexing="ij")
    c = (p - 1) / 2.0
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (p / 2.0) ** 2).float().view(1, 1, p, p)


def sample_placements(n, cfg, gen, device):
    u = torch.rand(n, 4, generator=gen)
    lo, hi = cfg["scale"]
    s = lo + (hi - lo) * u[:, 0]
    ang = (2 * u[:, 1] - 1) * math.radians(cfg["rot"])
    reach = s * (math.sqrt(2) if cfg["shape"] == "square" else 1.0)
    lim = (1 - reach).clamp(min=0)
    cx, cy = (2 * u[:, 2] - 1) * lim, (2 * u[:, 3] - 1) * lim
    return [t.to(device) for t in (s, ang, cx, cy)]


def apply_patch(x, patch, mask, placements):
    s, ang, cx, cy = placements
    B, _, H, W = x.shape
    cos, sin = torch.cos(ang), torch.sin(ang)
    a11, a12, a21, a22 = cos / s, sin / s, -sin / s, cos / s
    theta = torch.stack([torch.stack([a11, a12, -(a11 * cx + a12 * cy)], 1),
                         torch.stack([a21, a22, -(a21 * cx + a22 * cy)], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, H, W), align_corners=False)
    p = F.grid_sample(patch.expand(B, -1, -1, -1), grid, align_corners=False)
    m = F.grid_sample(mask.expand(B, -1, -1, -1), grid, align_corners=False)
    return x * (1 - m) + p * m


def prepare(ctx, atk):
    a, dev = ctx.args, ctx.device
    cfg = _cfg(atk, a)
    target = ctx.resolve_target() if atk.targeted else None
    if atk.targeted and target is None:
        raise ValueError(f"{atk.name} needs --target_class")
    path = os.path.join(ctx.artifact_dir(), f"{atk.name}{a.suffix}.pt")
    patch = load_artifact(path, ctx, cfg)
    if patch is None:
        g = torch.Generator().manual_seed(stable_seed(a.seed, atk.name, "learn"))
        loader = DataLoader(ctx.train_dataset(), batch_size=a.batch_size, shuffle=True, generator=g,
                            num_workers=a.num_workers, pin_memory=dev.type == "cuda")
        mask = make_mask(cfg["shape"], cfg["res"], dev)
        w = (torch.rand(1, 3, cfg["res"], cfg["res"], generator=g) * 2 - 1).to(dev).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=cfg["lr"])
        rate = 0.0
        for ep in range(cfg["epochs"]):
            hit = seen = 0
            pbar = tqdm(loader, desc=f"    learn {atk.name} {ep + 1}/{cfg['epochs']}",
                        total=min(len(loader), cfg["max_batches"]), leave=False)
            for bi, (x, y, _) in enumerate(pbar):
                if bi >= cfg["max_batches"]:
                    break
                x, y = x.to(dev), y.to(dev)
                logits = ctx.model(apply_patch(x, torch.sigmoid(w), mask,
                                               sample_placements(x.size(0), cfg, g, dev)))
                if target is None:
                    loss = -F.cross_entropy(logits, y)
                    hit += (logits.argmax(1) != y).sum().item()
                else:
                    loss = F.cross_entropy(logits, torch.full_like(y, target))
                    hit += (logits.argmax(1) == target).sum().item()
                opt.zero_grad()
                loss.backward()
                opt.step()
                seen += y.numel()
                pbar.set_postfix(rate=f"{hit / seen:.3f}")
            rate = hit / max(seen, 1)
            print(f"    {atk.name} epoch {ep + 1}: train {'target' if target is not None else 'fooling'}"
                  f" rate {rate:.4f}")
        patch = torch.sigmoid(w).detach()
        save_artifact(patch, path, ctx, cfg, {"train_rate": rate, "target_index": target})
        save_png(quantize(patch)[0], path[:-3] + ".png")
        print(f"  saved {path}")
    ctx.state[("patch", atk.name)] = (patch.to(dev), make_mask(cfg["shape"], patch.shape[-1], dev), cfg,
                                      path)


def perturb(ctx, atk, x, y, idx, split):
    patch, mask, cfg, _ = ctx.state[("patch", atk.name)]
    with torch.no_grad():
        return apply_patch(x, patch, mask, sample_placements(x.size(0), cfg, split_generator(ctx, atk, split),
                                                             x.device))


def _params(name):
    def f(a):
        class _A:  # so _cfg can read the name/targeted flag
            pass
        t = _A()
        t.name, t.targeted = name, name.endswith("_targeted")
        return {**_cfg(t, a), "artifact": f"_artifacts/{name}{a.suffix}.pt", "learned_on": "train"}
    return f


for _name, _desc, _groups in [
        ("patch_circle", "universal circular EOT patch, learned on train", ("core", "patch")),
        ("patch_square", "universal square EOT patch, learned on train", ("core", "patch")),
        ("adv_patch", "Brown et al. patch preset (60 px, ±30°), learned on train", ("patch", "universal")),
        ("adv_patch_targeted", "targeted Brown patch (--target_class)", ("patch",))]:
    register(Attack(_name, "patch", _desc, perturb, prepare=prepare, params=_params(_name),
                    targeted=_name.endswith("_targeted")), *_groups)
