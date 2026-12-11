"""
Script Name : rp2.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    RP2 physical perturbations (poster and sticker masks, EOT), optimised per image.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .base import Attack, register, stable_seed


def add_args(p):
    g = p.add_argument_group("rp2_poster / rp2_sticker")
    g.add_argument("--rp2_steps", type=int, default=300)
    g.add_argument("--rp2_lr", type=float, default=0.01)
    g.add_argument("--rp2_eot", type=int, default=10, help="EOT samples per step")
    g.add_argument("--rp2_eps", type=float, default=0.15, help="L∞ bound inside the mask")
    g.add_argument("--rp2_nps", type=float, default=0.1)
    g.add_argument("--rp2_tv", type=float, default=0.3)
    g.add_argument("--rp2_stickers", type=int, default=4)
    g.add_argument("--rp2_sticker_size", type=float, default=0.12, help="sticker side / image side")
    g.add_argument("--rp2_batch_size", type=int, default=4, help="RP2 is memory-heavy")


def poster_mask(h, w, device, margin=0.05):
    m = int(min(h, w) * margin)
    mask = torch.zeros(1, 1, h, w, device=device)
    mask[:, :, m:h - m, m:w - m] = 1.0
    return mask


def sticker_mask(h, w, device, n, frac, rng):
    mask = torch.zeros(1, 1, h, w, device=device)
    s = int(min(h, w) * frac)
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    for _ in range(n):
        y, x = rng.randint(0, h - s), rng.randint(0, w - s)
        if rng.rand() > 0.5:
            mask[:, :, y:y + s, x:x + s] = 1.0
        else:
            circle = ((yy - (y + s // 2)) ** 2 + (xx - (x + s // 2)) ** 2) <= (s // 2) ** 2
            mask[0, 0] = torch.maximum(mask[0, 0], circle.float())
    return mask


def physical_transform(x):
    B = x.size(0)
    dev = x.device
    angle = float(torch.empty(1).uniform_(-15, 15))
    scale = float(torch.empty(1).uniform_(0.85, 1.15))
    c, s = np.cos(np.radians(angle)) * scale, np.sin(np.radians(angle)) * scale
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    theta[:, :, 2] = torch.empty(B, 2).uniform_(-0.05, 0.05).to(dev)
    out = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                        align_corners=False, mode="bilinear", padding_mode="border")
    bright = float(torch.empty(1).uniform_(0.7, 1.3))
    contrast = float(torch.empty(1).uniform_(0.7, 1.3))
    mu = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mu) * contrast + mu * bright
    out = out + torch.randn(out.shape).to(dev) * float(torch.empty(1).uniform_(0.01, 0.04))
    return out.clamp(0, 1)


def printable_palette(device, n_colors=30):
    cols = np.array([[r, g, b] for r in np.linspace(0, 1, 6) for g in np.linspace(0, 1, 5)
                     for b in np.linspace(0, 1, 5)])
    idx = np.linspace(0, len(cols) - 1, n_colors).astype(int)
    return torch.tensor(cols[idx], dtype=torch.float32, device=device)


def nps_loss(images, palette, mask):
    pix = images.permute(0, 2, 3, 1).reshape(-1, 3)
    sel = mask.expand(images.size(0), 1, *images.shape[2:]).reshape(-1) > 0
    pix = pix[sel]
    if pix.numel() == 0:
        return images.sum() * 0
    return ((pix[:, None] - palette[None]) ** 2).sum(2).min(1)[0].mean()


def tv_loss(d):
    return (d[:, :, 1:] - d[:, :, :-1]).abs().mean() + (d[:, :, :, 1:] - d[:, :, :, :-1]).abs().mean()


def perturb(ctx, atk, x, y, idx, split):
    a, model, dev = ctx.args, ctx.model, x.device
    B, _, H, W = x.shape
    if atk.name.startswith("rp2_poster"):
        mask = poster_mask(H, W, dev).expand(B, 1, H, W)
    else:
        mask = torch.cat([sticker_mask(H, W, dev, a.rp2_stickers, a.rp2_sticker_size,
                                       np.random.RandomState(stable_seed(a.seed, atk.name, split, int(i))))
                          for i in idx.tolist()], 0)
    target = None
    if atk.targeted:
        t = ctx.resolve_target()
        with torch.no_grad():
            target = torch.full_like(y, t) if t is not None else model(x).argmin(1)
    palette = printable_palette(dev) if a.rp2_nps > 0 else None
    eps = a.rp2_eps

    delta = torch.empty_like(x).uniform_(-0.01, 0.01).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=a.rp2_lr)
    best_score = torch.full((B,), -float("inf"), device=dev)
    best_succ = torch.zeros(B, dtype=torch.bool, device=dev)
    best = x.clone()
    for _ in range(a.rp2_steps):
        md = delta.clamp(-eps, eps) * mask
        adv = (x + md).clamp(0, 1)
        cls = 0.0
        for _ in range(a.rp2_eot):
            logits = model(physical_transform(adv))
            # loss is MINIMISED: untargeted → −CE(true), targeted → CE(target)
            cls = cls + (F.cross_entropy(logits, target) if target is not None
                         else -F.cross_entropy(logits, y))
        loss = cls / a.rp2_eot + a.rp2_tv * tv_loss(md)
        if palette is not None:
            loss = loss + a.rp2_nps * nps_loss(adv, palette, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            adv = (x + delta.clamp(-eps, eps) * mask).clamp(0, 1)
            logits = model(adv)
            if target is not None:
                score, succ = -F.cross_entropy(logits, target, reduction="none"), logits.argmax(1) == target
            else:
                score, succ = F.cross_entropy(logits, y, reduction="none"), logits.argmax(1) != y
            take = (succ & ~best_succ) | ((succ == best_succ) & (score > best_score))
            best_score = torch.where(take, score, best_score)
            best_succ |= succ
            best[take] = adv[take]
    return best


def _params(a):
    return {"steps": a.rp2_steps, "lr": a.rp2_lr, "eot": a.rp2_eot, "eps": a.rp2_eps,
            "lambda_nps": a.rp2_nps, "lambda_tv": a.rp2_tv, "stickers": a.rp2_stickers,
            "sticker_size": a.rp2_sticker_size, "target_class": a.target_class}


for _name in ("rp2_poster", "rp2_sticker", "rp2_poster_targeted", "rp2_sticker_targeted"):
    register(Attack(_name, "rp2", f"RP2 {_name[4:].replace('_', ' ')} (EOT, NPS, TV), L∞ --rp2_eps in mask",
                    perturb, linf=lambda a: a.rp2_eps, params=_params,
                    batch_size=lambda a: min(a.batch_size, a.rp2_batch_size),
                    targeted=_name.endswith("_targeted")),
             "rp2")
