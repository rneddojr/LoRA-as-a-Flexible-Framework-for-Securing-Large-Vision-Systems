"""
Script Name : gradient.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Per-image white-box and score-based attacks in [0,1] pixel space
    (fgsm, pgd, apgd, square, cw, deepfool, etc.).

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Attack, register


def add_args(p):
    g = p.add_argument_group("L∞ / L2 gradient and score attacks")
    g.add_argument("--eps", type=float, default=8 / 255,
                   help="L∞ budget (pixel space) for fgsm, pgd, mifgsm, tpgd, apgd, square, autoattack")
    g.add_argument("--pgd_alpha", type=float, default=2 / 255)
    g.add_argument("--pgd_steps", type=int, default=10)
    g.add_argument("--pgd_restarts", type=int, default=1)
    g.add_argument("--mifgsm_steps", type=int, default=10)
    g.add_argument("--mifgsm_decay", type=float, default=1.0)
    g.add_argument("--tpgd_steps", type=int, default=20)
    g.add_argument("--apgd_steps", type=int, default=100)
    g.add_argument("--square_queries", type=int, default=1000,
                   help="Square attack query budget (AutoAttack itself uses 5000)")
    g.add_argument("--cw_c", type=float, default=1.0)
    g.add_argument("--cw_kappa", type=float, default=0.0)
    g.add_argument("--cw_steps", type=int, default=100)
    g.add_argument("--cw_lr", type=float, default=0.01)
    g.add_argument("--deepfool_steps", type=int, default=50)
    g.add_argument("--deepfool_overshoot", type=float, default=0.02)
    g.add_argument("--deepfool_candidates", type=int, default=10)
    g.add_argument("--hsv_eps", type=float, nargs=3, default=[0.05, 0.15, 0.10],
                   metavar=("H", "S", "V"), help="colorspace attack budgets")
    g.add_argument("--hsv_steps", type=int, default=20)
    g.add_argument("--hsv_lr", type=float, default=0.01)
    g.add_argument("--lpips_bound", type=float, default=0.2)
    g.add_argument("--lpips_steps", type=int, default=40)
    g.add_argument("--lpips_lr", type=float, default=0.005)
    g.add_argument("--pgdl2_eps", type=float, default=1.0, help="L2 budget (pixel space) for pgdl2")
    g.add_argument("--pgdl2_alpha", type=float, default=0.2)
    g.add_argument("--pgdl2_steps", type=int, default=10)
    g.add_argument("--ffgsm_alpha", type=float, default=10 / 255)
    g.add_argument("--jitter_steps", type=int, default=10)
    g.add_argument("--jitter_scale", type=float, default=10.0)
    g.add_argument("--jitter_std", type=float, default=0.1)
    g.add_argument("--tpgd_kl_steps", type=int, default=10)


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def _eps(a):
    return a.eps


def fgsm(ctx, atk, x, y, idx, split):
    x = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(F.cross_entropy(ctx.model(x), y), x)
    return (x.detach() + ctx.args.eps * g.sign()).clamp(0, 1)


def pgd(ctx, atk, x, y, idx, split):
    a, model = ctx.args, ctx.model
    eps = a.eps
    best = x.clone()
    best_loss = torch.full((x.size(0),), -float("inf"), device=x.device)
    fooled = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    for _ in range(a.pgd_restarts):
        adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(a.pgd_steps):
            adv.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(model(adv), y), adv)
            adv = adv.detach() + a.pgd_alpha * g.sign()
            adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
        with torch.no_grad():
            logits = model(adv)
            loss = F.cross_entropy(logits, y, reduction="none")
            succ = logits.argmax(1) != y
            take = (~fooled) & (succ | (loss > best_loss))
            best[take] = adv[take]
            best_loss = torch.where(take, loss, best_loss)
            fooled |= succ
    return best


def mifgsm(ctx, atk, x, y, idx, split):
    """Momentum iterative FGSM (Dong et al. 2018), step eps/4."""
    a, model = ctx.args, ctx.model
    eps, alpha = a.eps, a.eps / 4
    adv, mom = x.clone(), torch.zeros_like(x)
    for _ in range(a.mifgsm_steps):
        adv.requires_grad_(True)
        g, = torch.autograd.grad(F.cross_entropy(model(adv), y), adv)
        mom = a.mifgsm_decay * mom + g / (g.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        adv = adv.detach() + alpha * mom.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
    return adv.detach()


def tpgd(ctx, atk, x, y, idx, split):
    """Targeted PGD towards the least-likely class"""
    a, model = ctx.args, ctx.model
    eps, alpha = a.eps, a.eps / 4
    with torch.no_grad():
        target = model(x).argmin(1)
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(a.tpgd_steps):
        adv.requires_grad_(True)
        g, = torch.autograd.grad(F.cross_entropy(model(adv), target), adv)
        adv = adv.detach() - alpha * g.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
    return adv.detach()


def apgd(ctx, atk, x, y, idx, split):
    """APGD-CE from the official autoattack package; best_loss=True keeps the
    highest-loss point for every image (not the clean image on failure)."""
    from autoattack.autopgd_base import APGDAttack
    key = ("apgd", split)
    if key not in ctx.state:
        ctx.state[key] = APGDAttack(ctx.model, n_iter=ctx.args.apgd_steps, norm="Linf",
                                    eps=ctx.args.eps, loss="ce", n_restarts=1,
                                    seed=0, device=ctx.device)
    return ctx.state[key].perturb(x, y, best_loss=True).detach()


def square(ctx, atk, x, y, idx, split):
    """Square attack (Andriushchenko et al. 2020), official implementation."""
    from autoattack.square import SquareAttack
    key = ("square", split)
    if key not in ctx.state:
        ctx.state[key] = SquareAttack(ctx.model, p_init=0.8, n_queries=ctx.args.square_queries,
                                      eps=ctx.args.eps, norm="Linf", n_restarts=1, seed=0,
                                      verbose=False, device=ctx.device, resc_schedule=False)
    with torch.no_grad():
        return ctx.state[key].perturb(x, y).detach()


# Minimum-norm L2 (unbounded: no projection on save)

def cw(ctx, atk, x, y, idx, split):
    """Carlini & Wagner L2, fixed c, Adam in tanh space. Keeps the smallest
    successful example per image, else the last iterate."""
    a, model = ctx.args, ctx.model
    w = torch.atanh(2 * x.clamp(1e-6, 1 - 1e-6) - 1).detach().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=a.cw_lr)
    best = x.clone()
    best_l2 = torch.full((x.size(0),), float("inf"), device=x.device)
    one_hot = F.one_hot(y, ctx.num_classes).float()
    for _ in range(a.cw_steps):
        adv = 0.5 * (torch.tanh(w) + 1)
        logits = model(adv)
        real = (logits * one_hot).sum(1)
        other = ((1 - one_hot) * logits - one_hot * 1e4).max(1)[0]
        l2 = ((adv - x) ** 2).flatten(1).sum(1)
        loss = (l2 + a.cw_c * torch.clamp(real - other + a.cw_kappa, min=0)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            better = (logits.argmax(1) != y) & (l2 < best_l2)
            best_l2 = torch.where(better, l2, best_l2)
            best[better] = adv[better].detach()
    with torch.no_grad():
        never = torch.isinf(best_l2)
        best[never] = (0.5 * (torch.tanh(w) + 1))[never]
    return best


def deepfool(ctx, atk, x, y, idx, split):
    """DeepFool (Moosavi-Dezfooli et al. 2016), multi-class L2, restricted to
    the top-k candidate classes of the clean prediction."""
    a, model = ctx.args, ctx.model
    x0 = x.detach()
    with torch.no_grad():
        k = min(a.deepfool_candidates, ctx.num_classes)
        cand = model(x0).topk(k, dim=1).indices
    B = x0.size(0)
    r_tot = torch.zeros_like(x0)
    for _ in range(a.deepfool_steps):
        xi = (x0 + (1 + a.deepfool_overshoot) * r_tot).clamp(0, 1).requires_grad_(True)
        logits = model(xi)
        active = logits.argmax(1) == y
        if not active.any():
            break
        fy = logits.gather(1, y[:, None]).squeeze(1)
        gy = torch.autograd.grad(fy.sum(), xi, retain_graph=True)[0]
        best_ratio = torch.full((B,), float("inf"), device=x.device)
        best_w = torch.zeros_like(x0)
        for j in range(k):
            ck = cand[:, j]
            fk = logits.gather(1, ck[:, None]).squeeze(1)
            gk = torch.autograd.grad(fk.sum(), xi, retain_graph=j < k - 1)[0]
            wv = gk - gy
            ratio = (fk - fy).detach().abs() / (wv.flatten(1).norm(dim=1) + 1e-8)
            ratio[ck == y] = float("inf")
            upd = ratio < best_ratio
            best_ratio = torch.where(upd, ratio, best_ratio)
            best_w[upd] = wv[upd]
        wn = best_w.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8
        r_i = (best_ratio.view(-1, 1, 1, 1) + 1e-4) * best_w / wn
        r_i[~active] = 0
        r_i[torch.isinf(best_ratio)] = 0
        r_tot = (r_tot + r_i).detach()
    return (x0 + (1 + a.deepfool_overshoot) * r_tot).clamp(0, 1).detach()


def _rgb_to_hsv(rgb):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    maxc = rgb.max(1, keepdim=True)[0]
    minc = rgb.min(1, keepdim=True)[0]
    d = maxc - minc + 1e-8
    s = (maxc - minc) / (maxc + 1e-8)
    rc, gc, bc = (maxc - r) / d, (maxc - g) / d, (maxc - b) / d
    h = torch.where(r == maxc, bc - gc, torch.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    return torch.cat([(h / 6.0) % 1.0, s, maxc], 1)


def _hsv_to_rgb(hsv):
    h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]
    h6 = h * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    rgb = torch.zeros_like(hsv)
    for k, (r, g, b) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = (i == k).float()
        rgb = rgb + torch.cat([r * m, g * m, b * m], 1)
    return rgb


def colorspace(ctx, atk, x, y, idx, split):
    """Adam ascent on a bounded hue / saturation / value shift."""
    a, model = ctx.args, ctx.model
    hsv0 = _rgb_to_hsv(x).detach()
    eps = torch.tensor(a.hsv_eps, device=x.device).view(1, 3, 1, 1)
    d = torch.zeros_like(hsv0, requires_grad=True)
    opt = torch.optim.Adam([d], lr=a.hsv_lr)

    def render(delta):
        hsv = hsv0 + delta.clamp(-eps, eps)
        hsv = torch.cat([hsv[:, :1] % 1.0, hsv[:, 1:].clamp(0, 1)], 1)
        return _hsv_to_rgb(hsv).clamp(0, 1)

    for _ in range(a.hsv_steps):
        loss = -F.cross_entropy(model(render(d)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return render(d)


def lpips_attack(ctx, atk, x, y, idx, split):
    """Perceptually bounded attack: CE ascent with a penalty above
    --lpips_bound """
    a, model = ctx.args, ctx.model
    if "lpips_fn" not in ctx.state:
        try:
            import lpips
            ctx.state["lpips_fn"] = lpips.LPIPS(net="squeeze", verbose=False).to(ctx.device).eval()
        except ImportError as e:
            print(f"Import failed: {e}")
            ctx.state["lpips_fn"] = None
    fn = ctx.state["lpips_fn"]
    blur = nn.AvgPool2d(4, stride=2, padding=1)

    def dist(u, v):
        return fn(u * 2 - 1, v * 2 - 1).mean() if fn is not None else ((blur(u) - blur(v)) ** 2).mean()

    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=a.lpips_lr)
    for _ in range(a.lpips_steps):
        adv = (x + delta).clamp(0, 1)
        loss = -F.cross_entropy(model(adv), y) + 100 * torch.clamp(dist(adv, x) - a.lpips_bound, min=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            dd = dist((x + delta).clamp(0, 1), x)
            if dd > a.lpips_bound * 1.5:
                delta.mul_(a.lpips_bound / (dd + 1e-8))
    with torch.no_grad():
        return (x + delta).clamp(0, 1)


# torchattacks implementations (pgdl2, ffgsm, jitter, tpgd_kl).

def _ta(name, build):
    def run(ctx, atk, x, y, idx, split):
        key = ("ta", name)
        if key not in ctx.state:
            import torchattacks
            ctx.state[key] = build(torchattacks, ctx.model, ctx.args)
            ctx.state[key].set_model_training_mode(model_training=False)
        return ctx.state[key](x, y).detach()
    return run


pgdl2 = _ta("pgdl2", lambda ta, m, a: ta.PGDL2(m, eps=a.pgdl2_eps, alpha=a.pgdl2_alpha,
                                               steps=a.pgdl2_steps, random_start=True))
ffgsm = _ta("ffgsm", lambda ta, m, a: ta.FFGSM(m, eps=a.eps, alpha=a.ffgsm_alpha))
jitter = _ta("jitter", lambda ta, m, a: ta.Jitter(m, eps=a.eps, alpha=a.eps / 4, steps=a.jitter_steps,
                                                  scale=a.jitter_scale, std=a.jitter_std,
                                                  random_start=True))
tpgd_kl = _ta("tpgd_kl", lambda ta, m, a: ta.TPGD(m, eps=a.eps, alpha=a.eps / 4, steps=a.tpgd_kl_steps))


_L = "gradient"
register(Attack("fgsm", _L, "FGSM, L∞ --eps", fgsm, linf=_eps,
                params=lambda a: {"eps": a.eps}), "core", "gradient", "linf")
register(Attack("pgd", _L, "PGD, L∞ --eps, random start", pgd, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.pgd_alpha, "steps": a.pgd_steps,
                                  "restarts": a.pgd_restarts}), "core", "gradient", "linf")
register(Attack("mifgsm", _L, "momentum iterative FGSM, L∞ --eps", mifgsm, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.eps / 4, "steps": a.mifgsm_steps,
                                  "decay": a.mifgsm_decay}), "gradient", "linf", "gradient_extra")
register(Attack("tpgd", _L, "targeted PGD to least-likely class, L∞ --eps", tpgd, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.eps / 4, "steps": a.tpgd_steps}),
         "gradient", "linf")
register(Attack("apgd", _L, "APGD-CE (official autoattack), L∞ --eps", apgd, linf=_eps,
                params=lambda a: {"eps": a.eps, "n_iter": a.apgd_steps}), "gradient", "linf")
register(Attack("square", _L, "Square attack, score-based, L∞ --eps", square, linf=_eps,
                params=lambda a: {"eps": a.eps, "n_queries": a.square_queries}), "gradient", "linf")
register(Attack("cw", _L, "Carlini-Wagner L2 (unbounded)", cw,
                params=lambda a: {"c": a.cw_c, "kappa": a.cw_kappa, "steps": a.cw_steps,
                                  "lr": a.cw_lr}), "gradient", "l2")
register(Attack("deepfool", _L, "DeepFool, multi-class L2 (unbounded)", deepfool,
                params=lambda a: {"steps": a.deepfool_steps, "overshoot": a.deepfool_overshoot,
                                  "candidates": a.deepfool_candidates}), "gradient", "l2")
register(Attack("colorspace", _L, "bounded HSV shift", colorspace,
                params=lambda a: {"hsv_eps": a.hsv_eps, "steps": a.hsv_steps, "lr": a.hsv_lr}),
         "gradient")
register(Attack("lpips", _L, "perceptually bounded (LPIPS)", lpips_attack,
                params=lambda a: {"bound": a.lpips_bound, "steps": a.lpips_steps, "lr": a.lpips_lr,
                                  "distance": "lpips-squeeze" if _has("lpips") else "blurred-L2 proxy"}),
         "gradient")
register(Attack("pgdl2", _L, "PGD L2 (torchattacks), --pgdl2_eps", pgdl2,
                params=lambda a: {"eps_l2": a.pgdl2_eps, "alpha": a.pgdl2_alpha, "steps": a.pgdl2_steps}),
         "gradient", "l2", "gradient_extra")
register(Attack("ffgsm", _L, "fast FGSM with random start (torchattacks), L∞ --eps", ffgsm, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.ffgsm_alpha}), "gradient", "linf", "gradient_extra")
register(Attack("jitter", _L, "Jitter attack (torchattacks), L∞ --eps", jitter, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.eps / 4, "steps": a.jitter_steps,
                                  "scale": a.jitter_scale, "std": a.jitter_std}),
         "gradient", "linf", "gradient_extra")
register(Attack("tpgd_kl", _L, "TRADES-KL PGD (torchattacks TPGD), L∞ --eps", tpgd_kl, linf=_eps,
                params=lambda a: {"eps": a.eps, "alpha": a.eps / 4, "steps": a.tpgd_kl_steps}),
         "gradient", "linf", "gradient_extra")
