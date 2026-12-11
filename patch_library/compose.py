"""
Script Name : compose.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Merge methods for a set of patches: sum, average, TIES, RegMean. The result
    depends only on the set; required patches (a core) are always added whole.

Usage:
    Imported by the patch_library scripts.
"""

from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import adversarial as A

METHODS = ("sum", "average", "ties", "regmean")
GRAM_FORMAT = "patch_library.grams/1"


def _rows(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The vectors the layer's LoRA A acts on: features for Linear, unfolded patches for Conv2d."""
    if isinstance(mod, nn.Conv2d):
        u = F.unfold(x, mod.kernel_size, dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
        return u.transpose(1, 2).reshape(-1, u.shape[1])
    return x.reshape(-1, x.shape[-1])


def add_compose_args(p, method: bool = True):
    g = p.add_argument_group("recomposition (how a set of patches becomes one model)")
    if method:
        g.add_argument("--method", default="sum", choices=METHODS,
                       help="sum: W0 + Σ ΔW (default); average: the sum / N; ties: TIES-merging; "
                            "regmean: per-layer least squares on each patch's own layer inputs")
    g.add_argument("--merge_scale", type=float, default=1.0,
                   help="multiply the merged ΔW of average / ties / regmean by this")
    g.add_argument("--ties_density", type=float, default=0.2,
                   help="ties: share of each patch's ΔW entries that is kept (largest magnitude)")
    g.add_argument("--regmean_alpha", type=float, default=0.9,
                   help="regmean: off-diagonal entries of each Gram matrix are multiplied by this (1 = plain "
                        "least squares; lower is more stable and closer to a per-input-direction average)")
    g.add_argument("--gram_images", type=int, default=512,
                   help="training images used for a patch's Gram matrices when they have to be computed")


def options(a) -> dict:
    return {"merge_scale": getattr(a, "merge_scale", 1.0), "ties_density": getattr(a, "ties_density", 0.2),
            "regmean_alpha": getattr(a, "regmean_alpha", 0.9)}


def ties_merge(deltas: Dict[str, Dict[str, torch.Tensor]], weights: Dict[str, float],
               density: float = 0.2, scale: float = 1.0) -> Dict[str, torch.Tensor]:
    """TIES: trim each patch to its largest entries, elect a sign per entry, mean of the agreeing entries."""
    if not 0 < density <= 1:
        raise ValueError(f"ties_density must be in (0, 1], got {density}")
    names = sorted(deltas)
    thr = {}
    for n in names:
        flat = torch.cat([v.abs().flatten() for v in deltas[n].values()])
        keep = max(1, int(round(density * flat.numel())))
        thr[n] = float(torch.kthvalue(flat, flat.numel() - keep + 1).values) if keep < flat.numel() else 0.0
    out = {}
    for k in sorted({k for n in names for k in deltas[n]}):
        t = torch.stack([weights[n] * torch.where(deltas[n][k].abs() >= thr[n], deltas[n][k],
                                                  torch.zeros_like(deltas[n][k]))
                         for n in names if k in deltas[n]])
        sign = torch.sign(t.sum(0))
        agree = (torch.sign(t) == sign) & (t != 0)
        out[k] = scale * (t * agree).sum(0) / agree.sum(0).clamp(min=1)
    return out


def regmean_merge(deltas: Dict[str, Dict[str, torch.Tensor]], grams: Dict[str, Dict[str, torch.Tensor]],
                  weights: Dict[str, float], alpha: float = 0.9, scale: float = 1.0, ridge: float = 1e-6,
                  device="cpu") -> Dict[str, torch.Tensor]:
    """RegMean per layer: ΔW = (Σ w_i ΔW_i G_i)(Σ w_i G_i)⁻¹; weighted mean where a tensor has no Gram matrix."""
    if not 0 <= alpha <= 1:
        raise ValueError(f"regmean_alpha must be in [0, 1], got {alpha}")
    names = sorted(deltas)
    out = {}
    for k in sorted({k for n in names for k in deltas[n]}):
        have = [n for n in names if k in deltas[n]]
        wsum = sum(weights[n] for n in have)
        if not all(k in grams[n] for n in have) or wsum == 0:
            out[k] = scale * sum(weights[n] * deltas[n][k] for n in have) / (wsum or 1.0)
            continue
        shape = deltas[have[0]][k].shape
        g_sum = lhs = None
        for n in have:
            g = grams[n][k].to(device).double()
            d = deltas[n][k].to(device).double().reshape(shape[0], -1)
            if g.shape != (d.shape[1], d.shape[1]):
                raise ValueError(f"{n}: Gram matrix of {k} is {tuple(g.shape)}, the layer has {d.shape[1]} inputs")
            g = alpha * g + (1 - alpha) * torch.diag(torch.diagonal(g))
            g_sum = weights[n] * g if g_sum is None else g_sum + weights[n] * g
            lhs = weights[n] * (d @ g) if lhs is None else lhs + weights[n] * (d @ g)
        g_sum = g_sum + ridge * torch.diagonal(g_sum).mean() * torch.eye(g_sum.shape[0], dtype=g_sum.dtype,
                                                                         device=g_sum.device)
        x = torch.linalg.solve(g_sum, lhs.T).T          # G is symmetric: X G = L  ⇔  G Xᵀ = Lᵀ
        out[k] = (scale * x).reshape(shape).float().cpu()
    return out


def compose_state(lib, base_state: Dict[str, torch.Tensor], names: Iterable[str], method: str = "sum",
                  weights: Optional[Dict[str, float]] = None, opts: Optional[dict] = None,
                  device="cpu") -> Dict[str, torch.Tensor]:
    """The composed state dict of 'names' under 'method'."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} (choose from {METHODS})")
    names = lib.closure(names)
    weights = dict(weights or {})
    cores = sorted({r for n in names for r in lib.closure([n]) if r != n})   # required by another patch in the set
    names = [n for n in names if n not in cores]                             # the patches the method combines
    if method == "sum" or len(names) <= 1:
        return lib.compose(base_state, names + cores, weights)
    o = {"merge_scale": 1.0, "ties_density": 0.2, "regmean_alpha": 0.9, **(opts or {})}
    w = {n: float(weights.get(n, 1.0)) for n in names}
    if cores:
        base_state = lib.compose(base_state, cores, weights)
    deltas = {n: lib.deltas(n) for n in names}
    if method == "average":
        tot = sum(w.values()) or 1.0
        return _add(base_state, {k: sum(o["merge_scale"] * w[n] / tot * deltas[n][k] for n in names if k in deltas[n])
                                 for k in sorted({k for n in names for k in deltas[n]})})
    if method == "ties":
        merged = ties_merge(deltas, w, o["ties_density"], o["merge_scale"])
    else:
        missing = [n for n in names if not lib.has_grams(n)]
        if missing:
            raise FileNotFoundError(f"no Gram matrices for {', '.join(missing)} in {lib.root}; run "
                                    f"patch_library/library_compose.py grams (they need the training data)")
        grams = {n: lib.load_grams(n)["grams"] for n in names}
        merged = regmean_merge(deltas, grams, w, o["regmean_alpha"], o["merge_scale"], device=device)
    return _add(base_state, merged)


def _add(state: Dict[str, torch.Tensor], deltas: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in state.items()}
    for k, d in deltas.items():
        out[k] = (out[k].float() + d).to(out[k].dtype)
    return out


def delta_norm(lib, names: Iterable[str], weights: Optional[Dict[str, float]] = None) -> float:
    """‖Σ w_i ΔW_i‖_F over every changed tensor."""
    acc: Dict[str, torch.Tensor] = {}
    for n in sorted(set(names)):
        w = float((weights or {}).get(n, 1.0))
        for k, d in lib.deltas(n).items():
            acc[k] = acc[k] + w * d.double() if k in acc else w * d.double()
    return float(sum(float(d.pow(2).sum()) for d in acc.values()) ** 0.5)


def state_delta_norm(state: Dict[str, torch.Tensor], base_state: Dict[str, torch.Tensor]) -> float:
    """‖W − W0‖_F between a composed state and the base."""
    tot = 0.0
    for k, v in state.items():
        if v.is_floating_point():
            tot += float((v.double() - base_state[k].double()).pow(2).sum())
    return tot ** 0.5


# Gram matrices of a patch (for regmean), computed from base + that patch only
def _patch_batches(S, lib, name: str, n_images: int, seed: int, model, px):
    from elytra import data as D
    from elytra import models as M
    a, e = S.args, lib.entry(name)
    clean = D.clean_dataset(a.data_root, "train", S.c2i, a.model_type, a.source)
    if e.get("threat"):                      # adversarially trained: attack base + patch on the fly
        st = e["threat"]
        t = A.Threat(**{**st, "scale": tuple(st["scale"])})
        sub = A.subset(clean, n_images, seed)
        ld = A.loader(sub, a.batch_size, False, 0, a.num_workers)
        f = lambda z: M.logits(model, px.norm(z))
        on = " + ".join(["base"] + lib.closure([name]))
        desc = f"{len(sub)} clean train images + the same under {t.name} (train settings) against {on}"

        def gen():
            for b, (x, y, _) in enumerate(ld):
                x, y = x.to(S.device), y.to(S.device)
                yield x
                torch.manual_seed(A.stable_seed(seed, "grams", name, b))
                with torch.enable_grad():
                    adv = A.perturb(f, px.to01(x), y, t, train=True)
                yield px.norm(adv)
        return gen(), desc
    atk = e["attack"]
    half = max(1, n_images // 2)
    ads = D.attack_dataset(a.adv_root, a.model_type, a.source, atk, "train", S.c2i, required=False)
    sets = [A.subset(clean, half if ads is not None else n_images, seed)]
    if ads is not None:
        sets.append(A.subset(ads, n_images - half, seed))
        desc = f"{len(sets[0])} clean + {len(sets[1])} stored '{atk}' train images"
    else:
        print(f"    WARNING: no stored train set for '{atk}'; Gram matrices of {name} use clean images only")
        desc = f"{len(sets[0])} clean train images (no stored '{atk}' train set)"

    def gen():
        for ds in sets:
            for x, _, _ in A.loader(ds, a.batch_size, False, 0, a.num_workers):
                yield x.to(S.device)
    return gen(), desc


def compute_grams(S, lib, name: str, n_images: int = 512, seed: Optional[int] = None,
                  max_rows: int = 4096) -> dict:
    """E[x xᵀ] of the input of every LoRA layer of 'name', in the model base + this patch, on its own data."""
    from elytra import models as M
    a = S.args
    seed = a.seed if seed is None else seed
    patch = lib.load(name)
    keys = sorted(patch["lora"])
    if not keys:
        raise ValueError(f"{name} has no LoRA layers; nothing to measure")
    model = M.load_model(lib.compose(S.base_state, [name]), a.model_type, S.num_classes, S.device)
    px = A.Pixels(a.model_type, S.device)
    acc, count, hooks, on = {}, {}, [], [False]
    g = torch.Generator(device="cpu").manual_seed(A.stable_seed(seed, "gram_rows", name))

    def hook(key, mod):
        def f(_m, inp, _out):
            if not on[0]:
                return
            r = _rows(mod, inp[0].detach()).double()
            if r.shape[0] > max_rows:
                r = r[torch.randperm(r.shape[0], generator=g)[:max_rows].to(r.device)]
            acc[key] = acc[key] + r.T @ r if key in acc else r.T @ r
            count[key] = count.get(key, 0) + r.shape[0]
        return f
    for k in keys:
        mod = model.get_submodule(k[:-len(".weight")])
        hooks.append(mod.register_forward_hook(hook(k, mod)))
    batches, desc = _patch_batches(S, lib, name, n_images, seed, model, px)
    try:
        for x in batches:
            on[0] = True
            with torch.no_grad():
                M.logits(model, x)
            on[0] = False
    finally:
        for h in hooks:
            h.remove()
    grams, pr = {}, {}
    for k in keys:
        m = acc[k] / count[k]
        grams[k] = m.float().cpu()
        pr[k] = float(torch.diagonal(m).sum() ** 2 / m.pow(2).sum().clamp(min=1e-300))
    dims = {k: int(grams[k].shape[0]) for k in keys}
    meta = {"patch": name, "patch_added": lib.entry(name).get("added"), "images_requested": n_images, "data": desc,
            "seed": seed, "max_rows_per_batch": max_rows, "rows": count, "dims": dims,
            "participation_ratio": pr}
    del model
    return {"format": GRAM_FORMAT, "meta": meta, "grams": grams}


def gram_summary(meta: dict) -> dict:
    """Effective input dimension (participation ratio of E[x xᵀ]) across a patch's LoRA layers."""
    pr, dims = meta["participation_ratio"], meta["dims"]
    rel = sorted(pr[k] / dims[k] for k in pr)
    vals = sorted(pr.values())
    kmin = min(pr, key=lambda k: pr[k])
    return {"images_requested": meta["images_requested"], "data": meta["data"], "layers": len(pr),
            "effective_dim_median": vals[len(vals) // 2], "effective_dim_min": pr[kmin],
            "effective_dim_min_layer": kmin, "effective_dim_min_layer_dims": dims[kmin],
            "effective_dim_share_median": rel[len(rel) // 2]}


def store_grams(S, lib, name: str, n_images: int = 512, seed: Optional[int] = None) -> dict:
    obj = compute_grams(S, lib, name, n_images, seed)
    s = gram_summary(obj["meta"])
    lib.save_grams(name, obj, s)
    print(f"    Gram matrices of {name}: {s['layers']} layers on {s['data']}; effective input dimension "
          f"median {s['effective_dim_median']:.1f}, smallest {s['effective_dim_min']:.1f} of "
          f"{s['effective_dim_min_layer_dims']} ({s['effective_dim_min_layer']})")
    return s


def ensure_grams(S, lib, names: List[str], n_images: int = 512) -> None:
    """Compute and store the Gram matrices of the patches that lack them."""
    for n in names:
        if not lib.has_grams(n):
            print(f"  computing Gram matrices for {n} ({n_images} images)")
            store_grams(S, lib, n, n_images)
