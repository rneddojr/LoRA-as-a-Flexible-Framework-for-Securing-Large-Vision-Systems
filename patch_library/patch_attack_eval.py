"""
Script Name : patch_attack_eval.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    A stronger patch-attack test for exported models: a cascade of attacks on
    the surviving images and, with --universal, a patch learned against each model.

Usage:
    python patch_library/patch_attack_eval.py --model_type deit3_base --name strong_patch --checkpoints LABEL=<model.pth> ...
"""

import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from tqdm import tqdm

from elytra import cli
from elytra import data as D
from elytra import models as M
from elytra.runs import read_json, write_json
from patch_library import adversarial as A

DEFAULT_OUT = "./results/patch_attack_eval/{model}/{name}"
LOSSES = ["ce", "margin"]


def sample_geometry(b, h, w, scale, largest=False):
    hi = torch.full((b,), float(scale[1]))
    side = ((hi if largest else torch.empty(b).uniform_(scale[0], scale[1])) * min(h, w)).round().clamp(min=2)
    circle = torch.rand(b) < 0.5
    return side, circle


def random_position(side, h, w):
    b = side.numel()
    top = (torch.rand(b) * (h - side + 1)).floor()
    left = (torch.rand(b) * (w - side + 1)).floor()
    return top, left


def salient_position(g, side):
    """For each image, the top-left corner of the side×side window with the largest summed
    |gradient| (g: (B,C,H,W) gradient of the loss w.r.t. the clean pixels)."""
    sal = g.abs().sum(1, keepdim=True)
    tops, lefts = [], []
    for i in range(sal.size(0)):
        k = int(side[i])
        win = F.avg_pool2d(sal[i:i + 1], k, stride=1)
        j = int(win.flatten().argmax())
        tops.append(j // win.size(-1))
        lefts.append(j % win.size(-1))
    return torch.tensor(tops).float(), torch.tensor(lefts).float()


def make_mask(side, top, left, circle, h, w, dev):
    b = side.numel()
    yy = torch.arange(h, device=dev).view(1, h, 1).float()
    xx = torch.arange(w, device=dev).view(1, 1, w).float()
    side, top, left, circle = (v.to(dev).view(b, 1, 1) for v in (side, top, left, circle))
    sq = (yy >= top) & (yy < top + side) & (xx >= left) & (xx < left + side)
    cy, cx, r = top + side / 2 - 0.5, left + side / 2 - 0.5, side / 2
    ci = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    return torch.where(circle, ci, sq).unsqueeze(1).float()


def attack_loss(out, y, kind):
    if kind == "ce":
        return F.cross_entropy(out, y)
    true = out.gather(1, y.view(-1, 1)).squeeze(1)
    other = out.masked_fill(F.one_hot(y, out.size(1)).bool(), float("-inf")).max(1).values
    return (other - true).sum()


def patch_pgd(f, x, y, m, steps, alpha, loss):
    """PGD inside the mask m with a cosine step size (alpha → alpha/10). Returns a bool per
    image: was the model fooled at any step (including the random start and the last step)."""
    adv = x * (1 - m) + torch.rand_like(x) * m
    fooled = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    for s in range(steps):
        adv.requires_grad_(True)
        out = f(adv)
        fooled |= out.argmax(1) != y
        g, = torch.autograd.grad(attack_loss(out, y, loss), adv)
        a = alpha * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / max(steps - 1, 1))))
        adv = (adv.detach() + a * g.sign() * m).clamp(0, 1)
    with torch.no_grad():
        fooled |= f(adv).argmax(1) != y
    return fooled


def _paste(x, patch, side, top, left, circle):
    """x with 'patch' (3,S,S) resized to side×side and pasted at (top, left) of each image."""
    b, _, h, w = x.shape
    p = F.interpolate(patch.unsqueeze(0), size=(side, side), mode="bilinear", align_corners=False)[0]
    canvas = torch.stack([F.pad(p, (int(left[i]), w - int(left[i]) - side, int(top[i]), h - int(top[i]) - side))
                          for i in range(b)])
    sides = torch.full((b,), float(side))
    m = make_mask(sides, top, left, torch.full((b,), bool(circle)), h, w, x.device)
    return x * (1 - m) + canvas * m


def universal_patch(model, train_ld, test_ld, px, a, device, label):
    """One learned patch per shape against 'model'. accuracy with it on the test images."""
    f = lambda z: M.logits(model, px.norm(z))
    out = {}
    for shape in ("circle", "square"):
        torch.manual_seed(A.stable_seed(a.seed, "universal", shape))
        h = w = None
        patch = None
        opt = None
        it = iter(train_ld)
        for step in tqdm(range(a.universal_steps), desc=f"    {label} universal {shape}", leave=False):
            try:
                x, y, _ = next(it)
            except StopIteration:
                it = iter(train_ld)
                x, y, _ = next(it)
            x, y = px.to01(x.to(device)), y.to(device)
            if patch is None:
                h, w = x.shape[-2:]
                s0 = int(round(a.patch_scale[1] * min(h, w)))
                patch = torch.rand(3, s0, s0, device=device).requires_grad_(True)
                opt = torch.optim.Adam([patch], lr=a.universal_lr)
            side = int(round(float(torch.empty(1).uniform_(a.patch_scale[0], a.patch_scale[1])) * min(h, w)))
            side = max(side, 2)
            top, left = random_position(torch.full((x.size(0),), float(side)), h, w)
            loss = -F.cross_entropy(f(_paste(x, patch, side, top, left, shape == "circle")), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
        patch = patch.detach()
        correct = n = 0
        for b, (x, y, _) in enumerate(test_ld):
            x, y = px.to01(x.to(device)), y.to(device)
            torch.manual_seed(A.stable_seed(a.seed, "universal_test", shape, b))
            side = max(2, int(round(float(torch.empty(1).uniform_(a.patch_scale[0], a.patch_scale[1])) * min(h, w))))
            top, left = random_position(torch.full((x.size(0),), float(side)), h, w)
            with torch.no_grad():
                correct += int((f(_paste(x, patch, side, top, left, shape == "circle")).argmax(1) == y).sum())
            n += y.numel()
        out[f"universal_{shape}"] = correct / n
    return out


def stages(a):
    out = [("standard", None)]
    for loss in a.losses:
        out.append((loss, {"loss": loss, "restarts": a.restarts, "placed": False, "largest": False}))
    if a.placed_restarts > 0:
        out.append(("placed", {"loss": "margin", "restarts": a.placed_restarts, "placed": True, "largest": False}))
    if a.largest:
        out.append(("largest", {"loss": "margin", "restarts": max(a.placed_restarts, 1), "placed": True,
                                "largest": True}))
    return out


def evaluate_model(model, ld, px, a, device, label):
    model.eval()
    f = lambda z: M.logits(model, px.norm(z))
    plan = stages(a)
    std = A.replace(A.THREATS["patch"], scale=tuple(a.patch_scale))
    n = n_clean = 0
    alive_after = {name: 0 for name, _ in plan}
    for b, (x, y, _) in enumerate(tqdm(ld, desc=f"    {label}", leave=False)):
        x, y = x.to(device), y.to(device)
        x01 = px.to01(x)
        with torch.no_grad():
            alive = f(x01).argmax(1) == y
        n += y.numel()
        n_clean += int(alive.sum())
        h, w = x01.shape[-2:]
        for name, cfg in plan:
            idx = alive.nonzero().flatten()
            if idx.numel():
                xs, ys = x01[idx], y[idx]
                if cfg is None:          # the library's own test, same seed as adversarial.robust_eval
                    torch.manual_seed(A.stable_seed(a.seed, "patch", b))
                    adv = A.perturb(f, x01, y, std, train=False)
                    with torch.no_grad():
                        fooled = (f(adv).argmax(1) != y)[idx]
                else:
                    fooled = torch.zeros(idx.numel(), dtype=torch.bool, device=device)
                    for r in range(cfg["restarts"]):
                        keep = (~fooled).nonzero().flatten()
                        if not keep.numel():
                            break
                        torch.manual_seed(A.stable_seed(a.seed, "strong_patch", name, b, r))
                        xk, yk = xs[keep], ys[keep]
                        side, circle = sample_geometry(keep.numel(), h, w, a.patch_scale, cfg["largest"])
                        if cfg["placed"]:
                            xg = xk.clone().requires_grad_(True)
                            g, = torch.autograd.grad(attack_loss(f(xg), yk, cfg["loss"]), xg)
                            if r > 0:    # later restarts: blur the choice with noise so positions differ
                                g = g * (1 + 0.5 * torch.rand_like(g))
                            top, left = salient_position(g.detach(), side)
                        else:
                            top, left = random_position(side, h, w)
                        m = make_mask(side, top, left, circle, h, w, device)
                        fooled[keep] |= patch_pgd(f, xk, yk, m, a.steps, a.alpha, cfg["loss"])
                alive[idx[fooled]] = False
            alive_after[name] += int(alive.sum())
    if n == 0:
        raise RuntimeError("empty loader")
    row = {"n": n, "clean": n_clean / n}
    for name, _ in plan:
        row[name] = alive_after[name] / n
    row["worst_case"] = row[plan[-1][0]]
    return row


def build_report(results, a, plan):
    names = [n for n, _ in plan]
    uni = [c for c in ("universal_circle", "universal_square") if results and c in next(iter(results.values()))]
    head = {"standard": "current test", "ce": f"+ CE x{a.restarts}", "margin": f"+ margin x{a.restarts}",
            "placed": f"+ placed x{a.placed_restarts}", "largest": "+ largest"}
    L = ["STRONGER PATCH-ATTACK TEST", "=" * 100,
         f"  patch side {a.patch_scale[0]:.2f}–{a.patch_scale[1]:.2f} of the image, square or circle, any pixel "
         f"values; {a.steps} steps per attempt",
         "  Each column is robust accuracy after that stage and all stages left of it (same images).",
         "  'current test' is the adaptive_patch column of the library reports (20 CE steps, one position).",
         "", "  " + f"{'model':<34}{'clean':>8}" + "".join(f"{head[n]:>16}" for n in names) + f"{'drop':>8}"
         + "".join(f"{c.replace('universal_', 'univ. '):>14}" for c in uni),
         "  " + "-" * (42 + 16 * len(names) + 8 + 14 * len(uni))]
    for label, r in results.items():
        L.append("  " + f"{label:<34}{r['clean']:>8.4f}" + "".join(f"{r[n]:>16.4f}" for n in names)
                 + f"{r['standard'] - r['worst_case']:>8.4f}" + "".join(f"{r[c]:>14.4f}" for c in uni))
    if uni:
        L += ["", f"  univ. circle / square: one patch per shape learned against that model ({a.universal_steps} steps on",
              f"  {a.universal_images} training images), pasted at a random position and size on every test image.",
              "  Compare with the stored patch_circle / patch_square sets, which were made against the base model."]
    L += ["", "  drop = current test − last column. A drop of a few points is normal for any model; a much",
          "  larger drop for one model than for the others means the current test overstated its robustness.",
          f"  n = {next(iter(results.values()))['n'] if results else 0} test images, seed {a.seed}."]
    return "\n".join(L)


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--checkpoints", nargs="+", required=True, metavar="LABEL=PATH",
                   help="full model checkpoints to test")
    p.add_argument("--name", default=None, help="output folder name")
    p.add_argument("--output_dir", default=DEFAULT_OUT)
    p.add_argument("--max_eval", type=int, default=1000, help="test images (the same subset as --adaptive_max)")
    p.add_argument("--steps", type=int, default=100, help="steps per attempt")
    p.add_argument("--alpha", type=float, default=0.1, help="first step size (decays to a tenth)")
    p.add_argument("--restarts", type=int, default=5, help="random positions per loss")
    p.add_argument("--losses", nargs="+", default=list(LOSSES), choices=LOSSES)
    p.add_argument("--placed_restarts", type=int, default=2,
                   help="attempts with the patch placed where the gradient is largest (0 = off)")
    p.add_argument("--largest", action="store_true",
                   help="add a last stage with every patch at the maximum size (a harder threat than training used)")
    p.add_argument("--patch_scale", type=float, nargs=2, default=[0.10, 0.25], metavar=("MIN", "MAX"))
    p.add_argument("--universal", action="store_true",
                   help="also learn one circle and one square patch against each model and test with them")
    p.add_argument("--universal_steps", type=int, default=500)
    p.add_argument("--universal_images", type=int, default=2000, help="training images the patch is learned on")
    p.add_argument("--universal_lr", type=float, default=0.05)
    a = p.parse_args(argv)

    ckpts = {}
    for item in a.checkpoints:
        label, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--checkpoints takes label=path, got '{item}'")
        if not os.path.isfile(path):
            raise SystemExit(f"checkpoint not found: {path}")
        ckpts[label] = path
    name = a.name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.output_dir.format(model=a.model_type, name=name)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, "config.json"), {**vars(a), "checkpoints": ckpts})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_path = cli.model_path(a)
    c2i = D.load_class_mapping(base_path)
    px = A.Pixels(a.model_type, device)
    test_ds = D.clean_dataset(a.data_root, "test", c2i, a.model_type, a.source)
    ld = A.loader(A.subset(test_ds, a.max_eval, a.seed), a.batch_size, False, 0, a.num_workers)
    plan = stages(a)
    settings = {k: getattr(a, k) for k in ("steps", "alpha", "restarts", "losses", "placed_restarts", "largest",
                                           "patch_scale", "max_eval", "seed", "batch_size")}
    train_ld = None
    if a.universal:
        settings.update({k: getattr(a, k) for k in ("universal", "universal_steps", "universal_images",
                                                    "universal_lr")})
        train_ds = D.clean_dataset(a.data_root, "train", c2i, a.model_type, a.source)
        train_ld = A.loader(A.subset(train_ds, a.universal_images, a.seed), a.batch_size, True, a.seed,
                            a.num_workers)

    results = {}
    for label, path in ckpts.items():
        res_path = os.path.join(out_dir, f"{label}.json")
        if os.path.isfile(res_path) and not a.overwrite:
            old = read_json(res_path)
            if not a.resume:
                raise SystemExit(f"{res_path} exists. Use --resume to reuse it or --overwrite to redo it.")
            if old.get("settings") != settings:
                raise SystemExit(f"{res_path} was made with other settings; use --overwrite or another --name.")
            results[label] = old["result"]
            print(f"  [resume] {label}")
            continue
        print(f"\n  {label}: {path}")
        t0 = time.time()
        model = M.load_model(M.load_state(path), a.model_type, len(c2i), device)
        for q in model.parameters():
            q.requires_grad_(False)
        row = evaluate_model(model, ld, px, a, device, label)
        if a.universal:
            row.update(universal_patch(model, train_ld, ld, px, a, device, label))
        row["seconds"] = round(time.time() - t0, 1)
        results[label] = row
        write_json(res_path, {"checkpoint": path, "settings": settings, "result": row})
        print("    " + "  ".join(f"{k} {row[k]:.4f}" for k in ["clean"] + [n for n, _ in plan]
                                 + [c for c in row if c.startswith("universal_")])
              + f"  ({row['seconds']:.0f}s)")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(os.path.join(out_dir, "results.json"), {"settings": settings, "checkpoints": ckpts,
                                                         "stages": [n for n, _ in plan], "results": results})
    cols = ["clean"] + [n for n, _ in plan] + ["worst_case"] + (
        ["universal_circle", "universal_square"] if a.universal else []) + ["n", "seconds"]
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model"] + cols)
        for label, r in results.items():
            wr.writerow([label] + [r.get(c, "") for c in cols])
    report = build_report(results, a, plan)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print("\n" + report)
    print(f"\n  outputs in {out_dir}")


if __name__ == "__main__":
    main()
