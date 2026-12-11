"""
Script Name : stored_eval.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Exported models on any stored test sets (unseen attacks, corruptions, sets
    made against another model), with per-class results.

Usage:
    python patch_library/stored_eval.py --model_type deit3_base --name unseen --attacks mifgsm uap --checkpoints LABEL=<model.pth> ...
"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from elytra import cli
from elytra import data as D # also puts classifier/ on the path
from elytra.data import MetaImageDataset, model_transform
from elytra import models as M
from elytra.runs import write_json
from patch_library import adversarial as A

DEFAULT_OUT = "./results/stored_eval/{model}/{name}"


@torch.no_grad()
def predict(model, ld, device, desc):
    ys, ps = [], []
    for x, y, _ in tqdm(ld, desc=f"    {desc}", leave=False):
        ps.append(M.logits(model, x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys), torch.cat(ps)


def summarise(y, p, names, min_n):
    k = len(names)
    conf = torch.zeros(k, k, dtype=torch.long)
    conf.index_put_((y, p), torch.ones_like(y), accumulate=True)
    n = conf.sum(1)
    rec = conf.diag().float() / n.clamp(min=1).float()
    seen = n > 0
    big = n >= min_n
    off = conf.clone()
    off.fill_diagonal_(0)
    t, q = divmod(int(off.argmax()), k)
    out = {"acc": float((y == p).float().mean()), "n": int(y.numel()),
           "balanced_acc": float(rec[seen].mean()),
           "per_class": {names[i]: {"acc": float(rec[i]), "n": int(n[i])} for i in range(k) if seen[i]}}
    if big.any():
        w = int(torch.where(big, rec, torch.ones_like(rec) * 2).argmin())
        out["worst_class"] = {"name": names[w], "acc": float(rec[w]), "n": int(n[w])}
    if int(off.max()) > 0:
        out["top_confusion"] = {"true": names[t], "predicted": names[q], "count": int(off[t, q]),
                                "share_of_class": float(off[t, q]) / max(int(n[t]), 1)}
    return out


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--checkpoints", nargs="+", required=True, metavar="LABEL=PATH")
    p.add_argument("--attacks", nargs="+", required=True, help="stored test sets (clean is always included)")
    p.add_argument("--from_model", default=None,
                   help="read the attack sets of this model type instead (transfer from another model)")
    p.add_argument("--max_eval", type=int, default=None, help="at most this many images per set")
    p.add_argument("--min_class_n", type=int, default=10, help="smallest class counted for the worst class")
    p.add_argument("--name", default=None)
    p.add_argument("--output_dir", default=DEFAULT_OUT)
    a = p.parse_args(argv)
    ckpts = {}
    for item in a.checkpoints:
        label, sep, path = item.partition("=")
        if not sep or not os.path.isfile(path):
            raise SystemExit(f"--checkpoints takes label=path to an existing file, got '{item}'")
        ckpts[label] = path
    name = a.name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.output_dir.format(model=a.model_type, name=name)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2i = D.load_class_mapping(cli.model_path(a))
    names = [k for k, _ in sorted(c2i.items(), key=lambda kv: kv[1])]
    src = a.from_model or a.model_type
    tf = model_transform(a.model_type)            # the tested model's normalisation, whatever made the images
    sets = {"clean": D.clean_dataset(a.data_root, "test", c2i, a.model_type, a.source)}
    skipped = []
    for atk in a.attacks:
        d = D.attack_dir(a.adv_root, src, a.source, "test", atk)
        meta = os.path.join(d, "metadata.csv")
        if not os.path.isfile(meta):
            skipped.append(atk)
            print(f"  NOTE: no stored test set '{atk}' for {src} ({meta}); skipped")
            continue
        sets[atk if src == a.model_type else f"{atk}@{src}"] = MetaImageDataset(meta, c2i, tf, root_dir=d,
                                                                                source=a.source)
    loaders = {k: A.loader(A.subset(ds, a.max_eval, a.seed), a.batch_size, False, 0, a.num_workers)
               for k, ds in sets.items()}
    results = {}
    for label, path in ckpts.items():
        print(f"\n  {label}: {path}")
        model = M.load_model(M.load_state(path), a.model_type, len(c2i), device)
        results[label] = {}
        for k, ld in loaders.items():
            y, pr = predict(model, ld, device, k)
            results[label][k] = summarise(y, pr, names, a.min_class_n)
        print("    " + "  ".join(f"{k} {v['acc']:.4f}" for k, v in results[label].items()))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cols = list(loaders)
    write_json(os.path.join(out_dir, "results.json"), {"checkpoints": ckpts, "sets": cols, "from_model": src,
                                                         "skipped": skipped, "results": results})
    with open(os.path.join(out_dir, "accuracy.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric"] + cols)
        for label, r in results.items():
            w.writerow([label, "acc"] + [f"{r[c]['acc']:.6f}" for c in cols])
            w.writerow([label, "balanced_acc"] + [f"{r[c]['balanced_acc']:.6f}" for c in cols])
    with open(os.path.join(out_dir, "per_class.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "class", "n", "acc"])
        for label, r in results.items():
            for c in cols:
                for cls, v in r[c]["per_class"].items():
                    w.writerow([label, c, cls, v["n"], f"{v['acc']:.6f}"])
    lw = max(len(k) for k in results) + 2
    cw = max(10, max(len(c) for c in cols) + 2)
    L = ["STORED TEST SETS" + (f" (attack sets made against {src}, tested on {a.model_type})" if a.from_model else ""),
         "", "accuracy", f"{'':<{lw}}" + "".join(f"{c:>{cw}}" for c in cols)]
    L += [f"{k:<{lw}}" + "".join(f"{r[c]['acc']:>{cw}.4f}" for c in cols) for k, r in results.items()]
    L += ["", "balanced accuracy (mean per-class recall)", f"{'':<{lw}}" + "".join(f"{c:>{cw}}" for c in cols)]
    L += [f"{k:<{lw}}" + "".join(f"{r[c]['balanced_acc']:>{cw}.4f}" for c in cols) for k, r in results.items()]
    L += ["", f"worst class (classes with at least {a.min_class_n} test images) and most frequent confusion"]
    for k, r in results.items():
        for c in cols:
            wc, tc = r[c].get("worst_class"), r[c].get("top_confusion")
            L.append(f"  {k:<{lw}}{c:<{cw}}"
                     + (f"worst: {wc['name']} {wc['acc']:.3f} (n={wc['n']})   " if wc else "")
                     + (f"confusion: {tc['true']} -> {tc['predicted']} x{tc['count']} "
                        f"({tc['share_of_class']:.1%} of that class)" if tc else ""))
    if skipped:
        L += ["", "not found, skipped: " + ", ".join(skipped)]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text + f"\n  outputs in {out_dir}")


if __name__ == "__main__":
    main()
