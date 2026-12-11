"""
Script Name : baseline_train.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Single-model baselines: one LoRA or the full model trained on stored attack
    sets, on-the-fly threats, or both.

Usage:
    python patch_library/baseline_train.py --model_type deit3_base --method at_lora --threats linf patch
"""

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import ConcatDataset

from elytra import cli
from elytra import data as D
from elytra import models as M
from elytra.engine import TrainConfig, evaluate, set_seed
from elytra.experiments import Setup
from elytra.runs import check_attack_provenance, existing_results, write_config, write_json
from patch_library import adversarial as A

METHODS = ("fixed_full", "fixed_lora", "at_full", "at_lora", "mixed_lora", "mixed_full")


def _has_test(a, attack):
    return os.path.isfile(os.path.join(a.adv_root, a.model_type, a.source, "test", attack, "metadata.csv"))


def build(S, a):
    model = S.fresh_model()
    if a.method.endswith("_full"):
        return M.unfreeze_blocks(model, a.model_type, a.blocks)
    return M.apply_condition(model, a.condition, a.model_type, a.rank, a.lora_alpha_mult, a.lora_dropout,
                             a.blocks)


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--attacks", nargs="+", default=cli.CORE_ATTACKS,
                   help="fixed_*: the stored attack sets to train on (train split) and select on (val)")
    p.add_argument("--eval_attacks", nargs="+", default=None,
                   help="stored test sets to report (default: --attacks, or the core sets that exist)")
    p.add_argument("--eval_threats", nargs="*", default=["linf", "patch"], choices=list(A.THREATS),
                   help="adaptive attacks run against the trained model on --eval_max test images "
                        "(pass the flag with no names to skip)")
    p.add_argument("--no_clean", action="store_true", help="fixed_*: train on the attack sets only")
    p.add_argument("--condition", default="lora_only", choices=["lora_only", "full_lora"],
                   help="*_lora: lora_only keeps the head frozen (as the library patches); full_lora trains it")
    p.add_argument("--output_dir", default="./results/baselines")
    p.add_argument("--tag", default="")
    p.add_argument("--retain_every", type=int, default=2,
                   help="mixed_*: add the on-the-fly threat loss on every N-th step")
    p.add_argument("--retain_weight", type=float, default=1.0, help="mixed_*: weight of that loss")
    p.add_argument("--max_stored", type=int, default=None,
                   help="train on a fixed subset of this many images of each stored attack set (for trial runs; "
                        "the default uses the whole set)")
    p.add_argument("--blocks", default=None, metavar="SPEC",
                   help="train only in these blocks (counted from the input, 0 first): all (default), "
                        "last:K, first:K, last:P%%, first:P%% or A-B. *_full: those blocks and the head are trained at full rank, the rest is frozen; *_lora: LoRA in those blocks only")
    A.add_at_args(p)
    p.set_defaults(lr=None)
    a = p.parse_args(argv)
    if a.resume and a.overwrite:
        p.error("--resume and --overwrite are mutually exclusive")
    full = a.method.endswith("_full")
    a.lr = a.lr if a.lr is not None else (2e-5 if full else 1e-4)
    at = a.method.startswith("at_")
    mixed = a.method.startswith("mixed_")

    out_dir = os.path.join(a.output_dir, a.model_type, a.source, a.method + (f"_{a.tag}" if a.tag else ""))
    if existing_results(out_dir, a) is not None:
        return
    ckpt = os.path.join(out_dir, "checkpoint_last.pt")
    if a.overwrite and os.path.isfile(ckpt):
        os.remove(ckpt)

    S = Setup(a, cli.model_path(a))
    set_seed(a.seed)
    px = A.Pixels(a.model_type, S.device)
    threats = A.make_threats(a) if at else []
    mixed_threats = A.make_threats(a) if mixed else []
    eval_threats = A.make_threats(a, a.eval_threats) if a.eval_threats else []
    eval_attacks = a.eval_attacks or ([x for x in a.attacks if _has_test(a, x)] if not at
                                      else [x for x in cli.CORE_ATTACKS if _has_test(a, x)])
    write_config(out_dir, a, S.model_path, {
        "experiment": "baseline", "method": a.method, "threats": [t.to_dict() for t in threats + mixed_threats],
        "eval_threats": [t.to_dict() for t in eval_threats], "eval_attacks": eval_attacks,
        "attack_sets": check_attack_provenance(a, sorted(set(eval_attacks) | (set() if at else set(a.attacks))),
                                               S.model_path)})

    clean = lambda split: D.clean_dataset(a.data_root, split, S.c2i, a.model_type, a.source)
    if at:
        train_ds = A.subset(clean("train"), a.max_train, a.seed)
        val_ld = A.loader(A.subset(clean("val"), a.val_max, a.seed), a.batch_size, False, 0, a.num_workers)

        def val_fn(m):
            r = A.robust_eval(m, val_ld, threats, px, S.device, a.seed, "val")
            return sum(r[t.name] for t in threats) / len(threats), {k: v for k, v in r.items() if k != "n"}
    else:
        parts = [] if a.no_clean else [A.subset(clean("train"), a.max_train, a.seed)]
        parts += [A.subset(D.attack_dataset(a.adv_root, a.model_type, a.source, x, "train", S.c2i), a.max_stored,
                           a.seed) for x in a.attacks]
        train_ds = ConcatDataset(parts)
        vals = {"clean": clean("val")}
        for x in a.attacks:
            v = D.attack_dataset(a.adv_root, a.model_type, a.source, x, "val", S.c2i, required=False)
            if v is not None:
                vals[x] = v
        val_lds = {k: A.loader(v, a.batch_size, False, 0, a.num_workers) for k, v in vals.items()}

        rob_val = (A.loader(A.subset(clean("val"), a.val_max, a.seed), a.batch_size, False, 0, a.num_workers)
                   if mixed else None)

        def val_fn(m):
            r = {k: evaluate(m, ld, S.device, S.num_classes, f"val {k}")["acc"] for k, ld in val_lds.items()}
            if mixed:
                rr = A.robust_eval(m, rob_val, mixed_threats, px, S.device, a.seed, "val")
                r.update({f"adaptive_{t.name}": rr[t.name] for t in mixed_threats})
            return sum(r.values()) / len(r), r
    train_ld = A.loader(train_ds, a.batch_size, True, a.seed, a.num_workers)
    print(f"\n  {a.model_type} | {a.method} | train images {len(train_ds)} | lr {a.lr} | "
          + (f"threats {' '.join(t.name for t in threats)}" if at else f"attacks {' '.join(a.attacks)}"))

    model = build(S, a)
    cfg = TrainConfig(epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, grad_clip=a.grad_clip, select=a.select)
    extra = None
    if mixed:
        from patch_library.experiments import Retainer
        extra = Retainer(A.subset(clean("train"), a.max_train, a.seed), mixed_threats, px, a.batch_size,
                         a.num_workers, S.device, a.seed, a.retain_every, a.retain_weight)
    info = A.fit(model, train_ld, cfg, S.device, px=px, threats=threats, clean_weight=a.clean_weight,
                 val_fn=val_fn, seed=a.seed, ckpt_path=ckpt, resume=a.resume, extra_loss=extra,
                 run_key={"method": a.method, "base": S.model_path, "attacks": None if at else a.attacks,
                          "no_clean": a.no_clean, "condition": None if full else a.condition,
                          "max_train": a.max_train, "val_max": a.val_max if at else None,
                          **({"blocks": a.blocks} if a.blocks else {}),
                          **({"max_stored": a.max_stored} if a.max_stored else {}),
                          **({"mixed_threats": [t.name for t in mixed_threats], "retain_every": a.retain_every,
                              "retain_weight": a.retain_weight} if mixed else {})})

    model.eval()
    x, _, _ = next(iter(S.clean_test()))
    with torch.no_grad():
        ref = M.logits(model, x.to(S.device))           # the trained model, before LoRA is merged
    merged = M.merge(model) if not full else model
    state = M.cpu_state(merged)
    reloaded = M.load_model(state, a.model_type, S.num_classes, S.device)
    with torch.no_grad():
        diff = float((ref - M.logits(reloaded, x.to(S.device))).abs().max())
    if diff > 1e-3:
        print(f"    WARNING: the saved model differs from the trained one (max |Δlogit| {diff:.2e})")
    model_path = os.path.join(out_dir, "model.pth")
    torch.save({"model_state_dict": state, "baseline": {"method": a.method, "base_model": S.model_path}},
               model_path + ".tmp")
    os.replace(model_path + ".tmp", model_path)
    shutil.copy2(os.path.join(os.path.dirname(S.model_path), "class_mappings.txt"),
                 os.path.join(out_dir, "class_mappings.txt"))

    res = {"clean": evaluate(reloaded, S.clean_test(), S.device, S.num_classes, "clean test")}
    for x in eval_attacks:
        ld = A.loader(D.attack_dataset(a.adv_root, a.model_type, a.source, x, "test", S.c2i),
                      a.batch_size, False, 0, a.num_workers)
        res[x] = evaluate(reloaded, ld, S.device, S.num_classes, f"{x} test")
    adaptive = None
    if eval_threats:
        test_ld = A.loader(A.subset(clean("test"), a.eval_max, a.seed), a.batch_size, False, 0, a.num_workers)
        adaptive = A.robust_eval(reloaded, test_ld, eval_threats, px, S.device, a.seed, "adaptive")
    h, sel = info["history"], info["selected_epoch"]
    results = {"method": a.method, "model_type": a.model_type, "lr": a.lr, "train_images": len(train_ds),
               "blocks": a.blocks or "all", "rank": None if full else a.rank, "amp": bool(a.amp),
               "trainable_params": info["trainable_params"], "total_params": info["total_params"],
               "selected_epoch": sel, "best_val_score": h["val_score"][sel - 1] if h["val_score"] and sel else None,
               "training_time_s": info["seconds"], "resumes": info["resumes"], "saved_vs_trained_max_logit_diff": diff,
               "test": {k: {"acc": v["acc"], "macro_f1": v["macro_f1"]} for k, v in res.items()},
               "adaptive": adaptive, "adaptive_threats": [t.to_dict() for t in eval_threats],
               "history": h, "model": os.path.abspath(model_path)}
    lines = [f"BASELINE {a.method}  ({a.model_type}, {len(train_ds)} train images, "
             f"{info['trainable_params'] / 1e6:.2f}M trainable, {info['seconds'] / 60:.1f} min, epoch {sel})", "",
             "test set (stored, made against the base model)        acc     macro-F1"]
    lines += [f"  {k:<50} {v['acc']:.4f}  {v['macro_f1']:.4f}" for k, v in res.items()]
    if adaptive:
        lines += ["", f"adaptive, against this model ({adaptive['n']} test images)"]
        lines += [f"  {k:<50} {v:.4f}" for k, v in adaptive.items() if k != "n"]
    report = "\n".join(lines) + "\n"
    results["report"] = report
    write_json(os.path.join(out_dir, "results.json"), results)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    if os.path.isfile(ckpt):
        os.remove(ckpt)
    print("\n" + report + f"→ {out_dir}")


if __name__ == "__main__":
    main()
