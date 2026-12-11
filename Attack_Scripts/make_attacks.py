"""
Script Name : make_attacks.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Generates adversarial and corruption sets against a base model.
    --resume continues an interrupted run
    --list shows every attack and group.

Usage:
    python Attack_Scripts/make_attacks.py --model_type deit3_base --attacks core --resume
"""

import argparse
import json
import os
import sys
import time
import traceback

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import attacks
from attacks.base import (Context, REGISTRY, GROUPS, NormalisedModel,
                          load_base_model, load_class_mapping)
from attacks.runner import mismatch, out_dir_for, run_split, split_state


DEFAULT_MODEL = "./base_models_fine/{model}/{source}/{model}_best_model_finetuned.pth"
DEFAULT_DATA = "./Datasets/Mapillary_Signs_fine"
DEFAULT_ADV = "./Datasets/Mapillary_Signs_fine_Adv"


def load_model(model_path, model_type, num_classes, device):
    base = load_base_model(model_path, model_type, num_classes, device)
    model = NormalisedModel(base, model_type).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def class_mapping(args):
    if args.model_path:
        return load_class_mapping(args.model_path)
    if args.class_mappings:
        return load_class_mapping(args.class_mappings)
    import csv
    meta = os.path.join(args.data_root, "train", "metadata.csv")
    with open(meta, newline="", encoding="utf-8") as f:
        names = sorted({r["unified_class"] for r in csv.DictReader(f)})
    print(f"  no --model_path / --class_mappings: labels from sorted classes of {meta}")
    return {n: i for i, n in enumerate(names)}


def expand(names):
    out = []
    for n in names:
        if n == "all":
            items = list(REGISTRY)
        elif n in GROUPS:
            items = GROUPS[n]
        elif n in REGISTRY:
            items = [n]
        else:
            sys.exit(f"unknown attack or group '{n}'. Use --list.")
        out += [i for i in items if i not in out]
    return out


def print_list():
    fam = {}
    for a in REGISTRY.values():
        fam.setdefault(a.family, []).append(a)
    for f, items in fam.items():
        print(f"\n{f}:")
        for a in items:
            bound = "" if a.linf is None else "  [L∞-bounded]"
            print(f"  {a.name:22s} {a.description}{bound}")
    print("\ngroups:")
    for g, items in GROUPS.items():
        print(f"  {g:12s} {' '.join(items)}")
    print("  all          every attack")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data / model / output")
    g.add_argument("--model_path", help="base checkpoint (class_mappings.txt must sit next to it); default: "
                   "the 55-class base model if it exists, " + DEFAULT_MODEL)
    g.add_argument("--model_type", default="deit3_base", choices=["dinov2_base", "swinv2_base", "deit3_base", "resnet50", "convnext_tiny"])
    g.add_argument("--class_mappings", help="only for corruptions without --model_path")
    g.add_argument("--source", default="mapillary")
    g.add_argument("--data_root", default=DEFAULT_DATA)
    g.add_argument("--adv_root", default=DEFAULT_ADV)
    g.add_argument("--attacks", nargs="+", default=["core"], help="attack names and/or groups")
    g.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    g.add_argument("--no_share", action="store_true",
                   help="corruptions: write a full copy of the images per model instead of sharing one")
    g.add_argument("--max_images", type=int, default=None,
                   help="attack a fixed random subset of this many images per split (same subset for every attack)")
    g.add_argument("--suffix", default="", help="appended to attack folder names, e.g. _eps4")
    g.add_argument("--overwrite", action="store_true", help="replace existing attack folders")
    g.add_argument("--resume", action="store_true",
                   help="skip finished attack folders and continue an interrupted split where it stopped")
    g.add_argument("--relearn", action="store_true", help="learn patches / UAP again")
    g.add_argument("--keep_going", action="store_true", help="continue with the next attack on error")
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--list", action="store_true", help="list attacks and groups, then exit")
    attacks.add_all_args(p)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.resume and args.overwrite:
        sys.exit("--resume and --overwrite are mutually exclusive")
    if args.list:
        print_list()
        return {}
    if not args.data_root or not args.adv_root:
        sys.exit("--data_root and --adv_root are required")
    names = expand(args.attacks)
    selected = [REGISTRY[n] for n in names]
    if args.model_path:
        args.model_path = args.model_path.format(model=args.model_type, source=args.source)
        if not os.path.isfile(args.model_path):
            sys.exit(f"--model_path not found: {args.model_path}")
    else:
        default = DEFAULT_MODEL.format(model=args.model_type, source=args.source)
        if os.path.isfile(default):
            args.model_path = default
            print(f"  --model_path not given: using {default}")
        elif any(a.needs_model for a in selected):
            sys.exit(f"--model_path not given and {default} does not exist (train it with classifier/train.py)")

    need_model = [a.name for a in selected if a.needs_model]
    if need_model and not args.model_path:
        sys.exit(f"--model_path is required for {need_model}")
    if any(a.family in ("autoattack",) or a.name in ("apgd", "square") for a in selected):
        try:
            import autoattack
        except ImportError:
            sys.exit("autoattack not installed: pip install git+https://github.com/fra31/auto-attack")

    if not args.overwrite and not args.resume:
        clash = [d for d in (out_dir_for(args, a, s) for a in selected for s in args.splits)
                 if os.path.isdir(os.path.join(d, "images")) or os.path.isfile(os.path.join(d, "metadata.csv"))]
        if clash:
            sys.exit("these attack folders already exist (use --resume to keep finished ones and continue "
                     "interrupted ones, --overwrite to replace them, or --suffix):\n  " + "\n  ".join(clash))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2i = class_mapping(args)
    model = load_model(args.model_path, args.model_type, len(c2i), device) if args.model_path else None
    ctx = Context(args=args, device=device, c2i=c2i, model=model, model_path=args.model_path)
    print(f"{len(selected)} attack(s): {' '.join(names)}\nsplits: {' '.join(args.splits)}  "
          f"classes: {len(c2i)}  device: {device}  model: {args.model_path or '-'}")

    done = set()
    if args.resume:
        problems, plan = [], []
        for atk in selected:
            states = []
            for s in args.splits:
                if not os.path.isfile(os.path.join(args.data_root, s, "metadata.csv")):
                    continue
                st, detail = split_state(ctx, atk, s)
                d = out_dir_for(args, atk, s)
                if st == "unknown":
                    problems.append(f"{d}: data without _generation.json or a progress record "
                                    f"(written by another tool, or an interrupted run) – use --overwrite for it")
                elif st in ("complete", "partial"):
                    diff = mismatch(ctx, atk, s, st, detail)
                    if diff:
                        problems.append(f"{d} ({st}) was made with different settings: "
                                        + ", ".join(f"{k} {h!r} -> {w!r}" for k, (h, w) in diff.items()))
                    elif st == "complete":
                        done.add((atk.name, s))
                    else:
                        st = f"partial ({detail['counters']['n']} images)"
                states.append(f"{s}:{st}")
            plan.append(f"  {atk.name:22s} " + "  ".join(states))
        print("resume plan:\n" + "\n".join(plan))
        if problems:
            sys.exit("cannot resume:\n  " + "\n  ".join(problems)
                     + "\n(--overwrite replaces them, --suffix writes next to them)")

    summary, failed = {}, {}
    t_start = time.time()
    for k, atk in enumerate(selected, 1):
        print(f"\n=== [{k}/{len(selected)}] {atk.name} ({atk.family}) ===")
        todo = [s for s in args.splits if (atk.name, s) not in done]
        if not todo:
            print("    every split is complete, skipped")
            summary[atk.name] = {s: run_split(ctx, atk, s) for s in args.splits}
            continue
        try:
            if atk.prepare:
                atk.prepare(ctx, atk)
            summary[atk.name] = {s: run_split(ctx, atk, s) for s in args.splits}
        except Exception as e:  # noqa: BLE001
            if not args.keep_going:
                raise
            traceback.print_exc()
            failed[atk.name] = repr(e)
        finally:
            for key in [k_ for k_ in ctx.state if isinstance(k_, tuple) and k_[0] in ("apgd", "square", "autoattack")]:
                del ctx.state[key]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    run_dir = os.path.join(args.adv_root, args.model_type, args.source, "_runs")
    os.makedirs(run_dir, exist_ok=True)
    run_path = os.path.join(run_dir, f"make_attacks_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv if argv is None else argv, "args": vars(args), "attacks": names,
                   "summary": summary, "failed": failed,
                   "minutes": round((time.time() - t_start) / 60, 1)}, f, indent=2, default=str)

    print("\nSummary (base-model accuracy on the saved images):")
    for name, per in summary.items():
        for s, st in per.items():
            if st is None:
                continue
            acc = f"clean={st['clean_acc']:.4f} adv={st['adv_acc_on_saved_png']:.4f}" if "clean_acc" in st else ""
            print(f"  {name:22s} {s:5s} n={st['n']:6d} max|δ|={st['max_linf_u8']:3d}/255 {acc}")
    if failed:
        print("\nFAILED: " + ", ".join(failed))
    print(f"\nrun record → {run_path}")
    return summary


if __name__ == "__main__":
    main()
