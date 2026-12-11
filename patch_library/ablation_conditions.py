"""
Script Name : ablation_conditions.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Trains the same known-attack patch under each trainable-parameter condition
    (lora_only, full_lora, head_only, output_proj) and writes one comparison table.

Usage:
    python patch_library/ablation_conditions.py --model_type deit3_base [--from_base] [--dry_run]
"""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDITIONS = ("lora_only", "full_lora", "head_only", "output_proj")
FULL_RANK = ("head_only", "output_proj")


def lr_text(lr: float) -> str:
    mant, exp = f"{lr:e}".split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


def runs(a):
    out = []
    for c in a.conditions:
        lrs = a.full_lrs if c in FULL_RANK else [None]
        for lr in lrs:
            tag = f"abl_{c}" + (f"_lr{lr_text(lr)}" if lr is not None and len(lrs) > 1 else "")
            out.append({"condition": c, "lr": lr if lr is not None else a.lr, "tag": tag})
    return out


def patch_names(a, run):
    return [f"{atk}_r{a.rank}_{run['tag']}" for atk in a.attacks]


def run_cmd(cmd, dry):
    print("\n> " + " ".join(shlex.quote(x) for x in cmd), flush=True)
    if dry:
        return
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        raise SystemExit(f"FAILED (exit code {r.returncode})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_type", required=True)
    p.add_argument("--library", default="./results/patch_library/{model}/{source}")
    p.add_argument("--source", default="mapillary")
    p.add_argument("--attacks", nargs="+", default=["pgd", "patch_circle"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate of the LoRA conditions")
    p.add_argument("--full_lrs", type=float, nargs="+", default=[1e-4, 1e-3],
                   help="learning rates tried for head_only and output_proj")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--core", default="at_linf_r16", help="the core the patches are trained on")
    p.add_argument("--from_base", action="store_true", help="train from the base model, not on the core")
    p.add_argument("--retain_every", type=int, default=2)
    p.add_argument("--name", default="ablation_conditions", help="output folder under <library>/eval/")
    p.add_argument("--train_args", default="", help="extra flags for every library_train.py command")
    p.add_argument("--eval_args", default="", help="extra flags for the library_eval.py command")
    p.add_argument("--dry_run", action="store_true", help="print the commands only")
    a = p.parse_args()

    py = sys.executable
    common = ["--model_type", a.model_type, "--source", a.source, "--library", a.library, "--seed", str(a.seed)]
    on_core = [] if a.from_base else ["--on_top_of", a.core, "--retain_core", "--retain_every", str(a.retain_every)]
    plan = runs(a)
    for r in plan:
        run_cmd([py, "patch_library/library_train.py", *common, "--attacks", *a.attacks, "--condition", r["condition"],
                 "--rank", str(a.rank), "--lr", str(r["lr"]), "--tag", r["tag"], "--gram_images", "0", "--resume",
                 *on_core, *shlex.split(a.train_args)], a.dry_run)

    names = [n for r in plan for n in patch_names(a, r)]
    ref = [] if a.from_base else ["--compose", a.core]
    adaptive = [] if a.from_base else ["--adaptive", "linf"]
    run_cmd([py, "patch_library/library_eval.py", *common, "--patches", *names, "--sets", "base", "each", *ref,
             *adaptive, "--name", a.name, "--resume", *shlex.split(a.eval_args)], a.dry_run)
    if a.dry_run:
        return

    lib_root = os.path.join(ROOT, a.library.format(model=a.model_type, source=a.source))
    reg = json.load(open(os.path.join(lib_root, "library.json"), encoding="utf-8"))["patches"]
    res = json.load(open(os.path.join(lib_root, "eval", a.name, "composition_results.json"), encoding="utf-8"))
    matrix = res["matrix"]
    ref_rows = ["base"] + ([] if a.from_base else [a.core])
    rows = []
    for label in ref_rows:
        if label in matrix:
            m = matrix[label]
            rows.append({"attack": "-", "condition": label, "lr": "", "patch": label, "clean": m.get("clean"),
                         "own_attack": None, "adaptive_linf": m.get("adaptive_linf"),
                         "trainable_params": "", "training_min": ""})
    for r in plan:
        for atk, n in zip(a.attacks, patch_names(a, r)):
            m, meta = matrix.get(n, {}), reg.get(n, {})
            t = meta.get("training_time_s")
            rows.append({"attack": atk, "condition": r["condition"], "lr": lr_text(r["lr"]), "patch": n,
                         "clean": m.get("clean"), "own_attack": m.get(atk), "adaptive_linf": m.get("adaptive_linf"),
                         "trainable_params": meta.get("trainable_params", ""),
                         "training_min": round(t / 60, 1) if t else ""})

    out_dir = os.path.join(lib_root, "eval", a.name)
    cols = list(rows[0])
    with open(os.path.join(out_dir, "ablation_conditions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    acc_cols = ("clean", "own_attack", "adaptive_linf")

    def cell(col, v):
        if v is None:
            return "-"
        return f"{100 * v:.1f}" if col in acc_cols and isinstance(v, float) else str(v)
    head = ["attack", "condition", "lr", "clean", "own_attack", "adaptive_linf", "trainable_params", "training_min"]
    table = [head] + [[cell(c, r[c]) for c in head] for r in rows]
    widths = [max(len(t[i]) for t in table) for i in range(len(head))]
    lines = [("Trainable-parameter ablation, " + ("from the base model" if a.from_base else
              f"on {a.core} with retain every {a.retain_every} steps") + f", {a.model_type}, seed {a.seed}"),
             "accuracy in %; own_attack = the patch's stored test set; adaptive_linf = PGD against the model", ""]
    lines += ["  ".join(t[i].ljust(widths[i]) for i in range(len(head))) for t in table]
    text = "\n".join(lines) + "\n"
    open(os.path.join(out_dir, "ablation_conditions.txt"), "w", encoding="utf-8").write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
