"""
Script Name : library_compose.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Merges sets of library patches (sum, average, ties, regmean): compare the
    methods (eval), export a merged checkpoint (export), store Gram matrices (grams).

Usage:
    python patch_library/library_compose.py eval --model_type deit3_base --methods sum ties --sets all loo
    python patch_library/library_compose.py export --model_type deit3_base --method ties --patches <patch> ... --out <model.pth>
"""

import csv
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra.experiments import Setup
from elytra.runs import existing_results, write_json
from patch_library import adversarial as A
from patch_library import compose as CM
from patch_library.experiments import eval_key, eval_targets, evaluate_compositions, plan_compositions
from patch_library.library import PatchLibrary
from patch_library.library_eval import parse_weights
from patch_library.library_train import DEFAULT_LIBRARY


def cmd_grams(a, lib, names):
    S = Setup(a, cli.model_path(a))
    lib.check_base(S.model_path)
    for n in names:
        if lib.has_grams(n) and not a.overwrite:
            g = lib.entry(n)["grams"]
            print(f"  {n}: already stored ({g['data']}; --overwrite recomputes)")
            continue
        print(f"  {n}")
        CM.store_grams(S, lib, n, a.gram_images)
    print("\n  Effective input dimension of the LoRA layers (participation ratio of E[x xᵀ]):")
    for n in names:
        g = lib.entry(n)["grams"]
        print(f"    {n:<24} median {g['effective_dim_median']:8.1f}   smallest {g['effective_dim_min']:8.1f} "
              f"of {g['effective_dim_min_layer_dims']} ({g['effective_dim_min_layer']})")


def cmd_export(a, lib, names):
    S = Setup(a, cli.model_path(a))
    lib.check_base(S.model_path)
    w = parse_weights(a.weights)
    if a.method == "regmean":
        CM.ensure_grams(S, lib, names, a.gram_images)
    state = CM.compose_state(lib, S.base_state, names, a.method, w, CM.options(a), S.device)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"model_state_dict": state,
                "patch_library": {"library": os.path.abspath(lib.root), "patches": sorted(names), "method": a.method,
                               "method_opts": CM.options(a), "weights": {n: float(w.get(n, 1.0)) for n in names},
                               "base_model": lib.reg["base_model"]}}, a.out)
    cm = os.path.join(os.path.dirname(S.model_path), "class_mappings.txt")
    if os.path.isfile(cm):
        shutil.copy2(cm, os.path.join(os.path.dirname(a.out) or ".", "class_mappings.txt"))
    unit = sum(CM.delta_norm(lib, [n]) for n in names) / len(names)
    print(f"wrote {a.out} = {a.method}({', '.join(sorted(names))}); ‖W − W0‖ = "
          f"{CM.state_delta_norm(state, S.base_state) / unit:.2f}× one patch (class_mappings.txt copied next to it)")


def cmd_eval(a, lib, names):
    if len(names) < 2:
        raise SystemExit("eval compares ways of combining patches; give at least two")
    weights = parse_weights(a.weights)
    eval_attacks, adaptive = eval_targets(a, lib, names, a.eval_attacks, a.adaptive, a.eval_steps)
    plan = plan_compositions(names, ["base", "each"] + list(a.sets), a.compose, a.subset_sizes)
    cores = [n for n in lib.closure(names) if n not in names]      # required patches: a reference row each
    for c in cores:
        plan.setdefault(c, [c])
    multi = [k for k, v in plan.items() if len(v) > 1]
    root = os.path.join(lib.root, "eval", a.name or time.strftime("methods_%Y%m%d_%H%M%S"))
    S = Setup(a, cli.model_path(a))
    lib.check_base(S.model_path)
    opts = CM.options(a)
    if "regmean" in a.methods:
        CM.ensure_grams(S, lib, sorted({n for k in multi for n in plan[k]}), a.gram_images)
    unit = sum(CM.delta_norm(lib, [n]) for n in names) / len(names)
    results, sizes, reuse = {}, {}, None
    for m in a.methods:
        print(f"\n=== {m} ===")
        out_dir = os.path.join(root, m)
        res = existing_results(out_dir, a, "composition_results.json")
        if res is None:
            res = evaluate_compositions(S, lib, plan, eval_attacks, out_dir, weights, adaptive, a.adaptive_max,
                                        m, opts, reuse)
        results[m] = res
        reuse = reuse or {k: res["matrix"][k] for k, v in plan.items() if len(v) <= 1}
        sizes[m] = {k: CM.state_delta_norm(CM.compose_state(lib, S.base_state, plan[k], m, weights, opts, S.device),
                                           S.base_state) / unit for k in multi}

    first = results[a.methods[0]]["matrix"]
    cols = [c for c in first["base"] if "__" not in c and c not in ("clean_delta_vs_base", "adaptive_clean_subset")]
    own = {n: eval_key(lib.entry(n)) for n in names}
    mw = max(9, max(len(m) for m in a.methods) + 2)
    lw = max(14, max(len(k) for k in multi) + 2)
    L = [f"RECOMPOSITION METHODS  ({lib.root})",
         f"patches: {', '.join(names)}" + (f"   (each on {' + '.join(cores)})" if cores else ""),
         f"options: {opts}", "",
         "Reference rows (the same for every method):",
         f"{'':<{lw}}" + "".join(f"{c:>{max(10, len(c) + 2)}}" for c in cols)]
    for k in ["base"] + cores + names:
        L.append(f"{k:<{lw}}" + "".join(f"{first[k][c]:>{max(10, len(c) + 2)}.4f}" for c in cols))
    rows = []
    for c in ["size"] + cols:
        L += ["", "size of the composed change, ‖W − W0‖ in units of one average patch" if c == "size" else c,
              f"{'composition':<{lw}}" + "".join(f"{m:>{mw}}" for m in a.methods)]
        for k in multi:
            vals = [sizes[m][k] if c == "size" else results[m]["matrix"][k][c] for m in a.methods]
            L.append(f"{k:<{lw}}" + "".join(f"{v:>{mw}.{2 if c == 'size' else 4}f}" for v in vals))
            rows.append([c, k] + [f"{v:.4f}" for v in vals])
    L += ["", "INTERFERENCE (each patch's own column: alone − composed; > 0 = lost), mean / worst over the "
              "multi-patch compositions"]
    for m in a.methods:
        it = [r["interference"] for r in results[m]["interference"]]
        L.append(f"  {m:<{mw}} " + (f"{sum(it) / len(it):+.4f} / {max(it):+.4f}  (n={len(it)})" if it else "n/a"))
    if "all" in plan:
        L += ["", "Each patch's own column in the composition of all patches (alone → per method):"]
        for n in names:
            c = own[n]
            if c in cols:
                L.append(f"  {n:<24} {c:<16} {first[n][c]:.4f} → "
                         + "  ".join(f"{m} {results[m]['matrix']['all'][c]:.4f}" for m in a.methods))
    L += ["", "Attack-named columns are stored transfer sets; adaptive_<threat> columns attack each composed model",
          "itself. A method that keeps clean accuracy has only stopped the collapse: whether the patches still",
          "do their job is in their own columns, and robustness is in the adaptive ones."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(root, "methods_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(root, "methods.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["column", "composition"] + list(a.methods))
        w.writerows(rows)
    write_json(os.path.join(root, "methods_results.json"),
               {"patches": names, "methods": list(a.methods), "options": opts, "compositions": plan,
                "sizes": sizes, "matrix": {m: results[m]["matrix"] for m in a.methods},
                "interference": {m: results[m]["interference"] for m in a.methods}})
    print("\n" + text)
    print(f"  → {root}")


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("cmd", choices=["grams", "eval", "export"])
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="+", help="patches to use (default: all in the library)")
    p.add_argument("--weights", nargs="+", metavar="NAME=W", help="per-patch weights (default 1.0)")
    CM.add_compose_args(p)
    g = p.add_argument_group("eval")
    g.add_argument("--methods", nargs="+", default=list(CM.METHODS), choices=CM.METHODS)
    g.add_argument("--sets", nargs="+", default=["all"], choices=["all", "loo", "pairs"],
                   help="multi-patch compositions to evaluate (base and each patch alone are always included)")
    g.add_argument("--max_test", type=int, default=None,
                   help="evaluate on a fixed subset of this many images of the clean and stored test sets "
                        "(for trial runs; the default uses the whole sets)")
    g.add_argument("--subset_sizes", type=int, nargs="+", default=None, metavar="K",
                   help="also evaluate every subset of the patches of these sizes (e.g. 2 3 4)")
    g.add_argument("--compose", nargs="+", action="append", metavar="PATCH",
                   help="an extra composition to evaluate (repeatable)")
    g.add_argument("--eval_attacks", nargs="+", help="stored test sets (default: the patches' own attacks)")
    g.add_argument("--adaptive", nargs="*", default=None, choices=list(A.THREATS),
                   help="adaptive threats (default: those of the adversarially trained patches)")
    g.add_argument("--adaptive_max", type=int, default=1000, help="test images for the adaptive columns")
    g.add_argument("--eval_steps", type=int, default=None, help="attack steps for the adaptive columns")
    g.add_argument("--name", default=None, help="output folder name under <library>/eval/")
    p.add_argument("--out", default=None, help="export: path of the composed checkpoint")
    a = p.parse_args(argv)
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    if not lib.exists:
        raise SystemExit(f"no library at {lib.root}; train one with patch_library/library_train.py")
    names = sorted(set(a.patches)) if a.patches else lib.names()
    if not names:
        raise SystemExit("the library is empty")
    for n in names + [x for c in (a.compose or []) for x in c]:
        lib.entry(n)
    if a.cmd == "export" and not a.out:
        p.error("export needs --out")
    {"grams": cmd_grams, "eval": cmd_eval, "export": cmd_export}[a.cmd](a, lib, names)


if __name__ == "__main__":
    main()
