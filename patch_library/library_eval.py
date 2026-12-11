"""
Script Name : library_eval.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Evaluates sets of library patches on clean test, each stored attack set and
    fresh attacks (--adaptive); writes the composition matrix and interference.

Usage:
    python patch_library/library_eval.py --model_type deit3_base --sets base each all loo [--compose <core>]
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elytra import cli
from elytra.experiments import Setup
from elytra.runs import existing_results
from patch_library import adversarial as A
from patch_library import compose as CM
from patch_library.experiments import evaluate_compositions, plan_compositions
from patch_library.library import PatchLibrary
from patch_library.library_train import DEFAULT_LIBRARY

SETS = ["base", "each", "all", "loo", "pairs"]


def parse_weights(items):
    out = {}
    for it in items or []:
        name, _, w = it.partition("=")
        if not _:
            raise SystemExit(f"--weights takes name=value, got '{it}'")
        out[name] = float(w)
    return out


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="+", help="patches to use (default: all in the library)")
    p.add_argument("--sets", nargs="+", default=["base", "each", "all", "loo"], choices=SETS)
    p.add_argument("--compose", nargs="+", action="append", metavar="PATCH",
                   help="an extra composition to evaluate (repeatable)")
    p.add_argument("--max_test", type=int, default=None,
                   help="evaluate on a fixed subset of this many images of the clean and stored test sets "
                        "(for trial runs; the default uses the whole sets)")
    p.add_argument("--subset_sizes", type=int, nargs="+", default=None, metavar="K",
                   help="also evaluate every subset of the patches of these sizes (e.g. 2 3 4)")
    p.add_argument("--weights", nargs="+", metavar="NAME=W", help="per-patch weights (default 1.0)")
    p.add_argument("--eval_attacks", nargs="+", help="test sets (default: the patches' own attacks)")
    p.add_argument("--name", default=None, help="output folder name under <library>/eval/")
    p.add_argument("--adaptive", nargs="*", default=None, choices=list(A.THREATS),
                   help="also attack every composed model with these threats (default: the threats of the "
                        "adversarially trained patches; pass --adaptive with no names to switch it off)")
    p.add_argument("--adaptive_max", type=int, default=1000, help="test images for the adaptive columns")
    p.add_argument("--eval_steps", type=int, default=None, help="attack steps for the adaptive columns")
    CM.add_compose_args(p)
    a = p.parse_args(argv)
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    if not lib.exists:
        raise SystemExit(f"no library at {lib.root}; train one with patch_library/library_train.py")
    names = sorted(a.patches) if a.patches else lib.names()
    for n in names + [x for c in (a.compose or []) for x in c]:
        lib.entry(n)
    weights = parse_weights(a.weights)
    for n in weights:
        lib.entry(n)
    used = lib.closure(names + [x for c in (a.compose or []) for x in c])
    fixed = sorted({lib.entry(n)["attack"] for n in used if not lib.entry(n).get("threat")} - {"clean"})
    at_threats = sorted({lib.entry(n)["threat"]["name"] for n in used if lib.entry(n).get("threat")})
    if a.eval_attacks:
        eval_attacks = a.eval_attacks
    elif fixed:
        eval_attacks = fixed
    else:     # only AT patches: report the stored core sets that exist
        eval_attacks = [x for x in cli.CORE_ATTACKS if os.path.isfile(os.path.join(
            a.adv_root, a.model_type, a.source, "test", x, "metadata.csv"))]
    names_adaptive = at_threats if a.adaptive is None else a.adaptive
    adaptive = []
    for t in names_adaptive:      # each AT patch is evaluated with its own stored settings
        stored = next((lib.entry(n)["threat"] for n in used
                       if (lib.entry(n).get("threat") or {}).get("name") == t), None)
        th = A.Threat(**{**stored, "scale": tuple(stored["scale"])}) if stored else A.THREATS[t]
        if a.eval_steps is not None:
            th = A.replace(th, eval_steps=a.eval_steps)
        adaptive.append(th)
    plan = plan_compositions(names, a.sets, a.compose, a.subset_sizes)
    out_dir = os.path.join(lib.root, "eval", a.name or time.strftime("%Y%m%d_%H%M%S"))
    if existing_results(out_dir, a, "composition_results.json") is not None:
        print("  results exist; nothing to do")
        return
    S = Setup(a, cli.model_path(a))
    if a.method == "regmean":
        CM.ensure_grams(S, lib, sorted({n for v in plan.values() if len(v) > 1 for n in v}), a.gram_images)
    evaluate_compositions(S, lib, plan, eval_attacks, out_dir, weights, adaptive, a.adaptive_max,
                          a.method, CM.options(a))
    print(open(os.path.join(out_dir, "report.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
