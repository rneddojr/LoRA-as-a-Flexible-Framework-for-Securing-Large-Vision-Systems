"""
Script Name : core_swap.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Puts patches trained on one core, unchanged, on another core and evaluates
    them.

Usage:
    python patch_library/core_swap.py --model_type deit3_base --new_core <core> --patches <patch> ...
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra import data as D
from elytra import models as M
from elytra.engine import evaluate
from elytra.experiments import Setup
from elytra.runs import read_json, write_json
from patch_library import adversarial as A
from patch_library import compose as CM
from patch_library import experiments as E
from patch_library.library import PatchLibrary
from patch_library.library_train import DEFAULT_LIBRARY
from patch_library.sequential_chain import columns


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="+", required=True, help="patches trained on the old core")
    p.add_argument("--new_core", required=True, help="library patch to use as the core instead")
    CM.add_compose_args(p)
    p.set_defaults(method="ties")
    p.add_argument("--adaptive", nargs="*", default=None, choices=list(A.THREATS))
    p.add_argument("--adaptive_max", type=int, default=1000)
    p.add_argument("--eval_steps", type=int, default=None)
    p.add_argument("--max_test", type=int, default=None,
                   help="evaluate on a fixed subset of this many images of the clean and stored test sets "
                        "(for trial runs; the default uses the whole sets)")
    p.add_argument("--name", default="core_swap")
    a = p.parse_args(argv)
    if a.method == "regmean":
        p.error("regmean needs Gram matrices measured on the old core; use sum, average or ties")
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    S = Setup(a, cli.model_path(a))
    lib.check_base(S.model_path)
    lib.entry(a.new_core)
    olds = {tuple(lib.requires(n)) for n in a.patches}
    if len(olds) != 1 or not next(iter(olds)):
        raise SystemExit("--patches must all be trained on top of the same core")
    old_core = next(iter(olds))[0]
    if lib.requires(a.new_core):
        raise SystemExit(f"{a.new_core} itself requires {lib.requires(a.new_core)}; give a core trained from the base")
    fixed, threats = columns(a, lib, list(a.patches) + [a.new_core], old_core)
    cols = ["clean"] + fixed + [f"adaptive_{t.name}" for t in threats]
    opts = CM.options(a)
    out_dir = os.path.join(lib.root, "eval", a.name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.json")
    settings = {"patches": list(a.patches), "old_core": old_core, "new_core": a.new_core, "method": a.method,
                "options": opts, "columns": cols, "adaptive_max": a.adaptive_max, "seed": a.seed}
    rows = {}
    if os.path.isfile(path) and not a.overwrite:
        old = read_json(path)
        if a.resume and old.get("settings") == settings:
            rows = old["rows"]
        elif not a.resume:
            raise SystemExit(f"{path} exists; use --resume or --overwrite")

    loaders = {"clean": S.clean_test() if not a.max_test else E.test_loader(S, None, a.max_test)}
    for atk in fixed:
        loaders[atk] = E.test_loader(S, atk, a.max_test)
    px = A.Pixels(a.model_type, S.device)
    rob_ld = None
    if threats:
        tds = D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source)
        rob_ld = A.loader(A.subset(tds, a.adaptive_max, a.seed), a.batch_size, False, 0, a.num_workers)

    def measure(label, make):
        if label in rows:
            print(f"  [resume] {label}")
            return
        print(f"\n  {label}")
        model = M.load_model(make(), a.model_type, S.num_classes, S.device)
        row = {k: evaluate(model, ld, S.device, S.num_classes, k)["acc"] for k, ld in loaders.items()}
        if threats:
            rob = A.robust_eval(model, rob_ld, threats, px, S.device, a.seed, "adaptive")
            row.update({f"adaptive_{t.name}": rob[t.name] for t in threats})
        rows[label] = row
        print("    " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))
        write_json(path, {"settings": settings, "rows": rows})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_new(names):
        ground = lib.compose(S.base_state, [a.new_core])
        deltas = {n: lib.deltas(n) for n in names}
        if len(names) == 1 or a.method == "sum":
            for n in names:
                ground = CM._add(ground, deltas[n])
            return ground
        if a.method == "average":
            keys = sorted({k for n in names for k in deltas[n]})
            return CM._add(ground, {k: sum(opts["merge_scale"] / len(names) * deltas[n][k]
                                           for n in names if k in deltas[n]) for k in keys})
        return CM._add(ground, CM.ties_merge(deltas, {n: 1.0 for n in names}, opts["ties_density"],
                                             opts["merge_scale"]))

    names = list(a.patches)
    order = [f"old core: {old_core}", f"old core + patches [{a.method}]", f"new core: {a.new_core}"]
    measure(order[0], lambda: lib.compose(S.base_state, [old_core]))
    measure(order[1], lambda: CM.compose_state(lib, S.base_state, names, a.method, None, opts, S.device))
    measure(order[2], lambda: lib.compose(S.base_state, [a.new_core]))
    for n in names:
        order.append(f"new core + {n}")
        measure(order[-1], lambda n=n: on_new([n]))
    if len(names) > 1:
        order.append(f"new core + patches [{a.method}]")
        measure(order[-1], lambda: on_new(names))
    rows = {k: rows[k] for k in order}
    write_json(path, {"settings": settings, "rows": rows})
    cw = max(11, max(len(c) for c in cols) + 2)
    rw = max(len(r) for r in rows) + 2
    L = [f"CORE SWAP  ({lib.root})", f"patches trained on {old_core}, moved unchanged to {a.new_core}", "",
         " " * rw + "".join(f"{c:>{cw}}" for c in cols)]
    L += [f"{k:<{rw}}" + "".join(f"{r[c]:>{cw}.4f}" for c in cols) for k, r in rows.items()]
    a_, b_ = rows[order[1]], rows[order[-1]]
    L += ["", "all patches, new core minus old core:",
          " " * rw + "".join(f"{b_[c] - a_[c]:>+{cw}.4f}" for c in cols), "",
          "If the patches keep their columns on the new core, the core can be replaced without retraining them."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "matrix.csv"), "w", encoding="utf-8") as f:
        f.write("model," + ",".join(cols) + "\n")
        for k, r in rows.items():
            f.write(k + "," + ",".join(f"{r[c]:.6f}" for c in cols) + "\n")
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text + f"\n  outputs in {out_dir}")


if __name__ == "__main__":
    main()
