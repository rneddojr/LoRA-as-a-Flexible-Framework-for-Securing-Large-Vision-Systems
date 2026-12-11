"""
Script Name : sequential_chain.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Sequential patching: each patch trained on the ones before it. Reports
    forgetting after every step and the cost of removing a patch.

Usage:
    python patch_library/sequential_chain.py --model_type deit3_base --name seqA --chain patch_circle pgd fgsm
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra import data as D
from elytra import models as M
from elytra.engine import evaluate
from elytra.experiments import Setup
from elytra.runs import read_json, write_config, write_json
from patch_library import adversarial as A
from patch_library import experiments as E
from patch_library.library import PatchLibrary
from patch_library.library_train import build_parser


def step_name(item: str, rank: int, tag: str) -> str:
    if item.startswith("at_"):
        return E.at_patch_name(item[3:], rank, tag)
    return E.patch_name(item, rank, tag)


def train_chain(a, S, lib, chain, start):
    """Train the missing steps. Returns the patch names in chain order."""
    names, prev = [], start
    for i, item in enumerate(chain):
        tag = f"{a.name}{i + 1}"
        name = step_name(item, a.rank, tag)
        b = copy.copy(a)
        b.on_top_of = prev
        b.retain_core = bool(a.retain_core and prev and E.core_threats(lib, prev))
        S.args = b
        if lib.exists and name in lib.reg["patches"]:
            if lib.requires(name) != ([prev] if prev else []):
                raise SystemExit(f"{name} exists but was trained on {lib.requires(name) or 'the base model'}, "
                                 f"not on {prev}; use another --name")
            if not (a.resume or a.overwrite):
                raise SystemExit(f"{name} is already in the library; use --resume to reuse the chain so far "
                                 f"or another --name")
        print(f"\n=== chain {a.name}, step {i + 1}/{len(chain)}: {item} on "
              f"{prev or 'the base model'} ===")
        if item.startswith("at_"):
            t = item[3:]
            if t not in A.THREATS:
                raise SystemExit(f"unknown threat in '{item}' (choices: {', '.join(A.THREATS)})")
            E.train_at_patches(S, lib, A.make_threats(b, [t]), a.rank, a.seed + i, a.condition, tag,
                               a.overwrite, a.resume)
        else:
            E.train_patches(S, lib, [item], a.rank, a.seed + i, a.condition, tag, a.overwrite, a.resume)
        names.append(name)
        prev = name
    S.args = a
    return names


def columns(a, lib, names, start):
    """(stored attack test sets, adaptive threats) for the chain and what it stands on."""
    used = lib.closure(names + ([start] if start else []))
    fixed = [lib.entry(n)["attack"] for n in names if not lib.entry(n).get("threat")]
    fixed = [x for i, x in enumerate(fixed) if x != E.CLEAN and x not in fixed[:i]]
    for n in used:                      # stored sets of known-attack patches below the chain
        e = lib.entry(n)
        if not e.get("threat") and e["attack"] != E.CLEAN and e["attack"] not in fixed:
            fixed.append(e["attack"])
    at = []
    for n in used:
        t = (lib.entry(n).get("threat") or {}).get("name")
        if t and t not in at:
            at.append(t)
    threats = []
    for t in (at if a.adaptive is None else a.adaptive):
        st = next((lib.entry(n)["threat"] for n in used
                   if (lib.entry(n).get("threat") or {}).get("name") == t), None)
        th = A.Threat(**{**st, "scale": tuple(st["scale"])}) if st else A.THREATS[t]
        threats.append(A.replace(th, eval_steps=a.eval_steps) if a.eval_steps is not None else th)
    return fixed, threats


def own_column(lib, name):
    e = lib.entry(name)
    t = (e.get("threat") or {}).get("name")
    return f"adaptive_{t}" if t else e["attack"]


def build_report(a, lib, names, start, rows, cols):
    cw = max(11, max(len(c) for c in cols) + 2)
    rw = max(len(r) for r in rows) + 2
    fmt = lambda row: "".join(f"{row[c]:>{cw}.4f}" if row.get(c) is not None else f"{'-':>{cw}}" for c in cols)
    head = " " * rw + "".join(f"{c:>{cw}}" for c in cols)
    steps = [r for r in rows if not r.startswith("final - ")]
    L = [f"SEQUENTIAL CHAIN '{a.name}'  ({lib.root})",
         "chain: " + (f"[{start}] -> " if start else "base -> ") + " -> ".join(names),
         "Attack-named columns are stored test sets (made against the base model); adaptive_<threat>",
         f"columns attack each model itself ({a.adaptive_max} test images).", "",
         "1. FORGETTING (rows = the model after each step)", head, "-" * len(head)]
    L += [f"{r:<{rw}}" + fmt(rows[r]) for r in steps]
    final = rows[steps[-1]]
    L += ["", "   each step's own column: right after its step -> in the final model"]
    for i, n in enumerate(names):
        c = own_column(lib, n)
        after = rows[f"step {i + 1}: {n}"].get(c)
        if after is not None and final.get(c) is not None:
            L.append(f"   {n:<34} {c:<16} {after:.4f} -> {final[c]:.4f}  ({final[c] - after:+.4f})")
    rem = [r for r in rows if r.startswith("final - ")]
    if rem:
        L += ["", "2. REMOVAL (the final model with one earlier patch subtracted; change against the final model)",
              head, "-" * len(head), f"{'final':<{rw}}" + fmt(final)]
        for r in rem:
            L.append(f"{r:<{rw}}" + fmt(rows[r]))
            L.append(f"{'':<{rw}}" + "".join(
                f"{rows[r][c] - final[c]:>+{cw}.4f}" if rows[r].get(c) is not None else f"{'-':>{cw}}" for c in cols))
        L += ["", "   The removed patch's own column is expected to fall. A fall in any other column, or in",
              "   clean accuracy, is what the later patches lose because they were trained with it in place:",
              "   in a sequential chain a patch cannot be withdrawn without retraining the ones after it."]
    t = [(n, lib.entry(n).get("training_time_s")) for n in names]
    if all(v is not None for _, v in t):
        L += ["", "Training time per step (s): " + ", ".join(f"{v:.0f}" for _, v in t)
              + f"   total {sum(v for _, v in t) / 60:.1f} min"]
    return "\n".join(L)


def main(argv=None):
    p = build_parser(__doc__)
    p.add_argument("--chain", nargs="+", required=True, metavar="STEP",
                   help="steps in training order: stored attack names and/or at_<threat>")
    p.add_argument("--name", required=True, help="chain name; step i is tagged <name><i>")
    p.add_argument("--start", default=None, metavar="PATCH",
                   help="library patch the chain is built on (e.g. a robust core); default: the base model")
    p.add_argument("--adaptive", nargs="*", default=None, choices=list(A.THREATS),
                   help="adaptive threats to report (default: those of adversarially trained patches in or "
                        "below the chain; give names to add fresh-attack columns to a known-attack chain)")
    p.add_argument("--adaptive_max", type=int, default=1000, help="test images for the adaptive columns")
    p.add_argument("--max_test", type=int, default=None,
                   help="evaluate on a fixed subset of this many images of the clean and stored test sets "
                        "(for trial runs; the default uses the whole sets)")
    p.add_argument("--no_removal", action="store_true", help="skip the removal rows")
    p.add_argument("--train_only", action="store_true", help="train the chain and stop")
    a = p.parse_args(argv)
    if a.resume and a.overwrite:
        p.error("--resume and --overwrite are mutually exclusive")
    if a.on_top_of:
        p.error("use --start, not --on_top_of")
    if len(set(a.chain)) != len(a.chain):
        p.error("a step appears twice in --chain")
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    S = Setup(a, cli.model_path(a))
    if a.start:
        if not lib.exists:
            raise SystemExit(f"--start {a.start}: no library at {lib.root}")
        lib.entry(a.start)
    names = train_chain(a, S, lib, a.chain, a.start)
    if a.train_only:
        return
    lib = PatchLibrary(lib.root)            # fresh registry after training
    lib.check_base(S.model_path)

    out_dir = os.path.join(lib.root, "eval", f"{a.name}_chain")
    fixed, threats = columns(a, lib, names, a.start)
    cols = ["clean"] + fixed + [f"adaptive_{t.name}" for t in threats]
    settings = {"chain": names, "start": a.start, "columns": cols, "adaptive_max": a.adaptive_max,
                "threats": [t.to_dict() for t in threats], "seed": a.seed, "max_test": a.max_test}
    rows_path = os.path.join(out_dir, "results.json")
    rows = {}
    if os.path.isfile(rows_path) and not a.overwrite:
        old = read_json(rows_path)
        if old.get("settings") == settings and a.resume:
            rows = old["rows"]
        elif not a.resume:
            raise SystemExit(f"{rows_path} exists; use --resume or --overwrite")
    write_config(out_dir, a, S.model_path, {"experiment": "sequential_chain", **settings})

    loaders = {"clean": S.clean_test() if not a.max_test else E.test_loader(S, None, a.max_test)}
    for atk in fixed:
        loaders[atk] = E.test_loader(S, atk, a.max_test)
    px = A.Pixels(a.model_type, S.device)
    rob_ld = None
    if threats:
        tds = D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source)
        rob_ld = A.loader(A.subset(tds, a.adaptive_max, a.seed), a.batch_size, False, 0, a.num_workers)

    def measure(label, state):
        if label in rows:
            print(f"  [resume] {label}")
            return
        print(f"\n  {label}")
        model = M.load_model(state, a.model_type, S.num_classes, S.device)
        row = {k: evaluate(model, ld, S.device, S.num_classes, k)["acc"] for k, ld in loaders.items()}
        if threats:
            rob = A.robust_eval(model, rob_ld, threats, px, S.device, a.seed, "adaptive")
            row.update({f"adaptive_{t.name}": rob[t.name] for t in threats})
        rows[label] = row
        print("    " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))
        write_json(rows_path, {"settings": settings, "rows": rows})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = ["base"]
    measure("base", S.base_state)
    if a.start:
        order.append(f"start: {a.start}")
        measure(order[-1], lib.compose(S.base_state, [a.start]))
    for i, n in enumerate(names):
        order.append(f"step {i + 1}: {n}")
        measure(order[-1], lib.compose(S.base_state, [n]))
    if not a.no_removal and len(names) > 1:
        ground = lib.compose(S.base_state, [a.start]) if a.start else S.base_state
        for j in range(len(names) - 1):
            order.append(f"final - {names[j]}")
            if order[-1] in rows:
                measure(order[-1], None)
                continue
            st = ground
            for i, n in enumerate(names):
                if i != j:
                    st = E._compose_one(st, lib.load(n))
            measure(order[-1], st)
    rows = {k: rows[k] for k in order}
    write_json(rows_path, {"settings": settings, "rows": rows})
    with open(os.path.join(out_dir, "matrix.csv"), "w", encoding="utf-8") as f:
        f.write("model," + ",".join(cols) + "\n")
        for k, row in rows.items():
            f.write(k + "," + ",".join("" if row.get(c) is None else f"{row[c]:.6f}" for c in cols) + "\n")
    report = build_report(a, lib, names, a.start, rows, cols)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\n  outputs in {out_dir}")


if __name__ == "__main__":
    main()
