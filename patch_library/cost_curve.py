"""
Script Name : cost_curve.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    One table of cost against result for library patches and baselines, from
    what their training runs stored.

Usage:
    python patch_library/cost_curve.py --model_type deit3_base --name cost --patches <patch> ... --baselines <name> ...
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elytra import cli
from elytra.runs import read_json
from patch_library.library import PatchLibrary
from patch_library.library_train import DEFAULT_LIBRARY


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="*", default=[])
    p.add_argument("--baselines", nargs="*", default=[])
    p.add_argument("--baseline_dir", default="./results/baselines")
    p.add_argument("--name", default="cost_curve")
    a = p.parse_args(argv)
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    rows = []
    for n in a.patches:
        e = lib.entry(n)
        on = lib.requires(n)
        cols = {("clean" if k == "clean" else k): v["acc"] for k, v in (e.get("alone") or {}).items()}
        rows.append({"name": n, "kind": "patch" + (f" on {on[0]}" if on else ""),
                     "training": "adversarial" if e.get("threat") else "stored set",
                     "blocks": e.get("blocks", "all"), "rank": e.get("rank"),
                     "params": e.get("trainable_params"), "minutes": (e.get("training_time_s") or 0) / 60, **cols})
    for n in a.baselines:
        path = os.path.join(a.baseline_dir, a.model_type, a.source, n, "results.json")
        if not os.path.isfile(path):
            raise SystemExit(f"no baseline results at {path}")
        r = read_json(path)
        cols = {k: v["acc"] for k, v in r["test"].items()}
        cols.update({f"adaptive_{k}": v for k, v in (r.get("adaptive") or {}).items() if k not in ("n", "clean")})
        rows.append({"name": n, "kind": "baseline " + r["method"],
                     "training": "adversarial" if r["method"].startswith("at_") else "stored set",
                     "blocks": r.get("blocks", "all"), "rank": r.get("rank"),
                     "params": r.get("trainable_params"), "minutes": r["training_time_s"] / 60, **cols})
    if not rows:
        raise SystemExit("give --patches and/or --baselines")
    fixed = ["name", "kind", "training", "blocks", "rank", "params", "minutes", "clean"]
    extra = sorted({k for r in rows for k in r} - set(fixed))
    rows.sort(key=lambda r: r["minutes"])
    out_dir = os.path.join(lib.root, "eval", a.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cost_curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fixed + extra)
        for r in rows:
            w.writerow([r.get(c, "") if r.get(c) is not None else "" for c in fixed + extra])
    nw = max(len(r["name"]) for r in rows) + 2
    kw = max(len(r["kind"]) for r in rows) + 2
    L = ["COST AGAINST RESULT (sorted by training time; accuracy columns as stored at training time)",
         f"{'':<{nw}}{'kind':<{kw}}{'blocks':>10}{'rank':>6}{'params':>11}{'minutes':>9}"
         + "".join(f"{c[:15]:>16}" for c in ["clean"] + extra)]
    for r in rows:
        par = f"{r['params'] / 1e6:.2f}M" if r.get("params") else "-"
        L.append(f"{r['name']:<{nw}}{r['kind']:<{kw}}{str(r['blocks']):>10}{str(r['rank'] or '-'):>6}{par:>11}"
                 f"{r['minutes']:>9.1f}" + "".join(
                     f"{r[c]:>16.4f}" if isinstance(r.get(c), float) else f"{'-':>16}" for c in ["clean"] + extra))
    L += ["", "Attack-named columns are stored test sets; adaptive_<threat> columns attack that model itself.",
          "Training times are comparable only between runs on the same machine and the same number of images."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "cost_curve.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text + f"\n  -> {out_dir}")


if __name__ == "__main__":
    main()
