"""
Script Name : aggregate_seeds.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Mean and standard deviation of one evaluation over the libraries of several
    seeds. Nothing is trained.

Usage:
    python patch_library/aggregate_seeds.py --model_type deit3_base --eval core_methods --libraries <lib> <lib> ...
"""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elytra import cli
from elytra.runs import read_json, write_json

SKIP = ("clean_delta_vs_base", "adaptive_clean_subset")


def load_eval(folder):
    p = os.path.join(folder, "methods_results.json")
    if os.path.isfile(p):
        m = read_json(p)["matrix"]
        return {f"{method} | {comp}": row for method, rows in m.items() for comp, row in rows.items()}
    p = os.path.join(folder, "composition_results.json")
    if os.path.isfile(p):
        return dict(read_json(p)["matrix"])
    return None


def stats(vals):
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return mean, sd, n


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--libraries", nargs="*", default=[], help="one library per seed ({model}/{source} filled in)")
    p.add_argument("--eval", default=None, help="evaluation folder name under <library>/eval/")
    p.add_argument("--baseline_dirs", nargs="*", default=[], help="one baseline output folder per seed")
    p.add_argument("--baselines", nargs="*", default=[], help="baseline folder names to summarise")
    p.add_argument("--name", default=None)
    p.add_argument("--output_dir", default="./results/seed_summary/{model}/{name}")
    a = p.parse_args(argv)
    table = {}
    used = []
    if a.eval:
        for lib in a.libraries:
            folder = os.path.join(lib.format(model=a.model_type, source=a.source), "eval", a.eval)
            rows = load_eval(folder)
            if rows is None:
                print(f"  NOTE: no results in {folder}; skipped")
                continue
            used.append(folder)
            for r, row in rows.items():
                for c, v in row.items():
                    if isinstance(v, (int, float)) and "__" not in c and c not in SKIP:
                        table.setdefault(r, {}).setdefault(c, []).append(float(v))
    for b in a.baselines:
        for d in a.baseline_dirs:
            path = os.path.join(d, a.model_type, a.source, b, "results.json")
            if not os.path.isfile(path):
                print(f"  NOTE: no {path}; skipped")
                continue
            used.append(path)
            r = read_json(path)
            row = {k: v["acc"] for k, v in r["test"].items()}
            row.update({f"adaptive_{k}": v for k, v in (r.get("adaptive") or {}).items() if k not in ("n", "clean")})
            row["training_minutes"] = r["training_time_s"] / 60
            for c, v in row.items():
                table.setdefault(f"baseline | {b}", {}).setdefault(c, []).append(float(v))
    if not table:
        raise SystemExit("nothing found: give --libraries with --eval and/or --baseline_dirs with --baselines")
    cols = []
    for row in table.values():
        cols += [c for c in row if c not in cols]
    name = a.name or (a.eval or "baselines")
    out_dir = a.output_dir.format(model=a.model_type, name=name)
    os.makedirs(out_dir, exist_ok=True)
    summary = {r: {c: dict(zip(("mean", "std", "n"), stats(v))) for c, v in row.items()} for r, row in table.items()}
    write_json(os.path.join(out_dir, "summary.json"), {"sources": used, "summary": summary})
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row"] + [x for c in cols for x in (c + "_mean", c + "_std", c + "_n")])
        for r, row in summary.items():
            w.writerow([r] + [x for c in cols for x in ((f"{row[c]['mean']:.6f}", f"{row[c]['std']:.6f}", row[c]["n"])
                                                        if c in row else ("", "", ""))])
    rw = max(len(r) for r in summary) + 2
    cw = max(16, max(len(c) for c in cols) + 2)
    pct = lambda c: c != "training_minutes"
    L = [f"MEAN ± STD OVER SEEDS  ({a.model_type}; accuracy in %, {len(used)} result files)",
         " " * rw + "".join(f"{c[:cw - 2]:>{cw}}" for c in cols)]
    for r, row in summary.items():
        cells = []
        for c in cols:
            if c not in row:
                cells.append(f"{'-':>{cw}}")
                continue
            k = 100 if pct(c) else 1
            v = row[c]
            cell = "%.1f ± %.1f (%d)" % (k * v["mean"], k * v["std"], v["n"])
            cells.append(f"{cell:>{cw}}")
        L.append(f"{r:<{rw}}" + "".join(cells))
    L += ["", "(n) = number of seeds behind the cell. Std is the sample standard deviation (n - 1)."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text + f"\n  -> {out_dir}")


if __name__ == "__main__":
    main()
