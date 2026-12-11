"""
Script Name : compare_libraries.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Puts evaluation folders side by side, composition by composition.

Usage:
    python patch_library/compare_libraries.py LABEL=<eval folder> LABEL=<eval folder> [--cols ...] [--csv out.csv]
"""

import argparse
import csv
import json
import os
import sys


def load(arg):
    label, _, path = arg.partition("=")
    if not path:
        sys.exit(f"expected LABEL=PATH, got {arg!r}")
    f = os.path.join(path, "composition_results.json")
    if not os.path.isfile(f):
        sys.exit(f"{f} not found")
    with open(f, encoding="utf-8") as fh:
        return label, json.load(fh)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="LABEL=<eval folder>")
    p.add_argument("--cols", nargs="+", default=None,
                   help="columns to show (default: clean and every adaptive_* column present in all runs)")
    p.add_argument("--csv", default=None, help="also write the table to this CSV file")
    a = p.parse_args(argv)
    runs = [load(r) for r in a.runs]
    labels = [l for l, _ in runs]

    rows = []
    for _, res in runs:
        for k in res["compositions"]:
            if k not in rows:
                rows.append(k)
    common = set.intersection(*[set(next(iter(res["matrix"].values())).keys()) for _, res in runs])
    cols = a.cols or (["clean"] + sorted(c for c in common if c.startswith("adaptive_") and c != "adaptive_clean_subset"))
    cols = [c for c in cols if c in common] or sys.exit(f"none of the columns are in every run; have {sorted(common)}")

    lw = max(14, max(len(r) for r in rows) + 2)
    cw = max(9, max(len(l) for l in labels) + 2)
    table = []
    for c in cols:
        print(f"\n{c}")
        print(f"{'composition':<{lw}}" + "".join(f"{l:>{cw}}" for l in labels) +
              (f"{'Δ ' + labels[1] + '−' + labels[0]:>{cw + 12}}" if len(runs) == 2 else ""))
        for r in rows:
            vals = [res["matrix"].get(r, {}).get(c) for _, res in runs]
            cells = "".join(f"{v:>{cw}.4f}" if v is not None else f"{'–':>{cw}}" for v in vals)
            diff = (f"{vals[1] - vals[0]:>+{cw + 12}.4f}" if len(runs) == 2 and None not in vals else "")
            print(f"{r:<{lw}}{cells}{diff}")
            table.append([c, r] + ["" if v is None else f"{v:.4f}" for v in vals])

    print("\nInterference (accuracy on a patch's own column: alone − composed; > 0 = lost)")
    print(f"{'patches combined':<18}" + "".join(f"{l + ' mean':>{cw + 6}}{l + ' worst':>{cw + 7}}" for l in labels))
    sizes = sorted({r["n_patches"] for _, res in runs for r in res.get("interference", [])})
    for n in sizes:
        cells = ""
        for _, res in runs:
            v = [r["interference"] for r in res.get("interference", []) if r["n_patches"] == n]
            cells += (f"{sum(v) / len(v):>{cw + 6}.4f}{max(v):>{cw + 7}.4f}" if v else f"{'–':>{cw + 6}}{'–':>{cw + 7}}")
        print(f"{n:<18}{cells}")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["column", "composition"] + labels)
            w.writerows(table)
        print(f"\n→ {a.csv}")


if __name__ == "__main__":
    main()
