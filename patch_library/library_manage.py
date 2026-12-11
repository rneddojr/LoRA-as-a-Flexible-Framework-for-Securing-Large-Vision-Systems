"""
Script Name : library_manage.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Looks after a patch library: list, remove, check, export, stats.

Usage:
    python patch_library/library_manage.py --model_type deit3_base list | check | stats | remove <patch>
    python patch_library/library_manage.py --model_type deit3_base export --patches <patch> ... --out <model.pth>
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra.models import load_state
from patch_library import ortho as O
from patch_library.library import PatchLibrary
from patch_library.library_eval import parse_weights
from patch_library.library_train import DEFAULT_LIBRARY


def _lib(a):
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    if not lib.exists:
        raise SystemExit(f"no library at {lib.root}")
    return lib


def _base(a, lib):
    path = a.model_path.format(model=a.model_type, source=a.source)
    if not os.path.isfile(path):
        raise SystemExit(f"base checkpoint not found: {path}")
    lib.check_base(path)
    return path, load_state(path)


def cmd_list(a):
    lib = _lib(a)
    r = lib.reg
    print(f"library   {lib.root}\nbase      {r['base_model']}\nmodel     {r['model_type']} / {r['source']}, "
          f"{r['num_classes']} classes\npatches   {len(r['patches'])}")
    print()
    for n in lib.names():
        e = lib.entry(n)
        alone = "  ".join(f"{k} {v['acc']:.4f}" for k, v in e.get("alone", {}).items())
        req = lib.requires(n)
        dep = lib.dependents(n)
        print(f"  {n:<24} {e['attack']:<16} rank {e['rank']:<3} {e['condition']:<10} seed {e['seed']:<5} "
              f"{e['stored_params'] / 1e6:5.2f}M params | {'on ' + '+'.join(req) if req else 'alone'}: {alone}"
              + (f" | required by {', '.join(dep)}" if dep else ""))


def cmd_remove(a):
    lib = _lib(a)
    dep = lib.dependents(a.name)
    try:
        lib.remove(a.name, keep_file=a.keep_file, force=a.force)
    except ValueError as e:
        raise SystemExit(f"{e} (--force)")
    if dep:
        print(f"WARNING: {', '.join(dep)} were trained on top of {a.name}; they no longer compose (their "
              f"registry entries still require it). Retrain or remove them.")
    print(f"removed {a.name}" + (" (file kept in removed/)" if a.keep_file else "") +
          f"; library now: {', '.join(lib.names()) or 'empty'}")


def _maxdiff(s1, s2):
    return max(float((s1[k].float() - s2[k].float()).abs().max()) for k in s1)


def cmd_check(a):
    lib = _lib(a)
    _, base = _base(a, lib)
    names = lib.names()
    if not names:
        raise SystemExit("library is empty")
    tol = 1e-5
    ok = True
    d0 = _maxdiff(lib.compose(base, []), base)
    print(f"  compose([]) == base: max |Δ| {d0:.2e}")
    ok &= d0 == 0.0
    shuffled = names[:]
    random.Random(0).shuffle(shuffled)
    d1 = _maxdiff(lib.compose(base, names), lib.compose(base, shuffled))
    print(f"  order invariance ({' + '.join(shuffled)}): max |Δ| {d1:.2e}")
    ok &= d1 == 0.0
    full = lib.compose(base, names)
    for n in names:
        if lib.dependents(n):
            print(f"  remove {n}: skipped, required by {', '.join(lib.dependents(n))} (a core is not removable alone)")
            continue
        rest = [m for m in names if m != n]
        minus = {k: v.clone() for k, v in full.items()}
        for k, d in lib.deltas(n).items():
            minus[k] = (minus[k].float() - d).to(minus[k].dtype)
        d2 = _maxdiff(minus, lib.compose(base, rest))
        print(f"  remove {n}: (all) − ΔW vs all-but-{n}: max |Δ| {d2:.2e}")
        ok &= d2 < tol
    biggest = max(float(d.abs().max()) for n in names for d in lib.deltas(n).values())
    print(f"\n  largest single-patch |ΔW| entry: {biggest:.3e}  (float32 rounding is ~1e-7 of the weights)")
    print("  OK" if ok else "  FAILED")
    if not ok:
        sys.exit(1)


def cmd_export(a):
    lib = _lib(a)
    path, base = _base(a, lib)
    names = a.patches or lib.names()
    for n in names:
        lib.entry(n)
    w = parse_weights(a.weights)
    out = lib.export(base, names, a.out, w, os.path.join(os.path.dirname(path), "class_mappings.txt"))
    print(f"wrote {out} = base + {' + '.join(lib.closure(names))}  (class_mappings.txt copied next to it)")


def cmd_stats(a):
    import json
    import math
    lib = _lib(a)
    _, base = _base(a, lib)
    names = a.patches or lib.names()
    if not names:
        raise SystemExit("library is empty")
    pats = {n: lib.load(n) for n in names}
    flat = {n: O.flat_delta(p) for n, p in pats.items()}
    keys = sorted({k for f in flat.values() for k in f}, key=lambda k: [int(t) if t.isdigit() else t
                                                                         for t in k.replace(".", " ").split()])
    w0 = {k: base[k].double().reshape(base[k].shape[0], -1) for k in keys}
    w0_fro = {k: float(w0[k].norm()) for k in keys}
    w0_spec = {k: float(torch.linalg.matrix_norm(w0[k], 2)) for k in keys}

    def rel(d, k):
        return float(d.norm()) / w0_fro[k], float(torch.linalg.matrix_norm(d, 2)) / w0_spec[k]

    out = {"patches": {}, "cosine": {}, "sum": {}}
    w = max(len(n) for n in names)
    print(f"Size relative to the base weights (per LoRA layer, {len(keys)} layers):")
    print(f"  {'patch':<{w}}  ‖ΔW‖_F total   ‖ΔW‖/‖W0‖ mean   max (layer)                      spectral max")
    for n in names:
        r = {k: rel(flat[n][k], k) for k in flat[n]}
        tot = math.sqrt(sum(float(d.pow(2).sum()) for d in flat[n].values()))
        kmax = max(r, key=lambda k: r[k][0])
        smax = max(v[1] for v in r.values())
        cons = lib.entry(n).get("constraints", {}).get("orthogonal", "off")
        out["patches"][n] = {"total_fro": tot, "mean_rel_fro": sum(v[0] for v in r.values()) / len(r),
                             "max_rel_fro": r[kmax][0], "max_rel_fro_layer": kmax, "max_rel_spec": smax,
                             "orthogonal": cons, "per_layer": {k: {"rel_fro": v[0], "rel_spec": v[1]} for k, v in r.items()}}
        print(f"  {n:<{w}}  {tot:12.2f}   {out['patches'][n]['mean_rel_fro']:14.4f}   {r[kmax][0]:.4f} ({kmax:<24}) "
              f"{smax:9.4f}   [{cons}]")
    print("\nCosine similarity of ΔW (0 = orthogonal):")
    print(" " * (w + 2) + "".join(f"{n[:10]:>11}" for n in names))
    for x in names:
        row = []
        for y in names:
            c = 1.0 if x == y else O.overlap(pats[x], pats[y])
            out["cosine"].setdefault(x, {})[y] = c
            row.append(f"{c:11.3f}")
        print(f"  {x:<{w}}" + "".join(row))
    if len(names) > 1:
        tot_single = [out["patches"][n]["total_fro"] for n in names]
        ssum = {k: sum(flat[n][k] for n in names if k in flat[n]) for k in keys}
        tot_sum = math.sqrt(sum(float(d.pow(2).sum()) for d in ssum.values()))
        mean_single = sum(tot_single) / len(tot_single)
        r = {k: rel(d, k) for k, d in ssum.items()}
        out["sum"] = {"patches": names, "total_fro": tot_sum, "ratio_to_mean_single": tot_sum / mean_single,
                      "orthogonal_ratio": math.sqrt(sum(t * t for t in tot_single)) / mean_single,
                      "identical_ratio": float(len(names)),
                      "per_layer": {k: {"rel_fro": v[0], "rel_spec": v[1]} for k, v in r.items()}}
        print(f"\nSum of all {len(names)}: ‖Σ ΔW‖ = {tot_sum:.2f} = {tot_sum / mean_single:.2f}× a single patch "
              f"(orthogonal patches: {out['sum']['orthogonal_ratio']:.2f}×, identical: {len(names)}×)")
        top = sorted(r, key=lambda k: -r[k][1])[:a.layers]
        print(f"  layers changed most by the sum (‖ΣΔW‖/‖W0‖, Frobenius / spectral):")
        for k in top:
            single = max(rel(flat[n][k], k)[1] for n in names if k in flat[n])
            print(f"    {k:<32} {r[k][0]:.4f} / {r[k][1]:.4f}   (largest single patch, spectral: {single:.4f})")
    path = os.path.join(lib.root, "stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n→ {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--model_type", default="deit3_base", choices=["dinov2_base", "swinv2_base", "deit3_base", "resnet50", "convnext_tiny"])
    p.add_argument("--source", default="mapillary")
    p.add_argument("--model_path", default=cli.DEFAULT_MODEL)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("remove")
    r.add_argument("name")
    r.add_argument("--keep_file", action="store_true", help="move the patch file to removed/ instead of deleting it")
    r.add_argument("--force", action="store_true",
                   help="remove a patch that other patches were trained on top of (they must then be retrained)")
    sub.add_parser("check")
    st = sub.add_parser("stats")
    st.add_argument("--patches", nargs="+", help="default: every patch in the library")
    st.add_argument("--layers", type=int, default=8, help="how many of the most-changed layers to list")
    e = sub.add_parser("export")
    e.add_argument("--patches", nargs="+", help="default: every patch in the library")
    e.add_argument("--weights", nargs="+", metavar="NAME=W")
    e.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"list": cmd_list, "remove": cmd_remove, "check": cmd_check, "export": cmd_export, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    with torch.no_grad():
        main()
