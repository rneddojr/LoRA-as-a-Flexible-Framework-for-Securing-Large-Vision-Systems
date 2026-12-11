"""
Script Name : library_sweep.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Why does a sum of patches collapse? Scale sweep, pairs, and the overlap of
    the patches' effects on the logits. Nothing is trained.

Usage:
    python patch_library/library_sweep.py --model_type deit3_base --name sweep [--pairs]
"""

import csv
import itertools
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra import data as D
from elytra import models as M
from elytra.engine import evaluate
from elytra.experiments import Setup
from elytra.runs import read_json, write_config, write_json
from patch_library import adversarial as A
from patch_library import compose as CM
from patch_library import ortho as O
from patch_library.experiments import _free, eval_key, eval_targets
from patch_library.library import PatchLibrary
from patch_library.library_train import DEFAULT_LIBRARY

RESULTS = "sweep_results.json"


def default_sum_alphas(n: int):
    return sorted({round(v, 4) for v in (1 / n, 1 / math.sqrt(n), 0.25, 0.5, 0.75, 1.0)})


def plan_points(names, alphas, sum_alphas, sizes, sum_size, pairs, core=()):
    """[{label, kind, weights}] – base, each patch scaled, the sum scaled, optionally every pair."""
    pts = [{"label": "base", "kind": "base", "weights": {}, "alpha": 0.0}]
    if core:
        pts.append({"label": " + ".join(core), "kind": "base", "weights": {c: 1.0 for c in core}, "alpha": 1.0})
    for n in names:
        for al in alphas:
            pts.append({"label": f"{n} x{al:g}", "kind": "single", "weights": {n: float(al)}, "alpha": float(al)})
        if len(names) > 1 and sizes[n] > 0:
            al = sum_size / sizes[n]
            pts.append({"label": f"{n} @sum-size", "kind": "single_at_sum_size", "weights": {n: al}, "alpha": al})
    if len(names) > 1:
        for al in sum_alphas:
            pts.append({"label": f"sum x{al:g}", "kind": "sum", "weights": {n: float(al) for n in names},
                        "alpha": float(al)})
        if pairs and len(names) > 2:
            for x, y in itertools.combinations(names, 2):
                pts.append({"label": f"{x}+{y}", "kind": "pair", "weights": {x: 1.0, y: 1.0}, "alpha": 1.0})
    return pts


def function_overlap(S, lib, names, loaders, n_images, pairs):
    """Logit changes of each patch on the same images: cosines, pile-up of the sum, additivity gaps."""
    a = S.args
    xs, cols = [], []
    for col, ld in loaders.items():
        got = 0
        for x, _, _ in ld:
            x = x[:n_images - got]
            xs.append(x)
            cols += [col] * x.shape[0]
            got += x.shape[0]
            if got >= n_images:
                break
    is_clean = torch.tensor([c == "clean" for c in cols])

    @torch.no_grad()
    def out(sel):
        m = M.load_model(lib.compose(S.base_state, sel), a.model_type, S.num_classes, S.device)
        r = torch.cat([M.logits(m, x.to(S.device)).double().cpu() for x in xs])
        del m
        _free()
        return r

    # patches trained on a shared core: measure their changes from base + core, not from the base model
    ref = sorted(set.intersection(*[set(lib.closure([n])) - {n} for n in names]) - set(names))
    f0 = out(ref)
    d = {n: out([n]) - f0 for n in names}

    def cos(u, v):
        den = float(u.norm() * v.norm())
        return float((u * v).sum()) / den if den > 0 else 0.0

    res = {"images_per_column": n_images, "columns": list(loaders), "n": len(cols), "reference": ref,
           "logit_change_norm": {n: float(d[n].norm()) for n in names},
           "function_cosine": {x: {y: (1.0 if x == y else cos(d[x], d[y])) for y in names} for x in names},
           "function_cosine_clean": {x: {y: (1.0 if x == y else cos(d[x][is_clean], d[y][is_clean])) for y in names}
                                     for x in names},
           "weight_cosine": {x: {y: (1.0 if x == y else O.overlap(lib.load(x), lib.load(y))) for y in names}
                             for x in names}}
    if len(names) > 1:
        tot = sum(d.values())
        mean_single = sum(float(v.norm()) for v in d.values()) / len(names)
        f_all = out(names) - f0
        res["sum"] = {"n_patches": len(names),
                      "sum_of_changes_vs_one": float(tot.norm()) / mean_single if mean_single else None,
                      "if_identical": float(len(names)), "if_unrelated": math.sqrt(len(names)),
                      "actual_change_vs_one": float(f_all.norm()) / mean_single if mean_single else None,
                      "additivity_gap": float((f_all - tot).norm() / tot.norm().clamp(min=1e-30))}
    if pairs and len(names) > 2:
        res["pair_additivity_gap"] = {}
        for x, y in itertools.combinations(names, 2):
            pred = d[x] + d[y]
            res["pair_additivity_gap"][f"{x}+{y}"] = float((out([x, y]) - f0 - pred).norm()
                                                           / pred.norm().clamp(min=1e-30))
    return res


def _matrix(title, m, names, w):
    lines = [title, " " * (w + 2) + "".join(f"{n[:10]:>11}" for n in names)]
    for x in names:
        lines.append(f"  {x:<{w}}" + "".join(f"{m[x][y]:11.3f}" for y in names))
    return lines


def report(res) -> str:
    rows, cols, names = res["rows"], res["columns"], res["patches"]
    base = rows.get(res.get("reference_row") or "base", rows["base"])
    tol = res["clean_tol"]
    ok = lambda r: r["clean"] >= base["clean"] - tol
    lw = max(16, max(len(k) for k in rows) + 2)
    cw = max(9, max(len(c) for c in cols) + 2)
    head = f"{'model':<{lw}}{'alpha':>8}{'size':>7}" + "".join(f"{c:>{cw}}" for c in cols)
    L = ["SCALE SWEEP (accuracy; size = ‖W − W0‖ in units of one average patch)", head, "-" * len(head)]
    for kind in ("base", "single", "single_at_sum_size", "sum", "pair"):
        part = [(k, r) for k, r in rows.items() if r["kind"] == kind]
        if part and kind != "base":
            L.append("")
        for k, r in part:
            L.append(f"{k:<{lw}}{r['alpha']:>8.3f}{r['size']:>7.2f}" + "".join(f"{r[c]:>{cw}.4f}" for c in cols))

    L += ["", f"READING (clean accuracy counts as kept if it is within {tol:.2f} of "
              + (f"{res['reference_row']}'s" if res.get("reference_row") else "the base model's") + f" {base['clean']:.4f})"]
    for n in names:
        mine = sorted((r for r in rows.values() if r["kind"].startswith("single") and list(r["weights"]) == [n]),
                      key=lambda r: r["size"])
        kept = [r for r in mine if ok(r)]
        lost = [r for r in mine if not ok(r)]
        L.append(f"  {n}: clean kept up to size {max(r['size'] for r in kept):.2f}" if kept else
                 f"  {n}: clean not kept at any tested size"
                 )
        if lost:
            L[-1] += f"; lost from size {min(r['size'] for r in lost):.2f} (clean {min(lost, key=lambda r: r['size'])['clean']:.4f})"
    sums = sorted((r for r in rows.values() if r["kind"] == "sum"), key=lambda r: r["alpha"])
    if sums:
        full = next((r for r in sums if abs(r["alpha"] - 1.0) < 1e-9), sums[-1])
        at = [r for r in rows.values() if r["kind"] == "single_at_sum_size"]
        L.append(f"  sum of all {len(names)} at α = {full['alpha']:g}: size {full['size']:.2f}, clean {full['clean']:.4f} "
                 f"({'kept' if ok(full) else 'LOST'})")
        if at:
            cl = sorted(r["clean"] for r in at)
            L.append(f"  single patches scaled to that size ({res['sum_size']:.2f}): clean min {cl[0]:.4f}, "
                     f"median {cl[len(cl) // 2]:.4f}, max {cl[-1]:.4f} ({sum(ok(r) for r in at)} of {len(at)} kept)")
        kept = [r for r in sums if ok(r)]
        L.append(f"  the sum keeps clean accuracy up to α = {max(r['alpha'] for r in kept):g} "
                 f"(size {max(r['size'] for r in kept):.2f})" if kept else
                 "  the sum does not keep clean accuracy at any tested α")
        L.append("  each patch's own column: alone (α = 1) → inside the scaled sum")
        for r in sums:
            parts = []
            for n in names:
                c = res["own_column"].get(n)
                alone = rows.get(f"{n} x1")
                if c in cols and alone is not None:
                    parts.append(f"{n} {alone[c]:.3f}→{r[c]:.3f}")
            if parts:
                L.append(f"    α = {r['alpha']:<6g} " + "  ".join(parts))
    fo = res.get("function_overlap")
    if fo:
        w = max(len(n) for n in names)
        L += ["", f"FUNCTION OVERLAP (logit change of each patch on the same {fo['n']} images: "
                  f"up to {fo['images_per_column']} from each of {', '.join(fo['columns'])})"
                  + (f"; changes are measured from base + {' + '.join(fo['reference'])}" if fo.get("reference") else "")]
        L += _matrix("Cosine of the logit changes (1 = the patches do the same thing to the outputs):",
                     fo["function_cosine"], names, w)
        L += [""] + _matrix("The same on the clean images only:", fo["function_cosine_clean"], names, w)
        L += [""] + _matrix("Cosine of the weights ΔW, for comparison:", fo["weight_cosine"], names, w)
        if "sum" in fo:
            s = fo["sum"]
            L += ["", f"  Σ of the {s['n_patches']} single-patch changes is {s['sum_of_changes_vs_one']:.2f}× one change "
                      f"(identical patches: {s['if_identical']:.0f}×, unrelated: {s['if_unrelated']:.2f}×)",
                  f"  the composed model actually changes the logits by {s['actual_change_vs_one']:.2f}× one change; "
                  f"additivity gap {s['additivity_gap']:.3f} (0 = the patches' effects simply add)"]
        if fo.get("pair_additivity_gap"):
            L.append("  additivity gap per pair:")
            for k, v in sorted(fo["pair_additivity_gap"].items(), key=lambda kv: -kv[1]):
                L.append(f"    {k:<{2 * w + 3}} {v:.3f}")
    L += ["", "Attack-named columns are stored transfer sets; adaptive_<threat> columns attack each swept model itself.",
          f"Accuracies are on at most {res['max_eval']} test images per column"
          + (f" ({res['adaptive_n']} for the adaptive columns)." if res.get("adaptive_n") else ".")]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="+", help="patches to sweep (default: all in the library)")
    p.add_argument("--alphas", type=float, nargs="+", default=[1, 2, 3, 4], help="scales of each single patch")
    p.add_argument("--sum_alphas", type=float, nargs="+", default=None,
                   help="scales of the sum of all patches (default: 1/N, 1/√N, 0.25, 0.5, 0.75, 1)")
    p.add_argument("--pairs", action="store_true", help="also every pair at α = 1 (and its additivity gap)")
    p.add_argument("--eval_attacks", nargs="+", help="stored test sets (default: the patches' own attacks)")
    p.add_argument("--adaptive", nargs="*", default=None, choices=list(A.THREATS),
                   help="adaptive threats (default: those of the adversarially trained patches; "
                        "--adaptive with no names switches them off)")
    p.add_argument("--max_eval", type=int, default=2000, help="test images per column (0 = all)")
    p.add_argument("--adaptive_max", type=int, default=500, help="test images for the adaptive columns")
    p.add_argument("--eval_steps", type=int, default=None, help="attack steps for the adaptive columns")
    p.add_argument("--overlap_images", type=int, default=128,
                   help="images per column for the function-overlap check (0 = skip it)")
    p.add_argument("--clean_tol", type=float, default=0.05,
                   help="report: clean accuracy is 'kept' if it is within this of the base model's")
    p.add_argument("--name", default=None, help="output folder name under <library>/eval/")
    a = p.parse_args(argv)
    if a.resume and a.overwrite:
        p.error("--resume and --overwrite are mutually exclusive")
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    if not lib.exists:
        raise SystemExit(f"no library at {lib.root}; train one with patch_library/library_train.py")
    names = sorted(set(a.patches)) if a.patches else lib.names()
    if not names:
        raise SystemExit("the library is empty")
    for n in names:
        lib.entry(n)
    out_dir = os.path.join(lib.root, "eval", a.name or time.strftime("sweep_%Y%m%d_%H%M%S"))
    res_path = os.path.join(out_dir, RESULTS)
    done = {}
    if os.path.isfile(res_path):
        if a.resume:
            done = read_json(res_path).get("rows", {})
            print(f"  [resume] {len(done)} models already measured in {res_path}")
        elif not a.overwrite:
            raise SystemExit(f"{res_path} exists. Use --resume to continue it, --overwrite to redo it, "
                             f"or another --name.")

    eval_attacks, adaptive = eval_targets(a, lib, names, a.eval_attacks, a.adaptive, a.eval_steps)
    sizes = {n: CM.delta_norm(lib, [n]) for n in names}
    unit = sum(sizes.values()) / len(sizes)
    sum_size = CM.delta_norm(lib, names)
    sum_alphas = a.sum_alphas if a.sum_alphas is not None else default_sum_alphas(len(names))
    core = sorted(set(lib.closure(names)) - set(names))    # required patches that are not swept: always at weight 1
    if core:
        print(f"  the swept patches require {', '.join(core)}: included in every model at weight 1; "
              f"sizes count the swept patches only")
    pts = plan_points(names, a.alphas, sum_alphas, sizes, sum_size, a.pairs, core)
    for pt in pts:
        if pt["kind"].startswith("single"):
            pt["size"] = abs(pt["alpha"]) * sizes[next(iter(pt["weights"]))] / unit
        elif pt["kind"] == "sum":
            pt["size"] = abs(pt["alpha"]) * sum_size / unit
        else:
            sw = {k: v for k, v in pt["weights"].items() if k in names}
            pt["size"] = CM.delta_norm(lib, list(sw), sw) / unit if sw else 0.0

    S = Setup(a, cli.model_path(a))
    lib.check_base(S.model_path)
    write_config(out_dir, a, S.model_path, {"experiment": "patch_library_sweep", "library": os.path.abspath(lib.root),
                                            "patches": names, "points": [pt["label"] for pt in pts],
                                            "eval_attacks": eval_attacks,
                                            "adaptive_threats": [t.to_dict() for t in adaptive]})
    cap = a.max_eval or None
    test = D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source)
    loaders = {"clean": A.loader(A.subset(test, cap, a.seed), a.batch_size, False, 0, a.num_workers)}
    for atk in eval_attacks:
        ds = D.attack_dataset(a.adv_root, a.model_type, a.source, atk, "test", S.c2i)
        loaders[atk] = A.loader(A.subset(ds, cap, a.seed), a.batch_size, False, 0, a.num_workers)
    adaptive_ld = A.loader(A.subset(test, a.adaptive_max, a.seed), a.batch_size, False, 0, a.num_workers) \
        if adaptive else None
    px = A.Pixels(a.model_type, S.device)
    cols = list(loaders) + [f"adaptive_{t.name}" for t in adaptive]
    res = {"library": os.path.abspath(lib.root), "patches": names, "columns": cols,
           "own_column": {n: eval_key(lib.entry(n)) for n in names},
           "patch_size": sizes, "unit_size": unit, "sum_size": sum_size / unit,
           "sum_size_if_orthogonal": math.sqrt(sum(v * v for v in sizes.values())) / unit,
           "max_eval": a.max_eval or len(test), "adaptive_n": a.adaptive_max if adaptive else None,
           "clean_tol": a.clean_tol, "reference_row": " + ".join(core) if core else None, "rows": {}}
    print(f"  {len(names)} patches, {len(pts)} models; ‖Σ ΔW‖ = {res['sum_size']:.2f}× one patch "
          f"(orthogonal patches would give {res['sum_size_if_orthogonal']:.2f}×, identical ones {len(names)}×)")

    for i, pt in enumerate(pts):
        key = pt["label"]
        prev = done.get(key)
        if prev is not None and prev.get("weights") == pt["weights"] and all(c in prev for c in cols):
            res["rows"][key] = prev
            continue
        print(f"\n  [{i + 1}/{len(pts)}] {key}  (size {pt['size']:.2f})")
        model = M.load_model(lib.compose(S.base_state, list(pt["weights"]), pt["weights"]),
                             a.model_type, S.num_classes, S.device)
        row = dict(pt)
        for c, ld in loaders.items():
            row[c] = evaluate(model, ld, S.device, S.num_classes, c)["acc"]
        if adaptive:
            rob = A.robust_eval(model, adaptive_ld, adaptive, px, S.device, a.seed, "adaptive")
            for t in adaptive:
                row[f"adaptive_{t.name}"] = rob[t.name]
        res["rows"][key] = row
        print("    " + "  ".join(f"{c}={row[c]:.4f}" for c in cols))
        write_json(res_path, res)
        del model
        _free()

    if a.overlap_images > 0:
        print("\n  function overlap")
        res["function_overlap"] = function_overlap(S, lib, names, loaders, a.overlap_images, a.pairs)
    write_json(res_path, res)
    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "n_patches", "alpha", "size"] + cols)
        for k, r in res["rows"].items():
            w.writerow([k, r["kind"], len(r["weights"]), f"{r['alpha']:.4f}", f"{r['size']:.4f}"]
                       + [f"{r[c]:.4f}" for c in cols])
    fo = res.get("function_overlap")
    if fo:
        with open(os.path.join(out_dir, "function_overlap.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["patch_a", "patch_b", "function_cosine", "function_cosine_clean", "weight_cosine",
                        "pair_additivity_gap"])
            for x, y in itertools.combinations(names, 2):
                gap = (fo.get("pair_additivity_gap") or {}).get(f"{x}+{y}")
                w.writerow([x, y, f"{fo['function_cosine'][x][y]:.4f}", f"{fo['function_cosine_clean'][x][y]:.4f}",
                            f"{fo['weight_cosine'][x][y]:.4f}", "" if gap is None else f"{gap:.4f}"])
    text = report(res)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"  → {out_dir}")


if __name__ == "__main__":
    main()
