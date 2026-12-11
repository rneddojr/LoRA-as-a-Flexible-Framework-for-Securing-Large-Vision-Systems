"""
Script Name : process_mapillary.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Builds the sign-crop dataset from the raw Mapillary Traffic Sign Dataset:
    index the annotations, plan a split by photo group (no leakage), crop.
    Writes 40-class and 55-class metadata over the same images.

Usage:
    python Datasets/process_mapillary.py --workers 8
    python Datasets/process_mapillary.py --plan_only | --crop_only
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

FULLY_ANN = ("mtsd_fully_annotated_annotation", "mtsd_v2_fully_annotated")
PARTIAL_ANN = ("mtsd_partially_annotated_annotation", "mtsd_v2_partially_annotated")
FLAG_KEYS = ("ambiguous", "dummy", "occluded", "out-of-frame", "exterior", "barrier",
             "included", "direction-or-information", "highway")


class ClassSpec:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        self.coarse = [(c, [re.compile(p) for p in pats]) for c, pats in spec["classes"].items()]
        self.fine = {}
        for c, rules in spec.get("fine", {}).items():
            rules = rules if isinstance(rules, list) else [rules]
            self.fine[c] = [(re.compile(d["value_regex"]), set(int(v) for v in d["keep_values"]), d["name"])
                            for d in rules]
        self.path = path

    def classify(self, label):
        for c, pats in self.coarse:
            if any(p.search(label) for p in pats):
                fine = c
                if c in self.fine:
                    fine = None
                    for rx, keep, name in self.fine[c]:
                        m = rx.search(label)
                        if m:
                            v = int(m.group(1))
                            fine = name.format(v=v) if v in keep else None
                            break
                return c, fine
        return None, None


def read_keys(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def ann_path(mtsd_root, subset, key):
    a, b = FULLY_ANN if subset == "fully" else PARTIAL_ANN
    return os.path.join(mtsd_root, a, b, "annotations", f"{key}.json")


def union_find_groups(rows, fully_split):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        node = ("F:" if r["subset"] == "fully" else "P:") + r["image_key"]
        find(node)
        if r.get("linked_fully_key"):
            a, b = find("F:" + r["linked_fully_key"]), find(node)
            if a != b:
                parent[b] = a
    members = defaultdict(set)
    for n in list(parent):
        members[find(n)].add(n)
    gsplit = {}
    for g, nodes in members.items():
        ss = {fully_split.get(n[2:], "train") for n in nodes if n.startswith("F:")} or {"train"}
        gsplit[g] = "test" if ss & {"val", "test"} else "train"
    for r in rows:
        g = find(("F:" if r["subset"] == "fully" else "P:") + r["image_key"])
        r["group"], r["group_split"] = g, gsplit[g]
    return {"n_groups": len(members),
            "multi_photo_groups": sum(len(v) > 1 for v in members.values()),
            "largest_group_photos": max((len(v) for v in members.values()), default=0)}


def index_from_annotations(args):
    root = args.mtsd_root
    fully_split = {}
    for s in ("train", "val", "test"):
        for k in read_keys(os.path.join(root, *FULLY_ANN, "splits", f"{s}.txt")):
            fully_split[k] = s
    partial_keys = read_keys(os.path.join(root, *PARTIAL_ANN, "splits", "train.txt"))
    jobs = [("fully", k, s) for k, s in fully_split.items()] + [("partial", k, "train") for k in partial_keys]
    print(f"Indexing {len(jobs)} annotation files …")
    rows, missing, t0 = [], 0, time.time()
    for n, (subset, key, mtsd_split) in enumerate(jobs):
        if n % 20000 == 0:
            print(f"  {n}/{len(jobs)}  ({time.time()-t0:.0f}s)")
        p = ann_path(root, subset, key)
        if not os.path.isfile(p):
            missing += 1
            continue
        with open(p, encoding="utf-8") as f:
            ann = json.load(f)
        W, H = ann.get("width"), ann.get("height")
        for obj in ann.get("objects", []):
            bbox, props = obj.get("bbox") or {}, obj.get("properties") or {}
            corr = obj.get("correspondence") or obj.get("correspondance") or {}
            r = dict(subset=subset, image_key=key, object_key=obj.get("key"), label=obj.get("label", ""),
                     linked_fully_key=corr.get("image_key") if subset == "partial" else "",
                     sign_id=(corr.get("object_key") or obj.get("key")) if subset == "partial" else obj.get("key"),
                     mtsd_split=mtsd_split, img_w=W, img_h=H, ispano=ann.get("ispano", False),
                     flags=";".join(k for k in FLAG_KEYS if props.get(k)), flags_verified=True,
                     cross_boundary="cross_boundary" in bbox)
            for k in ("xmin", "ymin", "xmax", "ymax"):
                r[k] = bbox.get(k)
            rows.append(r)
    print(f"  {len(rows)} objects ({missing} images without annotation file, e.g. MTSD test) "
          f"in {time.time()-t0:.0f}s")
    stats = union_find_groups(rows, fully_split)
    return rows, stats


def index_from_csv(path):
    """Reuse an objects_index.csv from a previous run. An index may lack property
    flags for some objects, so flags are re-checked at crop time."""
    import pandas as pd
    df = pd.read_csv(path, low_memory=False, keep_default_na=False)
    rows = df.to_dict("records")
    for r in rows:
        if "flags" not in r:
            reason = str(r.get("reason", ""))
            r["flags"] = reason[5:].replace(",", ";") if reason.startswith("flag:") else ""
            r["flags_verified"] = False
        if "cross_boundary" not in r:
            r["cross_boundary"] = str(r.get("reason", "")) == "cross_boundary_or_no_bbox"
        for k in ("xmin", "ymin", "xmax", "ymax", "img_w", "img_h"):
            try:
                r[k] = float(r[k]) if r[k] != "" else None
            except (TypeError, ValueError):
                r[k] = None
    if not all("group" in r and "group_split" in r for r in rows[:1]):
        raise ValueError("index has no group columns – rebuild it from the annotations")
    n_groups = len({r["group"] for r in rows})
    print(f"Loaded {len(rows)} objects / {n_groups} groups from {path}")
    return rows, {"n_groups": n_groups, "source": path}


def apply_filters(rows, spec, args):
    drop_flags = set(f for f in args.drop_flags.split(",") if f)
    why = Counter()
    for r in rows:
        r["keep"], r["reason"] = False, ""
        coarse, fine = spec.classify(r["label"])
        r["unified_class"], r["unified_class_fine"] = coarse or "", fine or ""
        if r.get("xmin") not in (None, "") and not r.get("cross_boundary"):
            W, H = r.get("img_w") or 1e9, r.get("img_h") or 1e9
            x1, y1 = max(0, int(r["xmin"])), max(0, int(r["ymin"]))
            x2, y2 = int(min(W, r["xmax"])), int(min(H, r["ymax"]))
            r.update(x1=x1, y1=y1, bbox_w=x2 - x1, bbox_h=y2 - y1, native_side=max(x2 - x1, y2 - y1))
        flags = set(str(r.get("flags", "")).split(";")) - {""}
        if coarse is None:
            r["reason"] = "class_not_in_spec"
        elif "x1" not in r:
            r["reason"] = "cross_boundary_or_no_bbox"
        elif flags & drop_flags:
            r["reason"] = "flag:" + ",".join(sorted(flags & drop_flags))
        elif r["bbox_w"] < args.min_size or r["bbox_h"] < args.min_size:
            r["reason"] = "too_small"
        else:
            r["keep"] = True
        why[r["reason"] or "kept"] += 1
    return why


def stratified_group_split(kept, args):
    """Whole groups only. MTSD val/test groups are forced to test; the rest are
    visited in a seeded random order and each goes to whichever of test/val
    most reduces its per-class shortfall (else train). Groups larger than
    --max_eval_group crops always go to train, so val/test are made of many
    independent groups instead of a few huge street sequences."""
    stratum = lambda r: r["unified_class_fine"] or r["unified_class"]
    total = Counter(stratum(r) for r in kept)
    groups = defaultdict(list)
    for r in kept:
        groups[r["group"]].append(r)
    target = {"test": {c: args.test_frac * n for c, n in total.items()},
              "val": {c: args.val_frac * n for c, n in total.items()}}
    cur = {"test": Counter(), "val": Counter()}
    assign = {}
    free = []
    for g, rs in groups.items():
        if rs[0]["group_split"] == "test":
            assign[g] = "test"
            cur["test"].update(stratum(r) for r in rs)
        else:
            free.append(g)
    rng = random.Random(args.seed)
    rng.shuffle(free)
    for g in free:
        if len(groups[g]) > args.max_eval_group:
            assign[g] = "train"
            continue
        cnt = Counter(stratum(r) for r in groups[g])
        best, best_score = "train", 0.0
        for s in ("test", "val"):
            gain = over = 0.0
            for c, k in cnt.items():
                need = max(0.0, target[s][c] - cur[s][c])
                gain += min(k, need) / total[c]
                over += max(0.0, k - need) / total[c]
            score = gain - over
            if score > best_score:
                best, best_score = s, score
        assign[g] = best
        if best != "train":
            cur[best].update(cnt)
    for r in kept:
        r["split"] = assign[r["group"]]


def pct(a, qs=(10, 25, 50, 75, 90)):
    a = np.asarray(a, float)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} if len(a) else {}


PLAN_COLS = ["image_path", "source", "original_class", "unified_class", "unified_class_fine",
             "original_split", "subset", "image_key", "object_key", "group", "sign_id",
             "x1", "y1", "bbox_w", "bbox_h", "native_side", "flags", "flags_verified"]


def plan(rows, spec, args, group_stats):
    why = apply_filters(rows, spec, args)
    kept = [r for r in rows if r["keep"]]
    stratified_group_split(kept, args)
    for r in kept:
        r["image_path"] = "/".join([args.out_dir.rstrip("/\\").replace("\\", "/"), r["split"], "images",
                                    f"mapillary_{r['subset']}_{r['image_key']}_{r['object_key']}.png"])
        r["source"], r["original_class"], r["original_split"] = "mapillary", r["label"], r["mtsd_split"]

    gs, ss = defaultdict(set), defaultdict(set)
    for r in kept:
        gs[r["group"]].add(r["split"]); ss[r["sign_id"]].add(r["split"])
    crossing = (sum(len(v) > 1 for v in gs.values()), sum(len(v) > 1 for v in ss.values()))
    assert crossing == (0, 0), f"groups/signs crossing splits: {crossing}"

    plan_dir = os.path.join(args.out_dir, "split_plan")
    os.makedirs(plan_dir, exist_ok=True)
    for s in ("train", "val", "test"):
        with open(os.path.join(plan_dir, f"{s}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=PLAN_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(r for r in kept if r["split"] == s)

    def counts(key):
        out = {}
        for s in ("train", "val", "test"):
            out[s] = dict(sorted(Counter(r[key] for r in kept if r["split"] == s and r[key]).items()))
        return out

    coarse, fine = counts("unified_class"), counts("unified_class_fine")
    n = {s: sum(1 for r in kept if r["split"] == s) for s in ("train", "val", "test")}
    sides = [r["native_side"] for r in kept]
    report = {
        "config": {k: v for k, v in vars(args).items()}, "class_spec": spec.path,
        "grouping": group_stats, "objects_total": len(rows), "objects_kept": len(kept),
        "filter_counts": dict(why), "split_sizes": n,
        "split_fractions": {s: n[s] / max(len(kept), 1) for s in n},
        "groups_per_split": {s: len({r["group"] for r in kept if r["split"] == s}) for s in n},
        "n_classes": {"coarse": len({r["unified_class"] for r in kept}),
                      "fine": len({r["unified_class_fine"] for r in kept if r["unified_class_fine"]})},
        "min_test_count": {"coarse": min(coarse["test"].values()), "fine": min(fine["test"].values())},
        "class_counts_coarse": coarse, "class_counts_fine": fine,
        "native_size_px": {**pct(sides), "share_le_32": float(np.mean(np.asarray(sides) <= 32)),
                           "share_ge_224": float(np.mean(np.asarray(sides) >= 224))},
        "flags_verified_at_index": not bool(args.from_index),  # else re-checked at crop time
    }
    with open(os.path.join(args.out_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nkept {len(kept)}/{len(rows)}  filters: {dict(why)}")
    print(f"split sizes: {n}  fractions: " + ", ".join(f"{s}={v:.3f}" for s, v in report["split_fractions"].items()))
    print(f"classes: {report['n_classes']}   smallest test class: {report['min_test_count']}")
    print(f"→ {plan_dir}/{{train,val,test}}.csv\n→ {os.path.join(args.out_dir, 'split_report.json')}")
    return kept


def index_images(mtsd_root):
    paths = {}
    for d in os.listdir(mtsd_root):
        m = re.match(r"mtsd_(fully|partially)_annotated_images\.", d)
        img_dir = os.path.join(mtsd_root, d, "images")
        if m and os.path.isdir(img_dir):
            subset = "fully" if m.group(1) == "fully" else "partial"
            with os.scandir(img_dir) as it:
                for e in it:
                    if e.name.lower().endswith(".jpg"):
                        paths[(subset, e.name[:-4])] = e.path
    return paths


def square_crop(img, x1, y1, x2, y2, margin):
    import cv2
    H, W = img.shape[:2]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    s = int(round(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)))
    a, b = int(round(cx - s / 2)), int(round(cy - s / 2))
    crop = img[max(0, b):min(H, b + s), max(0, a):min(W, a + s)]
    pads = (max(0, -b), max(0, b + s - H), max(0, -a), max(0, a + s - W))
    if any(pads):
        crop = cv2.copyMakeBorder(crop, *pads, cv2.BORDER_REPLICATE)
    return crop


def crop_worker(img_path, ann_file, objs, margin, save_size, drop_flags):
    import cv2
    props = {}
    if ann_file and os.path.isfile(ann_file):
        with open(ann_file, encoding="utf-8") as f:
            props = {o.get("key"): (o.get("properties") or {}) for o in json.load(f).get("objects", [])}
    todo = []
    out = []
    for o in objs:
        p = props.get(o["object_key"], {})
        if any(p.get(fl) for fl in drop_flags):
            out.append((o["image_path"], "flag_dropped"))
        else:
            todo.append(o)
    if not todo:
        return out
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        return out + [(o["image_path"], "unreadable") for o in todo]
    for o in todo:
        x1, y1 = int(o["x1"]), int(o["y1"])
        c = square_crop(img, x1, y1, x1 + int(o["bbox_w"]), y1 + int(o["bbox_h"]), margin)
        if save_size:
            c = cv2.resize(c, (save_size, save_size),
                           interpolation=cv2.INTER_AREA if c.shape[0] > save_size else cv2.INTER_CUBIC)
        os.makedirs(os.path.dirname(o["image_path"]), exist_ok=True)
        cv2.imwrite(o["image_path"], c)
        out.append((o["image_path"], "ok"))
    return out


def crop(args):
    plan_dir = os.path.join(args.out_dir, "split_plan")
    planned = []
    for s in ("train", "val", "test"):
        with open(os.path.join(plan_dir, f"{s}.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["split"] = s
                planned.append(r)
    fine_dir = args.out_dir.rstrip("/\\") + "_fine"
    for d in (args.out_dir, fine_dir):
        for s in ("train", "val", "test"):
            meta = os.path.join(d, s, "metadata.csv")
            if os.path.isfile(meta) and not args.overwrite:
                sys.exit(f"{meta} exists; use --overwrite")
    print(f"Cropping {len(planned)} planned objects …")
    img_paths = index_images(args.mtsd_root)
    by_image, missing = defaultdict(list), 0
    for r in planned:
        p = img_paths.get((r["subset"], r["image_key"]))
        if p is None:
            missing += 1
            continue
        by_image[(p, ann_path(args.mtsd_root, r["subset"], r["image_key"]))].append(r)
    print(f"  {len(by_image)} images to decode; {missing} planned objects have no image file")
    drop_flags = [f for f in args.drop_flags.split(",") if f]
    status, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(crop_worker, p, a,
                          [{k: o[k] for k in ("image_path", "object_key", "x1", "y1", "bbox_w", "bbox_h")}
                           for o in objs], args.margin, args.save_size, drop_flags)
                for (p, a), objs in by_image.items()]
        for i, fu in enumerate(as_completed(futs)):
            status.update(dict(fu.result()))
            if i % 2000 == 0:
                print(f"  {i}/{len(futs)} images ({time.time()-t0:.0f}s)")
    cols = [c for c in PLAN_COLS if c not in ("x1", "y1", "flags_verified")]
    for d, level in ((args.out_dir, "coarse"), (fine_dir, "fine")):
        for s in ("train", "val", "test"):
            rows = []
            for r in planned:
                if r["split"] != s or status.get(r["image_path"]) != "ok":
                    continue
                if level == "fine":
                    if not r["unified_class_fine"]:
                        continue
                    r = dict(r, unified_class=r["unified_class_fine"])
                rows.append(r)
            os.makedirs(os.path.join(d, s), exist_ok=True)
            with open(os.path.join(d, s, "metadata.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            print(f"  {level:6s} {s:5s}: {len(rows)} crops → {os.path.join(d, s, 'metadata.csv')}")
    print(f"Done in {time.time()-t0:.0f}s; status: {dict(Counter(status.values()))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mtsd_root", default="./Datasets/Mapillary")
    ap.add_argument("--out_dir", default="./Datasets/Mapillary_Signs")
    ap.add_argument("--class_spec", default="./Datasets/mapillary_classes.json")
    ap.add_argument("--from_index", default="", help="reuse an objects_index.csv instead of reading annotations")
    ap.add_argument("--drop_flags", default="ambiguous,dummy")
    ap.add_argument("--min_size", type=int, default=24)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--save_size", type=int, default=0, help="0 = native resolution")
    ap.add_argument("--test_frac", type=float, default=0.15, help="target share of every class in test")
    ap.add_argument("--val_frac", type=float, default=0.15, help="target share of every class in val")
    ap.add_argument("--max_eval_group", type=int, default=40,
                    help="MTSD-train groups with more crops than this always stay in train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--crop_only", action="store_true", help="crop an existing split_plan/")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.crop_only:
        return crop(args)
    spec = ClassSpec(args.class_spec)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.from_index:
        rows, gstats = index_from_csv(args.from_index)
    else:
        rows, gstats = index_from_annotations(args)
        idx_cols = ["subset", "image_key", "object_key", "label", "linked_fully_key", "sign_id",
                    "mtsd_split", "group", "group_split", "img_w", "img_h", "ispano",
                    "xmin", "ymin", "xmax", "ymax", "flags", "flags_verified", "cross_boundary"]
        with open(os.path.join(args.out_dir, "objects_index.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=idx_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    plan(rows, spec, args, gstats)
    if not args.plan_only:
        crop(args)


if __name__ == "__main__":
    main()
