"""
Script Name : runner.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Runs one attack over one split: loading, rounding, the L∞ projection, saving,
    metadata, the _generation.json record and resuming.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

import json
import os
import time

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .base import (SCRIPT_VERSION, MetaImageDataset, file_fingerprint, pixel_transform,
                   quantize, save_png, stable_seed)

from adv_common import (MARKER_NAME, prepare_output_dir, unique_name, write_marker,
                        write_metadata)

PROGRESS = "_progress.json"
PROGRESS_ROWS = "_progress_rows.jsonl"


def out_dir_for(a, attack, split):
    return os.path.join(a.adv_root, a.model_type, a.source, split, attack.name + a.suffix)


def _norm(obj):
    return json.loads(json.dumps(obj, default=str))


def run_key(ctx, attack, split):
    a = ctx.args
    return _norm({"attack": attack.name, "params": attack.params(a),
                  "linf_eps": attack.linf(a) if attack.linf else None, "seed": a.seed,
                  "data_root": os.path.abspath(a.data_root),
                  "model_fingerprint": file_fingerprint(ctx.model_path) if ctx.model_path else None})


def progress_key(ctx, attack, split):
    a = ctx.args
    bs = attack.batch_size(a) if attack.batch_size else a.batch_size
    return dict(run_key(ctx, attack, split), batch_size=bs, script_version=SCRIPT_VERSION)


def split_state(ctx, attack, split):
    d = out_dir_for(ctx.args, attack, split)
    marker, prog = os.path.join(d, MARKER_NAME), os.path.join(d, PROGRESS)
    if os.path.isfile(marker) and os.path.isfile(os.path.join(d, "metadata.csv")):
        with open(marker, encoding="utf-8") as f:
            return "complete", json.load(f)
    if os.path.isfile(prog):
        with open(prog, encoding="utf-8") as f:
            return "partial", json.load(f)
    if os.path.isfile(os.path.join(d, "metadata.csv")) or os.path.isdir(os.path.join(d, "images")):
        return "unknown", None
    return "absent", None


def mismatch(ctx, attack, split, state, detail):
    want = run_key(ctx, attack, split) if state == "complete" else progress_key(ctx, attack, split)
    if state == "complete":
        have = _norm({"attack": detail.get("attack"), "params": detail.get("params"),
                      "linf_eps": detail.get("linf_eps"), "seed": detail.get("seed"),
                      "data_root": detail.get("data_root"),
                      "model_fingerprint": detail.get("model_fingerprint")})
    else:
        have = detail.get("key", {})
    return {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    for attempt in range(5):           # Windows: a virus scanner can hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.5)


def run_split(ctx, attack, split):
    a, dev, model = ctx.args, ctx.device, ctx.model
    meta = os.path.join(a.data_root, split, "metadata.csv")
    if not os.path.isfile(meta):
        print(f"    skipping {split}: no {meta}")
        return None
    out_dir = out_dir_for(a, attack, split)
    state, detail = split_state(ctx, attack, split) if getattr(a, "resume", False) else ("absent", None)
    if state == "complete":
        print(f"    {split}: already complete, skipped")
        return detail.get("stats")

    ds = MetaImageDataset(meta, ctx.c2i, pixel_transform(), root_dir=a.data_root, source=a.source)
    bs = attack.batch_size(a) if attack.batch_size else a.batch_size
    split_seed = stable_seed(a.seed, attack.name, split)
    eps = attack.linf(a) if attack.linf else None
    eps_u8 = int(eps * 255 + 1e-6) if eps is not None else None
    img_dir = os.path.join(out_dir, "images")
    prog_path, rows_path = os.path.join(out_dir, PROGRESS), os.path.join(out_dir, PROGRESS_ROWS)

    c = {"batches_done": 0, "n_rows": 0, "n": 0, "clean_ok": 0, "adv_ok_float": 0, "adv_ok_saved": 0,
         "max_linf": 0, "sum_l2": 0.0, "seconds": 0.0}
    rows = []
    if state == "partial":
        c.update(detail["counters"])
        with open(rows_path, encoding="utf-8") as f:
            for line in f:
                if len(rows) == c["n_rows"]:
                    break                   # rows appended after the last progress write
                rows.append(json.loads(line))
        if len(rows) != c["n_rows"]:
            raise RuntimeError(f"{rows_path} has {len(rows)} rows, {prog_path} expects {c['n_rows']}; "
                               f"use --overwrite for this attack")
        with open(rows_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"    {split}: resuming at batch {c['batches_done']} ({c['n']}/{len(ds)} images done)")
    else:
        prepare_output_dir(out_dir, a.overwrite)
        open(rows_path, "w").close()
    key = progress_key(ctx, attack, split)
    _atomic_json({"key": key, "counters": c}, prog_path)
    used = {os.path.basename(r["image_path"]) for r in rows}

    start = c["batches_done"] * bs
    loader = DataLoader(Subset(ds, range(start, len(ds))), batch_size=bs, shuffle=False,
                        num_workers=a.num_workers, pin_memory=dev.type == "cuda")
    t0 = time.time() - c["seconds"]
    pbar = tqdm(loader, desc=f"    {attack.name}/{split}", unit="batch",
                initial=c["batches_done"], total=c["batches_done"] + len(loader))
    with open(rows_path, "a", encoding="utf-8") as rows_f:
        for b, (x, y, idx) in enumerate(pbar, start=c["batches_done"]):
            # every batch from its own seed: a resumed split matches an uninterrupted one
            bseed = stable_seed(a.seed, attack.name, split, "batch", b)
            torch.manual_seed(bseed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(bseed)
            ctx.state[("gen", attack.name, split)] = torch.Generator().manual_seed(bseed)

            x, y = x.to(dev), y.to(dev)
            adv = attack.perturb(ctx, attack, x, y, idx, split).detach()
            if adv.shape != x.shape:
                raise RuntimeError(f"{attack.name} returned shape {tuple(adv.shape)}, expected {tuple(x.shape)}")
            u8 = quantize(adv, x, eps) if eps is not None else quantize(adv)
            clean_u8 = torch.round(x * 255)
            d = u8.float() - clean_u8
            c["max_linf"] = max(c["max_linf"], int(d.abs().max()))
            c["sum_l2"] += float((d / 255).flatten(1).norm(dim=1).sum())
            if model is not None:
                with torch.no_grad():
                    c["clean_ok"] += (model(x).argmax(1) == y).sum().item()
                    c["adv_ok_float"] += (model(adv.clamp(0, 1)).argmax(1) == y).sum().item()
                    c["adv_ok_saved"] += (model(u8.float() / 255).argmax(1) == y).sum().item()
            c["n"] += y.numel()
            new_rows = []
            for j, i in enumerate(idx.tolist()):
                row = dict(ds.rows[i])
                stem = os.path.splitext(os.path.basename(ds.paths[i]))[0]
                path = os.path.abspath(os.path.join(img_dir, unique_name(stem + ".png", used)))
                save_png(u8[j], path)
                row["image_path"] = path
                row.setdefault("original_split", split)
                new_rows.append(row)
            rows.extend(new_rows)
            rows_f.writelines(json.dumps(r) + "\n" for r in new_rows)
            rows_f.flush()
            c["batches_done"], c["n_rows"], c["seconds"] = b + 1, len(rows), time.time() - t0
            _atomic_json({"key": key, "counters": c}, prog_path)
            if model is not None:
                pbar.set_postfix(clean=f"{c['clean_ok'] / c['n']:.3f}", adv=f"{c['adv_ok_saved'] / c['n']:.3f}")

    n, max_linf = c["n"], c["max_linf"]
    if eps_u8 is not None and max_linf > eps_u8:
        raise AssertionError(f"{attack.name}/{split}: L∞ on disk {max_linf}/255 > {eps_u8}/255")
    write_metadata(out_dir, rows)
    stats = {"n": n, "max_linf_u8": max_linf, "mean_l2": c["sum_l2"] / max(n, 1),
             "seconds": round(time.time() - t0, 1)}
    if model is not None:
        stats.update(clean_acc=c["clean_ok"] / max(n, 1), adv_acc_float=c["adv_ok_float"] / max(n, 1),
                     adv_acc_on_saved_png=c["adv_ok_saved"] / max(n, 1))
    info = {"script": "make_attacks.py", "script_version": SCRIPT_VERSION,
            "attack": attack.name, "family": attack.family, "description": attack.description,
            "params": attack.params(a), "linf_eps": eps, "split": split,
            "seed": a.seed, "split_seed": split_seed, "seeding": "per batch: (seed, attack, split, 'batch', b)",
            "batch_size": bs, "suffix": a.suffix, "resumed": state == "partial",
            "data_root": os.path.abspath(a.data_root), "stats": stats}
    if ctx.model_path:
        info.update(model_path=os.path.abspath(ctx.model_path),
                    model_fingerprint=file_fingerprint(ctx.model_path), model_type=a.model_type)
    write_marker(out_dir, info)          # last: its presence means the folder is complete
    for p in (prog_path, rows_path):
        if os.path.isfile(p):
            os.remove(p)
    msg = f"    {split}: n={n} max|δ|={max_linf}/255"
    if model is not None:
        msg += f" clean={stats['clean_acc']:.4f} adv(saved)={stats['adv_acc_on_saved_png']:.4f}"
    print(msg)
    return stats
