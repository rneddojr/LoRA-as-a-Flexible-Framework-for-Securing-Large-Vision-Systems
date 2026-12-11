"""
Script Name : deploy_cost.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Deployment cost of a patch set: file sizes, parameters, re-merge time and
    latency against the base model.

Usage:
    python patch_library/deploy_cost.py --model_type deit3_base --patches <patch> ...
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from elytra import cli
from elytra import models as M
from elytra.experiments import Setup
from elytra.runs import write_json
from patch_library import compose as CM
from patch_library.library import PatchLibrary
from patch_library.library_train import DEFAULT_LIBRARY


@torch.no_grad()
def latency(model, device, batch, iters, warmup=5):
    x = torch.randn(batch, 3, 224, 224, device=device)
    for _ in range(warmup):
        M.logits(model, x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        M.logits(model, x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main(argv=None):
    p = cli.parser(__doc__)
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--patches", nargs="+", required=True)
    CM.add_compose_args(p)
    p.set_defaults(method="ties")
    p.add_argument("--merge_repeats", type=int, default=3)
    p.add_argument("--latency_batches", type=int, nargs="+", default=[1, 32])
    p.add_argument("--latency_iters", type=int, default=30)
    p.add_argument("--name", default="deploy_cost")
    a = p.parse_args(argv)
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    S = Setup(a, cli.model_path(a))
    names = lib.closure(a.patches)
    mb = lambda path: os.path.getsize(path) / 2 ** 20
    total = sum(v.numel() for v in S.base_state.values())
    patches = {}
    for n in names:
        e = lib.entry(n)
        dl = lib.deltas(n)
        patches[n] = {"file_mb": mb(os.path.join(lib.root, e["file"])), "trainable_params": e.get("trainable_params"),
                      "share_of_model": (e.get("trainable_params") or 0) / total,
                      "tensors_changed": len(dl), "requires": lib.requires(n), "blocks": e.get("blocks", "all"),
                      "rank": e.get("rank"), "training_minutes": (e.get("training_time_s") or 0) / 60}
    times = []
    for _ in range(a.merge_repeats):
        t0 = time.perf_counter()
        state = CM.compose_state(lib, S.base_state, a.patches, a.method, None, CM.options(a), S.device)
        times.append(time.perf_counter() - t0)
    base = M.load_model(S.base_state, a.model_type, S.num_classes, S.device)
    merged = M.load_model(state, a.model_type, S.num_classes, S.device)
    lat = {str(b): {"base_ms": latency(base, S.device, b, a.latency_iters),
                    "merged_ms": latency(merged, S.device, b, a.latency_iters)} for b in a.latency_batches}
    res = {"base_checkpoint_mb": mb(S.model_path), "base_params": total, "patches": patches, "method": a.method,
           "merge_seconds": times, "latency": lat, "device": str(S.device)}
    out_dir = os.path.join(lib.root, "eval", a.name)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, "deploy_cost.json"), res)
    nw = max(len(n) for n in names) + 2
    L = [f"DEPLOYMENT COST  ({lib.root}, {S.device})",
         f"base checkpoint: {res['base_checkpoint_mb']:.1f} MB, {total / 1e6:.1f}M parameters", "",
         f"{'patch':<{nw}}{'file MB':>9}{'params':>10}{'% of model':>12}{'rank':>6}{'blocks':>10}{'train min':>11}"]
    for n, v in patches.items():
        par = f"{v['trainable_params'] / 1e6:.2f}M" if v["trainable_params"] else "-"
        L.append(f"{n:<{nw}}{v['file_mb']:>9.2f}{par:>10}{100 * v['share_of_model']:>11.2f}%"
                 f"{str(v['rank'] or '-'):>6}{str(v['blocks']):>10}{v['training_minutes']:>11.1f}")
    L += ["", f"re-merging {len(a.patches)} patch(es) with {a.method}: "
              + ", ".join(f"{t:.2f}s" for t in times) + "  (no training, no data)", "",
          "inference latency per batch (ms): base model / merged model"]
    L += [f"  batch {b:>3}: {v['base_ms']:.2f} / {v['merged_ms']:.2f}" for b, v in lat.items()]
    L += ["", "The merged model has the architecture of the base model; any latency difference is measurement noise."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "deploy_cost.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text + f"\n  outputs in {out_dir}")


if __name__ == "__main__":
    main()
