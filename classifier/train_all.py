"""
Script Name : train_all.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Trains several base models in turn with train.py, resuming or skipping as
    needed, and writes a table comparing them.

Usage:
    python classifier/train_all.py [--models deit3_base swinv2_base]
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train.py")
PIPELINE_MODELS = ["dinov2_base", "swinv2_base", "deit3_base", "resnet50", "convnext_tiny"]

SUMMARY_COLS = [
    ("model", "Model", "{}"), ("num_classes", "Classes", "{}"),
    ("params_total_m", "Params (M)", "{:.1f}"), ("gflops_per_image", "GFLOPs", "{:.1f}"),
    ("checkpoint_mb", "Checkpoint (MB)", "{:.0f}"),
    ("epochs", "Epochs", "{}"), ("stopped_early", "Early stop", "{}"), ("best_epoch", "Best epoch", "{}"),
    ("train_time_s", "Train time (h)", "{:.2f}"), ("avg_epoch_s", "s / epoch", "{:.0f}"),
    ("peak_train_memory_gb", "Peak train mem (GB)", "{:.1f}"),
    ("best_val_macro_f1", "Val macro-F1", "{:.4f}"),
    ("test_acc", "Test acc", "{:.4f}"), ("test_macro_f1", "Test macro-F1", "{:.4f}"),
    ("test_top5_acc", "Test top-5", "{:.4f}"), ("test_balanced_acc", "Balanced acc", "{:.4f}"),
    ("latency_bs1_ms", "Latency bs1 (ms)", "{:.1f}"), ("throughput_img_s", "Throughput (img/s)", "{:.0f}"),
]


def kv_list(items, cast, name):
    default, per = None, {}
    for it in items or []:
        if "=" in it:
            m, v = it.split("=", 1)
            if m not in PIPELINE_MODELS:
                sys.exit(f"--{name}: unknown model '{m}'")
            per[m] = cast(v)
        else:
            default = cast(it)
    return default, per


def status(out_dir, model, source):
    d = os.path.join(out_dir, model, source)
    summ = os.path.join(d, "experiment_summary.json")
    if os.path.isfile(summ):
        try:
            with open(summ) as f:
                if json.load(f).get("status") == "complete":
                    return "complete+ckpt" if os.path.isfile(os.path.join(d, "checkpoint_last.pt")) else "complete"
        except (OSError, ValueError):
            pass
    return "partial" if os.path.isfile(os.path.join(d, "checkpoint_last.pt")) else "new"


def run_logged(cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, env=env)
        while True:
            chunk = p.stdout.read(4096)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            log.write(chunk.decode("utf-8", errors="replace"))
            log.flush()
        return p.wait()


def write_summary(out_dir, source):
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*", source, "metrics.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    if not rows:
        return None
    rows.sort(key=lambda r: PIPELINE_MODELS.index(r["model"]) if r["model"] in PIPELINE_MODELS else 99)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    csv_path = os.path.join(out_dir, "training_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def cell(r, k, fmt):
        v = r.get(k)
        if v is None:
            return "–"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if k == "train_time_s":
            v = v / 3600
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)

    md = [f"# Base models ({source}, {out_dir})", "",
          "| " + " | ".join(h for _, h, _ in SUMMARY_COLS) + " |",
          "|" + "---|" * len(SUMMARY_COLS)]
    md += ["| " + " | ".join(cell(r, k, fmt) for k, _, fmt in SUMMARY_COLS) + " |" for r in rows]
    md += ["", "Test metrics are for the checkpoint with the best validation macro-F1. GFLOPs are per 224×224 "
           "image (FLOPs = 2 × MACs). Latency is batch 1; throughput is at the training batch size. "
           "Every column, and more, is in training_summary.csv.", ""]
    md_path = os.path.join(out_dir, "training_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return md_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=PIPELINE_MODELS,
                   choices=PIPELINE_MODELS)
    p.add_argument("--data_root", default="./Datasets/Mapillary_Signs_fine")
    p.add_argument("--output_dir", default="./base_models_fine")
    p.add_argument("--source", default="mapillary")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", nargs="+", metavar="[MODEL=]N", help="maximum epochs, default 50 (train.py)")
    p.add_argument("--patience", nargs="+", metavar="[MODEL=]N", help="early-stopping patience, default 10; 0 = off")
    p.add_argument("--min_epochs", nargs="+", metavar="[MODEL=]N", help="no early stop before this, default 25")
    p.add_argument("--min_delta", type=float, default=None, help="default 0.001 (train.py)")
    p.add_argument("--lr", nargs="+", metavar="[MODEL=]LR", help="default 1e-4 (train.py)")
    p.add_argument("--batch_size", nargs="+", metavar="[MODEL=]B", help="default 32 (train.py)")
    p.add_argument("--rrc_scale_min", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--retries", type=int, default=1, help="resume a failed model up to N more times (default 1)")
    p.add_argument("--keep_going", action="store_true", help="move on to the next model if one keeps failing")
    p.add_argument("--overwrite", action="store_true", help="retrain models that are already complete")
    p.add_argument("--keep_checkpoint", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="print the plan and the commands only")
    a = p.parse_args()

    epochs = kv_list(a.epochs, int, "epochs")
    lrs = kv_list(a.lr, float, "lr")
    bss = kv_list(a.batch_size, int, "batch_size")
    pats = kv_list(a.patience, int, "patience")
    mins = kv_list(a.min_epochs, int, "min_epochs")

    def cmd_for(m, overwrite):
        c = [sys.executable, "-u", TRAIN, "--model", m, "--data_root", a.data_root, "--output_dir", a.output_dir,
             "--source", a.source, "--seed", str(a.seed)]
        for flag, (default, per) in (("--epochs", epochs), ("--lr", lrs), ("--batch_size", bss),
                                     ("--patience", pats), ("--min_epochs", mins)):
            v = per.get(m, default)
            if v is not None:
                c += [flag, str(v)]
        if a.min_delta is not None:
            c += ["--min_delta", str(a.min_delta)]
        if a.rrc_scale_min is not None:
            c += ["--rrc_scale_min", str(a.rrc_scale_min)]
        if a.num_workers is not None:
            c += ["--num_workers", str(a.num_workers)]
        if a.keep_checkpoint:
            c.append("--keep_checkpoint")
        c.append("--overwrite" if overwrite else "--resume")
        return c

    print("Plan:")
    for m in a.models:
        st = status(a.output_dir, m, a.source)
        if st.startswith("complete"):
            action = "retrain (--overwrite)" if a.overwrite else \
                     ("check (continues if --epochs/--patience now allow more)" if st == "complete+ckpt"
                      else "skip (complete)")
        else:
            action = "resume" if st == "partial" else "train"
        print(f"  {m:<14} {st:<13} → {action}")
    if a.dry_run:
        for m in a.models:
            print(" ".join(cmd_for(m, a.overwrite and status(a.output_dir, m, a.source).startswith("complete"))))
        return

    results, t_all = {}, time.time()
    for m in a.models:
        st = status(a.output_dir, m, a.source)
        if st == "complete" and not a.overwrite:
            results[m] = "skipped (complete)"
            continue
        log_path = os.path.join(a.output_dir, m, a.source, "train_log.txt")
        print(f"\n{'=' * 72}\n  {m}  ({ {'partial': 'resuming', 'new': 'starting'}.get(st, 'checking') })\n{'=' * 72}")
        rc = run_logged(cmd_for(m, a.overwrite and st.startswith("complete")), log_path)
        tries = 0
        while rc != 0 and tries < a.retries:
            tries += 1
            print(f"\n  {m} exited with code {rc}; resuming (retry {tries}/{a.retries})")
            rc = run_logged(cmd_for(m, False), log_path)
        results[m] = "done" if rc == 0 else f"FAILED (exit {rc}; log: {log_path})"
        md = write_summary(a.output_dir, a.source)
        if rc != 0 and not a.keep_going:
            print(f"\n{m} failed; stopping. Run the same command again to resume it (or add --keep_going).")
            break

    md = write_summary(a.output_dir, a.source)
    print(f"\n{'=' * 72}\n  Summary ({(time.time() - t_all) / 3600:.2f} h this session)\n{'=' * 72}")
    for m, r in results.items():
        print(f"  {m:<14} {r}")
    if md:
        print(f"\n  table: {md}\n  all metrics: {os.path.join(a.output_dir, 'training_summary.csv')}")
    if any(r.startswith("FAILED") for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
