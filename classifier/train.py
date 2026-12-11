"""
Script Name : train.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Fine-tunes classifier. The best checkpoint is chosen on validation macro-F1.

Usage:
    python classifier/train.py --model deit3_base [--resume]
"""

import os
import copy
import random
import argparse
import time
import csv
import json
import platform
import sys
from datetime import datetime

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from Utils import TrafficSignDataset, create_model, get_normalization

# Left/right class pairs whose mutual confusion is reported
LR_REPORT_PAIRS = [("keep_left", "keep_right"), ("turn_left", "turn_right"),
                   ("no_left_turn", "no_right_turn"), ("chevron_left", "chevron_right"),
                   ("one_way_left", "one_way_right"), ("side_road_left", "side_road_right")]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def describe_transform(t):
    return [repr(x) for x in getattr(t, "transforms", [t])]

CKPT_NAME = "checkpoint_last.pt"
SUMMARY_NAME = "experiment_summary.json"


def count_flops(model, device, image_size=224, timeout=300):
    import threading
    out = {}

    def work():
        try:
            m = copy.deepcopy(model).cpu().eval()
        except Exception as e:
            out["result"] = (0.0, f"unavailable ({e})")
            return
        x = torch.randn(1, 3, image_size, image_size)
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                m(x)
            out["result"] = (float(fc.get_total_flops()), "torch.utils.flop_counter")
            return
        except Exception as e:
            print(f"FlopCounterMode failed ({e}); trying thop")
        try:
            from thop import profile
            with torch.no_grad():
                macs, _ = profile(m, inputs=(x,), verbose=False)
            out["result"] = (2.0 * float(macs), "thop (2 x MACs)")
        except Exception as e:
            print(f"Could not count FLOPs: {e}")
            out["result"] = (0.0, "unavailable")

    print("Counting FLOPs (CPU copy)...")
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if t.is_alive():
        print(f"FLOP counting did not finish in {timeout}s; continuing without it")
        return 0.0, "unavailable (timeout)"
    return out.get("result", (0.0, "unavailable"))


@torch.no_grad()
def measure_latency(model, device, runs=50, warmup=10, image_size=224):
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)), float(np.std(times))


def environment():
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    return {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_count": torch.cuda.device_count(), "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "transformers_version": ver("transformers"), "timm_version": ver("timm"),
            "torchvision_version": ver("torchvision"), "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}", "argv": sys.argv}


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=4, default=str)
    os.replace(tmp, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if st.get("cuda") is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in st["cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            torch.cuda.set_rng_state(cuda_states[0])


def get_model_output(outputs):
    if hasattr(outputs, 'logits'):
        return outputs.logits
    elif isinstance(outputs, dict) and 'logits' in outputs:
        return outputs['logits']
    else:
        return outputs


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    pbar = tqdm(dataloader, desc='Training', leave=False)

    for inputs, labels, _ in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        batch_size = inputs.size(0)
        total_samples += batch_size

        optimizer.zero_grad()
        outputs = model(inputs)
        logits = get_model_output(outputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(logits, 1)
        running_loss += loss.item() * batch_size
        running_corrects += torch.sum(preds == labels.data).item()

        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples

        pbar.set_postfix({'loss': f'{epoch_loss:.4f}', 'acc': f'{epoch_acc:.4f}'})

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    all_preds = []
    all_labels = []
    pbar = tqdm(dataloader, desc='Validation', leave=False)

    for inputs, labels, _ in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        batch_size = inputs.size(0)
        total_samples += batch_size

        with torch.no_grad():
            outputs = model(inputs)
            logits = get_model_output(outputs)
            loss = criterion(logits, labels)

        _, preds = torch.max(logits, 1)
        running_loss += loss.item() * batch_size
        running_corrects += torch.sum(preds == labels.data).item()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples
        pbar.set_postfix({'loss': f'{epoch_loss:.4f}', 'acc': f'{epoch_acc:.4f}'})

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects / len(dataloader.dataset)
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    epoch_macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1, epoch_macro_f1


def test(model, dataloader, device, idx_to_class=None):
    model.eval()
    all_preds = []
    all_labels = []
    total_time = 0.0
    total_images = 0
    use_cuda = torch.cuda.is_available()

    if len(dataloader) > 0:
        warmup_iter = iter(dataloader)
        inputs, _, _ = next(warmup_iter)
        inputs = inputs.to(device)
        with torch.no_grad():
            for _ in range(5):
                _ = model(inputs)
        if use_cuda:
            torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True) if use_cuda else None
    end_event = torch.cuda.Event(enable_timing=True) if use_cuda else None

    top5_correct = 0
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    pbar = tqdm(dataloader, desc='Testing')
    for inputs, labels, _ in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        if use_cuda:
            start_event.record()
        else:
            start_time = time.time()

        with torch.no_grad():
            outputs = model(inputs)
            logits = get_model_output(outputs)

        if use_cuda:
            end_event.record()
            torch.cuda.synchronize()
            elapsed = start_event.elapsed_time(end_event) / 1000.0
        else:
            elapsed = time.time() - start_time

        total_time += elapsed
        total_images += inputs.size(0)

        _, preds = torch.max(logits, 1)
        k = min(5, logits.size(1))
        top5_correct += int((logits.topk(k, 1).indices == labels[:, None]).any(1).sum())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_latency = total_time / total_images if total_images > 0 else 0.0
    throughput = total_images / total_time if total_time > 0 else 0.0

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    # Fix the label set so rows/cols of the confusion matrix are class indices even
    # if a class is absent from the predictions or the test split.
    labels = sorted(idx_to_class) if idx_to_class else sorted(set(all_labels) | set(all_preds))
    names = [idx_to_class[i] for i in labels] if idx_to_class else [str(i) for i in labels]
    report = classification_report(all_labels, all_preds, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    report["macro_f1"] = f1_score(all_labels, all_preds, labels=labels, average='macro', zero_division=0)
    report["confusion_matrix"] = confusion_matrix(all_labels, all_preds, labels=labels).tolist()
    report["confusion_matrix_labels"] = names
    report["top5_accuracy"] = top5_correct / max(total_images, 1)
    report["balanced_accuracy"] = report.get("macro avg", {}).get("recall")
    report["peak_inference_memory_gb"] = torch.cuda.max_memory_allocated() / 1024 ** 3 if use_cuda else None

    return acc, f1, avg_latency, throughput, report


def mirror_pair_summary(cm, class_to_idx):
    # How many test images of each left/right class were predicted as its partner
    out = {}
    for a, b in LR_REPORT_PAIRS:
        if a not in class_to_idx or b not in class_to_idx:
            continue
        ia, ib = class_to_idx[a], class_to_idx[b]
        na, nb = sum(cm[ia]), sum(cm[ib])
        out[f"{a}->{b}"] = {"count": cm[ia][ib], "of": na, "rate": cm[ia][ib] / max(na, 1)}
        out[f"{b}->{a}"] = {"count": cm[ib][ia], "of": nb, "rate": cm[ib][ia] / max(nb, 1)}
    return out


def _same_run(saved, args, num_classes):
    # Settings that must match to continue a checkpoint for resume
    keys = ("model", "source", "data_root", "seed", "lr", "batch_size", "rrc_scale_min")
    diff = {k: (saved.get(k), getattr(args, k)) for k in keys if saved.get(k) != getattr(args, k)}
    if saved.get("num_classes") != num_classes:
        diff["num_classes"] = (saved.get("num_classes"), num_classes)
    return diff


def epochs_since_improvement(scores, min_delta):
    # Epochs since val macro-F1 last rose by more than min_delta for early stopping
    best, since = float("-inf"), 0
    for v in scores:
        if v > best + min_delta:
            best, since = v, 0
        else:
            since += 1
    return since


def should_stop(history, args, has_val=True):
    scores = history.get("val_macro_f1", [])
    return (has_val and args.patience > 0 and len(scores) >= args.min_epochs
            and epochs_since_improvement(scores, args.min_delta) >= args.patience)


def train_model(args, device):
    model_name = args.model
    source = args.source

    args.data_root = os.path.abspath(args.data_root)
    args.output_dir = os.path.abspath(args.output_dir)

    model_output_dir = os.path.join(args.output_dir, model_name, source)
    os.makedirs(model_output_dir, exist_ok=True)
    ckpt_path = os.path.join(model_output_dir, CKPT_NAME)
    summary_path = os.path.join(model_output_dir, SUMMARY_NAME)
    best_model_path = os.path.join(model_output_dir, f"{model_name}_best_model_finetuned.pth")
    final_model_path = os.path.join(model_output_dir, f"{model_name}_final_model_finetuned.pth")
    epoch_log_path = os.path.join(model_output_dir, "epoch_log.csv")

    if os.path.isfile(summary_path) and not args.overwrite:
        with open(summary_path) as f:
            done = json.load(f)
        if done.get("status") == "complete":
            if not args.resume:
                raise SystemExit(f"{summary_path} exists (training complete). "
                                 f"Use --overwrite to train again, or --resume to skip it.")
            hist = done.get("training_history", {})
            n_done = len(hist.get("val_macro_f1", []))
            has_val = done.get("dataset_info", {}).get("val_samples", 0) > 0
            wants_more = n_done < args.epochs and not should_stop(hist, args, has_val)
            if wants_more and os.path.isfile(ckpt_path):
                # finished run with its checkpoint kept, and more epochs (or more patience) asked for
                print(f"{model_name}/{source} finished after {n_done} epochs; continuing to "
                      f"{args.epochs} from {ckpt_path}.")
            else:
                print(f"{model_name}/{source} is already complete ({summary_path}); nothing to do.")
                if wants_more:
                    print(f"  (to train past epoch {n_done} it needs {CKPT_NAME}, which is only kept with "
                          f"--keep_checkpoint; otherwise use --overwrite)")
                return
    if os.path.isfile(ckpt_path) and not (args.resume or args.overwrite):
        raise SystemExit(f"found an unfinished run ({ckpt_path}). "
                         f"Use --resume to continue it or --overwrite to start over.")
    if args.overwrite:
        for p in (ckpt_path, summary_path, epoch_log_path, best_model_path, final_model_path):
            if os.path.isfile(p):
                os.remove(p)

    print(f"Training {model_name.upper()} on {source}")
    print(f"Output directory: {model_output_dir}")

    mean, std = get_normalization(model_name)

    train_transform = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(224, scale=(args.rrc_scale_min, 1.0)),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    def load_and_filter_split(split):
        meta_path = os.path.join(args.data_root, split, 'metadata.csv')
        if not os.path.exists(meta_path):
            return pd.DataFrame()
        df = pd.read_csv(meta_path)
        return df[df['source'] == source]

    train_meta = load_and_filter_split('train')
    val_meta = load_and_filter_split('val')
    test_meta = load_and_filter_split('test')

    if train_meta.empty:
        raise ValueError(f"No training data found for source: {source}")

    all_classes = set(train_meta['unified_class'].unique())
    all_classes.update(val_meta['unified_class'].unique()) if not val_meta.empty else None
    all_classes.update(test_meta['unified_class'].unique()) if not test_meta.empty else None

    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(all_classes))}
    num_classes = len(class_to_idx)
    print(f"Number of classes: {num_classes}")

    def create_dataset(split, meta_df, transform):
        if meta_df.empty:
            return None
        temp_meta_path = os.path.join(model_output_dir, f'temp_{split}_metadata.csv')
        meta_df.to_csv(temp_meta_path, index=False)
        dataset = TrafficSignDataset(root_dir=args.data_root, metadata_file=temp_meta_path,
                                     transform=transform, class_to_idx=class_to_idx)
        try:
            os.remove(temp_meta_path)
        except OSError:
            pass
        return dataset

    train_dataset = create_dataset('train', train_meta, train_transform)
    val_dataset = create_dataset('val', val_meta, test_transform) if not val_meta.empty else None
    test_dataset = create_dataset('test', test_meta, test_transform) if not test_meta.empty else None

    if train_dataset is None:
        raise ValueError("No training dataset created!")

    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset) if val_dataset else 0}, "
          f"Test={len(test_dataset) if test_dataset else 0}")

    print(f"Creating {model_name} model...")
    model = create_model(model_name, num_classes).to(device)
    print("Model type:", type(model))

    params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {params / 1e6:.2f} M (trainable {trainable_params / 1e6:.2f} M)")
    flops, flops_method = count_flops(model, device)
    print(f"FLOPs per image: {flops / 1e9:.2f} G ({flops_method})")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    num_workers = args.num_workers if args.num_workers is not None else min(4, os.cpu_count())
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True) if val_dataset else None
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=num_workers, pin_memory=True) if test_dataset else None

    class_mapping_path = os.path.join(model_output_dir, 'class_mappings.txt')
    with open(class_mapping_path, 'w') as f:
        for cls_name, idx in class_to_idx.items():
            f.write(f"{idx}: {cls_name}\n")

    run_key = {"model": model_name, "source": source, "data_root": args.data_root, "seed": args.seed,
               "lr": args.lr, "batch_size": args.batch_size, "rrc_scale_min": args.rrc_scale_min,
               "num_classes": num_classes}

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': [],
               'val_macro_f1': [], 'lr': [], 'epoch_seconds': [], 'train_seconds': [], 'val_seconds': [],
               'peak_train_memory_gb': []}
    best_val_acc, best_val_macro_f1, best_epoch = 0.0, -1.0, 0
    start_epoch, resumes = 0, []
    if args.resume and os.path.isfile(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        diff = _same_run(ck["run_key"], args, num_classes)
        if diff:
            raise SystemExit("the checkpoint was made with different settings: "
                             + ", ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in diff.items())
                             + ". Use the same settings, or --overwrite to start over.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history = ck["history"]
        best_val_acc, best_val_macro_f1, best_epoch = ck["best_val_acc"], ck["best_val_macro_f1"], ck["best_epoch"]
        start_epoch = ck["epoch"]
        resumes = ck.get("resumes", []) + [{"from_epoch": start_epoch, "at": datetime.now().isoformat()}]
        set_rng_state(ck["rng"])
        print(f"Resuming from {ckpt_path}: {start_epoch}/{args.epochs} epochs done, "
              f"best val macro-F1 {best_val_macro_f1:.4f} (epoch {best_epoch})")
        if start_epoch >= args.epochs:
            print("All epochs are done; going straight to the test evaluation.")

    if start_epoch == 0 and os.path.isfile(epoch_log_path):
        os.remove(epoch_log_path)
    use_cuda = device.type == "cuda"

    for epoch in range(start_epoch, args.epochs):
        if should_stop(history, args, val_loader is not None):
            print(f"\nEarly stop after epoch {epoch}: val macro-F1 has not improved by more than "
                  f"{args.min_delta} for {args.patience} epochs (best {best_val_macro_f1:.4f} "
                  f"at epoch {best_epoch}).")
            break
        print(f'\nEpoch {epoch + 1}/{args.epochs}')
        g.manual_seed(args.seed + epoch)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        lr_now = optimizer.param_groups[0]["lr"]
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        t1 = time.time()
        if val_loader:
            val_loss, val_acc, val_f1, val_macro_f1 = validate(model, val_loader, criterion, device)
        else:
            val_loss, val_acc, val_f1, val_macro_f1 = 0.0, 0.0, 0.0, 0.0
        t2 = time.time()
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_macro_f1'].append(val_macro_f1)
        history['lr'].append(lr_now)
        history['train_seconds'].append(t1 - t0)
        history['val_seconds'].append(t2 - t1)
        history['epoch_seconds'].append(t2 - t0)
        history['peak_train_memory_gb'].append(torch.cuda.max_memory_allocated() / 1024 ** 3 if use_cuda else None)

        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  ({t1 - t0:.0f}s)")
        if val_loader:
            print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} "
                  f"macro-F1: {val_macro_f1:.4f}")

        if val_loader and val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1, best_val_acc, best_epoch = val_macro_f1, val_acc, epoch + 1
            atomic_torch_save(model.state_dict(), best_model_path)
            print(f"✓ New best model saved to: {best_model_path}")

        new_file = not os.path.isfile(epoch_log_path)
        with open(epoch_log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1",
                            "val_macro_f1", "train_seconds", "val_seconds", "peak_train_memory_gb", "is_best"])
            w.writerow([epoch + 1, lr_now, train_loss, train_acc, val_loss, val_acc, val_f1, val_macro_f1,
                        round(t1 - t0, 2), round(t2 - t1, 2), history['peak_train_memory_gb'][-1],
                        int(best_epoch == epoch + 1)])

        atomic_torch_save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "history": history,
                           "best_val_acc": best_val_acc, "best_val_macro_f1": best_val_macro_f1,
                           "best_epoch": best_epoch, "rng": rng_state(), "run_key": run_key,
                           "resumes": resumes, "saved_at": datetime.now().isoformat()}, ckpt_path)

    epochs_run = len(history['epoch_seconds'])
    stopped_early = epochs_run < args.epochs
    training_time = float(sum(history['epoch_seconds']))
    print(f"\nTraining time (summed over epochs): {training_time // 60:.0f}m {training_time % 60:.0f}s")

    atomic_torch_save(model.state_dict(), final_model_path)
    print(f"✓ Final model saved to: {final_model_path}")
    if not val_loader:               # no validation split: the last epoch is the selected model
        atomic_torch_save(model.state_dict(), best_model_path)
        best_epoch = epochs_run

    test_acc, test_f1, avg_latency, throughput, per_class_report = 0.0, 0.0, 0.0, 0.0, {}
    latency_bs1 = (None, None)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    if test_loader:
        print("\nEvaluating best model on test set...")
        test_acc, test_f1, avg_latency, throughput, per_class_report = test(
            model, test_loader, device, idx_to_class={v: k for k, v in class_to_idx.items()})
        print(f"Test Accuracy: {test_acc:.4f} (top-5 {per_class_report['top5_accuracy']:.4f}), "
              f"F1 weighted {test_f1:.4f}, macro {per_class_report['macro_f1']:.4f}, "
              f"balanced acc {per_class_report['balanced_accuracy']:.4f}")
        per_class_report["mirror_pairs"] = mirror_pair_summary(per_class_report["confusion_matrix"], class_to_idx)
        print("Left/right confusions on test:")
        for k, v in per_class_report["mirror_pairs"].items():
            print(f"  {k:28s} {v['count']:4d}/{v['of']:<4d} ({v['rate']:.3f})")
        print(f"Batched inference: {avg_latency * 1000:.2f} ms per image, {throughput:.1f} images/s "
              f"(batch {args.batch_size})")
    latency_bs1 = measure_latency(model, device)
    print(f"Batch-1 latency: {latency_bs1[0] * 1000:.2f} ± {latency_bs1[1] * 1000:.2f} ms")

    model_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
    peak_train = [m for m in history['peak_train_memory_gb'] if m is not None]
    metrics = {
        "model": model_name, "source": source, "num_classes": num_classes,
        "params_total_m": params / 1e6, "params_trainable_m": trainable_params / 1e6,
        "gflops_per_image": flops / 1e9, "gmacs_per_image": flops / 2e9, "flops_method": flops_method,
        "checkpoint_mb": model_size_mb,
        "epochs": epochs_run, "max_epochs": args.epochs, "stopped_early": stopped_early,
        "patience": args.patience, "min_epochs": args.min_epochs, "min_delta": args.min_delta,
        "best_epoch": best_epoch, "batch_size": args.batch_size, "lr": args.lr,
        "seed": args.seed,
        "train_time_s": training_time, "avg_epoch_s": training_time / max(len(history['epoch_seconds']), 1),
        "peak_train_memory_gb": max(peak_train) if peak_train else None,
        "best_val_acc": best_val_acc, "best_val_macro_f1": best_val_macro_f1,
        "test_acc": test_acc, "test_top5_acc": per_class_report.get("top5_accuracy"),
        "test_balanced_acc": per_class_report.get("balanced_accuracy"),
        "test_weighted_f1": test_f1, "test_macro_f1": per_class_report.get("macro_f1"),
        "latency_bs1_ms": latency_bs1[0] * 1000 if latency_bs1[0] is not None else None,
        "latency_bs1_std_ms": latency_bs1[1] * 1000 if latency_bs1[1] is not None else None,
        "batched_ms_per_image": avg_latency * 1000, "throughput_img_s": throughput,
        "peak_inference_memory_gb": per_class_report.get("peak_inference_memory_gb"),
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "resumes": len(resumes), "completed_at": datetime.now().isoformat(),
    }
    atomic_json(metrics, os.path.join(model_output_dir, "metrics.json"))

    results_path = os.path.join(model_output_dir, 'training_results.csv')
    with open(results_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        for key, value in {**metrics, "rrc_scale_min": args.rrc_scale_min}.items():
            writer.writerow([key, value])
    print(f"✓ Results saved to: {results_path}")

    full_experiment_log = {
        "status": "complete",
        "experiment_timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "source_dataset": source,
        "data_root": args.data_root,
        "environment": environment(),
        "dataset_info": {
            "num_classes": num_classes,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset) if val_dataset else 0,
            "test_samples": len(test_dataset) if test_dataset else 0
        },
        "hyperparameters": {
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "epochs_run": epochs_run,
            "early_stopping": {"metric": "val_macro_f1", "patience": args.patience,
                               "min_epochs": args.min_epochs, "min_delta": args.min_delta,
                               "stopped_early": stopped_early},
            "weight_decay": 1e-4,
            "scheduler": "StepLR(step_size=20, gamma=0.1)",
            "seed": args.seed,
            "num_workers": num_workers,
            "train_transform": describe_transform(train_transform),
            "eval_transform": describe_transform(test_transform),
        },
        "model_complexity": {
            "total_params": params,
            "trainable_params": trainable_params,
            "flops_per_image": flops,
            "flops_giga": flops / 1e9,
            "macs_giga": flops / 2e9,
            "flops_method": flops_method,
            "input_size": [1, 3, 224, 224],
            "model_size_mb": model_size_mb
        },
        "timing": {
            "total_training_seconds": training_time,
            "avg_epoch_seconds": metrics["avg_epoch_s"],
            "epoch_seconds": history["epoch_seconds"],
            "resumes": resumes,
            "inference_latency_seconds": avg_latency,
            "throughput_images_per_second": throughput,
            "latency_bs1_seconds": latency_bs1[0],
            "latency_bs1_std_seconds": latency_bs1[1],
            "peak_train_memory_gb": metrics["peak_train_memory_gb"],
            "peak_inference_memory_gb": metrics["peak_inference_memory_gb"]
        },
        "performance": {
            "best_val_accuracy": best_val_acc,
            "selected_on": "val_macro_f1",
            "best_val_macro_f1": best_val_macro_f1,
            "best_epoch": best_epoch,
            "test_accuracy": test_acc,
            "test_top5_accuracy": metrics["test_top5_acc"],
            "test_balanced_accuracy": metrics["test_balanced_acc"],
            "test_f1": test_f1,
            "test_macro_f1": metrics["test_macro_f1"],
            "per_class_metrics": per_class_report
        },
        "training_history": history
    }
    atomic_json(full_experiment_log, summary_path)
    print(f"✓ Comprehensive experiment log saved to: {summary_path}")
    if not args.keep_checkpoint and os.path.isfile(ckpt_path):
        os.remove(ckpt_path)        # holds the optimizer state too (about 3x the model size)


def main():
    parser = argparse.ArgumentParser(description='Train Vision Transformer or CNN Model')
    parser.add_argument('--data_root', default='./Datasets/Mapillary_Signs_fine',
                        help='dataset root (default: the 55-class set; ./Datasets/Mapillary_Signs for 40 classes)')
    parser.add_argument('--output_dir', default='./base_models_fine',
                        help='output directory (default matches the 55-class set; use ./base_models for 40 classes); '
                             'the patch scripts read ./base_models_fine/<model>/<source>/ by default')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50, help='maximum epochs (early stopping may end sooner)')
    parser.add_argument('--patience', type=int, default=10,
                        help='stop when val macro-F1 has not improved for this many epochs (0 = off)')
    parser.add_argument('--min_epochs', type=int, default=25,
                        help='never stop early before this many epochs (StepLR drops the LR at epoch 20)')
    parser.add_argument('--min_delta', type=float, default=0.001,
                        help='smallest val macro-F1 gain that counts as an improvement for --patience')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--source', default='mapillary', help='Source dataset')
    parser.add_argument('--model', default='deit3_base',
                        choices=['dinov2_base', 'swinv2_base', 'deit3_base', 'resnet50', 'convnext_tiny'],
                        help='Model architecture to use')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rrc_scale_min', type=float, default=0.5,
                        help='RandomResizedCrop lower area bound (old default was 0.08)')
    parser.add_argument('--num_workers', type=int, default=None, help='DataLoader workers (default min(4, CPUs))')
    parser.add_argument('--resume', action='store_true',
                        help='continue an unfinished run from checkpoint_last.pt; skip a finished one')
    parser.add_argument('--overwrite', action='store_true', help='discard earlier results and train from scratch')
    parser.add_argument('--keep_checkpoint', action='store_true',
                        help='keep checkpoint_last.pt (with optimizer state) after the run completes')

    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_model(args, device)


if __name__ == '__main__':
    main()
