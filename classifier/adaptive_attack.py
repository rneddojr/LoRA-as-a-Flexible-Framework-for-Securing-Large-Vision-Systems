"""
Script Name : adaptive_attack.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Attacks an exported model directly (FGSM, PGD, AutoAttack, an L∞ radius sweep)
    and compares the result with accuracy on the stored attack sets.

Usage:
    python classifier/adaptive_attack.py --patched_model <model.pth> --model_type deit3_base --attacks pgd autoattack
"""

import os
import sys
import gc
import json
import time
import argparse
import random
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Utils import TrafficSignDataset, get_normalization
import sys as _sys, os as _os

DEFAULT_MODEL = "./base_models_fine/{model}/{source}/{model}_best_model_finetuned.pth"
DEFAULT_DATA = "./Datasets/Mapillary_Signs_fine"
DEFAULT_ADV = "./Datasets/Mapillary_Signs_fine_Adv"


def _argv_value(argv, flag, default):
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


def _class_mappings_from_cli():
    argv, candidates = _sys.argv, []
    # a merged model may have no class_mappings.txt of its own: fall back to the
    # base model's (explicit --base_model, then the default 55-class base model)
    for flag in ("--patched_model", "--model_path", "--base_model"):
        v = _argv_value(argv, flag, None)
        if v:
            candidates.append(v)
    candidates.append(DEFAULT_MODEL)
    cm = None
    for path in candidates:
        path = path.format(model=_argv_value(argv, "--model_type", "deit3_base"),
                           source=_argv_value(argv, "--source", "mapillary"))
        c = _os.path.join(_os.path.dirname(path), "class_mappings.txt")
        if _os.path.isfile(c):
            cm = c
            break
    if cm is None:
        return None
    print(f"class mappings: {cm}")
    out = {}
    with open(cm, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                idx, name = line.strip().split(": ", 1)
                out[name.strip()] = int(idx)
    return out


_CLASS_MAPPINGS = _class_mappings_from_cli()
if not _CLASS_MAPPINGS and not ({"-h", "--help"} & set(__import__("sys").argv)):
    raise SystemExit("class_mappings.txt not found next to --patched_model, --base_model or the default base model")
NUM_CLASSES = len(_CLASS_MAPPINGS) if _CLASS_MAPPINGS else 0

def _check_labels(labels):
    # Labels must already be valid class indices (class_mappings.txt)
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES):
        raise ValueError(f"label outside 0..{NUM_CLASSES - 1}: check class_mappings.txt vs metadata")
    return labels


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(model_type="deit3_base"):
    mean, std = get_normalization(model_type)
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_norm_stats(model_type="deit3_base"):
    mean, std = get_normalization(model_type)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return m, s


def load_model(model_path: str, model_type: str, device: torch.device) -> nn.Module:
    from adv_common import load_base_model
    return load_base_model(model_path, model_type, NUM_CLASSES, device)


def _get_shared_class_to_idx(adv_root: str, model_type: str, source: str) -> dict:
    if _CLASS_MAPPINGS:
        return dict(_CLASS_MAPPINGS)
    test_dir = os.path.join(adv_root, model_type, source, "test")
    if not os.path.isdir(test_dir):
        return {}

    import csv as csv_mod
    for atk in sorted(os.listdir(test_dir)):
        meta = os.path.join(test_dir, atk, "metadata.csv")
        if not os.path.isfile(meta):
            continue
        classes = set()
        with open(meta, "r") as f:
            reader = csv_mod.DictReader(f)
            for row in reader:
                classes.add(row["unified_class"])
        if classes:
            mapping = {cls: idx for idx, cls in enumerate(sorted(classes))}
            print(f"  Shared class_to_idx: {len(mapping)} classes from {atk}")
            return mapping
    return {}


def build_clean_test_loader(
    data_root: str, adv_root: str, model_type: str, source: str,
    batch_size: int, class_to_idx: dict = None,
) -> Tuple[Optional[DataLoader], Optional[str]]:
    transform = get_transforms(model_type)

    candidates = [
        (os.path.join(data_root, "test"),
         os.path.join(data_root, "test", "metadata.csv")),
    ]
    test_dir = os.path.join(adv_root, model_type, source, "test")
    if os.path.isdir(test_dir):
        for atk in sorted(os.listdir(test_dir)):
            atk_dir = os.path.join(test_dir, atk)
            for fname in ["_tmp_clean_all.csv", "clean_metadata.csv"]:
                cand = os.path.join(atk_dir, fname)
                if os.path.isfile(cand):
                    candidates.append((atk_dir, cand))

    for root_dir, meta_path in candidates:
        if os.path.isfile(meta_path):
            ds = TrafficSignDataset(root_dir=root_dir, metadata_file=meta_path,
                                    transform=transform, class_to_idx=class_to_idx)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                num_workers=2, pin_memory=True, persistent_workers=False)
            return loader, meta_path

    return None, None


# Wrapper that makes HF models work with torchattacks

class HFModelWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)          # HF models take pixel_values first, CNNs take x
        if hasattr(out, "logits"):
            return out.logits
        return out


def attack_fgsm(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
    eps: float = 8/255, norm_mean: torch.Tensor = None,
    norm_std: torch.Tensor = None,
) -> torch.Tensor:
    images = images.clone().detach().requires_grad_(True)
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    loss.backward()

    if norm_std is not None:
        eps_norm = (eps / norm_std.to(images.device))
    else:
        eps_norm = eps

    adv = images + eps_norm * images.grad.sign()

    if norm_mean is not None and norm_std is not None:
        low = (0 - norm_mean.to(images.device)) / norm_std.to(images.device)
        high = (1 - norm_mean.to(images.device)) / norm_std.to(images.device)
        adv = torch.max(torch.min(adv, high), low)

    return adv.detach()


def attack_pgd(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
    eps: float = 8/255, alpha: float = 2/255, steps: int = 20,
    norm_mean: torch.Tensor = None, norm_std: torch.Tensor = None,
) -> torch.Tensor:
    if norm_std is not None:
        eps_norm = (eps / norm_std.to(images.device))
        alpha_norm = (alpha / norm_std.to(images.device))
    else:
        eps_norm = eps
        alpha_norm = alpha

    adv = images.clone().detach()
    adv = adv + torch.empty_like(adv).uniform_(-1, 1) * eps_norm
    if norm_mean is not None and norm_std is not None:
        low = (0 - norm_mean.to(images.device)) / norm_std.to(images.device)
        high = (1 - norm_mean.to(images.device)) / norm_std.to(images.device)
        adv = torch.max(torch.min(adv, high), low)

    for step_i in range(steps):
        adv.requires_grad_(True)
        outputs = model(adv)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()

        with torch.no_grad():
            grad_sign = adv.grad.sign()
            adv = adv.detach() + alpha_norm * grad_sign
            del grad_sign
            delta = torch.clamp(adv - images, -eps_norm, eps_norm)
            adv = images + delta
            if norm_mean is not None and norm_std is not None:
                adv = torch.max(torch.min(adv, high), low)

    return adv.detach()


def attack_autoattack(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
    eps: float = 8/255, norm_mean: torch.Tensor = None,
    norm_std: torch.Tensor = None, version: str = "standard",
) -> torch.Tensor:
    try:
        from autoattack import AutoAttack as AA

        if norm_mean is not None and norm_std is not None:
            dev = images.device
            m = norm_mean.to(dev)
            s = norm_std.to(dev)

            images_01 = images * s + m

            class NormWrapper(nn.Module):
                def __init__(self, inner, mean, std):
                    super().__init__()
                    self.inner = inner
                    self.mean = mean
                    self.std = std
                def forward(self, x):
                    return self.inner((x - self.mean) / self.std)

            aa_model = NormWrapper(model, m, s)
            adversary = AA(aa_model, norm="Linf", eps=eps, version=version,
                           verbose=False)
            adv_01 = adversary.run_standard_evaluation(images_01, labels,
                                                        bs=images.size(0))
            return ((adv_01 - m) / s).detach()
        else:
            adversary = AA(model, norm="Linf", eps=eps, version=version,
                           verbose=False)
            return adversary.run_standard_evaluation(images, labels,
                                                      bs=images.size(0)).detach()

    except ImportError as e:
        print(f"Import failed: {e}")


AA_STANDARD = ["apgd-ce", "apgd-t", "fab-t", "square"]


def autoattack_available() -> bool:
    try:
        import autoattack
        return True
    except ImportError:
        return False


def evaluate_autoattack_whole(
    model_wrapper: nn.Module, loader: DataLoader, device: torch.device,
    eps: float, norm_mean: torch.Tensor, norm_std: torch.Tensor,
    max_batches: int = None, bs: int = 16, seed: int = 0, verbose: bool = True,
) -> Dict[str, Any]:
    """Standard AutoAttack over the whole evaluated set at once (Dec 2026).

    The four attacks run one after another, each only on the images that survived the
    ones before it (the same cascade as AutoAttack's run_standard_evaluation), and the
    robust accuracy after each attack is recorded. A large drop at APGD-T or FAB-T
    after a small one at APGD-CE means the cross-entropy gradient is a poor guide for
    this model (the usual sign of gradient masking); a drop at Square means a
    gradient-free attack finds what the gradient attacks missed.
    """
    from autoattack import AutoAttack as AA

    model_wrapper.eval()
    m, s = norm_mean.to(device), norm_std.to(device)

    class NormWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner((x - m) / s)

    aa_model = NormWrapper(model_wrapper).eval()

    xs, ys = [], []
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        ys.append(_check_labels(batch[1]))
        xs.append((batch[0] * norm_std + norm_mean).clamp(0, 1))      # [0,1] pixels, kept on the CPU
    x01, y = torch.cat(xs), torch.cat(ys)
    n = y.numel()

    with torch.no_grad():
        preds = torch.cat([aa_model(x01[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, n, bs)])
        n_cls = int(aa_model(x01[:1].to(device)).shape[1])
    robust = preds.eq(y)
    n_clean = int(robust.sum())
    print(f"      AutoAttack on {n} images at once (batches of {bs}); clean correct: {n_clean}")

    adversary = AA(aa_model, norm="Linf", eps=eps, version="standard", verbose=verbose,
                   device=device, seed=seed)
    n_targets = min(9, n_cls - 1)        # the standard version assumes at least 10 classes
    adversary.apgd_targeted.n_target_classes = n_targets
    adversary.fab.n_target_classes = n_targets

    after, broken, seconds = {}, {}, {}
    for atk in AA_STANDARD:
        idx = torch.nonzero(robust, as_tuple=False).flatten()
        t0 = time.time()
        if atk == "apgd-t" and n_cls < 4:
            print("      apgd-t skipped: its loss needs at least 4 classes")
            broken[atk] = 0
        elif idx.numel():
            adversary.attacks_to_run = [atk]
            _, y_adv = adversary.run_standard_evaluation(x01[idx], y[idx], bs=bs, return_labels=True)
            fooled = ~y_adv.cpu().eq(y[idx])
            robust[idx[fooled]] = False
            broken[atk] = int(fooled.sum())
        else:
            broken[atk] = 0
        after[atk] = round(int(robust.sum()) / n, 6)
        seconds[atk] = round(time.time() - t0, 1)
        print(f"      after {atk:<8}: robust acc {after[atk]:.4f}  "
              f"({broken[atk]} of {idx.numel()} remaining images broken, {seconds[atk]:.0f}s)")

    adv_acc = int(robust.sum()) / n
    clean_acc = n_clean / n
    return {
        "clean_accuracy": round(clean_acc, 6),
        "adversarial_accuracy": round(adv_acc, 6),
        "attack_success_rate": round((n_clean - int(robust.sum())) / max(n_clean, 1), 6),
        "n_samples": n,
        "accuracy_drop": round(clean_acc - adv_acc, 6),
        "mode": "whole_set",
        "robust_acc_after": after,            # cumulative: after this attack and all those before it
        "newly_broken": broken,               # images this attack broke that survived the earlier ones
        "seconds": seconds,
        "n_target_classes": n_targets,
        "robust_flags": [int(v) for v in robust.tolist()],     # per image, in loader order
    }


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader: DataLoader,
                   device: torch.device) -> Dict[str, float]:
    model.eval()
    correct = total = 0
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        labels = _check_labels(labels)
        out = model(images)
        logits = out.logits if hasattr(out, "logits") else out
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return {"accuracy": correct / total if total > 0 else 0, "n_samples": total}


def evaluate_adaptive(
    model_wrapper: nn.Module,
    hf_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack_fn,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    max_batches: int = None,
) -> Dict[str, Any]:
    """
    Generate adaptive adversarial examples batch-by-batch and evaluate.

    model_wrapper: HFModelWrapper for attacks (returns logits)
    hf_model:      original HF model for clean evaluation
    """
    hf_model.eval()
    model_wrapper.eval()

    correct_clean = correct_adv = total = 0
    attack_success = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break

        images = batch[0].to(device)
        labels = batch[1].to(device)
        labels = _check_labels(labels)

        with torch.no_grad():
            clean_out = model_wrapper(images)
            clean_preds = clean_out.argmax(1)
            correct_clean += (clean_preds == labels).sum().item()

        adv_images = attack_fn(model_wrapper, images, labels,
                               norm_mean=norm_mean, norm_std=norm_std)

        with torch.no_grad():
            adv_out = model_wrapper(adv_images)
            adv_preds = adv_out.argmax(1)
            correct_adv += (adv_preds == labels).sum().item()

            # Attack success = originally correct but now wrong
            originally_correct = (clean_preds == labels)
            now_wrong = (adv_preds != labels)
            attack_success += (originally_correct & now_wrong).sum().item()

        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0:
            print(f"      Batch {batch_idx + 1}: "
                  f"clean={correct_clean/total:.4f}  "
                  f"adv={correct_adv/total:.4f}  "
                  f"ASR={attack_success/max(correct_clean,1):.4f}")

    clean_acc = correct_clean / total if total > 0 else 0
    adv_acc = correct_adv / total if total > 0 else 0
    asr = attack_success / max(correct_clean, 1)

    return {
        "clean_accuracy": round(clean_acc, 6),
        "adversarial_accuracy": round(adv_acc, 6),
        "attack_success_rate": round(asr, 6),
        "n_samples": total,
        "accuracy_drop": round(clean_acc - adv_acc, 6),
    }


def evaluate_transfer(
    model: nn.Module, adv_root: str, model_type: str, source: str,
    attacks: List[str], batch_size: int, device: torch.device,
    class_to_idx: dict = None,
) -> Dict[str, Dict]:
    """Evaluate on existing (transfer) adversarial test sets."""
    transform = get_transforms(model_type)
    results = {}

    for attack in attacks:
        meta = os.path.join(adv_root, model_type, source, "test", attack, "metadata.csv")
        if not os.path.isfile(meta):
            continue
        ds = TrafficSignDataset(root_dir=os.path.dirname(meta),
                                metadata_file=meta, transform=transform,
                                class_to_idx=class_to_idx)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, persistent_workers=False)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                images = batch[0].to(device, non_blocking=True)
                labels = batch[1].to(device, non_blocking=True)
                labels = _check_labels(labels)
                out = model(images)
                logits = out.logits if hasattr(out, "logits") else out
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

        results[attack] = {
            "transfer_accuracy": round(correct / total, 6) if total > 0 else 0,
            "n_samples": total,
        }

    return results


ROBUST_FRACTION = 0.5     # adaptive accuracy must keep at least this share of clean accuracy
GAP_SIGNIFICANT = 0.05    # transfer - adaptive gap that counts as gradient masking


def _fmt_eps(eps):
    if eps is None or eps == "?":
        return "?"
    k = round(float(eps) * 255)
    return f"{k}/255" if abs(float(eps) * 255 - k) < 1e-4 else f"{float(eps):.4f}"


def _verdict(clean_acc, t_acc, a_acc):
    if np.isnan(a_acc):
        return "-- (transfer only)"
    if a_acc < ROBUST_FRACTION * clean_acc:
        return "NOT ROBUST"
    if not np.isnan(t_acc) and t_acc - a_acc >= GAP_SIGNIFICANT:
        return "WEAKER (gap)"
    return "ROBUST"


def build_report(
    model_name: str,
    clean_results: Dict,
    transfer_results: Dict[str, Dict],
    adaptive_results: Dict[str, Dict],
    attack_configs: Dict[str, Dict],
) -> str:
    L = []
    L.append("ADAPTIVE ATTACK EVALUATION")
    L.append("=" * 80)
    L.append(f"  Model: {model_name}")
    L.append(f"  Clean accuracy: {clean_results['accuracy']:.4f} "
             f"({clean_results['n_samples']} samples)")

    L.append(f"\n\n{'=' * 80}")
    L.append(f"  TRANSFER vs ADAPTIVE COMPARISON")
    L.append(f"{'=' * 80}")
    L.append(f"\n  {'Attack':<20} {'Eps':>7} {'Transfer acc':>14} {'Adaptive acc':>14} "
             f"{'Gap':>8} {'ASR':>8}  Verdict")
    L.append(f"  {'-' * 95}")
    clean_acc = clean_results["accuracy"]
    for attack in sorted(set(transfer_results) | set(adaptive_results)):
        t_acc = transfer_results.get(attack, {}).get("transfer_accuracy", float("nan"))
        a = adaptive_results.get(attack, {})
        a_acc = a.get("adversarial_accuracy", float("nan"))
        asr = a.get("attack_success_rate", float("nan"))
        eps = _fmt_eps(attack_configs.get(attack, {}).get("eps"))
        gap = t_acc - a_acc if not (np.isnan(t_acc) or np.isnan(a_acc)) else float("nan")
        f = lambda v, spec, w: f"{'--':>{w}}" if np.isnan(v) else format(v, spec)
        L.append(f"  {attack:<20} {eps:>7} {f(t_acc, '>14.4f', 14)} {f(a_acc, '>14.4f', 14)} "
                 f"{f(gap, '>+8.4f', 8)} {f(asr, '>8.4f', 8)}  {_verdict(clean_acc, t_acc, a_acc)}")
    L.append(f"\n  Verdict rules: NOT ROBUST if adaptive acc < {ROBUST_FRACTION:.0%} of clean acc "
             f"({ROBUST_FRACTION * clean_acc:.4f}), whatever the gap;")
    L.append(f"  otherwise WEAKER if transfer - adaptive >= {GAP_SIGNIFICANT:.2f}, else ROBUST. "
             f"A small gap alone does not mean robust: both can be near 0.")

    L.append(f"\n\n{'=' * 80}")
    L.append(f"  PER-ATTACK DETAIL")
    L.append(f"{'=' * 80}")

    for attack in sorted(adaptive_results.keys()):
        a = adaptive_results[attack]
        cfg = attack_configs.get(attack, {})
        L.append(f"\n  {attack}:")
        L.append(f"    Config: eps={cfg.get('eps', '?')}, "
                 f"steps={cfg.get('steps', 'N/A')}, "
                 f"alpha={cfg.get('alpha', 'N/A')}")
        L.append(f"    Adaptive accuracy:    {a['adversarial_accuracy']:.4f}")
        L.append(f"    Attack success rate:  {a['attack_success_rate']:.4f}")
        L.append(f"    Accuracy drop:        {a['accuracy_drop']:.4f}")
        L.append(f"    Samples evaluated:    {a['n_samples']}")
        if a.get("robust_acc_after"):
            L.append(f"    Robust accuracy after each AutoAttack component (cumulative; clean "
                     f"{a['clean_accuracy']:.4f}):")
            for atk, acc in a["robust_acc_after"].items():
                L.append(f"      {atk:<8} {acc:.4f}   newly broken: {a['newly_broken'].get(atk, 0)}")
            sq = a["newly_broken"].get("square", 0)
            if sq:
                L.append(f"      Square (gradient-free) broke {sq} image(s) that all three gradient attacks "
                         f"missed ({sq / a['n_samples']:.2%} of the set).")

        t = transfer_results.get(attack, {})
        if t:
            L.append(f"    Transfer accuracy:    {t['transfer_accuracy']:.4f}")
            gap = t["transfer_accuracy"] - a["adversarial_accuracy"]
            L.append(f"    Transfer - Adaptive:  {gap:+.4f}")

    L.append(f"\n\n{'=' * 80}")
    L.append(f"  SUMMARY")
    L.append(f"{'=' * 80}")

    adaptive_accs = [a["adversarial_accuracy"] for a in adaptive_results.values()]
    transfer_accs = [t["transfer_accuracy"] for t in transfer_results.values()
                     if "transfer_accuracy" in t]

    if adaptive_accs:
        L.append(f"\n  Adaptive accuracy range: "
                 f"{min(adaptive_accs):.4f} – {max(adaptive_accs):.4f}")
    if transfer_accs:
        L.append(f"  Transfer accuracy range: "
                 f"{min(transfer_accs):.4f} – {max(transfer_accs):.4f}")

    if adaptive_accs:
        clean_acc = clean_results["accuracy"]
        worst = min(adaptive_results, key=lambda k: adaptive_results[k]["adversarial_accuracy"])
        worst_acc = adaptive_results[worst]["adversarial_accuracy"]
        gaps = [transfer_results[k]["transfer_accuracy"] - adaptive_results[k]["adversarial_accuracy"]
                for k in adaptive_results if "transfer_accuracy" in transfer_results.get(k, {})]
        if gaps:
            L.append(f"  Mean transfer-adaptive gap: {np.mean(gaps):+.4f}")
        L.append(f"  Worst adaptive attack: {worst} ({worst_acc:.4f}; clean {clean_acc:.4f})")
        if worst_acc < ROBUST_FRACTION * clean_acc:
            L.append(f"\n  VERDICT: NOT ROBUST to adaptive attack. An attacker who targets the patched")
            L.append(f"  model brings accuracy to {worst_acc:.4f} with {worst}, below {ROBUST_FRACTION:.0%} "
                     f"of clean accuracy.")
            if gaps and np.mean(gaps) < GAP_SIGNIFICANT:
                L.append(f"  (Transfer and adaptive accuracy are close, so the patches do not resist even")
                L.append(f"  the transferred examples; this is not evidence of robustness.)")
        elif gaps and max(gaps) >= GAP_SIGNIFICANT:
            L.append(f"\n  VERDICT: WEAKER under adaptive attack (largest gap {max(gaps):+.4f}).")
            L.append(f"  Part of the transfer robustness disappears when the patched model is attacked")
            L.append(f"  directly, which points to gradient masking / obfuscation.")
        else:
            L.append(f"\n  VERDICT: ROBUST to these adaptive attacks (accuracy stays at or above")
            L.append(f"  {ROBUST_FRACTION:.0%} of clean and close to transfer accuracy). Confirm with AutoAttack")
            L.append(f"  and more PGD steps / restarts before claiming robustness.")

    return "\n".join(L)


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive adversarial evaluation against the patched model")
    parser.add_argument("--patched_model", required=True,
                        help="Path to the merged (patched) model checkpoint")
    parser.add_argument("--base_model", default=DEFAULT_MODEL,
                        help="original (unpatched) model for comparison; default: the 55-class base model")
    parser.add_argument("--model_type", default="deit3_base",
                        choices=["dinov2_base", "swinv2_base", "deit3_base", "resnet50", "convnext_tiny"])
    parser.add_argument("--source", default="mapillary")
    parser.add_argument("--data_root", default=DEFAULT_DATA)
    parser.add_argument("--adv_root", default=DEFAULT_ADV)
    parser.add_argument("--output_dir", default="./results/adaptive_attack")
    parser.add_argument("--attacks", nargs="+", default=["fgsm", "pgd", "autoattack"],
                        choices=["fgsm", "pgd", "autoattack"])
    parser.add_argument("--eps", type=float, default=8/255,
                        help="Perturbation budget (Linf, in [0,1])")
    parser.add_argument("--pgd_steps", type=int, default=20)
    parser.add_argument("--pgd_alpha", type=float, default=2/255)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size (attacks need gradients, so keep small)")
    parser.add_argument("--max_batches", type=int, default=None,
                        help="Limit batches for quick testing (None = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps_sweep", type=float, nargs="+", default=None, metavar="K",
                        help="also run PGD at these L-inf radii, given in units of 1/255 (e.g. 2 4 8 16 32 64). "
                             "Accuracy must fall towards 0 as the radius grows; if it levels off, the "
                             "attack is not finding examples that exist (masked gradients)")
    parser.add_argument("--aa_per_batch", action="store_true",
                        help="old behaviour: run AutoAttack separately on every batch (no per-attack breakdown)")
    parser.add_argument("--aa_quiet", action="store_true", help="no AutoAttack progress lines")
    parser.add_argument("--no_base", action="store_true", help="do not also attack the base model")
    parser.add_argument("--overwrite", action="store_true", help="redo attacks that already have a result file")
    parser.add_argument("--transfer_attacks", nargs="+",
                        default=["autoattack", "patch_square",
                                 "patch_circle", "fgsm", "pgd"],
                        help="Existing adversarial test sets to evaluate (transfer)")
    args = parser.parse_args()
    if args.no_base:
        args.base_model = None
    if getattr(args, "base_model", None):
        args.base_model = args.base_model.format(model=args.model_type, source=args.source)

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {**vars(args), "device": str(device), "eps_decimal": f"{args.eps:.6f}"}
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print(f"Loading patched model: {args.patched_model}")
    patched = load_model(args.patched_model, args.model_type, device)
    patched_wrapper = HFModelWrapper(patched)

    shared_c2i = _get_shared_class_to_idx(args.adv_root, args.model_type, args.source)

    print("Building clean test loader...")
    clean_loader, clean_meta = build_clean_test_loader(
        args.data_root, args.adv_root, args.model_type, args.source,
        args.batch_size, class_to_idx=shared_c2i)

    if clean_loader is None:
        print("ERROR: Could not find clean test data")
        return

    print("Evaluating clean accuracy...")
    clean_results = evaluate_clean(patched, clean_loader, device)
    print(f"  Clean accuracy: {clean_results['accuracy']:.4f}")

    print("\nEvaluating on existing (transfer) adversarial test sets...")
    transfer_results = evaluate_transfer(
        patched, args.adv_root, args.model_type, args.source,
        args.transfer_attacks, args.batch_size, device,
        class_to_idx=shared_c2i)
    for attack, r in transfer_results.items():
        print(f"  {attack}: {r['transfer_accuracy']:.4f} (transfer)")

    print("\nGenerating ADAPTIVE adversarial examples against patched model...")
    norm_mean, norm_std = get_norm_stats(args.model_type)

    attack_configs = {}
    adaptive_results = {}

    attack_fns = {
        "fgsm": lambda m, img, lab, **kw: attack_fgsm(
            m, img, lab, eps=args.eps, **kw),
        "pgd": lambda m, img, lab, **kw: attack_pgd(
            m, img, lab, eps=args.eps, alpha=args.pgd_alpha,
            steps=args.pgd_steps, **kw),
        "autoattack": lambda m, img, lab, **kw: attack_autoattack(
            m, img, lab, eps=args.eps, **kw),
    }

    aa_whole = "autoattack" in args.attacks and not args.aa_per_batch and autoattack_available()
    if "autoattack" in args.attacks and not autoattack_available():
        print("  autoattack library not found: 'autoattack' will be PGD-50 with 5 restarts per batch")

    def run_attack(name, wrapper, model):
        if name == "autoattack" and aa_whole:
            return evaluate_autoattack_whole(wrapper, clean_loader, device, args.eps, norm_mean, norm_std,
                                             max_batches=args.max_batches, bs=args.batch_size,
                                             seed=args.seed, verbose=not args.aa_quiet)
        return evaluate_adaptive(wrapper, model, clean_loader, device, attack_fns[name], norm_mean, norm_std,
                                 max_batches=args.max_batches)

    for attack_name in args.attacks:
        result_path = os.path.join(args.output_dir, f"adaptive_{attack_name}.json")

        if os.path.isfile(result_path) and not args.overwrite:
            try:
                with open(result_path, encoding="utf-8") as f:
                    cached = json.load(f)
                if "adversarial_accuracy" in cached:
                    adaptive_results[attack_name] = cached
                    attack_configs[attack_name] = cached.get("config", {})
                    print(f"\n  [RESUME] {attack_name}: "
                          f"adaptive acc={cached['adversarial_accuracy']:.4f}")
                    continue
            except (json.JSONDecodeError, KeyError):
                pass

        print(f"\n  Running adaptive {attack_name}...")
        cfg = {"eps": args.eps}
        if attack_name == "pgd":
            cfg.update({"steps": args.pgd_steps, "alpha": args.pgd_alpha})
        elif attack_name == "autoattack":
            cfg.update({"version": "standard", "mode": "whole_set" if aa_whole else "per_batch"})
        attack_configs[attack_name] = cfg

        t0 = time.time()
        result = run_attack(attack_name, patched_wrapper, patched)
        result["time_s"] = round(time.time() - t0, 1)
        result["config"] = cfg
        adaptive_results[attack_name] = result

        print(f"    Adaptive {attack_name}: acc={result['adversarial_accuracy']:.4f}  "
              f"ASR={result['attack_success_rate']:.4f}  "
              f"time={result['time_s']:.0f}s")

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eps_sweep = {}
    sweep_path = os.path.join(args.output_dir, "eps_sweep.json")
    if args.eps_sweep:
        if os.path.isfile(sweep_path) and not args.overwrite:
            with open(sweep_path, encoding="utf-8") as f:
                eps_sweep = json.load(f)
        print(f"\nPGD-{args.pgd_steps} at several radii (step = 2.5 x radius / steps)...")
        for k in args.eps_sweep:
            key = f"{k:g}/255"
            if key in eps_sweep:
                print(f"  [RESUME] eps {key}: {eps_sweep[key]['adversarial_accuracy']:.4f}")
                continue
            e = k / 255
            fn = lambda m, img, lab, e=e, **kw: attack_pgd(m, img, lab, eps=e, alpha=2.5 * e / args.pgd_steps,
                                                           steps=args.pgd_steps, **kw)
            r = evaluate_adaptive(patched_wrapper, patched, clean_loader, device, fn, norm_mean, norm_std,
                                  max_batches=args.max_batches)
            eps_sweep[key] = r
            print(f"  eps {key}: acc={r['adversarial_accuracy']:.4f}")
            with open(sweep_path, "w", encoding="utf-8") as f:
                json.dump(eps_sweep, f, indent=4)

    base_adaptive = {}
    if args.base_model:
        print(f"\nAlso evaluating adaptive attacks on BASE (unpatched) model...")
        base = load_model(args.base_model, args.model_type, device)
        base_wrapper = HFModelWrapper(base)

        base_clean = evaluate_clean(base, clean_loader, device)
        print(f"  Base clean accuracy: {base_clean['accuracy']:.4f}")

        for attack_name in args.attacks:
            print(f"  Running adaptive {attack_name} on base model...")
            result = run_attack(attack_name, base_wrapper, base)
            result.pop("robust_flags", None)
            base_adaptive[attack_name] = result
            print(f"    Base adaptive {attack_name}: "
                  f"acc={result['adversarial_accuracy']:.4f}  "
                  f"ASR={result['attack_success_rate']:.4f}")

        with open(os.path.join(args.output_dir, "base_adaptive.json"),
                  "w", encoding="utf-8") as f:
            json.dump({"clean": base_clean, "attacks": base_adaptive}, f, indent=4)

        del base, base_wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = build_report(
        args.patched_model, clean_results,
        transfer_results, adaptive_results, attack_configs)
    if eps_sweep:
        report += "\n\n" + "=" * 80 + f"\n  ACCURACY AGAINST THE L-INF RADIUS (PGD-{args.pgd_steps})\n" + "=" * 80 + "\n"
        report += "".join(f"\n  eps {k:<8} {v['adversarial_accuracy']:.4f}" for k, v in eps_sweep.items())
        accs = [v["adversarial_accuracy"] for v in eps_sweep.values()]
        report += ("\n\n  Accuracy should fall steadily and approach 0 at the largest radius. A curve that levels"
                   "\n  off above 0, or rises, means the attack fails for reasons other than robustness.")
        if any(b > a + 0.02 for a, b in zip(accs, accs[1:])):
            report += "\n  WARNING: accuracy rises with the radius somewhere in this sweep."
    print(f"\n{report}")

    with open(os.path.join(args.output_dir, "adaptive_report.txt"),
              "w", encoding="utf-8") as f:
        f.write(report)

    all_results = {
        "patched_model": args.patched_model,
        "clean": clean_results,
        "transfer": transfer_results,
        "adaptive": adaptive_results,
        "attack_configs": attack_configs,
    }
    if base_adaptive:
        all_results["base_adaptive"] = base_adaptive
    if eps_sweep:
        all_results["eps_sweep"] = eps_sweep

    with open(os.path.join(args.output_dir, "all_results.json"),
              "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    print(f"\n{'=' * 40}")
    print(f"  Outputs in {args.output_dir}/")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    main()
