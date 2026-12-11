"""
Script Name : models.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Base-model loading, LoRA targets for each architecture, and the
    trainable-parameter conditions (lora_only, full_lora, head_only, output_proj).

Usage:
    Imported by the patch_library scripts.
"""

import copy
import os
from typing import Dict, Optional, Tuple

import re

import torch
import torch.nn as nn

from . import PROJECT_ROOT

HF_MODELS = ("dinov2_base", "swinv2_base")
TIMM_MODELS = ("deit3_base",)
CNN_MODELS = ("resnet50", "convnext_tiny")
PLAIN_MODELS = TIMM_MODELS + CNN_MODELS
MODEL_TYPES = HF_MODELS + PLAIN_MODELS

# PEFT target_modules: a suffix list for transformers, a full-name regex for CNNs
LORA_TARGETS = {
    "dinov2_base": ["query", "key", "value", "attention.output.dense"],
    "swinv2_base": ["query", "key", "value", "attention.output.dense"],
    "deit3_base": r"blocks\.\d+\.attn\.(qkv|proj)",
    "resnet50": r"layer[1-4]\.\d+\.conv[123]",
    "convnext_tiny": r"features\.\d+\.\d+\.block\.[35]",
}

# full-rank "output projection" of each block (output_proj condition), as a full-name regex
OUTPUT_PROJ = {
    "dinov2_base": r".*attention\.output\.dense", "swinv2_base": r".*attention\.output\.dense",
    "deit3_base": r"blocks\.\d+\.attn\.proj",
    "resnet50": r"layer[1-4]\.\d+\.conv3", "convnext_tiny": r"features\.\d+\.\d+\.block\.5",
}
HEAD = {"dinov2_base": "classifier", "swinv2_base": "classifier",
        "deit3_base": "head", "resnet50": "fc", "convnext_tiny": "classifier.2"}
CONDITIONS = ("base", "full_lora", "lora_only", "head_only", "output_proj")
# one "block" per transformer block / residual block, as a prefix of the module name; blocks are
# numbered from the input (0) in the order the model defines them
BLOCK_RE = {
    "dinov2_base": r"(.*encoder\.layer\.\d+)", "swinv2_base": r"(.*encoder\.layers\.\d+\.blocks\.\d+)",
    "deit3_base": r"(blocks\.\d+)", "resnet50": r"(layer[1-4]\.\d+)", "convnext_tiny": r"(features\.[1357]\.\d+)",
}

_CONFIG_CACHE: Dict[Tuple[str, int], object] = {}


def build_model(model_type: str, num_classes: int) -> nn.Module:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"unsupported model_type '{model_type}' (choose from {MODEL_TYPES})")
    if model_type in PLAIN_MODELS:
        from Utils import create_model
        return create_model(model_type, num_classes, pretrained=False)
    key = (model_type, num_classes)
    if key not in _CONFIG_CACHE:
        from Utils import create_model
        m = create_model(model_type, num_classes, pretrained=True)
        _CONFIG_CACHE[key] = m.config
        return m
    from transformers import Dinov2ForImageClassification, Swinv2ForImageClassification
    cls = {"dinov2_base": Dinov2ForImageClassification, "swinv2_base": Swinv2ForImageClassification}[model_type]
    return cls(_CONFIG_CACHE[key])


def load_state(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_model(state: Dict[str, torch.Tensor], model_type: str, num_classes: int, device) -> nn.Module:
    m = build_model(model_type, num_classes)
    m.load_state_dict(state, strict=True)
    return m.to(device).eval()


def logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward pass for PEFT-wrapped models. PEFT's SequenceClassification
    wrapper injects input_ids, which vision models reject"""
    from peft import PeftModel
    out = (model.base_model if isinstance(model, PeftModel) else model)(x)
    out = out.logits if hasattr(out, "logits") else out
    if not torch.is_tensor(out) or out.dim() != 2:
        raise RuntimeError(f"model returned {type(out).__name__} {getattr(out, 'shape', '')}, expected logits")
    return out


def block_units(model: nn.Module, model_type: str):
    pat = re.compile(BLOCK_RE[model_type] + r"(\.|$)")
    out = []
    for name, _ in model.named_modules():
        m = pat.match(name)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    if not out:
        raise RuntimeError(f"no blocks found for {model_type} (pattern {BLOCK_RE[model_type]})")
    return out


def parse_blocks(spec: Optional[str], n: int):
    """Indices selected by a --blocks value out of n blocks: all | last:K | first:K | last:P% |
    first:P% | A-B (0 = the block next to the input, inclusive)."""
    if spec is None or str(spec).lower() in ("", "all"):
        return None
    s = str(spec).lower()
    m = re.fullmatch(r"(first|last):(\d+)(%?)", s)
    if m:
        k = int(m.group(2))
        k = max(1, -(-n * k // 100)) if m.group(3) else k
        if not 1 <= k <= n:
            raise ValueError(f"--blocks {spec}: the model has {n} blocks")
        idx = list(range(k)) if m.group(1) == "first" else list(range(n - k, n))
    else:
        m = re.fullmatch(r"(\d+)-(\d+)", s)
        if not m or not 0 <= int(m.group(1)) <= int(m.group(2)) < n:
            raise ValueError(f"--blocks {spec}: use all, last:K, first:K, last:P%, first:P% or A-B "
                             f"with 0 <= A <= B < {n}")
        idx = list(range(int(m.group(1)), int(m.group(2)) + 1))
    return None if len(idx) == n else idx


def selected_units(model: nn.Module, model_type: str, blocks: Optional[str]):
    """The block prefixes a --blocks value selects, or None for every block."""
    units = block_units(model, model_type)
    idx = parse_blocks(blocks, len(units))
    return None if idx is None else [units[i] for i in idx]


def lora_targets(model: nn.Module, model_type: str, blocks: Optional[str] = None):
    targets = LORA_TARGETS[model_type]
    units = selected_units(model, model_type, blocks)
    if units is None:
        return targets
    if isinstance(targets, str):
        hit = lambda n: re.fullmatch(targets, n) is not None
    else:
        hit = lambda n: any(n == t or n.endswith("." + t) for t in targets)
    names = [n for n, _ in model.named_modules()
             if hit(n) and any(n == u or n.startswith(u + ".") for u in units)]
    if not names:
        raise RuntimeError(f"--blocks {blocks}: no LoRA target layers in the selected blocks")
    return names


def unfreeze_blocks(model: nn.Module, model_type: str, blocks: Optional[str], head: bool = True) -> nn.Module:
    units = selected_units(model, model_type, blocks)
    if units is None:
        for p in model.parameters():
            p.requires_grad_(True)
        return model
    freeze_all(model)
    for n, p in model.named_parameters():
        if any(n.startswith(u + ".") for u in units):
            p.requires_grad_(True)
    if head:
        for p in model.get_submodule(HEAD[model_type]).parameters():
            p.requires_grad_(True)
    return model


def add_lora(model: nn.Module, model_type: str, rank: int, alpha_mult: float = 2.0,
             dropout: float = 0.1, train_head: bool = True, blocks: Optional[str] = None) -> nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model
    common = dict(inference_mode=False, r=rank, lora_alpha=int(round(alpha_mult * rank)),
                  lora_dropout=dropout, target_modules=lora_targets(model, model_type, blocks))
    if model_type in HF_MODELS:
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, **common)   # keeps `classifier` trainable
    else:
        cfg = LoraConfig(modules_to_save=[HEAD[model_type]] if train_head else None, **common)
    pm = get_peft_model(model, cfg)
    if not train_head:
        for n, p in pm.named_parameters():
            if "lora_" not in n:
                p.requires_grad_(False)
    return pm


def merge(model: nn.Module) -> nn.Module:
    # Merge LoRA into the base weights.
    from peft import PeftModel
    return model.merge_and_unload() if isinstance(model, PeftModel) else model


def freeze_all(model: nn.Module) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def apply_condition(model: nn.Module, condition: str, model_type: str, rank: int = 16,
                    alpha_mult: float = 2.0, dropout: float = 0.1, blocks: Optional[str] = None) -> nn.Module:
    if condition == "base":
        return freeze_all(model)
    if condition == "full_lora":
        return add_lora(model, model_type, rank, alpha_mult, dropout, train_head=True, blocks=blocks)
    if condition == "lora_only":
        return add_lora(model, model_type, rank, alpha_mult, dropout, train_head=False, blocks=blocks)
    freeze_all(model)
    if condition == "head_only":
        for p in model.get_submodule(HEAD[model_type]).parameters():
            p.requires_grad_(True)
        return model
    if condition == "output_proj":
        pat = re.compile(OUTPUT_PROJ[model_type])
        n = 0
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)) and pat.fullmatch(name):
                for p in mod.parameters():
                    p.requires_grad_(True)
                n += 1
        if n == 0:
            raise RuntimeError(f"no '{OUTPUT_PROJ[model_type]}' layers found for output_proj")
        return model
    raise ValueError(f"unknown condition '{condition}' (choose from {CONDITIONS})")


def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def cpu_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def file_fingerprint(path: str) -> Optional[str]:
    from adv_common import file_fingerprint as fp
    return fp(path) if path and os.path.isfile(path) else None


__all__ = ["LORA_TARGETS", "CONDITIONS", "MODEL_TYPES", "HF_MODELS", "CNN_MODELS", "TIMM_MODELS", "PLAIN_MODELS", "HEAD", "build_model", "load_state", "load_model", "logits", "add_lora",
           "merge", "apply_condition", "count_params", "cpu_state", "freeze_all", "file_fingerprint", "copy"]
