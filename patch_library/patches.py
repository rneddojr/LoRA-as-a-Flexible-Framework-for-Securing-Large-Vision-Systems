"""
Script Name : patches.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The patch format: LoRA factors and dense deltas extracted from a trained
    model, keyed by the base model's parameter names.

Usage:
    Imported by the patch_library scripts..
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

_PEFT_PREFIX = "base_model.model."
FORMAT = "patch_library.patch/1"
OLD_FORMAT = "elytra_dev.patch/1" # still accepted, so libraries saved under the old folder name load


def _base_name(peft_module_name: str) -> str:
    return peft_module_name[len(_PEFT_PREFIX):] if peft_module_name.startswith(_PEFT_PREFIX) else peft_module_name


def extract_patch(peft_model: nn.Module, base_state: Dict[str, torch.Tensor], adapter: str = "default") -> dict:
    """LoRA factors and dense deltas of a trained (un-merged) PEFT model, on CPU in float32.
    A plain model (head_only / output_proj conditions) gives dense deltas of its trainable parameters."""
    from peft.tuners.lora import LoraLayer
    from peft.utils.other import ModulesToSaveWrapper

    lora, dense = {}, {}
    for name, mod in peft_model.named_modules():
        if isinstance(mod, LoraLayer) and adapter in getattr(mod, "lora_A", {}):
            if getattr(mod, "fan_in_fan_out", False):
                raise NotImplementedError(f"{name}: fan_in_fan_out LoRA layers are not supported")
            base_layer = mod.get_base_layer()
            if isinstance(base_layer, nn.Conv2d) and base_layer.groups != 1:
                raise NotImplementedError(f"{name}: grouped / depthwise conv LoRA is not supported")
            if getattr(mod, "use_dora", {}).get(adapter, False):
                raise NotImplementedError(f"{name}: DoRA is not additive and is not supported")
            key = _base_name(name) + ".weight"
            if key not in base_state:
                raise KeyError(f"LoRA layer {name} maps to {key}, which is not in the base state")
            lora[key] = {"A": mod.lora_A[adapter].weight.detach().float().cpu().clone(),
                         "B": mod.lora_B[adapter].weight.detach().float().cpu().clone(),
                         "scale": float(mod.scaling[adapter])}
        elif isinstance(mod, ModulesToSaveWrapper) and adapter in mod.modules_to_save:
            prefix = _base_name(name)
            for pname, p in mod.modules_to_save[adapter].named_parameters():
                key = f"{prefix}.{pname}"
                if key not in base_state:
                    raise KeyError(f"trained module {name} maps to {key}, which is not in the base state")
                d = p.detach().float().cpu() - base_state[key].float()
                if torch.any(d != 0):
                    dense[key] = d.clone()
    if not lora and not dense:
        for name, p in peft_model.named_parameters():
            if p.requires_grad and name in base_state:
                d = p.detach().float().cpu() - base_state[name].float()
                if torch.any(d != 0):
                    dense[name] = d.clone()
    if not lora and not dense:
        raise RuntimeError("no LoRA layers, trained modules or changed trainable parameters found")
    return {"lora": lora, "dense": dense}


def lora_delta(A: torch.Tensor, B: torch.Tensor, scale: float) -> torch.Tensor:
    """ΔW of one LoRA layer, as PEFT computes it for merging."""
    if A.dim() == 2:                                   # Linear
        return (B @ A) * scale
    if A.shape[2:] == (1, 1) and B.shape[2:] == (1, 1):  # 1×1 Conv2d
        return (B.squeeze(3).squeeze(2) @ A.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3) * scale
    return F.conv2d(A.permute(1, 0, 2, 3), B).permute(1, 0, 2, 3) * scale  # k×k Conv2d


def deltas(patch: dict) -> Dict[str, torch.Tensor]:
    """ΔW per parameter name (float32, CPU)."""
    out = {k: lora_delta(v["A"], v["B"], v["scale"]) for k, v in patch["lora"].items()}
    for k, d in patch["dense"].items():
        out[k] = out[k] + d if k in out else d.clone()
    return out


def stats(patch: dict) -> dict:
    n_lora = sum(v["A"].numel() + v["B"].numel() for v in patch["lora"].values())
    n_dense = sum(d.numel() for d in patch["dense"].values())
    ranks = sorted({int(v["A"].shape[0]) for v in patch["lora"].values()})
    return {"lora_layers": len(patch["lora"]), "lora_params": n_lora, "ranks": ranks,
            "dense_tensors": sorted(patch["dense"]), "dense_params": n_dense,
            "stored_params": n_lora + n_dense}


def save(path: str, patch: dict, meta: dict) -> None:
    torch.save({"format": FORMAT, "meta": meta, "lora": patch["lora"], "dense": patch["dense"]}, path)


def load(path: str) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("format") not in (FORMAT, OLD_FORMAT):
        raise ValueError(f"{path}: not a patch file")
    return obj
