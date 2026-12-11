"""
Script Name : ortho.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Constraints on a patch while it trains: orthogonal to the library's patches
    (--orthogonal hard|soft) and size-limited (--max_delta_rel, --delta_penalty).

Usage:
    Imported by patch_library/library_train.py and library_manage.py.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .patches import _base_name

MODES = ("off", "hard", "soft")
SIDES = ("in", "both")


def add_ortho_args(p):
    g = p.add_argument_group("interference control")
    g.add_argument("--orthogonal", default="off", choices=MODES,
                   help="keep the new patch orthogonal to the patches already in the library")
    g.add_argument("--ortho_side", default="in", choices=SIDES,
                   help="in: input directions (rows of A; enough for orthogonal ΔW); both: also output "
                        "directions (columns of B)")
    g.add_argument("--ortho_lambda", type=float, default=1.0, help="weight of the --orthogonal soft penalty")
    g.add_argument("--orthogonal_to", nargs="+", default=None,
                   help="library patches to stay orthogonal to (default: all of them)")
    g.add_argument("--max_delta_rel", type=float, default=None,
                   help="cap ‖ΔW‖_F at this fraction of ‖W0‖_F in every LoRA layer (e.g. 0.05)")
    g.add_argument("--delta_penalty", type=float, default=0.0,
                   help="add this × mean ‖ΔW‖_F²/‖W0‖_F² to the loss")


def _flat_a(a: torch.Tensor) -> torch.Tensor:
    return a.reshape(a.shape[0], -1)


def _flat_b(b: torch.Tensor) -> torch.Tensor:
    return b.reshape(b.shape[0], -1)


def row_basis(mats: List[torch.Tensor], tol: float = 1e-6) -> Optional[torch.Tensor]:
    """Orthonormal basis (d × m) of the row space of the stacked matrices."""
    if not mats:
        return None
    m = torch.cat([x.double() for x in mats], 0)
    if m.abs().max() == 0:
        return None
    _, s, vh = torch.linalg.svd(m, full_matrices=False)
    keep = s > tol * s.max()
    return vh[keep].T.contiguous().float()


def _lora_layers(model: nn.Module, adapter: str = "default"):
    from peft.tuners.lora import LoraLayer
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLayer) and adapter in getattr(mod, "lora_A", {}):
            yield (_base_name(name) + ".weight", mod.lora_A[adapter].weight, mod.lora_B[adapter].weight,
                   float(mod.scaling[adapter]))


class PatchConstraint:
    """Built per patch, after the LoRA model is created and before training."""
    def __init__(self, model: nn.Module, library, base_state: Dict[str, torch.Tensor], mode: str = "off",  # noqa: C901
                 side: str = "in", lam: float = 1.0, orthogonal_to: Optional[List[str]] = None,
                 max_delta_rel: Optional[float] = None, delta_penalty: float = 0.0,
                 exclude: Optional[str] = None):
        if mode not in MODES or side not in SIDES:
            raise ValueError(f"mode {mode!r} / side {side!r}")
        self.mode, self.side, self.lam = mode, side, lam
        self.max_delta_rel, self.delta_penalty = max_delta_rel, delta_penalty
        self.layers = list(_lora_layers(model))
        if not self.layers:
            if self.active:
                raise RuntimeError("orthogonality and size limits need LoRA layers; this model has none")
            self.orthogonal_to, self.q_in, self.q_out, self.w0 = [], {}, {}, {}
            return
        names = []
        if mode in ("hard", "soft"):
            names = list(orthogonal_to) if orthogonal_to is not None else library.names()
            names = [n for n in names if n != exclude]       # never against its own older version
            for n in names:
                library.entry(n)
        self.orthogonal_to = names
        dev = self.layers[0][1].device
        self.q_in, self.q_out, self.w0 = {}, {}, {}
        full = []
        for key, a, b, s in self.layers:
            w0 = base_state[key].float()
            self.w0[key] = float(w0.reshape(w0.shape[0], -1).norm())
            rows_a = [_flat_a(library.load(n)["lora"][key]["A"]) for n in names
                      if key in library.load(n)["lora"]]
            cols_b = [_flat_b(library.load(n)["lora"][key]["B"]).T for n in names
                      if key in library.load(n)["lora"]]
            qi = row_basis(rows_a)
            qo = row_basis(cols_b) if side == "both" else None
            self.q_in[key] = qi.to(dev) if qi is not None else None
            self.q_out[key] = qo.to(dev) if qo is not None else None
            d_in = _flat_a(a).shape[1]
            if qi is not None and qi.shape[1] + _flat_a(a).shape[0] > d_in:
                full.append(f"{key} ({qi.shape[1]}+{_flat_a(a).shape[0]} > {d_in} input directions)")
        if full and mode == "hard":
            print("    WARNING: not enough free directions for a full-rank patch in: " + "; ".join(full[:3]))
        if mode == "hard":
            self.project_()

    @torch.no_grad()
    def project_(self):
        for key, a, b, s in self.layers:
            qi = self.q_in[key]
            if self.mode == "hard" and qi is not None:
                fa = _flat_a(a.data)
                a.data.copy_((fa - (fa @ qi) @ qi.T).reshape(a.shape))
            qo = self.q_out[key]
            if self.mode == "hard" and qo is not None:
                fb = _flat_b(b.data)
                b.data.copy_((fb - qo @ (qo.T @ fb)).reshape(b.shape))
            if self.max_delta_rel is not None:
                rel = self._delta_norm(a.data, b.data, s) / max(self.w0[key], 1e-12)
                if rel > self.max_delta_rel:
                    b.data.mul_(self.max_delta_rel / rel)

    def post_step(self, model=None):
        if self.mode == "hard" or self.max_delta_rel is not None:
            self.project_()

    @staticmethod
    def _delta_norm(a, b, s):
        """‖s·B·A‖_F without forming B·A: tr((BᵀB)(AAᵀ))."""
        fa, fb = _flat_a(a), _flat_b(b)
        return float(abs(s) * torch.sqrt(torch.clamp(((fb.T @ fb) * (fa @ fa.T)).sum(), min=0)))

    def extra_loss(self, model=None):
        terms = []
        if self.mode == "soft":
            share = []
            for key, a, b, s in self.layers:
                qi = self.q_in[key]
                if qi is not None:
                    fa = _flat_a(a)
                    share.append((fa @ qi).pow(2).sum() / (fa.pow(2).sum() + 1e-12))
                qo = self.q_out[key]
                if qo is not None:
                    fb = _flat_b(b)
                    share.append((qo.T @ fb).pow(2).sum() / (fb.pow(2).sum() + 1e-12))
            if share:
                terms.append(self.lam * torch.stack(share).mean())
        if self.delta_penalty:
            rel = []
            for key, a, b, s in self.layers:
                fa, fb = _flat_a(a), _flat_b(b)
                n2 = (s ** 2) * ((fb.T @ fb) * (fa @ fa.T)).sum()
                rel.append(n2 / max(self.w0[key], 1e-12) ** 2)
            terms.append(self.delta_penalty * torch.stack(rel).mean())
        return sum(terms) if terms else None

    @property
    def active(self):
        return self.mode != "off" or self.max_delta_rel is not None or bool(self.delta_penalty)

    def config(self) -> dict:
        return {"orthogonal": self.mode,
                "ortho_side": self.side if self.mode in ("hard", "soft") else None,
                "ortho_lambda": self.lam if self.mode == "soft" else None,
                "orthogonal_to": self.orthogonal_to, "max_delta_rel": self.max_delta_rel,
                "delta_penalty": self.delta_penalty or None}


# Measurements on stored patches
def flat_delta(patch: dict) -> Dict[str, torch.Tensor]:
    """ΔW per LoRA layer as a 2-D matrix (out × in·k·k), float64."""
    return {k: v["scale"] * (_flat_b(v["B"]).double() @ _flat_a(v["A"]).double()) for k, v in patch["lora"].items()}


def overlap(p1: dict, p2: dict) -> float:
    """Cosine similarity of two patches' ΔW over all shared LoRA layers."""
    d1, d2 = flat_delta(p1), flat_delta(p2)
    keys = [k for k in d1 if k in d2]
    dot = sum(float((d1[k] * d2[k]).sum()) for k in keys)
    n1 = sum(float(d1[k].pow(2).sum()) for k in keys) ** 0.5
    n2 = sum(float(d2[k].pow(2).sum()) for k in keys) ** 0.5
    return dot / (n1 * n2) if n1 and n2 else 0.0


def input_overlap(p_new: dict, p_old: List[dict]) -> float:
    """Largest share of the new patch's A energy inside the old patches' A row space (0 = orthogonal)."""
    worst = 0.0
    for key, v in p_new["lora"].items():
        q = row_basis([_flat_a(p["lora"][key]["A"]) for p in p_old if key in p["lora"]])
        if q is None:
            continue
        fa = _flat_a(v["A"]).double()
        worst = max(worst, float((fa @ q.double()).pow(2).sum() / (fa.pow(2).sum() + 1e-30)))
    return worst


def layer_stats(patch: dict, base_state: Dict[str, torch.Tensor]) -> Dict[str, dict]:
    out = {}
    for k, d in flat_delta(patch).items():
        w = base_state[k].double().reshape(d.shape[0], -1)
        out[k] = {"rel_fro": float(d.norm() / w.norm()),
                  "rel_spec": float(torch.linalg.matrix_norm(d, 2) / torch.linalg.matrix_norm(w, 2))}
    return out
