"""
Script Name : experiments.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Training patches into a library (stored-attack and adversarial) and
    evaluating compositions of them.

Usage:
    Imported by the patch_library scripts.
"""

import csv
import gc
import itertools
import os
import time
from typing import Dict, List, Optional

import torch

from elytra import data as D
from elytra import models as M
from elytra.engine import TrainConfig, evaluate, set_seed, train
from elytra.experiments import Setup
from elytra.runs import check_attack_provenance, write_config, write_json

from . import adversarial as A
from . import compose as CM
from . import ortho as O
from . import patches as P
from .library import PatchLibrary

CONDITIONS = ("lora_only", "full_lora", "head_only", "output_proj")


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cfg(a) -> TrainConfig:
    return TrainConfig(epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, grad_clip=a.grad_clip, select=a.select)


def patch_name(attack: str, rank: int, tag: str = "") -> str:
    return f"{attack}_r{rank}{('_' + tag) if tag else ''}"


CLEAN = "clean"


def patch_data(a, attack: str, c2i, seed: int):
    if attack != CLEAN:
        dat = D.attack_data(a, attack, c2i, seed)
        cap = getattr(a, "max_stored", None)
        if cap:                      # trial runs only
            tr = A.subset(D.attack_dataset(a.adv_root, a.model_type, a.source, attack, "train", c2i), cap, seed)
            dat = D.AttackData(attack, D.make_loader(tr, a.batch_size, True, seed, a.num_workers), dat.val, dat.test)
        return dat
    ds = {s: D.clean_dataset(a.data_root, s, c2i, a.model_type, a.source) for s in ("train", "val", "test")}
    ds["train"] = A.subset(ds["train"], getattr(a, "max_train", None), seed)
    return D.AttackData(CLEAN, D.make_loader(ds["train"], a.batch_size, True, seed, a.num_workers),
                        D.make_loader(ds["val"], a.batch_size, False, seed, a.num_workers),
                        D.make_loader(ds["test"], a.batch_size, False, seed, a.num_workers))


def test_loader(S: Setup, attack: Optional[str], cap: Optional[int] = None):
    a = S.args
    ds = (D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source) if attack is None else
          D.attack_dataset(a.adv_root, a.model_type, a.source, attack, "test", S.c2i))
    return D.make_loader(A.subset(ds, cap, a.seed), a.batch_size, False, 0, a.num_workers)


def stored(attacks):
    return [x for x in attacks if x != CLEAN]


def core_setup(a, lib: PatchLibrary, S: Setup, tag: str):
    core = getattr(a, "on_top_of", None)
    if not core:
        return None, S.base_state, tag
    if not lib.exists:
        raise SystemExit(f"--on_top_of {core}: {lib.root} does not exist yet; train the core patch first")
    lib.entry(core)
    return core, lib.compose(S.base_state, [core]), tag or f"on_{core}"


@torch.no_grad()
def _max_logit_diff(m1, m2, loader, device) -> float:
    x, _, _ = next(iter(loader))
    x = x.to(device)
    return float((M.logits(m1, x) - M.logits(m2, x)).abs().max())


def core_threats(lib: PatchLibrary, core: Optional[str], skip: str = "") -> List["A.Threat"]:
    """The threat models the patches under 'core' were adversarially trained for."""
    out = []
    for n in (lib.closure([core]) if core else []):
        st = lib.entry(n).get("threat")
        if st and st["name"] != skip and st["name"] not in [x.name for x in out]:
            out.append(A.Threat(**{**st, "scale": tuple(st["scale"])}))
    return out


class Retainer:
    """--retain_core for a patch trained on stored attack images: an extra loss term that keeps the
    core's robustness. Every 'every'-th step it takes a batch of clean training images, attacks it
    with one of the core's threats against the model as it is now, and returns weight × CE on it."""

    def __init__(self, ds, threats, px, batch_size, num_workers, device, seed, every=1, weight=1.0):
        self.threats, self.px, self.device = list(threats), px, device
        self.every, self.weight, self.step, self.used = max(1, int(every)), float(weight), 0, 0
        self.loader = A.loader(ds, batch_size, True, A.stable_seed(seed, "retain"), num_workers)
        self.it = None

    def _batch(self):
        try:
            return next(self.it)
        except (StopIteration, TypeError):
            self.it = iter(self.loader)
            return next(self.it)

    def __call__(self, model):
        from elytra.engine import _freeze_frozen_bn
        self.step += 1
        if (self.step - 1) % self.every:
            return None
        x, y, _ = self._batch()
        x, y = x.to(self.device), y.to(self.device)
        t = self.threats[self.used % len(self.threats)]
        self.used += 1
        model.eval()                       # attack without dropout, as in adversarial training
        adv = self.px.norm(A.perturb(lambda z: M.logits(model, self.px.norm(z)), self.px.to01(x), y, t, train=True))
        model.train()
        _freeze_frozen_bn(model)
        return self.weight * torch.nn.functional.cross_entropy(M.logits(model, adv), y)

def _constraint(a, model, lib, S, name) -> "O.PatchConstraint":
    """Interference control for the patch about to be trained."""
    return O.PatchConstraint(model, lib, S.base_state, getattr(a, "orthogonal", "off"),
                             getattr(a, "ortho_side", "in"), getattr(a, "ortho_lambda", 1.0),
                             getattr(a, "orthogonal_to", None), getattr(a, "max_delta_rel", None),
                             getattr(a, "delta_penalty", 0.0), exclude=name)


def _constraint_meta(C, patch, lib, name, base_state) -> dict:
    """What was asked for and what came out: overlap with the library and size relative to W0."""
    others = [n for n in lib.names() if n != name]
    ls = O.layer_stats(patch, base_state)
    rel = [v["rel_fro"] for v in ls.values()]
    m = {"constraints": C.config(),
         "cosine_with_library": {n: round(O.overlap(patch, lib.load(n)), 4) for n in others},
         "max_rel_delta_fro": max(rel) if rel else None,
         "mean_rel_delta_fro": sum(rel) / len(rel) if rel else None}
    if C.orthogonal_to:
        m["input_overlap_with_orthogonal_to"] = O.input_overlap(patch, [lib.load(n) for n in C.orthogonal_to])
    cos = m["cosine_with_library"]
    print(f"    constraints: orthogonal {C.mode}" + (f" ({C.side}) to {len(C.orthogonal_to)} patches" if C.mode in ("hard", "soft") else "")
          + (f", ‖ΔW‖ ≤ {C.max_delta_rel}·‖W0‖" if C.max_delta_rel is not None else "")
          + (f", penalty {C.delta_penalty}" if C.delta_penalty else "")
          + f" | largest |cosine| with the library {max(map(abs, cos.values())) if cos else 0:.3f}"
          + (f", input overlap {m['input_overlap_with_orthogonal_to']:.1e}" if C.orthogonal_to else "")
          + (f" | ‖ΔW‖/‖W0‖ max {m['max_rel_delta_fro']:.3f} mean {m['mean_rel_delta_fro']:.3f}" if rel
             else " | dense patch, no LoRA layers"))
    return m


def train_patches(S: Setup, lib: PatchLibrary, attacks: List[str], rank: int, seed: int,
                  condition: str = "lora_only", tag: str = "", overwrite: bool = False,
                  resume: bool = False) -> Dict[str, dict]:
    a = S.args
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    lib.init(S.model_path, a.model_type, a.source, S.num_classes)
    core, start, tag = core_setup(a, lib, S, tag)
    write_config(os.path.join(lib.root, "runs", time.strftime("train_%Y%m%d_%H%M%S")), a, S.model_path,
                 {"experiment": "patch_library_train", "attacks": attacks, "rank": rank, "seed": seed,
                  "condition": condition, "on_top_of": core,
                  "attack_sets": check_attack_provenance(a, stored(attacks), S.model_path)})
    retain = core_threats(lib, core) if core and getattr(a, "retain_core", False) else []
    if core and getattr(a, "retain_core", False) and not retain:
        print(f"    NOTE: --retain_core: {core} was not adversarially trained; nothing to retain")
    kept = core_threats(lib, core)           # reported for every patch on an adversarially trained core
    px = A.Pixels(a.model_type, S.device) if kept else None
    rob_ld = None
    if kept:
        tds = D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source)
        rob_ld = A.loader(A.subset(tds, getattr(a, "eval_max", 1000), seed), a.batch_size, False, 0, a.num_workers)
    out = {}
    for i, atk in enumerate(attacks):
        name = patch_name(atk, rank, tag)
        if name in lib.reg["patches"]:
            if resume:
                print(f"\n  [resume] {name} is already in the library")
                out[name] = lib.entry(name)
                continue
            if not overwrite:
                raise FileExistsError(f"patch '{name}' is already in {lib.root}. "
                                      f"Use --resume to keep it or --overwrite to retrain it.")
        print(f"\n  [{i + 1}/{len(attacks)}] {name}: {condition}, rank {rank}, seed {seed}, from "
              + (f"base + {core}" if core else "the base model")
              + (f", retaining {', '.join(r.name for r in retain)} (every {getattr(a, 'retain_every', 1)} steps)"
                 if retain else ""))
        set_seed(seed)
        dat = patch_data(a, atk, S.c2i, seed)
        model = M.apply_condition(S.fresh_model(start), condition, a.model_type, rank, a.lora_alpha_mult,
                                  a.lora_dropout, getattr(a, "blocks", None))
        C = _constraint(a, model, lib, S, name)
        extra = C.extra_loss if C.active else None
        if retain:
            cds = A.subset(D.clean_dataset(a.data_root, "train", S.c2i, a.model_type, a.source),
                           getattr(a, "max_train", None), seed)
            R = Retainer(cds, retain, px, a.batch_size, a.num_workers, S.device, seed,
                         getattr(a, "retain_every", 1), getattr(a, "retain_weight", 1.0))

            def extra(m, R=R, C=C):
                parts = [v for v in ((C.extra_loss(m) if C.active else None), R(m)) if v is not None]
                return sum(parts) if parts else None
        info = train(model, dat.train, dat.val, _cfg(a), S.device, S.num_classes,
                     post_step=C.post_step if C.active else None, extra_loss=extra)
        model.eval()
        patch = P.extract_patch(model, start)
        cmeta = _constraint_meta(C, patch, lib, name, S.base_state)

        # the library's version of this patch (on what it requires) must reproduce the trained model
        composed = M.load_model(_compose_one(start, patch), a.model_type, S.num_classes, S.device)
        diff = _max_logit_diff(model, composed, S.clean_test(), S.device)
        if diff > 1e-3:
            print(f"    WARNING: composed patch differs from the trained model (max |Δlogit| {diff:.2e})")
        alone = {"clean": evaluate(composed, S.clean_test(), S.device, S.num_classes, "clean")}
        if dat.test is not None and atk != CLEAN:
            alone[atk] = evaluate(composed, dat.test, S.device, S.num_classes, f"{atk} test")
        rob = A.robust_eval(composed, rob_ld, kept, px, S.device, seed, "adaptive (core)") if kept else None
        h, sel = info["history"], info["selected_epoch"]
        meta = {"attack": atk, "blocks": getattr(a, "blocks", None) or "all", "amp": bool(getattr(a, "amp", False)), "rank": rank, "lora_alpha": int(round(a.lora_alpha_mult * rank)),
                "lora_dropout": a.lora_dropout, "condition": condition, "seed": seed, "tag": tag,
                "trained_from": f"base + {core}" if core else "base", "requires": [core] if core else [],
                "retain_threats": [r.name for r in retain],
                "retain_every": getattr(a, "retain_every", 1) if retain else None,
                "retain_weight": getattr(a, "retain_weight", 1.0) if retain else None,
                "train_config": _cfg(a).to_dict(), "selected_epoch": sel,
                "best_val_macro_f1": h["val_macro_f1"][sel - 1] if h["val_macro_f1"] and sel else None,
                "training_time_s": info["seconds"], "trainable_params": info["trainable_params"],
                "composed_vs_trained_max_logit_diff": diff, **cmeta,
                "alone": {**{k: {"acc": v["acc"], "macro_f1": v["macro_f1"]} for k, v in alone.items()},
                          **({f"adaptive_{x.name}": {"acc": rob[x.name], "n": rob["n"]} for x in kept} if rob else {})}}
        lib.add(name, patch, meta, overwrite=overwrite)
        if getattr(a, "gram_images", 0):
            CM.store_grams(S, lib, name, a.gram_images, seed)
        out[name] = lib.entry(name)
        print(f"    {'on ' + core if core else 'alone'}: " + "  ".join(f"{k} acc {v['acc']:.4f}" for k, v in alone.items())
              + ("".join(f"  adaptive_{x.name} {rob[x.name]:.4f}" for x in kept) if rob else "")
              + f"  (|Δlogit| vs trained {diff:.1e})")
        del model, composed
        _free()
    return out


def at_patch_name(threat: str, rank: int, tag: str = "") -> str:
    return f"at_{threat}_r{rank}{('_' + tag) if tag else ''}"


def train_at_patches(S: Setup, lib: PatchLibrary, threats: List["A.Threat"], rank: int, seed: int,
                     condition: str = "lora_only", tag: str = "", overwrite: bool = False,
                     resume: bool = False) -> Dict[str, dict]:
    """One patch per threat model, adversarially trained on the fly from the frozen base."""
    a = S.args
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    lib.init(S.model_path, a.model_type, a.source, S.num_classes)
    core, start, tag = core_setup(a, lib, S, tag)
    # --retain_core: also attack with the threats the required patches were trained for, so the new
    # patch learns its own threat without undoing theirs
    retain = core_threats(lib, core) if core and getattr(a, "retain_core", False) else []
    if core and getattr(a, "retain_core", False) and not retain:
        print(f"    NOTE: --retain_core: {core} was not adversarially trained; nothing to retain")
    write_config(os.path.join(lib.root, "runs", time.strftime("train_at_%Y%m%d_%H%M%S")), a, S.model_path,
                 {"experiment": "patch_library_train_adversarial", "threats": [t.to_dict() for t in threats],
                  "on_top_of": core, "retain_threats": [r.to_dict() for r in retain],
                  "rank": rank, "seed": seed, "condition": condition, "clean_weight": a.clean_weight,
                  "max_train": a.max_train, "val_max": a.val_max, "eval_max": a.eval_max})
    px = A.Pixels(a.model_type, S.device)
    train_ds = A.subset(D.clean_dataset(a.data_root, "train", S.c2i, a.model_type, a.source), a.max_train, seed)
    val_ds = A.subset(D.clean_dataset(a.data_root, "val", S.c2i, a.model_type, a.source), a.val_max, seed)
    test_ds = A.subset(D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source), a.eval_max, seed)
    val_ld = A.loader(val_ds, a.batch_size, False, 0, a.num_workers)
    test_ld = A.loader(test_ds, a.batch_size, False, 0, a.num_workers)
    out = {}
    for i, t in enumerate(threats):
        name = at_patch_name(t.name, rank, tag)
        work = os.path.join(lib.root, "_work", name)
        ckpt = os.path.join(work, "checkpoint_last.pt")
        if name in lib.reg["patches"]:
            if resume:
                print(f"\n  [resume] {name} is already in the library")
                out[name] = lib.entry(name)
                continue
            if not overwrite:
                raise FileExistsError(f"patch '{name}' is already in {lib.root}. "
                                      f"Use --resume to keep it or --overwrite to retrain it.")
        if overwrite and os.path.isfile(ckpt):
            os.remove(ckpt)
        keep = [r for r in retain if r.name != t.name]
        print(f"\n  [{i + 1}/{len(threats)}] {name}: {condition}, rank {rank}, seed {seed}, threat {t.name} "
              f"(train {t.steps} steps, eval {t.eval_steps}), adversarial training from "
              + (f"base + {core}" if core else "the base model")
              + (f", retaining {', '.join(r.name for r in keep)}" if keep else ""))
        set_seed(seed)
        model = M.apply_condition(S.fresh_model(start), condition, a.model_type, rank, a.lora_alpha_mult,
                                  a.lora_dropout, getattr(a, "blocks", None))
        C = _constraint(a, model, lib, S, name)
        train_ld = A.loader(train_ds, a.batch_size, True, seed, a.num_workers)
        both = [t] + keep

        def val_fn(m, both=both):
            r = A.robust_eval(m, val_ld, both, px, S.device, seed, "val")
            return sum(r[x.name] for x in both) / len(both), {"clean": r["clean"], **{x.name: r[x.name] for x in both}}

        run_key = {"patch": name, "condition": condition, "rank": rank, "base": S.model_path,
                   "max_train": a.max_train, "val_max": a.val_max, "constraints": C.config()}
        if core:
            run_key.update(on_top_of=core, retain=[r.name for r in keep])
        info = A.fit(model, train_ld, _cfg(a), S.device, px=px, threats=both, clean_weight=a.clean_weight,
                     val_fn=val_fn, seed=seed, ckpt_path=ckpt, resume=resume,
                     run_key=run_key,
                     post_step=C.post_step if C.active else None, extra_loss=C.extra_loss if C.active else None)
        model.eval()
        patch = P.extract_patch(model, start)
        cmeta = _constraint_meta(C, patch, lib, name, S.base_state)
        composed = M.load_model(_compose_one(start, patch), a.model_type, S.num_classes, S.device)
        diff = _max_logit_diff(model, composed, S.clean_test(), S.device)
        if diff > 1e-3:
            print(f"    WARNING: composed patch differs from the trained model (max |Δlogit| {diff:.2e})")
        clean = evaluate(composed, S.clean_test(), S.device, S.num_classes, "clean")
        # with a core: also the threats of what it requires, to see what the new patch did to them
        core_threats_ = core_threats(lib, core, skip=t.name)
        rob = A.robust_eval(composed, test_ld, [t] + core_threats_, px, S.device, seed, f"adaptive {t.name}")
        h, sel = info["history"], info["selected_epoch"]
        key = f"adaptive_{t.name}"
        meta = {"attack": f"at_{t.name}", "threat": t.to_dict(), "training": "adversarial (on the fly)",
                "blocks": getattr(a, "blocks", None) or "all", "amp": bool(getattr(a, "amp", False)),
                "eval_key": key, "rank": rank, "lora_alpha": int(round(a.lora_alpha_mult * rank)),
                "lora_dropout": a.lora_dropout, "condition": condition, "seed": seed, "tag": tag,
                "trained_from": f"base + {core}" if core else "base", "requires": [core] if core else [],
                "retain_threats": [r.name for r in keep],
                "train_config": _cfg(a).to_dict(), "clean_weight": a.clean_weight,
                "max_train": a.max_train, "train_images": len(train_ds), "selected_epoch": sel,
                "best_val_robust": h["val_score"][sel - 1] if h["val_score"] and sel else None,
                "training_time_s": info["seconds"], "trainable_params": info["trainable_params"],
                "resumes": info["resumes"], "composed_vs_trained_max_logit_diff": diff, **cmeta,
                "alone": {"clean": {"acc": clean["acc"], "macro_f1": clean["macro_f1"]},
                          key: {"acc": rob[t.name], "n": rob["n"]},
                          **{f"adaptive_{x.name}": {"acc": rob[x.name], "n": rob["n"]} for x in core_threats_}}}
        lib.add(name, patch, meta, overwrite=overwrite)
        if os.path.isfile(ckpt):
            os.remove(ckpt)
        if getattr(a, "gram_images", 0):
            CM.store_grams(S, lib, name, a.gram_images, seed)
        out[name] = lib.entry(name)
        print(f"    {'on ' + core if core else 'alone'}: clean acc {clean['acc']:.4f}  {key} {rob[t.name]:.4f} "
              + "".join(f" adaptive_{x.name} {rob[x.name]:.4f}" for x in core_threats_)
              + f" (n={rob['n']}, clean on that subset {rob['clean']:.4f})  (|Δlogit| vs trained {diff:.1e})")
        del model, composed
        _free()
    return out


def _compose_one(base_state, patch):
    st = {k: v.clone() for k, v in base_state.items()}
    for k, d in P.deltas(patch).items():
        st[k] = (st[k].float() + d).to(st[k].dtype)
    return st


def plan_compositions(names: List[str], sets: List[str], explicit: Optional[List[List[str]]] = None,
                      sizes: Optional[List[int]] = None) -> Dict[str, List[str]]:
    """label → patch names. sets ⊆ {base, each, all, loo, pairs}; sizes: also every subset of these sizes."""
    plan: Dict[str, List[str]] = {}
    if "base" in sets:
        plan["base"] = []
    if "each" in sets:
        for n in names:
            plan[n] = [n]
    if "pairs" in sets:
        for x, y in itertools.combinations(names, 2):
            plan[f"{x}+{y}"] = [x, y]
    for k in sorted(set(sizes or [])):
        if 2 <= k < len(names):
            for c in itertools.combinations(names, k):
                plan["+".join(c)] = list(c)
    if "loo" in sets and len(names) > 2:
        for n in names:
            plan[f"all-{n}"] = [m for m in names if m != n]
    if "all" in sets and len(names) > 1:
        plan["all"] = list(names)
    for s in explicit or []:
        plan["+".join(sorted(s))] = sorted(s)
    return plan


def eval_targets(a, lib: PatchLibrary, names: List[str], eval_attacks: Optional[List[str]] = None,
                 adaptive: Optional[List[str]] = None, eval_steps: Optional[int] = None):
    """(stored attack test sets, adaptive threats) a set of patches is evaluated on by default: the
    patches' own attack sets, and the threats of the adversarially trained patches with their stored
    settings. Only AT patches → the core stored sets that exist, as transfer numbers."""
    from elytra import cli
    names = lib.closure(names)          # a required (core) patch's attack / threat is evaluated too
    fixed = sorted({lib.entry(n)["attack"] for n in names if not lib.entry(n).get("threat")} - {CLEAN})
    at = sorted({lib.entry(n)["threat"]["name"] for n in names if lib.entry(n).get("threat")})
    if eval_attacks is None:
        eval_attacks = fixed or [x for x in cli.CORE_ATTACKS if os.path.isfile(os.path.join(
            a.adv_root, a.model_type, a.source, "test", x, "metadata.csv"))]
    threats = []
    for t in (at if adaptive is None else adaptive):
        stored = next((lib.entry(n)["threat"] for n in names
                       if (lib.entry(n).get("threat") or {}).get("name") == t), None)
        th = A.Threat(**{**stored, "scale": tuple(stored["scale"])}) if stored else A.THREATS[t]
        threats.append(A.replace(th, eval_steps=eval_steps) if eval_steps is not None else th)
    return list(eval_attacks), threats


def eval_key(entry: dict) -> str:
    """Column a patch is judged on: its stored attack set, or adaptive_<threat> for an AT patch."""
    return entry.get("eval_key") or entry["attack"]


def evaluate_compositions(S: Setup, lib: PatchLibrary, plan: Dict[str, List[str]], eval_attacks: List[str],
                          out_dir: str, weights: Optional[Dict[str, float]] = None,
                          adaptive: Optional[List["A.Threat"]] = None, adaptive_max: Optional[int] = 1000,
                          method: str = "sum", method_opts: Optional[dict] = None,
                          reuse: Optional[Dict[str, Dict[str, float]]] = None) -> dict:
    """How a set of patches becomes one model. "sum" is W0 + Σ w_i ΔW_i)."""
    a = S.args
    lib.check_base(S.model_path)
    adaptive = list(adaptive or [])
    write_config(out_dir, a, S.model_path, {"experiment": "patch_library_eval", "library": os.path.abspath(lib.root),
                                            "compositions": plan, "weights": weights or {},
                                            "method": method, "method_opts": method_opts or {},
                                            "eval_attacks": eval_attacks,
                                            "adaptive_threats": [t.to_dict() for t in adaptive],
                                            "adaptive_max": adaptive_max,
                                            "attack_sets": check_attack_provenance(a, eval_attacks, S.model_path)})
    px = A.Pixels(a.model_type, S.device)
    adaptive_ld = None
    if adaptive:
        test_ds = D.clean_dataset(a.data_root, "test", S.c2i, a.model_type, a.source)
        adaptive_ld = A.loader(A.subset(test_ds, adaptive_max, a.seed), a.batch_size, False, 0, a.num_workers)
    cap = getattr(a, "max_test", None)
    loaders = {"clean": S.clean_test() if not cap else test_loader(S, None, cap)}
    for atk in eval_attacks:
        loaders[atk] = test_loader(S, atk, cap)
    matrix: Dict[str, Dict[str, float]] = {}
    for label, names in plan.items():
        extra = [n for n in lib.closure(names) if n not in names]
        print(f"\n  {label}: " + (" + ".join(names) if names else "base model")
              + (f"  (on {' + '.join(extra)})" if extra else "")
              + (f"  [{method}]" if method != "sum" and len(names) > 1 else ""))
        if reuse and label in reuse and len(names) <= 1:
            matrix[label] = {k: v for k, v in reuse[label].items() if k != "clean_delta_vs_base"}
            print("    (reused: does not depend on the method)")
            continue
        state = CM.compose_state(lib, S.base_state, names, method, weights, method_opts, S.device)
        model = M.load_model(state, a.model_type, S.num_classes, S.device)
        del state
        row = {}
        for k, ld in loaders.items():
            r = evaluate(model, ld, S.device, S.num_classes, k)
            row[k], row[f"{k}__macro_f1"] = r["acc"], r["macro_f1"]
        if adaptive:
            rob = A.robust_eval(model, adaptive_ld, adaptive, px, S.device, a.seed, "adaptive")
            for t in adaptive:
                row[f"adaptive_{t.name}"] = rob[t.name]
            row["adaptive_clean_subset"] = rob["clean"]
        matrix[label] = row
        print("    " + "  ".join(f"{k}={row[k]:.4f}" for k in list(loaders) + [f"adaptive_{t.name}" for t in adaptive]))
        del model
        _free()

    # interference: each patch's own attack, alone vs inside every larger composition
    interference = []
    cols = list(loaders) + [f"adaptive_{t.name}" for t in adaptive]
    for n in lib.names():
        atk = eval_key(lib.entry(n))
        if n not in matrix or atk not in cols:
            continue
        alone = matrix[n][atk]
        for label, names in plan.items():
            full = lib.closure(names)        # with the patches the named ones require (a shared core)
            if n in full and len(full) > len(lib.closure([n])):
                interference.append({"patch": n, "attack": atk, "composition": label, "n_patches": len(full),
                                     "acc_alone": alone, "acc_composed": matrix[label][atk],
                                     "interference": alone - matrix[label][atk]})
    # clean cost of each composition relative to the base model
    if "base" in matrix:
        for label in matrix:
            matrix[label]["clean_delta_vs_base"] = matrix[label]["clean"] - matrix["base"]["clean"]

    res = {"compositions": plan, "weights": weights or {}, "method": method, "method_opts": method_opts or {},
           "matrix": matrix, "interference": interference,
           "adaptive_n": adaptive_max if adaptive else None}
    write_json(os.path.join(out_dir, "composition_results.json"), res)
    with open(os.path.join(out_dir, "composition_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["composition", "n_patches"] + cols)
        for label, names in plan.items():
            w.writerow([label, len(names)] + [f"{matrix[label][c]:.4f}" for c in cols])
    with open(os.path.join(out_dir, "interference.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patch", "attack", "composition", "n_patches", "acc_alone", "acc_composed", "interference"])
        for r in interference:
            w.writerow([r["patch"], r["attack"], r["composition"], r["n_patches"],
                        f"{r['acc_alone']:.4f}", f"{r['acc_composed']:.4f}", f"{r['interference']:+.4f}"])
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(_report(plan, matrix, interference, cols, bool(adaptive)))
    print(f"\n  → {out_dir}")
    return res


def _report(plan, matrix, interference, cols, adaptive=False) -> str:
    lw = max(14, max(len(k) for k in plan) + 2)
    cw = max(10, max(len(c) for c in cols) + 2)
    lines = ["COMPOSITION MATRIX (accuracy; rows = composed model, cols = test set)",
             f"{'composition':<{lw}}" + "".join(f"{c:>{cw}}" for c in cols)]
    lines.append("-" * len(lines[-1]))
    for label in plan:
        lines.append(f"{label:<{lw}}" + "".join(f"{matrix[label][c]:>{cw}.4f}" for c in cols))
    if interference:
        lines += ["", "INTERFERENCE (accuracy on the patch's own attack: alone − composed; > 0 = lost)"]
        for r in sorted(interference, key=lambda r: (r["patch"], r["n_patches"])):
            lines.append(f"  {r['patch']:<22} in {r['composition']:<{lw}} {r['interference']:+.4f} "
                         f"({r['acc_alone']:.4f} → {r['acc_composed']:.4f})")
        worst = max(interference, key=lambda r: r["interference"])
        lines.append(f"\n  worst: {worst['patch']} in {worst['composition']} ({worst['interference']:+.4f})")
    lines += ["", "Columns named after an attack are the stored transfer sets (made against the base model): they",
              "measure composition, not robustness to an attacker who targets the composed model."]
    if adaptive:
        lines += ["adaptive_<threat> columns attack each composed model itself (PGD / patch PGD, test subset); confirm",
                  "with AutoAttack before claiming robustness (library_manage.py export + classifier/adaptive_attack.py)."]
    else:
        lines += ["For that, add --adaptive linf patch, or export and run classifier/adaptive_attack.py."]
    return "\n".join(lines) + "\n"
