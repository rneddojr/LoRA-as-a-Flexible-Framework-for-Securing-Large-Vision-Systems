"""
Script Name : autoattack_attack.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    AutoAttack with the official autoattack package.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

from .base import Attack, register, stable_seed


def add_args(p):
    g = p.add_argument_group("AutoAttack")
    g.add_argument("--aa_version", default="standard", choices=["standard", "plus", "rand"])


def autoattack(ctx, atk, x, y, idx, split):
    from autoattack import AutoAttack
    key = ("autoattack", split)
    if key not in ctx.state:
        if ctx.num_classes < 4:
            raise ValueError("AutoAttack's targeted DLR loss needs at least 4 classes")
        ctx.state[key] = AutoAttack(ctx.model, norm="Linf", eps=ctx.args.eps,
                                    version=ctx.args.aa_version, verbose=False,
                                    seed=stable_seed(ctx.args.seed, atk.name, split),
                                    device=str(ctx.device))
        k = min(9, ctx.num_classes - 1)   # standard: 9 target classes (fewer if the model has <10)
        ctx.state[key].apgd_targeted.n_target_classes = k
        ctx.state[key].fab.n_target_classes = k
    return ctx.state[key].run_standard_evaluation(x, y, bs=x.size(0)).detach()


register(Attack("autoattack", "autoattack", "AutoAttack (official), L∞ --eps", autoattack,
                linf=lambda a: a.eps,
                params=lambda a: {"eps": a.eps, "version": a.aa_version, "norm": "Linf"}),
         "core", "linf")
