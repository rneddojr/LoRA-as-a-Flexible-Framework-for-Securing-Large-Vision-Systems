"""
Script Name : library_train.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Trains patches into a library: known-attack patches (--attacks) or robust
    patches (--mode adversarial --threats), from the base or on a core (--on_top_of).

Usage:
    python patch_library/library_train.py --model_type deit3_base --mode adversarial --threats linf
    python patch_library/library_train.py --model_type deit3_base --attacks patch_circle --on_top_of at_linf_r16 --retain_core
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elytra import cli
from elytra.experiments import Setup
from patch_library import adversarial as A
from patch_library import ortho
from patch_library.experiments import CONDITIONS, train_at_patches, train_patches
from patch_library.library import PatchLibrary

DEFAULT_LIBRARY = "./results/patch_library/{model}/{source}"


def build_parser(doc=__doc__):
    p = cli.parser(doc)
    p.add_argument("--library", default=DEFAULT_LIBRARY, help="library folder; {model} and {source} are filled in")
    p.add_argument("--attacks", nargs="+", default=cli.CORE_ATTACKS)
    p.add_argument("--condition", default="lora_only", choices=CONDITIONS)
    p.add_argument("--tag", default="", help="suffix for the patch names, e.g. a seed or variant")
    p.add_argument("--max_stored", type=int, default=None,
                   help="train on a fixed subset of this many images of each stored attack set (for trial runs; "
                        "the default uses the whole set)")
    p.add_argument("--blocks", default=None, metavar="SPEC",
                   help="train only in these blocks (counted from the input, 0 first): all (default), "
                        "last:K, first:K, last:P%%, first:P%% or A-B. The patch has LoRA layers in those blocks only; give such patches a --tag")
    p.add_argument("--mode", default="fixed", choices=["fixed", "adversarial"],
                   help="fixed: train on the stored attack sets (--attacks); "
                        "adversarial: attack on the fly against the patched model (--threats)")
    A.add_at_args(p)
    ortho.add_ortho_args(p)
    p.add_argument("--on_top_of", default=None, metavar="PATCH",
                   help="core + residual: train the new patches from base + this library patch (frozen) instead "
                        "of from the base model. They store their change relative to it, require it in every "
                        "composition, and are named <attack>_r<rank>_on_<PATCH> unless --tag is given")
    p.add_argument("--retain_core", action="store_true",
                   help="with --on_top_of: also attack with the core's own threat while training, so the new "
                        "patch does not undo the core's robustness. Adversarial mode: alternating batches, "
                        "epoch selected on both threats. Fixed mode: an extra loss on clean training images "
                        "attacked on the fly (see --retain_every); costs about 6 extra passes per retain step")
    p.add_argument("--retain_every", type=int, default=1,
                   help="fixed mode with --retain_core: add the retain loss on every N-th step (1 = every step)")
    p.add_argument("--retain_weight", type=float, default=1.0,
                   help="fixed mode with --retain_core: weight of the retain loss")
    p.add_argument("--gram_images", type=int, default=512,
                   help="after training, store the patch's layer-input Gram matrices measured on this many of "
                        "its training images (<library>/grams/, used by --method regmean; 0 = skip, they can "
                        "be computed later with library_compose.py grams)")
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    if a.resume and a.overwrite:
        p.error("--resume and --overwrite are mutually exclusive")
    if a.retain_core and not a.on_top_of:
        p.error("--retain_core needs --on_top_of")
    S = Setup(a, cli.model_path(a))
    lib = PatchLibrary(a.library.format(model=a.model_type, source=a.source))
    if a.mode == "adversarial":
        train_at_patches(S, lib, A.make_threats(a), a.rank, a.seed, a.condition, a.tag, a.overwrite, a.resume)
    else:
        train_patches(S, lib, a.attacks, a.rank, a.seed, a.condition, a.tag, a.overwrite, a.resume)
    print(f"\nLibrary {lib.root}: {', '.join(lib.names())}")


if __name__ == "__main__":
    main()
