"""
Script Name : cli.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Command-line arguments shared by the patch_library scripts.

Usage:
    Imported by the patch_library scripts.
"""

import argparse
import os

from .engine import add_train_args
from .models import MODEL_TYPES
from .runs import add_run_args

DEFAULT_MODEL = "./base_models_fine/{model}/{source}/{model}_best_model_finetuned.pth"
DEFAULT_DATA = "./Datasets/Mapillary_Signs_fine"
DEFAULT_ADV = "./Datasets/Mapillary_Signs_fine_Adv"
CORE_ATTACKS = ["fgsm", "pgd", "autoattack", "patch_circle", "patch_square"]


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data / model")
    g.add_argument("--model_type", "--model_name", dest="model_type", default="deit3_base",
                   choices=list(MODEL_TYPES))
    g.add_argument("--model_path", default=DEFAULT_MODEL,
                   help="base checkpoint; {model} and {source} are filled in. class_mappings.txt must sit next to it")
    g.add_argument("--source", default="mapillary")
    g.add_argument("--data_root", default=DEFAULT_DATA, help="clean dataset (train/val/test/metadata.csv)")
    g.add_argument("--adv_root", default=DEFAULT_ADV, help="output root of Attack_Scripts/make_attacks.py")
    g.add_argument("--seed", type=int, default=42)
    add_train_args(p)
    add_run_args(p)
    return p


def model_path(args, model_type=None) -> str:
    path = args.model_path.format(model=model_type or args.model_type, source=args.source)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"base checkpoint not found: {path}")
    return path
