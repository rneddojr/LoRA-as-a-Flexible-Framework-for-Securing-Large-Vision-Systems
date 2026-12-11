"""
Script Name : runs.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Output folders and provenance: config.json, results.json, and the
    --resume / --overwrite rules.

Usage:
    Imported by the patch_library scripts.
"""

import functools
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, Iterable, Optional

from . import PROJECT_ROOT, __version__
from .data import attack_generation_info
from .models import file_fingerprint


def add_run_args(p):
    g = p.add_argument_group("output")
    g.add_argument("--overwrite", action="store_true", help="redo runs whose results already exist")
    g.add_argument("--resume", action="store_true", help="skip runs whose results already exist")


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path: str, obj) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=2, default=str)
    os.replace(tmp, path)
    return path


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def existing_results(run_dir: str, args, name: str = "results.json") -> Optional[dict]:
    res = os.path.join(run_dir, name)
    if not os.path.isfile(res):
        return None
    if getattr(args, "overwrite", False):
        print(f"  [overwrite] {run_dir}")
        return None
    if getattr(args, "resume", False):
        print(f"  [resume] reusing {res}")
        return read_json(res)
    raise FileExistsError(f"{res} exists. Use --resume to reuse it, --overwrite to redo it, "
                          f"or a different --output_dir.")


def check_attack_provenance(args, attacks: Iterable[str], model_path: str) -> Dict[str, dict]:
    # Warn if an attack set was generated against a different checkpoint
    fp = file_fingerprint(model_path)
    out = {}
    for atk in attacks:
        info = attack_generation_info(args.adv_root, args.model_type, args.source, atk) or {}
        gen_fp = info.get("model_fingerprint")
        status = ("same_model" if gen_fp and gen_fp == fp else
                  "no_model" if info and gen_fp is None else
                  "missing_marker" if not info else "different_model")
        if status == "missing_marker":
            print(f"  WARNING: {atk}: no _generation.json. Regenerate with make_attacks.py")
        elif status == "different_model":
            print(f"  NOTE: {atk} was generated against a different checkpoint ({info.get('model_path')}); "
                  f"this is a transfer setting.")
        out[atk] = {"status": status, "script": info.get("script"), "params": info.get("params"),
                    "model_path": info.get("model_path"), "stats": info.get("stats")}
    return out


@functools.lru_cache(maxsize=1)
def git_commit() -> Optional[str]:
    """The commit the code is at, with "-dirty" when tracked files differ from it. None outside a git repository."""
    def git(*a):
        return subprocess.run(("git",) + a, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=30, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.SubprocessError):
        return None


def write_config(run_dir: str, args, model_path: str, extra: Optional[dict] = None) -> str:
    cfg = {"argv": sys.argv, "args": vars(args) if hasattr(args, "__dict__") else dict(args),
           "elytra_version": __version__, "git_commit": git_commit(), "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "base_model": os.path.abspath(model_path), "base_model_fingerprint": file_fingerprint(model_path),
           **(extra or {})}
    return write_json(os.path.join(run_dir, "config.json"), cfg)
