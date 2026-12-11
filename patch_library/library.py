"""
Script Name : library.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The patch library on disk: library.json, patches/, grams/, and composing or
    removing patches. A patch trained on a core brings the core with it.

Usage:
    Imported by the patch_library scripts.
"""

import os
import shutil
import time
from typing import Dict, Iterable, List, Optional

import torch

from elytra.runs import read_json, write_json
from elytra.models import file_fingerprint

from . import patches as P

REGISTRY = "library.json"


class PatchLibrary:
    def __init__(self, root: str):
        self.root = root
        self.path = os.path.join(root, REGISTRY)
        self.reg = read_json(self.path) if os.path.isfile(self.path) else None
        self._cache: Dict[str, dict] = {}

    @property
    def exists(self) -> bool:
        return self.reg is not None

    def init(self, base_model: str, model_type: str, source: str, num_classes: int) -> None:
        """Create the library, or check that an existing one belongs to this base model."""
        fp = file_fingerprint(base_model)
        if self.reg is None:
            self.reg = {"format": "patch_library.library/1", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "base_model": os.path.abspath(base_model), "base_fingerprint": fp,
                        "model_type": model_type, "source": source, "num_classes": num_classes,
                        "patches": {}}
            self._save()
            return
        self.check_base(base_model)
        for k, v in (("model_type", model_type), ("source", source), ("num_classes", num_classes)):
            if self.reg[k] != v:
                raise ValueError(f"library {self.root} has {k}={self.reg[k]!r}, this run has {v!r}")

    def check_base(self, base_model: str) -> None:
        fp = file_fingerprint(base_model)
        if fp != self.reg["base_fingerprint"]:
            raise ValueError(f"library {self.root} was built on a different base model "
                             f"({self.reg['base_model']}); patches only compose on their own base")

    def _save(self) -> None:
        self.reg["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(self.path, self.reg)

    def requires(self, name: str) -> List[str]:
        return list(self.entry(name).get("requires") or [])

    def closure(self, names: Iterable[str]) -> List[str]:
        out, todo = set(), list(names)
        while todo:
            n = todo.pop()
            if n in out:
                continue
            out.add(n)
            todo.extend(self.requires(n))
        return sorted(out)

    def dependents(self, name: str) -> List[str]:
        return sorted(n for n in self.reg["patches"] if n != name and name in self.closure([n]))

    def names(self) -> List[str]:
        return sorted(self.reg["patches"]) if self.reg else []

    def entry(self, name: str) -> dict:
        if name not in self.reg["patches"]:
            raise KeyError(f"no patch '{name}' in {self.root} (have: {', '.join(self.names()) or 'none'})")
        return self.reg["patches"][name]

    def add(self, name: str, patch: dict, meta: dict, overwrite: bool = False) -> str:
        if name in self.reg["patches"] and not overwrite:
            raise FileExistsError(f"patch '{name}' is already in {self.root} (--overwrite replaces it)")
        rel = os.path.join("patches", f"{name}.pt")
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        P.save(tmp, patch, meta)
        os.replace(tmp, path)
        self.reg["patches"][name] = {"file": rel.replace(os.sep, "/"), "added": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     **P.stats(patch), **meta}
        self._save()
        self._cache.pop(name, None)
        if os.path.isfile(self.gram_path(name)):       # measured on the patch this one replaces
            os.remove(self.gram_path(name))
        return path

    def remove(self, name: str, keep_file: bool = False, force: bool = False) -> None:
        e = self.entry(name)
        dep = self.dependents(name)
        if dep and not force:
            raise ValueError(f"'{name}' is required by {', '.join(dep)} (they were trained on top of it); "
                             f"remove those first, or force the removal and retrain them")
        path = os.path.join(self.root, e["file"])
        if keep_file and os.path.isfile(path):
            dst = os.path.join(self.root, "removed", os.path.basename(path))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(path, dst)
        elif os.path.isfile(path):
            os.remove(path)
        gram = self.gram_path(name)
        if keep_file and os.path.isfile(gram):
            dst = os.path.join(self.root, "removed", "grams", os.path.basename(gram))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(gram, dst)
        elif os.path.isfile(gram):
            os.remove(gram)
        del self.reg["patches"][name]
        self._save()
        self._cache.pop(name, None)

    def load(self, name: str) -> dict:
        if name not in self._cache:
            self._cache[name] = P.load(os.path.join(self.root, self.entry(name)["file"]))
        return self._cache[name]

    def deltas(self, name: str) -> Dict[str, torch.Tensor]:
        return P.deltas(self.load(name))

    def gram_path(self, name: str) -> str:
        return os.path.join(self.root, "grams", f"{name}.pt")

    def load_grams(self, name: str) -> dict:
        obj = torch.load(self.gram_path(name), map_location="cpu", weights_only=False)
        if obj.get("format") not in ("patch_library.grams/1", "elytra_dev.grams/1"):
            raise ValueError(f"{self.gram_path(name)}: not a Gram file")
        return obj

    def has_grams(self, name: str) -> bool:
        #True if Gram matrices are stored for the patch as it is now
        return os.path.isfile(self.gram_path(name)) and bool(self.entry(name).get("grams"))

    def save_grams(self, name: str, obj: dict, summary: dict) -> str:
        e = self.entry(name)
        path = self.gram_path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
        e["grams"] = {**summary, "file": f"grams/{name}.pt"}
        self._save()
        return path

    def compose(self, base_state: Dict[str, torch.Tensor], names: Iterable[str],
                weights: Optional[Dict[str, float]] = None) -> Dict[str, torch.Tensor]:
        names = self.closure(names)
        weights = weights or {}
        out = {k: v.clone() for k, v in base_state.items()}
        acc: Dict[str, torch.Tensor] = {}
        for n in names:
            w = float(weights.get(n, 1.0))
            for k, d in self.deltas(n).items():
                acc[k] = acc[k] + w * d if k in acc else w * d
        for k, d in acc.items():
            out[k] = (out[k].float() + d).to(out[k].dtype)
        return out

    def export(self, base_state, names, out_path: str, weights=None, class_mappings: Optional[str] = None) -> str:
        # Write a composed checkpoint usable by every other scripts
        state = self.compose(base_state, names, weights)
        names = self.closure(names)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        torch.save({"model_state_dict": state,
                    "patch_library": {"library": os.path.abspath(self.root), "patches": sorted(names),
                                   "weights": {n: float((weights or {}).get(n, 1.0)) for n in names},
                                   "base_model": self.reg["base_model"]}}, out_path)
        if class_mappings and os.path.isfile(class_mappings):
            shutil.copy2(class_mappings, os.path.join(os.path.dirname(out_path) or ".", "class_mappings.txt"))
        return out_path
