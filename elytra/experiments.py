"""
Script Name : experiments.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Classes and shares for patch_library experiments

Usage:
    Imported by the patch_library scripts.
"""

from dataclasses import dataclass, field
from typing import Dict

import torch

from . import data as D
from . import models as M


@dataclass
class Setup:
    args: object
    model_path: str
    device: torch.device = None
    c2i: Dict[str, int] = None
    base_state: Dict[str, torch.Tensor] = None
    _clean_test: object = field(default=None, repr=False)

    def __post_init__(self):
        self.device = self.device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from .engine import set_amp
        if set_amp(getattr(self.args, "amp", False)):
            print("  mixed precision (bfloat16) for training steps; evaluation in full precision")
        self.c2i = D.load_class_mapping(self.model_path)
        self.base_state = M.load_state(self.model_path)

    @property
    def num_classes(self):
        return len(self.c2i)

    def fresh_model(self, state=None):
        return M.load_model(state or self.base_state, self.args.model_type, self.num_classes, self.device)

    def clean_test(self):
        if self._clean_test is None:
            a = self.args
            ds = D.clean_dataset(a.data_root, "test", self.c2i, a.model_type, a.source)
            self._clean_test = D.make_loader(ds, a.batch_size, False, 0, a.num_workers)
        return self._clean_test
