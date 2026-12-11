"""
Script Name : Utils.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    TrafficSignDataset, the model constructors and per-model normalisation.

Usage:
    Imported by the classifier scripts and elytra/models.py.
"""

import os
import torch
from PIL import Image
import csv

from torch.utils.data import Dataset
import torchvision.models as models


class TrafficSignDataset(Dataset):
    # Labels follow class_to_idx
    def __init__(self, root_dir, metadata_file, transform=None, class_to_idx=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.filenames = []
        self.available_classes = set()

        metadata_dir = os.path.dirname(metadata_file)
        pending = []
        with open(metadata_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = row['image_path']
                final_img_path = None
                for cand in (img_path,
                             os.path.join(metadata_dir, img_path),
                             os.path.join(self.root_dir, img_path)):
                    if os.path.exists(cand):
                        final_img_path = cand
                        break
                if final_img_path is None:
                    print(f"Warning: Image file not found: {img_path}")
                    continue
                final_img_path = os.path.normpath(final_img_path)
                label = row['unified_class']
                self.available_classes.add(label)
                pending.append((final_img_path, label))

        if class_to_idx:
            unknown = self.available_classes - set(class_to_idx)
            if unknown:
                raise ValueError(f"{metadata_file}: classes not in class_to_idx: {sorted(unknown)}")
            self.class_to_idx = dict(class_to_idx)
        else:
            self.class_to_idx = {cls: idx for idx, cls in enumerate(sorted(self.available_classes))}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        for p, label in pending:
            self.samples.append((p, self.class_to_idx[label]))
            self.filenames.append(os.path.basename(p))

        print(f"Loaded {len(self.samples)} samples from {metadata_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')  # fail loudly on unreadable files

        if self.transform:
            image = self.transform(image)

        return image, label, self.filenames[idx]


HF_MODELS = ("dinov2_base", "swinv2_base")

def create_dinov2_model(num_classes, pretrained=True):
    from transformers import Dinov2ForImageClassification
    return Dinov2ForImageClassification.from_pretrained(
        'facebook/dinov2-base', num_labels=num_classes, ignore_mismatched_sizes=True)


def create_swinv2_model(num_classes, pretrained=True):
    from transformers import Swinv2ForImageClassification
    return Swinv2ForImageClassification.from_pretrained(
        'microsoft/swinv2-base-patch4-window8-256', num_labels=num_classes, ignore_mismatched_sizes=True)


def create_deit3_model(num_classes, pretrained=True):
    try:
        import timm
    except ImportError as e:
        raise ImportError("deit3_base needs timm: pip install timm") from e
    return timm.create_model('deit3_base_patch16_224.fb_in22k_ft_in1k', pretrained=pretrained,
                             num_classes=num_classes)


def create_resnet50(num_classes, pretrained=True):
    if pretrained:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, num_classes)
    return model


def create_convnext_tiny(num_classes, pretrained=True):
    if pretrained:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    else:
        model = models.convnext_tiny(weights=None)
    num_ftrs = model.classifier[2].in_features
    model.classifier[2] = torch.nn.Linear(num_ftrs, num_classes)
    return model


def create_model(model_type, num_classes, pretrained=True):
    if model_type == 'resnet50':
        return create_resnet50(num_classes, pretrained)
    elif model_type == 'dinov2_base':
        return create_dinov2_model(num_classes, pretrained)
    elif model_type == 'swinv2_base':
        return create_swinv2_model(num_classes, pretrained)
    elif model_type == 'deit3_base':
        return create_deit3_model(num_classes, pretrained)
    elif model_type == 'convnext_tiny':
        return create_convnext_tiny(num_classes, pretrained)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def get_normalization(model_name):
    return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
