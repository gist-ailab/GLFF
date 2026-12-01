from copy import copy
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms


HAM10000_CLASS_MAPPING = {
    "MEL": 0,
    "NV": 1,
    "BCC": 2,
    "AKIEC": 3,
    "BKL": 4,
    "DF": 5,
    "VASC": 6,
}


def encode_labels(data, class_mapping):
    return data.iloc[:, 1:].idxmax(axis=1).map(class_mapping)


def apply_label_noise(labels, num_classes, noise_rate, seed):
    rng = np.random.RandomState(seed)
    labels = labels.to_numpy(copy=True)
    sample_count = len(labels)
    noisy_indices = rng.choice(sample_count, int(sample_count * noise_rate), replace=False)
    for index in noisy_indices:
        choices = [label for label in range(num_classes) if label != labels[index]]
        labels[index] = rng.choice(choices)
    return labels


def get_cls_transforms(train=True):
    spatial_transforms = [transforms.Resize((256, 256))]
    if train:
        spatial_transforms.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop((224, 224)),
        ])
    else:
        spatial_transforms.append(transforms.CenterCrop((224, 224)))
    return transforms.Compose([
        *spatial_transforms,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def split_paths(data_dir, split):
    csv_name = f"ISIC2018_Task3_{split}_GroundTruth.csv"
    image_dir = {"Training": "train", "Validation": "valid", "Test": "test"}[split]
    return os.path.join(data_dir, csv_name), os.path.join(data_dir, image_dir)


def set_subset_transforms(subset, **transforms):
    dataset = copy(subset.dataset)
    for name, transform in transforms.items():
        setattr(dataset, name, transform)
    subset.dataset = dataset


def load_image(image_dir, image_id):
    with Image.open(os.path.join(image_dir, image_id + ".jpg")) as image:
        return image.convert("RGB")


def load_mask(mask_dir, image_id, image_size, use_mask):
    if use_mask:
        path = os.path.join(mask_dir, image_id + "_segmentation.png")
        if os.path.exists(path):
            with Image.open(path) as mask:
                return mask.convert("L")
    return Image.new("L", image_size, 0)


def transform_image_and_mask(image, mask, image_transform, mask_transform):
    seed = random.randint(0, 2**32)
    random.seed(seed)
    torch.manual_seed(seed)
    image = image_transform(image)

    random.seed(seed)
    torch.manual_seed(seed)
    mask = mask_transform(mask)
    return image, mask


def make_split_loaders(datasets, batch_size, num_workers, pin_memory=False):
    return tuple(
        DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=index == 0,
        )
        for index, dataset in enumerate(datasets)
    )
