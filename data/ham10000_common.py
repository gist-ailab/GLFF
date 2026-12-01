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


def _spatial_transforms(train, img_size, crop_size, rotation):
    spatial = [transforms.Resize((img_size, img_size))]
    if train:
        spatial.append(transforms.RandomHorizontalFlip(p=0.5))
        if rotation:
            spatial.append(transforms.RandomRotation(degrees=rotation))
        spatial.append(transforms.RandomCrop((crop_size, crop_size)))
    else:
        spatial.append(transforms.CenterCrop((crop_size, crop_size)))
    return spatial


def get_cls_transforms(train=True, img_size=256, crop_size=224, rotation=0):
    return transforms.Compose([
        *_spatial_transforms(train, img_size, crop_size, rotation),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_paired_transforms(train=True, img_size=256, crop_size=224, rotation=0):
    image_transform = get_cls_transforms(train, img_size, crop_size, rotation)
    mask_transform = transforms.Compose([
        *_spatial_transforms(train, img_size, crop_size, rotation),
        transforms.ToTensor(),
    ])
    return image_transform, mask_transform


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
