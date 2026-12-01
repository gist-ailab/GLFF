import pandas as pd
import random
import torch
from torch.utils.data import Dataset, random_split

if __package__:
    from . import ham10000_common as ham10000
else:
    import ham10000_common as ham10000


get_cls_transforms = ham10000.get_cls_transforms


# -------------------------
# Dataset
# -------------------------
class HAM10000ClsDataset(Dataset):
    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None
    ):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

        self.class_mapping = ham10000.HAM10000_CLASS_MAPPING.copy()

        self.data["encoded_labels"] = ham10000.encode_labels(self.data, self.class_mapping)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = ham10000.load_image(self.image_dir, row.iloc[0])
        label = row["encoded_labels"]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# -------------------------
# Dataloader (train / test only)
# -------------------------
def get_cls_dataloaders_train_only(
    data_dir,
    batch_size=32,
    num_workers=4,
    split_ratio=0.9,
    random_seed=42
):
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    # paths
    train_csv, image_dir = ham10000.split_paths(data_dir, "Training")

    train_tf = ham10000.get_cls_transforms(train=True)
    val_tf   = ham10000.get_cls_transforms(train=False)

    # full dataset
    full_dataset = HAM10000ClsDataset(
        csv_file=train_csv,
        image_dir=image_dir,
        transform=None  # split 후 주입
    )

    total_len = len(full_dataset)
    train_len = int(total_len * split_ratio)
    val_len   = total_len - train_len

    train_set, val_set = random_split(
        full_dataset,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(random_seed)
    )

    ham10000.set_subset_transforms(train_set, transform=train_tf)
    ham10000.set_subset_transforms(val_set, transform=val_tf)

    train_loader, val_loader = ham10000.make_split_loaders(
        (train_set, val_set), batch_size, num_workers, pin_memory=True
    )

    print(f"CLS Train samples: {len(train_set)}")
    print(f"CLS Val   samples: {len(val_set)}")

    return train_loader, val_loader

# -------------------------
# Debug
# -------------------------
if __name__ == "__main__":
    data_dir = "/path/to/ham10000"

    train_loader, test_loader = get_cls_dataloaders_train_only(
        data_dir=data_dir,
        batch_size=16,
        num_workers=4,
        random_seed=42
    )

    images, labels = next(iter(train_loader))
    print(images.shape)  # [B, 3, 224, 224]
    print(labels.shape)  # [B]
