import os
import pandas as pd
import random
import torch
import time
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

if __package__:
    from .ham10000_common import HAM10000_CLASS_MAPPING, encode_labels, apply_label_noise
else:
    from ham10000_common import HAM10000_CLASS_MAPPING, encode_labels, apply_label_noise

# Custom dataset class
class HAM10000Dataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, noise_rate=0.0, seed=42):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.class_mapping = HAM10000_CLASS_MAPPING.copy()
        self.num_classes = len(self.class_mapping)
        
        # 기본 레이블 생성
        self.data["encoded_labels"] = encode_labels(self.data, self.class_mapping)

        if noise_rate > 0:
            self.data["encoded_labels"] = apply_label_noise(
                self.data["encoded_labels"], self.num_classes, noise_rate, seed
            )
            print(f"[Dataset] Applied {noise_rate * 100}% label noise (Seed: {seed})")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.data.iloc[idx, 0] + '.jpg')
        image = Image.open(img_name).convert('RGB') # 명시적 변환 추가
        label = self.data.iloc[idx]['encoded_labels']

        if self.transform:
            image = self.transform(image)

        return image, label

# DataLoader function with dynamic seed
def get_dataloaders(data_dir, batch_size=32, num_workers=4, random_seed=None, noise_rate=0.0):
    # Generate random seed from current time if not provided
    if random_seed is None:
        random_seed = int(time.time()) % (2**32)
    print(f"Using random seed: {random_seed}")  # 확인용 출력

    # Set random seed for reproducibility
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    # Image transformations
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(size=(224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_csv = os.path.join(data_dir, 'ISIC2018_Task3_Training_GroundTruth.csv')
    valid_csv = os.path.join(data_dir, 'ISIC2018_Task3_Validation_GroundTruth.csv')
    test_csv = os.path.join(data_dir, 'ISIC2018_Task3_Test_GroundTruth.csv')
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'valid')
    test_dir = os.path.join(data_dir, 'test')
    
    # Datasets
    # Train에만 노이즈 적용 (Seed는 random_seed와 동일하게 사용하여 일관성 유지)
    train_dataset = HAM10000Dataset(
        csv_file=train_csv, root_dir=train_dir, 
        transform=train_transform, noise_rate=noise_rate, seed=random_seed
    )
    
    # Valid/Test는 언제나 Clean Label로 평가
    valid_dataset = HAM10000Dataset(csv_file=valid_csv, root_dir=valid_dir, transform=test_transform, noise_rate=0.0)
    test_dataset = HAM10000Dataset(csv_file=test_csv, root_dir=test_dir, transform=test_transform, noise_rate=0.0)
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    print("Train dataset size:", len(train_dataset))
    print("Valid dataset size:", len(valid_dataset))
    print("Test dataset size:", len(test_dataset))
    
    return train_loader, valid_loader, test_loader
