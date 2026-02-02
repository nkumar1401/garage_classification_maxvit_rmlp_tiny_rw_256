# COPY THIS ENTIRE SCRIPT INTO A KAGGLE NOTEBOOK CELL
# MAKE SURE TO TURN ON GPU ACCELERATOR IN KAGGLE SETTINGS

import os
import sys
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from PIL import Image
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt

# Install dependencies if missing (Kaggle usually has torch/cv2, but needs timm/albumentations)
import subprocess
try:
    import timm
    import albumentations as A
except ImportError:
    print("Installing timm and albumentations...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "timm", "albumentations"])
    import timm
    import albumentations as A

from albumentations.pytorch import ToTensorV2

# --- CONFIG ---
# UPDATE THIS PATH TO MATCH YOUR KAGGLE DATASET LOCATION
DATA_DIR = "/kaggle/input/dataset/garbage_classification"
NUM_CLASSES = 12
# UPGRADE: 'maxvit_small_tf_224' -> Larger, more powerful than tiny. 
# Best trade-off for Kaggle P100 GPU.
MODEL_NAME = 'maxvit_small_tf_224.in1k' 
BATCH_SIZE = 16 # Decreased slightly for larger model
EPOCHS = 15 # Increased for better convergence
LR = 5e-5 # Lower LR for fine-tuning a larger model
IMG_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using Device: {DEVICE}")

# --- DATASET CLASS ---
class GarbageDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        image = cv2.imread(file_path)
        if image is None:
            image = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label

def get_transforms(mode, img_size):
    if mode == 'train':
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # Aggressive augmentation for "messy garbage"
            A.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.2, rotate_limit=180, p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
            A.HueSaturationValue(p=0.4),
            A.CoarseDropout(max_holes=8, max_height=img_size//10, max_width=img_size//10, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

# --- MODEL ---
def create_model(model_name, num_classes):
    print(f"Loading SOTA Model: {model_name}...")
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    return model

# --- TRAIN LOOPS ---
def train_one_epoch(model, optimizer, scheduler, dataloader, device, epoch, scaler):
    model.train()
    running_loss = 0.0
    preds_all, labels_all = [], []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Train")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        with autocast():
            outputs = model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
        pbar.set_postfix({'loss': loss.item()})

    scheduler.step()
    return running_loss / len(dataloader.dataset), accuracy_score(labels_all, preds_all)

# --- TTA VALIDATION ---
@torch.no_grad()
def validate_tta(model, dataloader, device, epoch):
    """
    Test Time Augmentation (TTA)
    A 'World Class' technique: Predicts on multiple versions of the image (flip, original)
    and averages the results. Increases accuracy significantly on real-world data.
    """
    model.eval()
    running_loss = 0.0
    preds_all, labels_all = [], []
    
    criterion = nn.CrossEntropyLoss()
    
    for images, labels in tqdm(dataloader, desc=f"Epoch {epoch+1} Val (TTA)"):
        images, labels = images.to(device), labels.to(device)
        
        # 1. Original
        with autocast():
            out1 = model(images)
            
            # 2. Horizontal Flip
            out2 = model(torch.flip(images, dims=[3]))
            
            # Average predictions
            outputs = (out1 + out2) / 2.0
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    return running_loss / len(dataloader.dataset), accuracy_score(labels_all, preds_all)

# --- MAIN ---
if __name__ == "__main__":
    # 1. Find Data (Recursive search if user unsure of path)
    if not os.path.exists(DATA_DIR):
        print(f"Path {DATA_DIR} not found. Searching for folders with images...")
        # Simple heuristic to find the dataset root in Kaggle
        found = False
        for root, dirs, files in os.walk('/kaggle/input'):
            if len(dirs) >= 2: # Found folder with subfolders
                # Check if it looks like a dataset
                DATA_DIR = root
                found = True
                print(f"Auto-detected dataset at: {DATA_DIR}")
                break
        if not found:
            print("ERROR: Could not find dataset. Please update DATA_DIR manually.")

    # 2. Prepare Paths
    all_image_paths = []
    all_labels = []
    class_names = sorted(os.listdir(DATA_DIR))
    class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}
    
    print(f"Classes: {class_names}")
    
    for cls_name in class_names:
        cls_dir = os.path.join(DATA_DIR, cls_name)
        if not os.path.isdir(cls_dir): continue
        for img_name in os.listdir(cls_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_image_paths.append(os.path.join(cls_dir, img_name))
                all_labels.append(class_to_idx[cls_name])

    # Shuffle & Split
    rng = np.random.RandomState(42)
    indices = np.arange(len(all_image_paths))
    rng.shuffle(indices)
    paths, labels = np.array(all_image_paths)[indices], np.array(all_labels)[indices]
    
    split = int(0.85 * len(paths)) # More training data
    train_ds = GarbageDataset(paths[:split], labels[:split], get_transforms('train', IMG_SIZE))
    val_ds = GarbageDataset(paths[split:], labels[split:], get_transforms('val', IMG_SIZE))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 3. Train
    model = create_model(MODEL_NAME, NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2) # Added weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5) # Better scheduler
    scaler = GradScaler()

    best_acc = 0.0
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_one_epoch(model, optimizer, scheduler, train_loader, DEVICE, epoch, scaler)
        v_loss, v_acc = validate_tta(model, val_loader, DEVICE, epoch) # Using TTA
        print(f"Epoch {epoch+1}: Train Loss {t_loss:.4f} Acc {t_acc:.4f} | Val Loss {v_loss:.4f} Acc {v_acc:.4f}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), "best_model_sota.pth")
            print("Saved Best SOTA Model!")
