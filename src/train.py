import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
import numpy as np
import os
import glob
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

# Relative imports assuming this script is run from project root or as module
from src.dataset import GarbageDataset, get_transforms
from src.model import create_model

def train_one_epoch(model, optimizer, scheduler, dataloader, device, epoch, scaler):
    model.train()
    running_loss = 0.0
    preds_all = []
    labels_all = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Train")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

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
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(labels_all, preds_all)
    
    return epoch_loss, epoch_acc

@torch.no_grad()
def validate(model, dataloader, device, epoch):
    model.eval()
    running_loss = 0.0
    preds_all = []
    labels_all = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Val")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        with autocast():
            outputs = model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(labels_all, preds_all)
    epoch_f1 = f1_score(labels_all, preds_all, average='macro')
    
    return epoch_loss, epoch_acc, epoch_f1

def main():
    # --- CONFIG ---
    DATA_DIR = r"G:\PythonPractice\python practice.py\guvi\music rnn\garbage_classification" # User needs to fill this
    NUM_CLASSES = 12
    MODEL_NAME = 'maxvit_rmlp_tiny_rw_256'
    BATCH_SIZE = 16
    EPOCHS = 10
    LR = 1e-4
    IMG_SIZE = 256
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # --- DATA PREPARATION ---
    # This is a placeholder that assumes folder structure: DATA_DIR/class_name/image.jpg
    if DATA_DIR == "PATH_TO_YOUR_DATASET":
        print("Please set the DATA_DIR variable in src/train.py")
        return

    all_image_paths = []
    all_labels = []
    class_names = sorted(os.listdir(DATA_DIR))
    class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}
    
    print(f"Classes found: {class_names}")
    
    for cls_name in class_names:
        cls_dir = os.path.join(DATA_DIR, cls_name)
        if not os.path.isdir(cls_dir): continue
        for img_name in os.listdir(cls_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_image_paths.append(os.path.join(cls_dir, img_name))
                all_labels.append(class_to_idx[cls_name])
                
    # Quick Shuffle
    rng = np.random.RandomState(42)
    indices = np.arange(len(all_image_paths))
    rng.shuffle(indices)
    all_image_paths = np.array(all_image_paths)[indices]
    all_labels = np.array(all_labels)[indices]

    # Simple split (80/20)
    split_idx = int(0.8 * len(all_image_paths))
    train_paths, val_paths = all_image_paths[:split_idx], all_image_paths[split_idx:]
    train_labels, val_labels = all_labels[:split_idx], all_labels[split_idx:]
    
    # --- DATASETS & LOADERS ---
    train_dataset = GarbageDataset(
        train_paths, train_labels, 
        transform=get_transforms({'mode': 'train', 'img_size': IMG_SIZE})
    )
    val_dataset = GarbageDataset(
        val_paths, val_labels,
        transform=get_transforms({'mode': 'val', 'img_size': IMG_SIZE})
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    # --- MODEL & TRAINING ---
    model = create_model(MODEL_NAME, NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, optimizer, scheduler, train_loader, DEVICE, epoch, scaler)
        val_loss, val_acc, val_f1 = validate(model, val_loader, DEVICE, epoch)
        
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved Best Model!")

if __name__ == "__main__":
    main()
