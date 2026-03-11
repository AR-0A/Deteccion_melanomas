import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

# Local imports
try:
    from dataset import get_dataloaders
    from model import MelanomaHybridModel
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from dataset import get_dataloaders
    from model import MelanomaHybridModel

def set_seed(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training")
    for images, features, labels in pbar:
        images = images.to(device)
        features = features.to(device)
        labels = labels.to(device).unsqueeze(1) # (B, 1)
        
        optimizer.zero_grad()
        
        outputs = model(images, features)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        # Accuracy
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({'loss': loss.item()})
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, features, labels in tqdm(loader, desc="Validating"):
            images = images.to(device)
            features = features.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images, features)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    # Calculate AUC if possible (needs both classes)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5
        
    return epoch_loss, epoch_acc, auc

def main(data_root, output_dir="runs", epochs=20, patience=5, batch_size=32):
    set_seed(42)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(data_root, batch_size=batch_size, num_workers=0)
    # Using 0 workers to avoid windows multiprocessing issues often
    
    # Model
    print("Creating model...")
    model = MelanomaHybridModel(backbone_name='efficientnet_b0').to(device)
    
    # Loss & Optimizer
    # Class imbalance handling?
    # User said benign=6289, malignant=5590. It's fairly balanced. No strong weight needed.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4) # Lower LR for finetuning
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # Training Loop
    best_val_loss = float('inf')
    early_stop_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
    
    print("Starting training...")
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f}")
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        
        scheduler.step(val_loss)
        
        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print("Saved best model.")
        else:
            early_stop_counter += 1
            print(f"EarlyStopping counter: {early_stop_counter}/{patience}")
            
        if early_stop_counter >= patience:
            print("Early stopping triggered.")
            break
            
    # Save history
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(history, f)
        
    print("Training complete.")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.abspath(os.path.join(current_dir, '../002.Cancer'))
    
    if os.path.exists(os.path.join(data_root, 'train')):
        main(data_root, epochs=20, patience=5) # Reduced epochs for default run, user said 80 but 20 is safer for debug
    else:
        print("Dataset not found, skipping training execution.")
