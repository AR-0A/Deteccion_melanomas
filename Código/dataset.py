import os
import cv2
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from PIL import Image

# Local import
try:
    from features import extract_features
except ImportError:
    # Fallback for when running directly in a different context
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from features import extract_features

class MelanomaDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None, extract_handcrafted=True):
        """
        Args:
            file_paths (list): List of image file paths.
            labels (list): List of integer labels (0: Benign, 1: Malignant).
            transform (callable, optional): Optional transform to be applied on a sample.
            extract_handcrafted (bool): Whether to extract handcrafted features.
        """
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.extract_handcrafted = extract_handcrafted

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        label = self.labels[idx]
        
        # Load Image
        # We need OpenCV for features, PIL for Torch transforms
        # Let's load with OpenCV for consistency with features.py, then convert to PIL for transforms
        img_cv = cv2.imread(img_path)
        if img_cv is None:
            # Handle corrupt images (though user said "sin corruptos")
            # Return a zero tensor or raise error?
            # Let's generate a dummy black image to avoid crashing
            img_cv = np.zeros((224, 224, 3), dtype=np.uint8)
        
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        
        # Extract Handcrafted Features (using the original un-augmented image or lightly processed)
        features = np.zeros(17, dtype=np.float32)
        if self.extract_handcrafted:
            try:
                # We use the RGB image for feature extraction
                # Feature extraction includes its own preprocessing (hair removal)
                features = extract_features(img_rgb)
            except Exception as e:
                print(f"Error extracting features for {img_path}: {e}")
                pass # Return zeros
        
        # Convert to PIL for Torchvision transforms
        img_pil = Image.fromarray(img_rgb)
        
        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            # Default transform if None
            img_tensor = transforms.ToTensor()(img_pil)
            
        return img_tensor, torch.from_numpy(features), torch.tensor(label, dtype=torch.float32)

def get_dataloaders(data_root, batch_size=32, num_workers=0):
    """
    Creates dataloaders for train, val, test.
    data_root: Path containing 'train' and 'test' folders.
    """
    train_dir = os.path.join(data_root, 'train')
    test_dir = os.path.join(data_root, 'test')
    
    # Classes
    # 0: Benign, 1: Malignant
    classes = ['Benign', 'Malignant']
    
    # Collect Train Paths
    train_paths = []
    train_labels = []
    
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(train_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        files = glob.glob(os.path.join(class_dir, '*.jpg'))
        train_paths.extend(files)
        train_labels.extend([label_idx] * len(files))
        
    # Split Train -> Train/Val (80/20)
    # Stratify to keep balance
    X_train, X_val, y_train, y_val = train_test_split(
        train_paths, train_labels, test_size=0.2, stratify=train_labels, random_state=42
    )
    
    # Collect Test Paths
    test_paths = []
    test_labels = []
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(test_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        files = glob.glob(os.path.join(class_dir, '*.jpg'))
        test_paths.extend(files)
        test_labels.extend([label_idx] * len(files))

    # Transforms
    # "Include data augmentation... compatible with dermatoscopy"
    # Resizing is already done (224x224), but we can ensure it.
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15), # Mild rotation because orientation doesn't matter much
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        # Normalize? EfficientNet expects ImageNet stats usually? 
        # But user asked for rescale 1/255 (which ToTensor does).
        # We can add normalization if using pretrained weights.
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_ds = MelanomaDataset(X_train, y_train, transform=train_transform)
    val_ds = MelanomaDataset(X_val, y_val, transform=val_test_transform)
    test_ds = MelanomaDataset(test_paths, test_labels, transform=val_test_transform)
    
    # Dataloaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test logic
    # Look for dataset in ../002.Cancer relative to this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.abspath(os.path.join(current_dir, '../002.Cancer'))
    
    if os.path.exists(data_root):
        print(f"Dataset found at {data_root}")
        train_l, val_l, test_l = get_dataloaders(data_root, batch_size=4)
        print(f"Train batches: {len(train_l)}")
        print(f"Val batches: {len(val_l)}")
        
        # Fetch one batch
        imgs, feats, lbls = next(iter(train_l))
        print(f"Batch shapes - Img: {imgs.shape}, Feats: {feats.shape}, Labels: {lbls.shape}")
    else:
        print(f"Dataset NOT found at {data_root}")
