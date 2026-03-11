import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tqdm import tqdm
import json
import cv2

# Local imports
try:
    from dataset import get_dataloaders
    from model import MelanomaHybridModel
    from gradcam import GradCAM, overlay_heatmap
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from dataset import get_dataloaders
    from model import MelanomaHybridModel
    from gradcam import GradCAM, overlay_heatmap

def evaluate_model(model_path, data_root, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Data
    _, _, test_loader = get_dataloaders(data_root, batch_size=32)
    
    # Load Model
    model = MelanomaHybridModel(backbone_name='efficientnet_b0')
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Evaluating...")
    with torch.no_grad():
        for images, features, labels in tqdm(test_loader):
            images = images.to(device)
            features = features.to(device)
            
            logits = model(images, features)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy().astype(int))
            
    # Metrics
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant'], output_dict=True)
    
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp+fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn+fp) > 0 else 0
    
    print(f"Confusion Matrix:\n{cm}")
    print(f"Sensitivity (Recall Malignant): {sensitivity:.4f}")
    print(f"Specificity (Recall Benign): {specificity:.4f}")
    
    # Save Metrics
    metrics = {
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "sensitivity": sensitivity,
        "specificity": specificity
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    # ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    metrics['auc'] = roc_auc
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, "roc_curve.png"))
    plt.show() # Show plot
    plt.close()
    
    # Confusion Matrix Plot
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.show() # Show plot
    plt.close()

    # Probability Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(all_probs, bins=20, kde=True)
    plt.title('Predicted Probability Distribution')
    plt.xlabel('Probability of Malignancy')
    plt.ylabel('Count')
    plt.axvline(0.5, color='r', linestyle='--', label='Threshold 0.5')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "prob_distribution.png"))
    plt.show()
    plt.close()
    
    # Generate Grad-CAM for a few examples
    # (First batch to save time)
    print("Generating Grad-CAM for examples...")
    grad_cam = GradCAM(model, model.get_cam_layer())
    
    # Get a batch
    images, features, labels = next(iter(test_loader))
    images = images.to(device)
    features = features.to(device)
    
    # Limit to 5 images
    for i in range(min(5, len(images))):
        img_tensor = images[i:i+1] # (1, 3, 224, 224)
        feat_tensor = features[i:i+1]
        label = labels[i].item()
        
        cam = grad_cam(img_tensor, feat_tensor)
        
        # Original Image for display
        # Un-normalize?
        # Our transform was: Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        inv_mean = np.array([-0.485/0.229, -0.456/0.224, -0.406/0.225])
        inv_std = np.array([1/0.229, 1/0.224, 1/0.225])
        
        img_np = img_tensor.cpu().numpy()[0].transpose(1, 2, 0)
        img_np = (img_np * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
        img_np = np.clip(img_np, 0, 1) * 255
        img_np = img_np.astype(np.uint8)
        
        heatmap_img = overlay_heatmap(img_np, cam)
        
        # Save
        cls_name = "Malignant" if label == 1 else "Benign"
        cv2.imwrite(os.path.join(output_dir, f"example_{i}_{cls_name}.jpg"), cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))

def plot_training_history(history_path="runs/history.json"):
    if not os.path.exists(history_path):
        print("History file not found.")
        return
        
    with open(history_path, 'r') as f:
        history = json.load(f)
        
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.abspath(os.path.join(current_dir, '../002.Cancer'))
    model_path = os.path.join(current_dir, "runs", "best_model.pth")
    history_path = os.path.join(current_dir, "runs", "history.json")
    
    # Plot history first if available
    if os.path.exists(history_path):
        print("Plotting training history...")
        plot_training_history(history_path)
    
    if os.path.exists(model_path) and os.path.exists(data_root):
        evaluate_model(model_path, data_root)
    else:
        print("Model or dataset not found. Run training first.")
