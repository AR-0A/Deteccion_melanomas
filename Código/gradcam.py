import torch
import torch.nn.functional as F
import cv2
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple
        self.gradients = grad_output[0]

    def __call__(self, x, features, class_idx=None):
        self.model.eval()
        
        # Forward pass
        logits = self.model(x, features)
        
        if class_idx is None:
            # If binary, usually we want to see what activated the positive class (1)
            # But if probability is low, maybe we want to see why.
            # Here we just look at the output logic.
            # For BCE, there is 1 output node.
            score = logits[:, 0]
        else:
             # Not really applicable for 1 output node unless we care about sign?
             # We just backprop the logit.
             score = logits[:, 0]

        self.model.zero_grad()
        score.backward(retain_graph=True)
        
        # Gradients: (B, C, H, W)
        gradients = self.gradients
        activations = self.activations
        
        # Global Average Pooling of gradients
        # weights = np.mean(gradients, axis=(2, 3))
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weight the activations
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        
        # ReLU
        cam = F.relu(cam)
        
        # Upsample to input size (224x224)
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Normalize
        cam = cam - torch.min(cam)
        cam = cam / (torch.max(cam) + 1e-7)
        
        return cam.detach().cpu().numpy()[0, 0] # Return 2D array

def overlay_heatmap(img_rgb, cam, alpha=0.5):
    """
    Overlays heatmap on image.
    img_rgb: (224, 224, 3) range 0-255
    cam: (224, 224) range 0-1
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    superimposed = heatmap * alpha + img_rgb * (1 - alpha)
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return superimposed
