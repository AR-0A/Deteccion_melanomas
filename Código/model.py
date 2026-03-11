import torch
import torch.nn as nn
from torchvision import models

class MelanomaHybridModel(nn.Module):
    def __init__(self, num_handcrafted_features=17, num_classes=1, backbone_name='efficientnet_b0', pretrained=True):
        """
        Hybrid model using EfficientNet backbone + handcrafted features.
        """
        super(MelanomaHybridModel, self).__init__()
        
        # 1. Backbone
        if backbone_name == 'efficientnet_b0':
            # Weights enum or True (deprecated but works)
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            # EfficientNet B0 classifier[1] is the linear layer: (1280 -> 1000)
            # Feature dimension before classifier is 1280
            self.cnn_feature_dim = 1280
        elif backbone_name == 'mobilenet_v3_small':
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_small(weights=weights)
            # MobileNetV3 Small classifier[3] is linear (576 -> 1000)
            self.cnn_feature_dim = 576
        else:
            raise ValueError(f"Backbone {backbone_name} not supported yet.")
            
        # Remove the original classifier
        # We want the output of the global average pooling.
        # In torchvision efficientnet: 
        # forward() -> features() -> avgpool() -> flatten() -> classifier()
        # We can just replace the classifier with Identity or slice the model.
        # But specifically, efficientnet implementation in torchvision returns the logits from 'classifier'
        
        # Let's replace the classifier with Identity to get the 1280 vector
        self.backbone.classifier = nn.Identity()
        
        # 2. Handcrafted Feature MLP
        # Small MLP to process the 17 features before concatenation (optional, but good to balance norms)
        self.meta_mlp = nn.Sequential(
            nn.Linear(num_handcrafted_features, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32)
        )
        
        # 3. Combined Head
        # Concatenate: CNN (1280) + Meta (32) = 1312
        combined_dim = self.cnn_feature_dim + 32
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes) # Logits (1 for binary BCE)
        )

    def forward(self, images, handcrafted_features):
        """
        images: (B, 3, 224, 224)
        handcrafted_features: (B, 17)
        """
        # CNN Features
        cnn_feats = self.backbone(images) # (B, 1280)
        
        # Meta Features
        meta_feats = self.meta_mlp(handcrafted_features) # (B, 32)
        
        # Concatenate
        combined = torch.cat((cnn_feats, meta_feats), dim=1) # (B, 1312)
        
        # Classify
        logits = self.classifier(combined) # (B, 1)
        
        return logits
    
    def get_cam_layer(self):
        """
        Returns the target layer for Grad-CAM.
        For EfficientNet, it's usually the last convolutional layer.
        In torchvision: backbone.features[-1]
        """
        return self.backbone.features[-1]

if __name__ == "__main__":
    # Test
    model = MelanomaHybridModel()
    print("Model created.")
    
    dummy_img = torch.randn(2, 3, 224, 224)
    dummy_feats = torch.randn(2, 17)
    
    out = model(dummy_img, dummy_feats)
    print("Output shape:", out.shape) # Should be (2, 1)
