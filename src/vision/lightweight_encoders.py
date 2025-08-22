"""
Lightweight vision encoders for development and testing.
These encoders use simpler models that don't require large downloads.
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
from typing import Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)

class LightweightCLIPEncoder:
    """Lightweight CLIP-like encoder using pre-trained ResNet."""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self._load_model()
    
    def _load_model(self):
        """Load a lightweight pre-trained ResNet model."""
        try:
            # Use ResNet18 as a lightweight alternative
            self.model = models.resnet18(pretrained=True)
            # Remove the final classification layer to get features
            self.model.fc = nn.Identity()
            self.model.to(self.device)
            self.model.eval()
            logger.info("Loaded lightweight ResNet18 encoder")
        except Exception as e:
            logger.error(f"Error loading lightweight model: {e}")
            # Create a simple random encoder as fallback
            self.model = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(3, 512)
            )
            self.model.to(self.device)
            logger.warning("Using fallback random encoder")
    
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode image to feature vector."""
        try:
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            
            # Transform image
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Get features
            with torch.no_grad():
                features = self.model(image_tensor)
                features = features.cpu().numpy().flatten()
            
            # Normalize features
            features = features / (np.linalg.norm(features) + 1e-8)
            
            return features
            
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            # Return random normalized vector as fallback
            features = np.random.randn(512)
            return features / (np.linalg.norm(features) + 1e-8)
    
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text to feature vector (simplified)."""
        # Simple text encoding based on hash and length
        # This is a placeholder - in real CLIP this would use a text transformer
        import hashlib
        
        text_hash = hashlib.md5(text.encode()).hexdigest()
        # Convert hex to numbers and create a feature vector
        features = np.array([int(text_hash[i:i+2], 16) for i in range(0, 32, 2)])
        features = np.tile(features, 512 // len(features) + 1)[:512]
        features = features.astype(np.float32)
        
        # Add some text-specific features
        features[0] = len(text)  # Text length
        features[1] = text.count(' ')  # Word count
        features[2] = sum(1 for c in text if c.isupper())  # Uppercase count
        
        # Normalize
        features = features / (np.linalg.norm(features) + 1e-8)
        return features


class SimpleFashionAttributeExtractor:
    """Simplified fashion attribute extractor."""
    
    def __init__(self):
        self.categories = ["dress", "top", "bottom", "shoes", "outerwear", "accessories"]
        self.styles = ["casual", "formal", "business", "sporty", "bohemian", "vintage"]
        self.colors = ["red", "blue", "green", "yellow", "black", "white", "brown", "pink", "purple", "orange"]
    
    def extract_all_attributes(self, image: Image.Image) -> Dict[str, Any]:
        """Extract fashion attributes from image using simple heuristics."""
        try:
            # Convert image to numpy array
            img_array = np.array(image)
            
            # Simple color analysis
            avg_color = np.mean(img_array, axis=(0, 1))
            dominant_color = self._get_dominant_color(avg_color)
            
            # Simple shape analysis for category
            height, width = img_array.shape[:2]
            aspect_ratio = height / width
            category = self._guess_category(aspect_ratio, dominant_color)
            
            # Simple style classification based on color brightness
            brightness = np.mean(avg_color)
            style = self._guess_style(brightness, dominant_color)
            
            return {
                "category": {
                    "category": category,
                    "confidence": 0.7
                },
                "style": {
                    "style": style,
                    "confidence": 0.6
                },
                "colors": {
                    "primary_color": dominant_color,
                    "color_palette": [dominant_color],
                    "confidence": 0.8
                }
            }
            
        except Exception as e:
            logger.error(f"Error extracting attributes: {e}")
            return {
                "category": {"category": "unknown", "confidence": 0.1},
                "style": {"style": "casual", "confidence": 0.1},
                "colors": {"primary_color": "unknown", "color_palette": ["unknown"], "confidence": 0.1}
            }
    
    def _get_dominant_color(self, avg_color: np.ndarray) -> str:
        """Get dominant color name from RGB values."""
        r, g, b = avg_color
        
        # Simple color classification
        if r > 200 and g > 200 and b > 200:
            return "white"
        elif r < 50 and g < 50 and b < 50:
            return "black"
        elif r > g and r > b:
            return "red"
        elif g > r and g > b:
            return "green"
        elif b > r and b > g:
            return "blue"
        elif r > 150 and g > 150:
            return "yellow"
        elif r > 100 and g < 100 and b > 100:
            return "purple"
        elif r > 100 and g > 50 and b < 100:
            return "brown"
        else:
            return "unknown"
    
    def _guess_category(self, aspect_ratio: float, color: str) -> str:
        """Guess category based on simple heuristics."""
        if aspect_ratio > 1.5:
            return "dress"
        elif aspect_ratio < 0.8:
            return "top"
        elif aspect_ratio > 1.2:
            return "outerwear"
        elif color == "black" and aspect_ratio > 1.0:
            return "bottom"
        else:
            return np.random.choice(self.categories)
    
    def _guess_style(self, brightness: float, color: str) -> str:
        """Guess style based on simple heuristics."""
        if color in ["black", "white"] and brightness < 100:
            return "formal"
        elif brightness > 150:
            return "casual"
        elif color in ["brown", "blue"]:
            return "business"
        else:
            return np.random.choice(self.styles)


class LightweightMultiModalEncoder:
    """Lightweight multimodal encoder combining image and text features."""
    
    def __init__(self, use_clip=True, use_fashion_model=True):
        self.use_clip = use_clip
        self.use_fashion_model = use_fashion_model
        
        # Initialize lightweight encoders
        if use_clip:
            self.clip_encoder = LightweightCLIPEncoder()
            logger.info("Initialized lightweight CLIP encoder")
        
        if use_fashion_model:
            # Use the same ResNet as fashion encoder
            self.fashion_encoder = LightweightCLIPEncoder()
            logger.info("Initialized lightweight fashion encoder")
    
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode image using available encoders."""
        features_list = []
        
        if self.use_clip and hasattr(self, 'clip_encoder'):
            clip_features = self.clip_encoder.encode_image(image)
            features_list.append(clip_features)
        
        if self.use_fashion_model and hasattr(self, 'fashion_encoder'):
            fashion_features = self.fashion_encoder.encode_image(image)
            features_list.append(fashion_features)
        
        if features_list:
            # Combine features by concatenation
            combined_features = np.concatenate(features_list)
            # Normalize combined features
            combined_features = combined_features / (np.linalg.norm(combined_features) + 1e-8)
            return combined_features
        else:
            # Fallback to random features
            features = np.random.randn(512)
            return features / (np.linalg.norm(features) + 1e-8)
    
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP encoder."""
        if self.use_clip and hasattr(self, 'clip_encoder'):
            return self.clip_encoder.encode_text(text)
        else:
            # Simple fallback text encoding
            features = np.random.randn(512)
            return features / (np.linalg.norm(features) + 1e-8)


# Update the import aliases for compatibility
CLIPEncoder = LightweightCLIPEncoder
MultiModalEncoder = LightweightMultiModalEncoder
FashionAttributeExtractor = SimpleFashionAttributeExtractor
