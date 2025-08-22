import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer
import timm
from PIL import Image
import numpy as np
from typing import Union, List, Optional
import logging

from ..config import settings

logger = logging.getLogger(__name__)

class CLIPEncoder:
    """CLIP-based image and text encoder for fashion items."""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.clip_model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self._load_model()
    
    def _load_model(self):
        """Load CLIP model and processor."""
        try:
            self.model = CLIPModel.from_pretrained(self.model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Loaded CLIP model: {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading CLIP model: {e}")
            logger.info("Falling back to lightweight encoder...")
            # Import and use lightweight encoder as fallback
            from .lightweight_encoders import LightweightCLIPEncoder
            self._lightweight_encoder = LightweightCLIPEncoder()
            self.model = None
            self.processor = None
    
    def encode_image(self, image: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """Encode image to feature vector."""
        try:
            # Use lightweight encoder if main model failed to load
            if self.model is None and hasattr(self, '_lightweight_encoder'):
                return self._lightweight_encoder.encode_image(image)
            
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image).convert("RGB")
            
            inputs = self.processor(images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            return image_features.cpu().numpy().flatten()
        
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            # Fallback to lightweight encoder
            if hasattr(self, '_lightweight_encoder'):
                return self._lightweight_encoder.encode_image(image)
            else:
                # Last resort: return random normalized vector
                features = np.random.randn(512)
                return features / (np.linalg.norm(features) + 1e-8)
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """Encode text to feature vector."""
        try:
            # Use lightweight encoder if main model failed to load
            if self.model is None and hasattr(self, '_lightweight_encoder'):
                if isinstance(text, list):
                    text = text[0]  # Take first text for simplicity
                return self._lightweight_encoder.encode_text(text)
            
            if isinstance(text, str):
                text = [text]
            
            inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            
            return text_features.cpu().numpy()
        
        except Exception as e:
            logger.error(f"Error encoding text: {e}")
            # Fallback to lightweight encoder
            if hasattr(self, '_lightweight_encoder'):
                if isinstance(text, list):
                    text = text[0]  # Take first text for simplicity
                return self._lightweight_encoder.encode_text(text)
            else:
                # Last resort: return random normalized vector
                features = np.random.randn(512)
                return features / (np.linalg.norm(features) + 1e-8)

class FashionVisualEncoder:
    """Specialized visual encoder for fashion items using fashion-specific models."""
    
    def __init__(self, model_name: str = "resnet50"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load fashion-specific model."""
        try:
            # Load a pre-trained model and adapt for fashion
            self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Loaded fashion visual encoder: {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading fashion model: {e}")
            raise
    
    def encode_image(self, image: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """Encode image using fashion-specific features."""
        try:
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image).convert("RGB")
            
            # Resize and normalize
            image = image.resize((224, 224))
            image_array = np.array(image) / 255.0
            image_tensor = torch.FloatTensor(image_array).permute(2, 0, 1).unsqueeze(0)
            image_tensor = image_tensor.to(self.device)
            
            with torch.no_grad():
                features = self.model(image_tensor)
                features = features / features.norm(p=2, dim=-1, keepdim=True)
            
            return features.cpu().numpy().flatten()
        
        except Exception as e:
            logger.error(f"Error encoding image with fashion model: {e}")
            raise

class MultiModalEncoder:
    """Combined encoder that fuses CLIP and fashion-specific features."""
    
    def __init__(self, use_clip: bool = True, use_fashion_model: bool = True):
        self.use_clip = use_clip
        self.use_fashion_model = use_fashion_model
        
        try:
            if self.use_clip:
                self.clip_encoder = CLIPEncoder()
        except Exception as e:
            logger.error(f"Failed to initialize CLIP encoder: {e}")
            self.use_clip = False
        
        try:
            if self.use_fashion_model:
                self.fashion_encoder = FashionVisualEncoder()
        except Exception as e:
            logger.error(f"Failed to initialize fashion encoder: {e}")
            self.use_fashion_model = False
        
        # Fallback to lightweight encoder if both fail
        if not self.use_clip and not self.use_fashion_model:
            logger.warning("All encoders failed, using lightweight fallback")
            from .lightweight_encoders import LightweightMultiModalEncoder
            self._lightweight_encoder = LightweightMultiModalEncoder()
            self._use_lightweight = True
        else:
            self._use_lightweight = False
        
        # Fusion network
        self.fusion_dim = 512
        if not self._use_lightweight:
            self._setup_fusion()
    
    def _setup_fusion(self):
        """Setup feature fusion network."""
        input_dims = []
        
        if self.use_clip:
            input_dims.append(512)  # CLIP dimension
        if self.use_fashion_model:
            input_dims.append(2048)  # ResNet50 dimension
        
        total_dim = sum(input_dims)
        
        self.fusion_network = nn.Sequential(
            nn.Linear(total_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim)
        )
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fusion_network.to(self.device)
    
    def encode_image(self, image: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """Encode image using multimodal features."""
        # Use lightweight encoder if main encoders failed
        if self._use_lightweight:
            return self._lightweight_encoder.encode_image(image)
        
        features = []
        
        if self.use_clip:
            try:
                clip_features = self.clip_encoder.encode_image(image)
                features.append(clip_features)
            except Exception as e:
                logger.error(f"Error with CLIP encoding: {e}")
        
        if self.use_fashion_model:
            try:
                fashion_features = self.fashion_encoder.encode_image(image)
                features.append(fashion_features)
            except Exception as e:
                logger.error(f"Error with fashion encoding: {e}")
        
        if not features:
            # Fallback to lightweight encoder
            logger.warning("All encoders failed, falling back to lightweight encoder")
            from .lightweight_encoders import LightweightMultiModalEncoder
            fallback = LightweightMultiModalEncoder()
            return fallback.encode_image(image)
        
        # Concatenate features
        combined_features = np.concatenate(features)
        
        # Apply fusion network
        try:
            with torch.no_grad():
                features_tensor = torch.FloatTensor(combined_features).unsqueeze(0).to(self.device)
                fused_features = self.fusion_network(features_tensor)
                fused_features = fused_features / fused_features.norm(p=2, dim=-1, keepdim=True)
            
            return fused_features.cpu().numpy().flatten()
        except Exception as e:
            logger.error(f"Error in fusion network: {e}")
            # Return normalized concatenated features
            return combined_features / (np.linalg.norm(combined_features) + 1e-8)
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """Encode text using CLIP (if available)."""
        if self.use_clip:
            return self.clip_encoder.encode_text(text)
        else:
            raise ValueError("Text encoding requires CLIP to be enabled")

class FashionAttributeExtractor:
    """Extract fashion-specific attributes from images."""
    
    def __init__(self):
        self.categories = settings.fashion_categories
        self.style_attributes = settings.style_attributes
        self.colors = settings.colors
        
        try:
            self.clip_encoder = CLIPEncoder()
        except Exception as e:
            logger.error(f"Failed to initialize CLIP encoder for attributes: {e}")
            # Use lightweight encoder as fallback
            from .lightweight_encoders import SimpleFashionAttributeExtractor
            self._fallback_extractor = SimpleFashionAttributeExtractor()
            self.clip_encoder = None
    
    def extract_category(self, image: Union[str, Image.Image, np.ndarray]) -> dict:
        """Extract fashion category from image."""
        try:
            image_features = self.clip_encoder.encode_image(image)
            
            # Create category prompts
            category_prompts = [f"a {category}" for category in self.categories]
            text_features = self.clip_encoder.encode_text(category_prompts)
            
            # Calculate similarities
            similarities = np.dot(text_features, image_features)
            best_category_idx = np.argmax(similarities)
            
            return {
                "category": self.categories[best_category_idx],
                "confidence": float(similarities[best_category_idx]),
                "all_scores": {cat: float(score) for cat, score in zip(self.categories, similarities)}
            }
        
        except Exception as e:
            logger.error(f"Error extracting category: {e}")
            return {"category": "unknown", "confidence": 0.0, "all_scores": {}}
    
    def extract_style(self, image: Union[str, Image.Image, np.ndarray]) -> dict:
        """Extract style attributes from image."""
        try:
            image_features = self.clip_encoder.encode_image(image)
            
            # Create style prompts
            style_prompts = [f"{style} style clothing" for style in self.style_attributes]
            text_features = self.clip_encoder.encode_text(style_prompts)
            
            # Calculate similarities
            similarities = np.dot(text_features, image_features)
            best_style_idx = np.argmax(similarities)
            
            return {
                "style": self.style_attributes[best_style_idx],
                "confidence": float(similarities[best_style_idx]),
                "all_scores": {style: float(score) for style, score in zip(self.style_attributes, similarities)}
            }
        
        except Exception as e:
            logger.error(f"Error extracting style: {e}")
            return {"style": "unknown", "confidence": 0.0, "all_scores": {}}
    
    def extract_colors(self, image: Union[str, Image.Image, np.ndarray]) -> dict:
        """Extract dominant colors from image."""
        try:
            image_features = self.clip_encoder.encode_image(image)
            
            # Create color prompts
            color_prompts = [f"{color} colored clothing" for color in self.colors]
            text_features = self.clip_encoder.encode_text(color_prompts)
            
            # Calculate similarities
            similarities = np.dot(text_features, image_features)
            
            # Get top 3 colors
            top_indices = np.argsort(similarities)[-3:][::-1]
            
            return {
                "primary_color": self.colors[top_indices[0]],
                "secondary_colors": [self.colors[idx] for idx in top_indices[1:]],
                "all_scores": {color: float(score) for color, score in zip(self.colors, similarities)}
            }
        
        except Exception as e:
            logger.error(f"Error extracting colors: {e}")
            return {"primary_color": "unknown", "secondary_colors": [], "all_scores": {}}
    
    def extract_all_attributes(self, image: Union[str, Image.Image, np.ndarray]) -> dict:
        """Extract all fashion attributes from image."""
        # Use fallback extractor if CLIP encoder failed
        if self.clip_encoder is None and hasattr(self, '_fallback_extractor'):
            return self._fallback_extractor.extract_all_attributes(image)
        
        try:
            return {
                "category": self.extract_category(image),
                "style": self.extract_style(image),
                "colors": self.extract_colors(image)
            }
        except Exception as e:
            logger.error(f"Error extracting attributes: {e}")
            # Fallback to simple extractor
            if hasattr(self, '_fallback_extractor'):
                return self._fallback_extractor.extract_all_attributes(image)
            else:
                # Return default attributes
                return {
                    "category": {"category": "unknown", "confidence": 0.1},
                    "style": {"style": "casual", "confidence": 0.1},
                    "colors": {"primary_color": "unknown", "color_palette": ["unknown"], "confidence": 0.1}
                }
