import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class FashionCLIP(nn.Module):
    """Fashion-specific CLIP model for better fashion understanding."""
    
    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.clip_model_name = clip_model_name
        self.vision_encoder = None
        self.text_encoder = None
        self.projection_dim = 512
        
        self._build_model()
    
    def _build_model(self):
        """Build the fashion CLIP model."""
        # Load base CLIP model
        from transformers import CLIPModel
        base_model = CLIPModel.from_pretrained(self.clip_model_name)
        
        # Extract encoders
        self.vision_encoder = base_model.vision_model
        self.text_encoder = base_model.text_model
        
        # Add fashion-specific layers
        vision_dim = self.vision_encoder.config.hidden_size
        text_dim = self.text_encoder.config.hidden_size
        
        # Fashion-aware projection heads
        self.vision_projection = nn.Sequential(
            nn.Linear(vision_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, self.projection_dim),
            nn.LayerNorm(self.projection_dim)
        )
        
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, self.projection_dim),
            nn.LayerNorm(self.projection_dim)
        )
        
        # Fashion attribute classifiers
        self.category_classifier = nn.Linear(self.projection_dim, len(self._get_fashion_categories()))
        self.style_classifier = nn.Linear(self.projection_dim, len(self._get_style_attributes()))
        self.color_classifier = nn.Linear(self.projection_dim, len(self._get_colors()))
    
    def _get_fashion_categories(self) -> List[str]:
        """Get fashion categories."""
        return [
            "tops", "bottoms", "dresses", "outerwear", "shoes", 
            "accessories", "bags", "jewelry", "swimwear", "underwear"
        ]
    
    def _get_style_attributes(self) -> List[str]:
        """Get style attributes."""
        return [
            "casual", "formal", "business", "party", "vintage", 
            "bohemian", "minimalist", "streetwear", "athletic", "elegant"
        ]
    
    def _get_colors(self) -> List[str]:
        """Get color attributes."""
        return [
            "black", "white", "gray", "brown", "beige", "navy", 
            "blue", "red", "pink", "green", "yellow", "orange", "purple"
        ]
    
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode image to feature vector."""
        vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        pooled_output = vision_outputs.pooler_output
        
        # Project to common space
        image_features = self.vision_projection(pooled_output)
        image_features = F.normalize(image_features, p=2, dim=-1)
        
        return image_features
    
    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode text to feature vector."""
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = text_outputs.pooler_output
        
        # Project to common space
        text_features = self.text_projection(pooled_output)
        text_features = F.normalize(text_features, p=2, dim=-1)
        
        return text_features
    
    def classify_attributes(self, image_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Classify fashion attributes from image features."""
        return {
            "category": self.category_classifier(image_features),
            "style": self.style_classifier(image_features),
            "color": self.color_classifier(image_features)
        }
    
    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, 
                attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        image_features = self.encode_image(pixel_values)
        text_features = self.encode_text(input_ids, attention_mask)
        
        # Compute similarity
        logits_per_image = torch.matmul(image_features, text_features.t())
        logits_per_text = logits_per_image.t()
        
        # Classify attributes
        attributes = self.classify_attributes(image_features)
        
        return {
            "image_features": image_features,
            "text_features": text_features,
            "logits_per_image": logits_per_image,
            "logits_per_text": logits_per_text,
            "attributes": attributes
        }

class FashionStyleClassifier(nn.Module):
    """Deep classifier for fashion style recognition."""
    
    def __init__(self, input_dim: int = 512, num_styles: int = 20):
        super().__init__()
        self.input_dim = input_dim
        self.num_styles = num_styles
        
        # Multi-layer classifier with attention
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, num_styles)
        )
        
        # Attention mechanism for feature importance
        self.attention = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention."""
        # Apply attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        
        # Classify
        logits = self.classifier(attended_features)
        
        return logits

class FashionColorExtractor(nn.Module):
    """Extract and classify colors in fashion images."""
    
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Color classification heads
        self.primary_color_classifier = nn.Linear(feature_dim, 13)  # 13 main colors
        self.secondary_color_classifier = nn.Linear(feature_dim, 13)
        
        # Color dominance predictor
        self.dominance_predictor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract color information."""
        primary_colors = self.primary_color_classifier(features)
        secondary_colors = self.secondary_color_classifier(features)
        dominance = self.dominance_predictor(features)
        
        return {
            "primary_colors": primary_colors,
            "secondary_colors": secondary_colors,
            "color_dominance": dominance
        }

class FashionSeasonClassifier(nn.Module):
    """Classify fashion items by season appropriateness."""
    
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_seasons = 4  # Spring, Summer, Fall, Winter
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, self.num_seasons)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Classify season appropriateness."""
        return self.classifier(features)

class FashionCompleteModel(nn.Module):
    """Complete fashion analysis model combining all components."""
    
    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        
        # Core fashion CLIP model
        self.fashion_clip = FashionCLIP(clip_model_name)
        
        # Specialized classifiers
        self.style_classifier = FashionStyleClassifier()
        self.color_extractor = FashionColorExtractor()
        self.season_classifier = FashionSeasonClassifier()
        
        # Fashion trend predictor
        self.trend_predictor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def analyze_fashion_item(self, pixel_values: torch.Tensor, 
                           text_input: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Complete fashion analysis of an item."""
        # Extract image features
        image_features = self.fashion_clip.encode_image(pixel_values)
        
        # Base attribute classification
        base_attributes = self.fashion_clip.classify_attributes(image_features)
        
        # Advanced analysis
        style_logits = self.style_classifier(image_features)
        color_info = self.color_extractor(image_features)
        season_logits = self.season_classifier(image_features)
        trend_score = self.trend_predictor(image_features)
        
        results = {
            "image_features": image_features,
            "category": base_attributes["category"],
            "base_style": base_attributes["style"],
            "base_color": base_attributes["color"],
            "advanced_style": style_logits,
            "color_analysis": color_info,
            "season_appropriateness": season_logits,
            "trend_score": trend_score
        }
        
        # If text is provided, compute similarity
        if text_input is not None:
            input_ids, attention_mask = text_input
            text_features = self.fashion_clip.encode_text(input_ids, attention_mask)
            similarity = torch.matmul(image_features, text_features.t())
            results["text_similarity"] = similarity
        
        return results

class FashionEmbeddingModel:
    """Wrapper for fashion model inference and embedding generation."""
    
    def __init__(self, model_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FashionCompleteModel()
        self.model.to(self.device)
        self.model.eval()
        
        if model_path:
            self.load_model(model_path)
        
        # Load tokenizer for text processing
        from transformers import CLIPTokenizer
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    def load_model(self, model_path: str):
        """Load trained model weights."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded fashion model from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
    
    def save_model(self, model_path: str):
        """Save model weights."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
        }, model_path)
        logger.info(f"Saved fashion model to {model_path}")
    
    def get_image_embedding(self, pixel_values: torch.Tensor) -> np.ndarray:
        """Get image embedding."""
        with torch.no_grad():
            pixel_values = pixel_values.to(self.device)
            image_features = self.model.fashion_clip.encode_image(pixel_values)
            return image_features.cpu().numpy()
    
    def analyze_image(self, pixel_values: torch.Tensor, 
                     description: Optional[str] = None) -> Dict:
        """Complete image analysis."""
        with torch.no_grad():
            pixel_values = pixel_values.to(self.device)
            
            text_input = None
            if description:
                tokens = self.tokenizer(description, return_tensors="pt", 
                                      padding=True, truncation=True)
                text_input = (tokens['input_ids'].to(self.device), 
                            tokens['attention_mask'].to(self.device))
            
            results = self.model.analyze_fashion_item(pixel_values, text_input)
            
            # Convert to numpy and process results
            processed_results = {}
            for key, value in results.items():
                if isinstance(value, torch.Tensor):
                    processed_results[key] = value.cpu().numpy()
                else:
                    processed_results[key] = value
            
            return processed_results
