import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # API Keys
    anthropic_api_key: str = ""
    huggingface_token: Optional[str] = None
    
    # Database settings
    chroma_persist_directory: str = "./data/chroma_db"
    faiss_index_path: str = "./data/faiss_index"
    
    # Model settings
    clip_model_name: str = "openai/clip-vit-base-patch32"
    fashion_model_path: str = "./models/fashion_model"
    
    # API settings
    api_host: str = "localhost"
    api_port: int = 8000
    debug: bool = True
    
    # Vector store settings
    vector_dimension: int = 512
    top_k: int = 10
    
    # Fashion categories
    fashion_categories: list = [
        "tops", "bottoms", "dresses", "outerwear", "shoes", 
        "accessories", "bags", "jewelry", "swimwear", "underwear"
    ]
    
    # Style attributes
    style_attributes: list = [
        "casual", "formal", "business", "party", "vintage", 
        "bohemian", "minimalist", "streetwear", "athletic", "elegant"
    ]
    
    # Colors
    colors: list = [
        "black", "white", "gray", "brown", "beige", "navy", 
        "blue", "red", "pink", "green", "yellow", "orange", "purple"
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()
