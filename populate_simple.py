"""
Simple script to populate the vector store with sample fashion items.
This bypasses the complex vision models and directly adds items to the database.
"""

import os
import numpy as np
from PIL import Image
import logging

from src.vector_store.chroma_store import ChromaFashionStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_image(color, size=(224, 224)):
    """Create a simple colored image as a placeholder."""
    img = Image.new('RGB', size, color=color)
    return img

def populate_simple_items():
    """Populate the vector store with simple sample items."""
    
    # Initialize just the vector store
    logger.info("Initializing ChromaDB vector store...")
    vector_store = ChromaFashionStore()
    
    # Sample fashion items with simple data
    sample_items = [
        {
            "item_id": "dress_001",
            "category": "dress",
            "style": "casual",
            "color": "blue",
            "brand": "Sample Brand",
            "description": "Blue casual summer dress",
            "rgb_color": (70, 130, 180)  # Steel blue
        },
        {
            "item_id": "dress_002", 
            "category": "dress",
            "style": "formal",
            "color": "black",
            "brand": "Elegant Fashion",
            "description": "Black formal evening dress",
            "rgb_color": (25, 25, 25)  # Dark black
        },
        {
            "item_id": "shirt_001",
            "category": "top",
            "style": "business",
            "color": "white",
            "brand": "Professional Wear",
            "description": "White business shirt",
            "rgb_color": (255, 255, 255)  # White
        },
        {
            "item_id": "shirt_002",
            "category": "top", 
            "style": "casual",
            "color": "red",
            "brand": "Casual Co",
            "description": "Red casual t-shirt",
            "rgb_color": (220, 20, 60)  # Crimson
        },
        {
            "item_id": "pants_001",
            "category": "bottom",
            "style": "business",
            "color": "navy",
            "brand": "Business Attire",
            "description": "Navy business trousers",
            "rgb_color": (25, 25, 112)  # Midnight blue
        },
        {
            "item_id": "pants_002",
            "category": "bottom",
            "style": "casual",
            "color": "blue",
            "brand": "Denim Co",
            "description": "Blue casual jeans",
            "rgb_color": (70, 130, 180)  # Steel blue
        },
        {
            "item_id": "jacket_001",
            "category": "outerwear",
            "style": "formal",
            "color": "black",
            "brand": "Formal Wear",
            "description": "Black formal blazer",
            "rgb_color": (25, 25, 25)  # Black
        },
        {
            "item_id": "jacket_002",
            "category": "outerwear",
            "style": "casual",
            "color": "brown",
            "brand": "Outdoor Gear",
            "description": "Brown casual jacket",
            "rgb_color": (139, 69, 19)  # Saddle brown
        },
        {
            "item_id": "shoes_001",
            "category": "shoes",
            "style": "formal",
            "color": "black",
            "brand": "Shoe Masters",
            "description": "Black formal shoes",
            "rgb_color": (25, 25, 25)  # Black
        },
        {
            "item_id": "shoes_002",
            "category": "shoes", 
            "style": "casual",
            "color": "white",
            "brand": "Sneaker Pro",
            "description": "White casual sneakers",
            "rgb_color": (255, 255, 255)  # White
        }
    ]
    
    # Create data directory if it doesn't exist
    data_dir = "data/sample_images"
    os.makedirs(data_dir, exist_ok=True)
    
    logger.info(f"Adding {len(sample_items)} sample items to the vector store...")
    
    for item in sample_items:
        try:
            # Create a sample image
            img = create_sample_image(item["rgb_color"])
            
            # Save the image
            image_path = os.path.join(data_dir, f"{item['item_id']}.jpg")
            img.save(image_path)
            
            # Create a simple random embedding (512 dimensions)
            embedding = np.random.randn(512)
            embedding = embedding / np.linalg.norm(embedding)  # Normalize
            
            # Prepare metadata (ensure all values are simple types)
            metadata = {
                "category": item["category"],
                "style": item["style"], 
                "primary_color": item["color"],
                "brand": item["brand"],
                "description": item["description"],
                "image_path": image_path,
                "sample_item": True
            }
            
            # Add to vector store directly
            vector_store.add_item(
                item_id=item["item_id"],
                embedding=embedding,
                metadata=metadata,
                image_path=image_path
            )
            
            logger.info(f"✅ Added {item['item_id']}: {item['description']}")
                
        except Exception as e:
            logger.error(f"Error adding item {item['item_id']}: {e}")
    
    # Verify the items were added
    try:
        item_count = vector_store.collection.count()
        logger.info(f"✅ Vector store now contains {item_count} items")
        
        # List all items
        logger.info("Items in database:")
        all_items = vector_store.collection.get(include=['metadatas'])
        for i, (item_id, metadata) in enumerate(zip(all_items['ids'], all_items['metadatas'])):
            logger.info(f"  {i+1}. {item_id}: {metadata.get('description', 'No description')}")
            
    except Exception as e:
        logger.error(f"Error verifying items: {e}")

if __name__ == "__main__":
    populate_simple_items()
