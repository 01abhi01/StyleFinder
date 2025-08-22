"""
Simple script to populate the vector store with sample fashion items.
This version creates a clean ChromaDB instance with proper embeddings.
"""

import os
import sys
import numpy as np
from PIL import Image
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import after adding to path
import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_dummy_embedding(item_id: str, category: str, color: str) -> np.ndarray:
    """Create a dummy but consistent embedding for an item."""
    # Create a deterministic embedding based on item properties
    import hashlib
    
    # Combine item properties to create a unique hash
    item_string = f"{item_id}_{category}_{color}"
    hash_object = hashlib.md5(item_string.encode())
    hash_hex = hash_object.hexdigest()
    
    # Convert hex to numbers
    embedding = []
    for i in range(0, len(hash_hex), 2):
        embedding.append(int(hash_hex[i:i+2], 16))
    
    # Pad or truncate to desired dimension
    target_dim = 512
    if len(embedding) < target_dim:
        # Repeat pattern to reach target dimension
        multiplier = target_dim // len(embedding) + 1
        embedding = (embedding * multiplier)[:target_dim]
    else:
        embedding = embedding[:target_dim]
    
    # Convert to numpy array and normalize
    embedding = np.array(embedding, dtype=np.float32)
    # Add some category-specific patterns
    if category == "dress":
        embedding[:10] += 10
    elif category == "top":
        embedding[10:20] += 10
    elif category == "bottom":
        embedding[20:30] += 10
    elif category == "shoes":
        embedding[30:40] += 10
    elif category == "outerwear":
        embedding[40:50] += 10
    
    # Add color-specific patterns
    color_map = {"blue": 1, "black": 2, "white": 3, "red": 4, "navy": 5, "brown": 6}
    color_code = color_map.get(color, 0)
    embedding[50:60] += color_code
    
    # Normalize the embedding
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    
    return embedding

def populate_vector_store():
    """Populate the vector store with sample items."""
    
    logger.info("Initializing ChromaDB store...")
    
    # Create ChromaDB client directly
    persist_directory = "data/chroma_db"
    os.makedirs(persist_directory, exist_ok=True)
    
    client = chromadb.PersistentClient(path=persist_directory)
    
    # Get or create collection
    try:
        collection = client.get_collection(name="fashion_items")
        logger.info("Found existing collection")
        # Clear existing items
        existing_count = collection.count()
        if existing_count > 0:
            logger.info(f"Clearing {existing_count} existing items...")
            all_items = collection.get()
            if all_items['ids']:
                collection.delete(ids=all_items['ids'])
    except:
        collection = client.create_collection(
            name="fashion_items",
            metadata={"description": "Fashion items vector store", "hnsw:space": "cosine"}
        )
        logger.info("Created new collection")
    
    # Sample fashion items
    sample_items = [
        {
            "item_id": "dress_blue_001",
            "category": "dress",
            "style": "casual",
            "color": "blue",
            "brand": "Summer Fashion",
            "description": "Blue casual summer dress"
        },
        {
            "item_id": "dress_black_002",
            "category": "dress", 
            "style": "formal",
            "color": "black",
            "brand": "Elegant Wear",
            "description": "Black formal evening dress"
        },
        {
            "item_id": "top_white_003",
            "category": "top",
            "style": "business",
            "color": "white", 
            "brand": "Professional",
            "description": "White business shirt"
        },
        {
            "item_id": "top_red_004",
            "category": "top",
            "style": "casual",
            "color": "red",
            "brand": "Casual Co",
            "description": "Red casual t-shirt"
        },
        {
            "item_id": "bottom_navy_005",
            "category": "bottom",
            "style": "business", 
            "color": "navy",
            "brand": "Business Attire", 
            "description": "Navy business trousers"
        },
        {
            "item_id": "bottom_blue_006",
            "category": "bottom",
            "style": "casual",
            "color": "blue",
            "brand": "Denim Co",
            "description": "Blue casual jeans"
        },
        {
            "item_id": "outerwear_black_007",
            "category": "outerwear",
            "style": "formal",
            "color": "black",
            "brand": "Formal Wear",
            "description": "Black formal blazer"
        },
        {
            "item_id": "outerwear_brown_008", 
            "category": "outerwear",
            "style": "casual",
            "color": "brown",
            "brand": "Outdoor Gear",
            "description": "Brown casual jacket"
        },
        {
            "item_id": "shoes_black_009",
            "category": "shoes",
            "style": "formal",
            "color": "black",
            "brand": "Shoe Masters",
            "description": "Black formal shoes"
        },
        {
            "item_id": "shoes_white_010",
            "category": "shoes",
            "style": "casual", 
            "color": "white",
            "brand": "Sneaker Pro",
            "description": "White casual sneakers"
        }
    ]
    
    logger.info(f"Adding {len(sample_items)} items to the vector store...")
    
    for item in sample_items:
        try:
            # Create embedding
            embedding = create_dummy_embedding(
                item["item_id"], 
                item["category"], 
                item["color"]
            )
            
            # Prepare metadata
            metadata = {
                "category": item["category"],
                "style": item["style"],
                "primary_color": item["color"],
                "brand": item["brand"],
                "description": item["description"],
                "sample_item": True
            }
            
            # Add to store
            collection.add(
                ids=[item["item_id"]],
                embeddings=[embedding.tolist()],
                metadatas=[metadata]
            )
            
            logger.info(f"✅ Added {item['item_id']}: {item['description']}")
            
        except Exception as e:
            logger.error(f"❌ Failed to add {item['item_id']}: {e}")
    
    # Verify items were added
    final_count = collection.count()
    logger.info(f"✅ Vector store now contains {final_count} items")
    
    # Test a simple query
    try:
        test_embedding = create_dummy_embedding("test", "dress", "blue")
        results = collection.query(
            query_embeddings=[test_embedding.tolist()],
            n_results=3,
            include=['metadatas', 'distances']
        )
        logger.info(f"✅ Search test successful: found {len(results['ids'][0])} similar items")
        for i, (item_id, metadata, distance) in enumerate(zip(results['ids'][0], results['metadatas'][0], results['distances'][0])):
            similarity = 1 - distance  # Convert distance to similarity
            logger.info(f"  - {item_id}: {metadata['description']} (similarity: {similarity:.3f})")
    except Exception as e:
        logger.error(f"❌ Search test failed: {e}")

if __name__ == "__main__":
    populate_vector_store()
