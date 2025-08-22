"""
Minimal ChromaDB setup for fashion items using simple embeddings.
This version doesn't require heavy ML models and uses deterministic embeddings.
"""

import os
import chromadb
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_simple_embedding(item_id: str, category: str, color: str, style: str) -> list:
    """Create a simple deterministic embedding based on fashion attributes."""
    
    # Category encoding (one-hot style)
    categories = ["dress", "top", "bottom", "shoes", "outerwear", "accessories"]
    category_vec = [1.0 if cat == category else 0.0 for cat in categories]
    
    # Color encoding
    colors = ["red", "blue", "green", "yellow", "black", "white", "brown", "pink", "purple", "orange", "navy"]
    color_vec = [1.0 if col == color else 0.0 for col in colors]
    
    # Style encoding  
    styles = ["casual", "formal", "business", "sporty", "bohemian", "vintage", "elegant"]
    style_vec = [1.0 if st == style else 0.0 for st in styles]
    
    # Combine all vectors
    embedding = category_vec + color_vec + style_vec
    
    # Pad to make it 512 dimensions (to match existing collection)
    while len(embedding) < 512:
        embedding.append(0.0)
    
    # Add some random noise based on item_id for uniqueness
    import hashlib
    hash_val = int(hashlib.md5(item_id.encode()).hexdigest()[:8], 16)
    np.random.seed(hash_val % 10000)
    noise = np.random.normal(0, 0.1, 512).tolist()
    
    # Combine and normalize
    final_embedding = [(embedding[i] + noise[i]) for i in range(512)]
    norm = sum(x*x for x in final_embedding) ** 0.5
    if norm > 0:
        final_embedding = [x/norm for x in final_embedding]
    
    return final_embedding

def setup_minimal_db():
    """Set up minimal ChromaDB with fashion items."""
    
    # Clear existing data
    data_dir = "./data/chroma_db"
    if os.path.exists(data_dir):
        import shutil
        shutil.rmtree(data_dir, ignore_errors=True)
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=data_dir)
    
    # Create or get collection
    try:
        collection = client.get_collection(name="fashion_items")
        logger.info("Found existing collection, clearing it...")
        # Clear existing items
        all_items = collection.get()
        if all_items['ids']:
            collection.delete(ids=all_items['ids'])
    except:
        collection = client.create_collection(
            name="fashion_items",
            metadata={"description": "Minimal fashion items store"}
        )
        logger.info("Created new collection")
    
    # Sample items with simple attributes
    items = [
        {"id": "dress_001", "category": "dress", "color": "blue", "style": "casual", "desc": "Blue casual dress"},
        {"id": "dress_002", "category": "dress", "color": "black", "style": "formal", "desc": "Black formal dress"},
        {"id": "top_001", "category": "top", "color": "white", "style": "business", "desc": "White business shirt"},
        {"id": "top_002", "category": "top", "color": "red", "style": "casual", "desc": "Red casual t-shirt"},
        {"id": "bottom_001", "category": "bottom", "color": "blue", "style": "casual", "desc": "Blue jeans"},
        {"id": "bottom_002", "category": "bottom", "color": "black", "style": "formal", "desc": "Black trousers"},
        {"id": "shoes_001", "category": "shoes", "color": "black", "style": "formal", "desc": "Black dress shoes"},
        {"id": "shoes_002", "category": "shoes", "color": "white", "style": "casual", "desc": "White sneakers"},
        {"id": "jacket_001", "category": "outerwear", "color": "navy", "style": "business", "desc": "Navy blazer"},
        {"id": "jacket_002", "category": "outerwear", "color": "brown", "style": "casual", "desc": "Brown jacket"},
    ]
    
    # Add items to collection
    logger.info(f"Adding {len(items)} items to ChromaDB...")
    
    ids = []
    embeddings = []
    metadatas = []
    
    for item in items:
        # Create embedding
        embedding = create_simple_embedding(item["id"], item["category"], item["color"], item["style"])
        
        # Prepare data
        ids.append(item["id"])
        embeddings.append(embedding)
        metadatas.append({
            "category": item["category"],
            "style": item["style"], 
            "primary_color": item["color"],
            "description": item["desc"],
            "brand": "Sample Brand",
            "sample_item": True
        })
    
    # Add all items at once
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    logger.info(f"✅ Added {len(items)} items successfully")
    
    # Test search
    test_embedding = create_simple_embedding("test", "dress", "blue", "casual")
    results = collection.query(
        query_embeddings=[test_embedding],
        n_results=3,
        include=['metadatas', 'distances']
    )
    
    logger.info("✅ Search test results:")
    for i, (item_id, metadata, distance) in enumerate(zip(results['ids'][0], results['metadatas'][0], results['distances'][0])):
        logger.info(f"  {i+1}. {item_id}: {metadata['description']} (distance: {distance:.3f})")
    
    return len(items)

if __name__ == "__main__":
    count = setup_minimal_db()
    print(f"✅ Successfully set up ChromaDB with {count} fashion items")
