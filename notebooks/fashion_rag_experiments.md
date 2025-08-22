# Jupyter Notebook for Fashion RAG Experimentation

This notebook provides examples and experimentation with the Fashion RAG system.

## Setup and Imports

```python
import sys
sys.path.append('../')

from src.fashion_rag import FashionRAG
from src.vision.encoders import CLIPEncoder, FashionAttributeExtractor
from src.llm.claude_client import ClaudeFashionAnalyst
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import json
import os

# Set up the Fashion RAG system
rag = FashionRAG(vector_store_type="chroma", use_multimodal_encoder=True)
```

## Basic Fashion Analysis

```python
# Analyze a fashion item
image_path = "../data/fashion_dataset/item_001.jpg"

if os.path.exists(image_path):
    result = rag.analyze_image(
        image_path=image_path,
        include_similar_search=True,
        include_llm_analysis=True
    )
    
    print("Analysis Results:")
    print(json.dumps(result, indent=2, default=str))
else:
    print("Sample image not found. Run create_sample_data.py first.")
```

## Vision Model Experimentation

```python
# Test different encoders
encoder = CLIPEncoder()
attribute_extractor = FashionAttributeExtractor()

# Load a sample image
image = Image.open(image_path)

# Extract features
features = encoder.encode_image(image)
print(f"Feature vector shape: {features.shape}")

# Extract attributes
attributes = attribute_extractor.extract_all_attributes(image)
print(f"Extracted attributes: {json.dumps(attributes, indent=2)}")
```

## Vector Search Experiments

```python
# Test similarity search
similar_items = rag.search_similar_items(
    image_path=image_path,
    top_k=5
)

print("Similar items found:")
for item in similar_items.get("similar_items", []):
    print(f"- {item['item_id']}: {item['similarity_score']:.3f}")
```

## LLM Analysis Testing

```python
# Test Claude analysis
if rag.llm:
    # Single item analysis
    analysis = rag.llm.analyze_single_item(
        image=image,
        context="Testing the fashion analysis system"
    )
    
    print("LLM Analysis:")
    print(analysis.get("analysis", {}))
    
    # Style advice
    advice = rag.llm.get_styling_advice(
        user_query="How can I style this item for a business meeting?",
        context_items=[],
        user_preferences={"style": "professional", "occasion": "business"}
    )
    
    print("\\nStyle Advice:")
    print(advice.get("advice", ""))
```

## Trend Analysis

```python
# Analyze collection trends
trends = rag.analyze_collection_trends(sample_size=100)

print("Collection Trends:")
print(json.dumps(trends, indent=2, default=str))
```

## Performance Testing

```python
import time

def test_analysis_speed(num_tests=5):
    """Test the speed of fashion analysis."""
    times = []
    
    for i in range(num_tests):
        start_time = time.time()
        
        result = rag.analyze_image(
            image_path=image_path,
            include_similar_search=True,
            include_llm_analysis=False  # Skip LLM for speed test
        )
        
        end_time = time.time()
        times.append(end_time - start_time)
        
        print(f"Test {i+1}: {times[-1]:.2f} seconds")
    
    avg_time = np.mean(times)
    print(f"\\nAverage analysis time: {avg_time:.2f} seconds")
    
    return times

# Run speed test
test_analysis_speed()
```

## Visualization

```python
def visualize_similar_items(query_image_path, similar_items, top_n=4):
    """Visualize query image and similar items."""
    
    fig, axes = plt.subplots(1, top_n + 1, figsize=(15, 3))
    
    # Query image
    query_img = Image.open(query_image_path)
    axes[0].imshow(query_img)
    axes[0].set_title("Query Image")
    axes[0].axis('off')
    
    # Similar items
    for i, item in enumerate(similar_items[:top_n]):
        item_path = item.get("metadata", {}).get("image_path")
        if item_path and os.path.exists(item_path):
            img = Image.open(item_path)
            axes[i + 1].imshow(img)
            axes[i + 1].set_title(f"Similarity: {item['similarity_score']:.3f}")
            axes[i + 1].axis('off')
        else:
            axes[i + 1].text(0.5, 0.5, "Image\\nNot Found", 
                           ha='center', va='center', transform=axes[i + 1].transAxes)
            axes[i + 1].set_title(f"Similarity: {item['similarity_score']:.3f}")
            axes[i + 1].axis('off')
    
    plt.tight_layout()
    plt.show()

# Test visualization
if similar_items.get("similar_items"):
    visualize_similar_items(image_path, similar_items["similar_items"])
```

## Batch Processing Example

```python
# Process multiple images
sample_dir = "../data/fashion_dataset"
sample_files = [f for f in os.listdir(sample_dir) if f.endswith('.jpg')][:5]

batch_results = []

for filename in sample_files:
    file_path = os.path.join(sample_dir, filename)
    
    print(f"Processing {filename}...")
    
    result = rag.analyze_image(
        image_path=file_path,
        include_similar_search=True,
        include_llm_analysis=False
    )
    
    batch_results.append({
        "filename": filename,
        "result": result
    })

print(f"\\nProcessed {len(batch_results)} images")

# Analyze batch results
categories = {}
styles = {}

for batch_result in batch_results:
    result = batch_result["result"]
    if result.get("success"):
        attrs = result.get("attributes", {})
        
        category = attrs.get("category", {}).get("category", "unknown")
        style = attrs.get("style", {}).get("style", "unknown")
        
        categories[category] = categories.get(category, 0) + 1
        styles[style] = styles.get(style, 0) + 1

print("\\nCategory distribution:")
for cat, count in categories.items():
    print(f"  {cat}: {count}")

print("\\nStyle distribution:")
for style, count in styles.items():
    print(f"  {style}: {count}")
```

## Custom Queries and Experiments

```python
# Test custom fashion queries
custom_queries = [
    "What colors go well with navy blue?",
    "How to dress for a summer wedding?",
    "What's trending in streetwear this season?",
    "How to style a blazer for different occasions?"
]

for query in custom_queries:
    print(f"\\nQuery: {query}")
    
    advice = rag.get_style_recommendations(
        user_query=query,
        style_preferences={"budget": "mid-range"},
        include_items=True
    )
    
    if advice.get("success"):
        print(f"Advice: {advice.get('advice', '')[:200]}...")
    else:
        print(f"Error: {advice.get('error')}")
```

## System Statistics

```python
# Get comprehensive system stats
stats = rag.get_collection_stats()
print("Collection Statistics:")
print(json.dumps(stats, indent=2))

# Memory usage (approximate)
try:
    import psutil
    process = psutil.Process()
    memory_info = process.memory_info()
    print(f"\\nMemory Usage: {memory_info.rss / 1024 / 1024:.1f} MB")
except ImportError:
    print("\\nInstall psutil to see memory usage: pip install psutil")
```
