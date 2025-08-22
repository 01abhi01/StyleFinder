# Fashion Style Finder - Sample Data Creator

import os
import requests
from PIL import Image, ImageDraw, ImageFont
import random
from typing import List, Dict, Any
import json

def create_sample_fashion_images(output_dir: str = "./data/fashion_dataset", num_images: int = 20):
    """Create sample fashion images for testing the system."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Fashion categories and styles
    categories = ["tops", "bottoms", "dresses", "outerwear", "shoes", "accessories"]
    styles = ["casual", "formal", "business", "party", "vintage", "minimalist", "streetwear"]
    colors = ["black", "white", "gray", "brown", "navy", "blue", "red", "pink", "green"]
    
    sample_items = []
    
    for i in range(num_images):
        # Create a simple colored rectangle as placeholder
        category = random.choice(categories)
        style = random.choice(styles)
        color = random.choice(colors)
        
        # Create image
        img = Image.new('RGB', (400, 600), color=color)
        draw = ImageDraw.Draw(img)
        
        # Add text
        try:
            # Try to use a default font
            font = ImageFont.load_default()
        except:
            font = None
        
        text = f"{style.title()} {category.title()}"
        
        # Get text size
        if font:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        else:
            text_width, text_height = 100, 20
        
        # Center text
        x = (400 - text_width) // 2
        y = (600 - text_height) // 2
        
        draw.text((x, y), text, fill="white" if color != "white" else "black", font=font)
        
        # Save image
        item_id = f"item_{i+1:03d}"
        image_path = os.path.join(output_dir, f"{item_id}.jpg")
        img.save(image_path)
        
        # Create metadata
        metadata = {
            "category": category,
            "style": style,
            "primary_color": color,
            "brand": random.choice(["Brand A", "Brand B", "Brand C", "Designer X"]),
            "price": round(random.uniform(20, 500), 2),
            "description": f"A {style} {category} in {color}",
            "season": random.choice(["Spring", "Summer", "Fall", "Winter"]),
            "occasion": random.choice(["Casual", "Work", "Party", "Formal"])
        }
        
        sample_items.append({
            "id": item_id,
            "image_path": image_path,
            "metadata": metadata
        })
    
    # Save items list
    with open(os.path.join(output_dir, "sample_items.json"), "w") as f:
        json.dump(sample_items, f, indent=2)
    
    print(f"Created {num_images} sample fashion images in {output_dir}")
    return sample_items

def load_sample_data_to_api(api_base_url: str = "http://localhost:8000"):
    """Load sample data into the Fashion RAG system via API."""
    
    # Create sample images first
    sample_items = create_sample_fashion_images()
    
    print("Loading sample data to Fashion RAG system...")
    
    successful = 0
    failed = 0
    
    for item in sample_items:
        try:
            # Read image file
            with open(item["image_path"], "rb") as img_file:
                files = {"file": ("image.jpg", img_file, "image/jpeg")}
                data = {
                    "item_id": item["id"],
                    "metadata": json.dumps(item["metadata"])
                }
                
                response = requests.post(f"{api_base_url}/add-item", files=files, data=data)
                
                if response.status_code == 200:
                    result = response.json()
                    if result.get("success"):
                        successful += 1
                        print(f"✅ Added {item['id']}")
                    else:
                        failed += 1
                        print(f"❌ Failed to add {item['id']}: {result.get('error')}")
                else:
                    failed += 1
                    print(f"❌ HTTP error adding {item['id']}: {response.status_code}")
                    
        except Exception as e:
            failed += 1
            print(f"❌ Exception adding {item['id']}: {str(e)}")
    
    print(f"\nSample data loading complete:")
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")

if __name__ == "__main__":
    # Check if API is running
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            print("API is running, loading sample data...")
            load_sample_data_to_api()
        else:
            print("API is not healthy, creating sample images only...")
            create_sample_fashion_images()
    except:
        print("API is not running, creating sample images only...")
        create_sample_fashion_images()
        print("\nTo load data into the system:")
        print("1. Start the API: uvicorn src.api:app --reload --port 8000")
        print("2. Run this script again")
