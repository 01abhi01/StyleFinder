#!/usr/bin/env python3
"""
Fashion Style Finder - Demo Script

This script demonstrates the key features of the Fashion RAG system.
Run this after setting up your environment and API key.
"""

import os
import sys
import time
from PIL import Image
import requests

# Add src to path
sys.path.append('src')

def check_api_health():
    """Check if the API server is running."""
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def demo_python_api():
    """Demonstrate the Python API."""
    print("🐍 Python API Demo")
    print("=" * 50)
    
    try:
        from src.fashion_rag import FashionRAG
        
        print("Initializing Fashion RAG system...")
        rag = FashionRAG(vector_store_type="chroma")
        
        # Check if sample data exists
        sample_dir = "./data/fashion_dataset"
        if not os.path.exists(sample_dir):
            print("Creating sample data...")
            from create_sample_data import create_sample_fashion_images
            create_sample_fashion_images()
        
        # Add a sample item
        sample_image = None
        for file in os.listdir(sample_dir):
            if file.endswith('.jpg'):
                sample_image = os.path.join(sample_dir, file)
                break
        
        if not sample_image:
            print("❌ No sample images found!")
            return
        
        print(f"Adding sample item to catalog...")
        result = rag.add_fashion_item(
            item_id="demo_item_1",
            image_path=sample_image,
            metadata={"category": "demo", "brand": "Demo Brand"}
        )
        
        if result["success"]:
            print("✅ Successfully added item to catalog")
            print(f"   Category: {result['attributes']['category']['category']}")
            print(f"   Style: {result['attributes']['style']['style']}")
            print(f"   Color: {result['attributes']['colors']['primary_color']}")
        else:
            print(f"❌ Failed to add item: {result.get('error')}")
            return
        
        # Analyze an image
        print(f"\nAnalyzing fashion image...")
        analysis = rag.analyze_image(
            image_path=sample_image,
            include_similar_search=True,
            include_llm_analysis=False  # Skip LLM for demo speed
        )
        
        if analysis["success"]:
            print("✅ Image analysis complete")
            attrs = analysis["attributes"]
            print(f"   Detected category: {attrs['category']['category']}")
            print(f"   Detected style: {attrs['style']['style']}")
            print(f"   Primary color: {attrs['colors']['primary_color']}")
            
            if analysis.get("similar_items"):
                print(f"   Found {len(analysis['similar_items'])} similar items")
        else:
            print(f"❌ Analysis failed: {analysis.get('error')}")
        
        # Get collection stats
        print(f"\nCollection statistics:")
        stats = rag.get_collection_stats()
        print(f"   Total items: {stats.get('total_items', 0)}")
        print(f"   Categories: {list(stats.get('categories', {}).keys())}")
        
        print("\n✅ Python API demo complete!")
        
    except Exception as e:
        print(f"❌ Python API demo failed: {str(e)}")
        print("Make sure you have installed all requirements and set up your API key.")

def demo_rest_api():
    """Demonstrate the REST API."""
    print("\n🌐 REST API Demo")
    print("=" * 50)
    
    if not check_api_health():
        print("❌ API server is not running!")
        print("Start it with: uvicorn src.api:app --reload --port 8000")
        return
    
    print("✅ API server is running")
    
    try:
        # Get collection stats
        print("\nGetting collection statistics...")
        response = requests.get("http://localhost:8000/collection-stats")
        
        if response.status_code == 200:
            stats = response.json()
            print(f"   Total items: {stats.get('total_items', 0)}")
            if stats.get('categories'):
                print(f"   Categories: {list(stats['categories'].keys())}")
        else:
            print(f"❌ Failed to get stats: {response.status_code}")
        
        # Test style advice
        print("\nTesting style advice...")
        advice_request = {
            "query": "What colors go well with black?",
            "style_preferences": {"style": "casual"},
            "include_items": False
        }
        
        response = requests.post("http://localhost:8000/style-advice", json=advice_request)
        
        if response.status_code == 200:
            result = response.json()
            if result.get("success"):
                advice = result.get("advice", "")
                print(f"✅ Style advice received ({len(advice)} characters)")
                print(f"   Preview: {advice[:100]}...")
            else:
                print(f"❌ Style advice failed: {result.get('error')}")
        else:
            print(f"❌ Style advice request failed: {response.status_code}")
        
        print("\n✅ REST API demo complete!")
        
    except Exception as e:
        print(f"❌ REST API demo failed: {str(e)}")

def demo_web_interface():
    """Demonstrate the web interface."""
    print("\n🌐 Web Interface Demo")
    print("=" * 50)
    
    print("The web interface provides:")
    print("• 🔍 Fashion item analysis")
    print("• 🔎 Similar item search")
    print("• 📸 Add items to catalog")
    print("• 💡 Style advice")
    print("• 📊 Trend analysis")
    print("• 📈 Collection statistics")
    
    print("\nTo launch the web interface:")
    print("1. Make sure the API server is running:")
    print("   uvicorn src.api:app --reload --port 8000")
    print("2. Start Streamlit:")
    print("   streamlit run app.py")
    print("3. Open your browser to:")
    print("   http://localhost:8501")

def main():
    """Run the complete demo."""
    print("👗 Fashion Style Finder - Demo")
    print("=" * 60)
    print("This demo showcases the multimodal RAG system for fashion analysis.")
    print("Combining computer vision, vector search, and LLM analysis.\n")
    
    # Check environment
    print("🔧 Environment Check")
    print("-" * 30)
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("❌ Python 3.8+ required")
        return
    else:
        print("✅ Python version OK")
    
    # Check API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        print("✅ Claude API key found")
    else:
        print("⚠️  Claude API key not found (LLM features will be limited)")
        print("   Set ANTHROPIC_API_KEY environment variable")
    
    # Check dependencies
    try:
        import torch
        import transformers
        import chromadb
        import anthropic
        print("✅ Core dependencies installed")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Run: pip install -r requirements.txt")
        return
    
    print("\n" + "=" * 60)
    
    # Run demos
    demo_python_api()
    demo_rest_api()
    demo_web_interface()
    
    print("\n" + "=" * 60)
    print("🎉 Demo complete!")
    print("\nNext steps:")
    print("• Add your own fashion images to the catalog")
    print("• Experiment with different analysis options")
    print("• Try the web interface for easier interaction")
    print("• Explore the API documentation at http://localhost:8000/docs")
    print("• Check out the Jupyter notebooks for advanced usage")

if __name__ == "__main__":
    main()
