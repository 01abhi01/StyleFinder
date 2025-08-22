"""
Demo script to run the fashion data pipeline
"""
import asyncio
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_pipeline.orchestrator import FashionDataPipeline

async def demo_pipeline():
    """Run a demo of the fashion data pipeline"""
    print("🚀 Starting Fashion Data Pipeline Demo")
    print("=" * 50)
    
    pipeline = FashionDataPipeline()
    
    # Run the complete pipeline
    print("\n📥 Running complete pipeline (scraping + processing + ingestion)")
    success = await pipeline.run_complete_pipeline(skip_scraping=False)
    
    if success:
        print("\n✅ Pipeline completed successfully!")
        
        # Show stats
        stats = pipeline.get_pipeline_stats()
        print(f"\n📊 Pipeline Results:")
        print(f"   • Raw data files: {stats['raw_files']}")
        print(f"   • Processed files: {stats['processed_files']}")
        print(f"   • Downloaded images: {stats['image_files']}")
        print(f"   • Products in ChromaDB: {stats['chroma_count']}")
        
        print(f"\n🎉 Your fashion database is now populated!")
        print(f"   You can now run the StyleFinder app to search through these products.")
        
    else:
        print("\n❌ Pipeline failed. Check the logs for details.")

if __name__ == "__main__":
    asyncio.run(demo_pipeline())
