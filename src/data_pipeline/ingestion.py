"""
ChromaDB ingestion pipeline for fashion products
Handles embedding generation and bulk insertion
"""
import json
import asyncio
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
from PIL import Image
import io
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from vector_store.chroma_store import ChromaFashionStore
    from vision.encoders import FashionVisualEncoder
except ImportError:
    # Fallback for different import paths
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.vector_store.chroma_store import ChromaFashionStore
    from src.vision.encoders import FashionVisualEncoder
import torch

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generates embeddings for fashion products"""
    
    def __init__(self):
        self.vision_encoder = FashionVisualEncoder()
        self.batch_size = 32
        
    def generate_image_embeddings(self, image_paths: List[str]) -> List[np.ndarray]:
        """Generate embeddings for product images"""
        embeddings = []
        
        for image_path in image_paths:
            try:
                if os.path.exists(image_path):
                    with Image.open(image_path) as img:
                        # Convert to RGB if needed
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        
                        # Generate embedding
                        embedding = self.vision_encoder.encode_image(img)
                        embeddings.append(embedding)
                else:
                    logger.warning(f"Image not found: {image_path}")
                    # Create zero embedding matching vision encoder output dimension
                    try:
                        sample_embedding = self.vision_encoder.encode_image(Image.new('RGB', (224, 224)))
                        embedding_dim = sample_embedding.shape[0]
                    except:
                        embedding_dim = 2048
                    embeddings.append(np.zeros(embedding_dim))
            except Exception as e:
                logger.error(f"Error processing image {image_path}: {e}")
                try:
                    sample_embedding = self.vision_encoder.encode_image(Image.new('RGB', (224, 224)))
                    embedding_dim = sample_embedding.shape[0]
                except:
                    embedding_dim = 2048
                embeddings.append(np.zeros(embedding_dim))
        
        return embeddings
    
    def generate_text_embedding(self, title: str, description: str, brand: str, category: str) -> np.ndarray:
        """Generate text embedding from product text"""
        # Combine text fields
        combined_text = f"{title} {brand} {category} {description}"
        
        try:
            # Use vision encoder's text encoding capability if available
            if hasattr(self.vision_encoder, 'encode_text'):
                return self.vision_encoder.encode_text(combined_text)
            else:
                # Fallback: simple word-based embedding (for demo)
                return self._simple_text_embedding(combined_text)
        except Exception as e:
            logger.error(f"Error generating text embedding: {e}")
            try:
                sample_embedding = self.vision_encoder.encode_image(Image.new('RGB', (224, 224)))
                embedding_dim = sample_embedding.shape[0]
            except:
                embedding_dim = 2048
            return np.zeros(embedding_dim)
    
    def _simple_text_embedding(self, text: str) -> np.ndarray:
        """Simple fallback text embedding"""
        # Convert text to lowercase and split
        words = text.lower().split()
        
        # Create a simple hash-based embedding matching vision encoder output
        # Get the dimension from vision encoder
        try:
            # Check if we can get the actual output dimension
            sample_embedding = self.vision_encoder.encode_image(Image.new('RGB', (224, 224)))
            embedding_dim = sample_embedding.shape[0]
        except:
            embedding_dim = 2048  # Default ResNet output dimension
        
        embedding = np.zeros(embedding_dim)
        for i, word in enumerate(words[:100]):  # Use first 100 words
            word_hash = hash(word) % embedding_dim
            embedding[word_hash] += 1.0 / (i + 1)  # Weight by position
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def combine_embeddings(self, image_embeddings: List[np.ndarray], text_embedding: np.ndarray) -> np.ndarray:
        """Combine image and text embeddings"""
        if not image_embeddings:
            return text_embedding
        
        # Average image embeddings if multiple images
        avg_image_embedding = np.mean(image_embeddings, axis=0)
        
        # Ensure both embeddings have the same dimension
        if avg_image_embedding.shape != text_embedding.shape:
            # Resize the smaller embedding to match the larger one
            target_dim = max(avg_image_embedding.shape[0], text_embedding.shape[0])
            
            if avg_image_embedding.shape[0] < target_dim:
                # Pad image embedding
                padding = target_dim - avg_image_embedding.shape[0]
                avg_image_embedding = np.pad(avg_image_embedding, (0, padding), mode='constant')
            
            if text_embedding.shape[0] < target_dim:
                # Pad text embedding
                padding = target_dim - text_embedding.shape[0]
                text_embedding = np.pad(text_embedding, (0, padding), mode='constant')
        
        # Combine with text (weighted average)
        image_weight = 0.7
        text_weight = 0.3
        
        combined = image_weight * avg_image_embedding + text_weight * text_embedding
        
        # Normalize
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        
        return combined

class ChromaIngestionPipeline:
    """Pipeline for ingesting processed data into ChromaDB"""
    
    def __init__(self, collection_name: str = "fashion_products"):
        self.embedding_generator = EmbeddingGenerator()
        self.chroma_store = ChromaFashionStore(collection_name=collection_name)
        self.batch_size = 100
    
    async def ingest_processed_data(self, processed_data_file: str) -> bool:
        """Ingest processed products into ChromaDB"""
        logger.info(f"Starting ingestion from {processed_data_file}")
        
        # Load processed data
        with open(processed_data_file, 'r', encoding='utf-8') as f:
            products = json.load(f)
        
        logger.info(f"Loaded {len(products)} products for ingestion")
        
        # Process in batches
        total_ingested = 0
        for i in range(0, len(products), self.batch_size):
            batch = products[i:i + self.batch_size]
            
            try:
                batch_result = await self._process_batch(batch, i)
                if batch_result:
                    total_ingested += len(batch)
                    logger.info(f"Ingested batch {i//self.batch_size + 1}: {len(batch)} products")
                else:
                    logger.error(f"Failed to ingest batch {i//self.batch_size + 1}")
            except Exception as e:
                logger.error(f"Error processing batch {i//self.batch_size + 1}: {e}")
                continue
        
        logger.info(f"Ingestion complete. Total products ingested: {total_ingested}")
        return total_ingested > 0
    
    async def _process_batch(self, batch: List[Dict[str, Any]], batch_offset: int) -> bool:
        """Process a batch of products"""
        embeddings = []
        metadatas = []
        ids = []
        
        for product in batch:
            try:
                # Generate embeddings
                product_embedding = await self._generate_product_embedding(product)
                if product_embedding is None:
                    continue
                
                # Prepare metadata
                metadata = self._prepare_metadata(product)
                
                embeddings.append(product_embedding.tolist())
                metadatas.append(metadata)
                ids.append(product['product_id'])
                
            except Exception as e:
                logger.error(f"Error processing product {product.get('product_id')}: {e}")
                continue
        
        if not embeddings:
            logger.warning("No valid embeddings in batch")
            return False
        
        # Add to ChromaDB
        try:
            self.chroma_store.add_items_batch(
                item_ids=ids,
                embeddings=embeddings,
                metadatas=metadatas
            )
            return True
        except Exception as e:
            logger.error(f"Error adding batch to ChromaDB: {e}")
            return False
    
    async def _generate_product_embedding(self, product: Dict[str, Any]) -> Optional[np.ndarray]:
        """Generate embedding for a single product"""
        try:
            # Generate image embeddings
            image_paths = product.get('image_paths', [])
            image_embeddings = []
            
            if image_paths:
                image_embeddings = self.embedding_generator.generate_image_embeddings(image_paths)
            
            # Generate text embedding
            text_embedding = self.embedding_generator.generate_text_embedding(
                title=product.get('title', ''),
                description=product.get('description', ''),
                brand=product.get('brand', ''),
                category=product.get('category', '')
            )
            
            # Combine embeddings
            combined_embedding = self.embedding_generator.combine_embeddings(
                image_embeddings, text_embedding
            )
            
            return combined_embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding for product {product.get('product_id')}: {e}")
            return None
    
    def _prepare_metadata(self, product: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata for ChromaDB storage"""
        metadata = {
            'title': product.get('title', ''),
            'brand': product.get('brand', ''),
            'category': product.get('category', ''),
            'subcategory': product.get('subcategory', ''),
            'price': product.get('price', 0.0),
            'currency': product.get('currency', 'USD'),
            'primary_color': product.get('colors', ['unknown'])[0],
            'colors': ','.join(product.get('colors', [])),
            'sizes': ','.join(product.get('sizes', [])),
            'materials': ','.join(product.get('materials', [])),
            'product_url': product.get('product_url', ''),
            'quality_score': product.get('quality_score', 0.0),
            'image_path': product.get('image_paths', [None])[0]  # First image path
        }
        
        # Convert numeric values to strings for ChromaDB compatibility
        for key, value in metadata.items():
            if isinstance(value, (int, float)):
                metadata[key] = str(value)
            elif value is None:
                metadata[key] = ''
        
        return metadata

class IngestionOrchestrator:
    """Orchestrates the complete ingestion pipeline"""
    
    def __init__(self):
        self.pipeline = ChromaIngestionPipeline()
    
    async def run_full_pipeline(self, data_source: str = "latest") -> bool:
        """Run the complete ingestion pipeline"""
        try:
            # Find data to ingest
            if data_source == "latest":
                processed_files = list(Path("data/processed").glob("*.json"))
                if not processed_files:
                    logger.error("No processed data files found")
                    return False
                
                data_file = max(processed_files, key=lambda p: p.stat().st_mtime)
            else:
                data_file = Path(data_source)
                if not data_file.exists():
                    logger.error(f"Data file not found: {data_file}")
                    return False
            
            logger.info(f"Starting ingestion pipeline with data: {data_file}")
            
            # Run ingestion
            success = await self.pipeline.ingest_processed_data(str(data_file))
            
            if success:
                logger.info("Ingestion pipeline completed successfully")
                # Print collection stats
                collection_count = self.pipeline.chroma_store.collection.count()
                logger.info(f"Total items in collection: {collection_count}")
            else:
                logger.error("Ingestion pipeline failed")
            
            return success
            
        except Exception as e:
            logger.error(f"Error in ingestion pipeline: {e}")
            return False
    
    async def ingest_from_raw(self, raw_data_file: str) -> bool:
        """Complete pipeline from raw data to ChromaDB"""
        from .processor import DataProcessor
        from .scraper import FashionScrapingOrchestrator
        
        try:
            # Process raw data
            processor = DataProcessor()
            processed_products = await processor.process_raw_data(raw_data_file)
            processed_file = processor.save_processed_data(processed_products)
            
            # Ingest into ChromaDB
            success = await self.pipeline.ingest_processed_data(str(processed_file))
            
            return success
            
        except Exception as e:
            logger.error(f"Error in full pipeline: {e}")
            return False

# Example usage and testing
async def main():
    # Initialize logging
    logging.basicConfig(level=logging.INFO)
    
    orchestrator = IngestionOrchestrator()
    
    # Run the pipeline
    success = await orchestrator.run_full_pipeline()
    
    if success:
        print("✅ Fashion data successfully ingested into ChromaDB")
    else:
        print("❌ Ingestion failed")

if __name__ == "__main__":
    asyncio.run(main())
