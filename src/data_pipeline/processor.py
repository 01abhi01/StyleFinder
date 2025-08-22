"""
Data processing pipeline for fashion products
Handles cleaning, standardization, and embedding generation
"""
import json
import hashlib
import asyncio
import aiohttp
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
from PIL import Image
import io
import numpy as np
from dataclasses import dataclass
import re
import requests
from concurrent.futures import ThreadPoolExecutor
import time

logger = logging.getLogger(__name__)

@dataclass
class ProcessedProduct:
    """Processed and standardized product data"""
    product_id: str
    title: str
    description: str
    brand: str
    category: str
    subcategory: str
    price: float
    currency: str
    availability: bool
    colors: List[str]
    sizes: List[str]
    materials: List[str]
    image_paths: List[str]  # Local paths to downloaded images
    product_url: str
    image_embeddings: Optional[List[np.ndarray]] = None
    text_embedding: Optional[np.ndarray] = None
    combined_embedding: Optional[np.ndarray] = None
    quality_score: float = 0.0
    is_duplicate: bool = False

class DataCleaner:
    """Cleans and standardizes raw product data"""
    
    # Standard category mapping
    CATEGORY_MAPPING = {
        'dresses': 'dress',
        'tops': 'top',
        'shirts': 'shirt',
        'jeans': 'pants',
        'jackets': 'outerwear',
        'coats': 'outerwear',
        'shoes': 'footwear',
        'bags': 'accessories',
        'jewelry': 'accessories'
    }
    
    # Standard color mapping
    COLOR_MAPPING = {
        'black': 'black',
        'white': 'white',
        'grey': 'gray',
        'gray': 'gray',
        'red': 'red',
        'blue': 'blue',
        'green': 'green',
        'yellow': 'yellow',
        'pink': 'pink',
        'purple': 'purple',
        'brown': 'brown',
        'beige': 'beige',
        'navy': 'blue',
        'maroon': 'red'
    }
    
    def clean_product_data(self, raw_product: Dict[str, Any]) -> Optional[ProcessedProduct]:
        """Clean and standardize a single product"""
        try:
            # Clean title and description
            title = self._clean_text(raw_product.get('title', ''))
            description = self._clean_text(raw_product.get('description', ''))
            
            if not title or len(title) < 3:
                logger.warning(f"Invalid title for product {raw_product.get('product_id')}")
                return None
            
            # Standardize category
            category = self._standardize_category(raw_product.get('category', ''))
            subcategory = self._standardize_category(raw_product.get('subcategory', ''))
            
            # Clean colors
            colors = self._standardize_colors(raw_product.get('colors', []))
            
            # Validate price
            price = self._validate_price(raw_product.get('price', 0))
            if price <= 0:
                logger.warning(f"Invalid price for product {raw_product.get('product_id')}")
                return None
            
            # Clean sizes
            sizes = self._standardize_sizes(raw_product.get('sizes', []))
            
            # Clean materials
            materials = self._clean_materials(raw_product.get('materials', []))
            
            # Validate brand
            brand = self._clean_text(raw_product.get('brand', '')).title()
            if not brand:
                brand = 'Unknown'
            
            return ProcessedProduct(
                product_id=raw_product.get('product_id', ''),
                title=title,
                description=description,
                brand=brand,
                category=category,
                subcategory=subcategory,
                price=price,
                currency=raw_product.get('currency', 'USD'),
                availability=raw_product.get('availability', True),
                colors=colors,
                sizes=sizes,
                materials=materials,
                image_paths=[],  # Will be populated after image download
                product_url=raw_product.get('product_url', ''),
                quality_score=self._calculate_quality_score(raw_product)
            )
            
        except Exception as e:
            logger.error(f"Error cleaning product {raw_product.get('product_id')}: {e}")
            return None
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\-.,!?]', '', text)
        
        return text
    
    def _standardize_category(self, category: str) -> str:
        """Standardize category names"""
        if not category:
            return 'unknown'
        
        category = category.lower().strip()
        return self.CATEGORY_MAPPING.get(category, category)
    
    def _standardize_colors(self, colors: List[str]) -> List[str]:
        """Standardize color names"""
        if not colors:
            return ['unknown']
        
        standardized = []
        for color in colors:
            if isinstance(color, str):
                clean_color = color.lower().strip()
                mapped_color = self.COLOR_MAPPING.get(clean_color, clean_color)
                if mapped_color not in standardized:
                    standardized.append(mapped_color)
        
        return standardized if standardized else ['unknown']
    
    def _standardize_sizes(self, sizes: List[str]) -> List[str]:
        """Standardize size names"""
        if not sizes:
            return ['onesize']
        
        size_mapping = {
            'extra small': 'XS',
            'small': 'S',
            'medium': 'M',
            'large': 'L',
            'extra large': 'XL',
            'extra extra large': 'XXL'
        }
        
        standardized = []
        for size in sizes:
            if isinstance(size, str):
                size_clean = size.strip().upper()
                # Check for number sizes
                if re.match(r'^\d+$', size_clean):
                    standardized.append(size_clean)
                else:
                    mapped_size = size_mapping.get(size.lower(), size_clean)
                    if mapped_size not in standardized:
                        standardized.append(mapped_size)
        
        return standardized if standardized else ['onesize']
    
    def _clean_materials(self, materials: List[str]) -> List[str]:
        """Clean material names"""
        if not materials:
            return ['unknown']
        
        common_materials = {
            'cotton', 'polyester', 'wool', 'silk', 'linen', 'denim',
            'leather', 'synthetic', 'viscose', 'rayon', 'spandex',
            'elastane', 'nylon', 'cashmere', 'acrylic'
        }
        
        cleaned = []
        for material in materials:
            if isinstance(material, str):
                clean_material = material.lower().strip()
                if clean_material in common_materials:
                    cleaned.append(clean_material)
        
        return cleaned if cleaned else ['unknown']
    
    def _validate_price(self, price: Any) -> float:
        """Validate and clean price"""
        try:
            if isinstance(price, str):
                # Remove currency symbols and non-numeric characters
                price_clean = re.sub(r'[^\d.]', '', price)
                return float(price_clean) if price_clean else 0.0
            return float(price)
        except (ValueError, TypeError):
            return 0.0
    
    def _calculate_quality_score(self, product: Dict[str, Any]) -> float:
        """Calculate quality score for the product"""
        score = 0.0
        
        # Title quality (0-0.3)
        title = product.get('title', '')
        if len(title) > 10:
            score += 0.1
        if len(title) > 20:
            score += 0.1
        if len(title.split()) >= 3:
            score += 0.1
        
        # Description quality (0-0.2)
        description = product.get('description', '')
        if len(description) > 50:
            score += 0.1
        if len(description) > 100:
            score += 0.1
        
        # Image availability (0-0.2)
        images = product.get('image_urls', [])
        if images:
            score += 0.1
        if len(images) > 1:
            score += 0.1
        
        # Complete metadata (0-0.3)
        if product.get('brand'):
            score += 0.1
        if product.get('colors'):
            score += 0.1
        if product.get('sizes'):
            score += 0.1
        
        return min(score, 1.0)

class ImageDownloader:
    """Downloads and processes product images"""
    
    def __init__(self, download_dir: str = "data/images"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def download_product_images(self, product: ProcessedProduct, image_urls: List[str]) -> List[str]:
        """Download images for a product"""
        downloaded_paths = []
        
        for i, url in enumerate(image_urls[:5]):  # Limit to 5 images per product
            try:
                image_path = await self._download_single_image(
                    url, f"{product.product_id}_{i}.jpg"
                )
                if image_path:
                    downloaded_paths.append(str(image_path))
            except Exception as e:
                logger.warning(f"Failed to download image {url}: {e}")
        
        return downloaded_paths
    
    async def _download_single_image(self, url: str, filename: str) -> Optional[Path]:
        """Download a single image"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            async with self.session.get(url, headers=headers) as response:
                if response.status == 200:
                    content = await response.read()
                    
                    # Validate it's an image
                    try:
                        img = Image.open(io.BytesIO(content))
                        img.verify()
                    except Exception:
                        logger.warning(f"Invalid image from {url}")
                        return None
                    
                    # Save image
                    filepath = self.download_dir / filename
                    with open(filepath, 'wb') as f:
                        f.write(content)
                    
                    return filepath
                
        except Exception as e:
            logger.error(f"Error downloading {url}: {e}")
            return None
    
    def validate_and_resize_image(self, image_path: Path, max_size: Tuple[int, int] = (800, 800)) -> bool:
        """Validate and resize image if needed"""
        try:
            with Image.open(image_path) as img:
                # Check if resize is needed
                if img.size[0] > max_size[0] or img.size[1] > max_size[1]:
                    img.thumbnail(max_size, Image.Resampling.LANCZOS)
                    img.save(image_path, quality=85, optimize=True)
                
                return True
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return False

class DuplicateDetector:
    """Detects duplicate products"""
    
    def __init__(self):
        self.seen_products = {}
    
    def is_duplicate(self, product: ProcessedProduct) -> bool:
        """Check if product is a duplicate"""
        # Create a signature based on title, brand, and key features
        signature = self._create_product_signature(product)
        
        if signature in self.seen_products:
            logger.info(f"Duplicate detected: {product.product_id}")
            return True
        
        self.seen_products[signature] = product.product_id
        return False
    
    def _create_product_signature(self, product: ProcessedProduct) -> str:
        """Create a unique signature for the product"""
        # Normalize text for comparison
        title_words = set(product.title.lower().split())
        brand_clean = product.brand.lower()
        
        # Create signature from key components
        signature_components = [
            brand_clean,
            product.category,
            f"{product.price:.2f}",
            "-".join(sorted(title_words)[:5])  # First 5 words sorted
        ]
        
        signature = "|".join(signature_components)
        return hashlib.md5(signature.encode()).hexdigest()

class DataProcessor:
    """Main data processing pipeline"""
    
    def __init__(self):
        self.cleaner = DataCleaner()
        self.duplicate_detector = DuplicateDetector()
        self.processed_dir = Path("data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    async def process_raw_data(self, raw_data_file: str) -> List[ProcessedProduct]:
        """Process raw scraped data"""
        logger.info(f"Processing raw data from {raw_data_file}")
        
        # Load raw data
        with open(raw_data_file, 'r', encoding='utf-8') as f:
            raw_products = json.load(f)
        
        processed_products = []
        
        # Clean and process each product
        for raw_product in raw_products:
            processed = self.cleaner.clean_product_data(raw_product)
            if processed and not self.duplicate_detector.is_duplicate(processed):
                processed_products.append(processed)
        
        # Download images
        async with ImageDownloader() as downloader:
            for product in processed_products:
                if 'image_urls' in raw_products[0]:  # Check if we have image URLs
                    raw_product = next(
                        (rp for rp in raw_products if rp['product_id'] == product.product_id),
                        None
                    )
                    if raw_product and raw_product.get('image_urls'):
                        image_paths = await downloader.download_product_images(
                            product, raw_product['image_urls']
                        )
                        product.image_paths = image_paths
        
        logger.info(f"Processed {len(processed_products)} products")
        return processed_products
    
    def save_processed_data(self, products: List[ProcessedProduct], filename: str = None) -> Path:
        """Save processed data"""
        if not filename:
            timestamp = int(time.time())
            filename = f"processed_products_{timestamp}.json"
        
        filepath = self.processed_dir / filename
        
        # Convert to serializable format
        products_data = []
        for product in products:
            product_dict = {
                'product_id': product.product_id,
                'title': product.title,
                'description': product.description,
                'brand': product.brand,
                'category': product.category,
                'subcategory': product.subcategory,
                'price': product.price,
                'currency': product.currency,
                'availability': product.availability,
                'colors': product.colors,
                'sizes': product.sizes,
                'materials': product.materials,
                'image_paths': product.image_paths,
                'product_url': product.product_url,
                'quality_score': product.quality_score,
                'is_duplicate': product.is_duplicate
            }
            products_data.append(product_dict)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(products_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(products)} processed products to {filepath}")
        return filepath

# Example usage
async def main():
    processor = DataProcessor()
    
    # Process the latest raw data file
    raw_files = list(Path("data/raw_products").glob("*.json"))
    if raw_files:
        latest_file = max(raw_files, key=lambda p: p.stat().st_mtime)
        processed_products = await processor.process_raw_data(str(latest_file))
        processor.save_processed_data(processed_products)
    else:
        print("No raw data files found")

if __name__ == "__main__":
    asyncio.run(main())
