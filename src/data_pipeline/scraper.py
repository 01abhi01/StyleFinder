"""
Fashion product scraper for various e-commerce sites
"""
import asyncio
import aiohttp
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import logging
from urllib.parse import urljoin, urlparse
import hashlib
from PIL import Image
import io
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ProductData:
    """Structure for fashion product data"""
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
    image_urls: List[str]
    product_url: str
    sku: Optional[str] = None
    rating: Optional[float] = None
    review_count: Optional[int] = None
    style_tags: Optional[List[str]] = None
    season: Optional[str] = None
    collection: Optional[str] = None

class BaseFashionScraper:
    """Base class for fashion e-commerce scrapers"""
    
    def __init__(self, rate_limit: float = 1.0):
        self.rate_limit = rate_limit
        self.last_request_time = 0
        self.session = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def _respect_rate_limit(self):
        """Ensure we don't exceed rate limits"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.rate_limit:
            await asyncio.sleep(self.rate_limit - time_since_last)
        self.last_request_time = time.time()
    
    async def fetch_page(self, url: str, headers: Optional[Dict] = None) -> Optional[str]:
        """Fetch a web page with rate limiting"""
        await self._respect_rate_limit()
        
        default_headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        if headers:
            default_headers.update(headers)
        
        try:
            async with self.session.get(url, headers=default_headers) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    logger.warning(f"Failed to fetch {url}: {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return None
    
    def extract_product_data(self, html: str, url: str) -> Optional[ProductData]:
        """Extract product data from HTML - to be implemented by subclasses"""
        raise NotImplementedError
    
    def generate_product_id(self, product_data: Dict) -> str:
        """Generate unique product ID"""
        content = f"{product_data.get('title', '')}{product_data.get('brand', '')}{product_data.get('sku', '')}"
        return hashlib.md5(content.encode()).hexdigest()

class ZaraScraper(BaseFashionScraper):
    """Scraper for Zara products"""
    
    def __init__(self):
        super().__init__(rate_limit=2.0)  # 2 second delay
        self.base_url = "https://www.zara.com"
    
    async def get_category_urls(self) -> List[str]:
        """Get URLs for different fashion categories"""
        # Mock implementation - in real scenario, would parse category pages
        categories = [
            "/woman/dresses",
            "/woman/tops",
            "/woman/jeans",
            "/man/shirts",
            "/man/jeans",
            "/man/jackets"
        ]
        return [urljoin(self.base_url, cat) for cat in categories]
    
    async def scrape_category(self, category_url: str) -> List[ProductData]:
        """Scrape all products from a category"""
        html = await self.fetch_page(category_url)
        if not html:
            return []
        
        # Mock product extraction - in real scenario would parse HTML
        products = []
        for i in range(5):  # Mock 5 products per category
            product = ProductData(
                product_id=f"zara_{hashlib.md5(f'{category_url}_{i}'.encode()).hexdigest()[:8]}",
                title=f"Zara Fashion Item {i+1}",
                description=f"Stylish fashion item from Zara category {category_url.split('/')[-1]}",
                brand="Zara",
                category=category_url.split('/')[-2] if '/' in category_url else "fashion",
                subcategory=category_url.split('/')[-1] if '/' in category_url else "item",
                price=29.99 + (i * 10),
                currency="USD",
                availability=True,
                colors=["black", "white", "gray"],
                sizes=["S", "M", "L", "XL"],
                materials=["cotton", "polyester"],
                image_urls=[f"https://static.zara.net/photos/item_{i}.jpg"],
                product_url=f"{category_url}/item-{i}",
                style_tags=["casual", "modern"],
                season="fall"
            )
            products.append(product)
        
        logger.info(f"Scraped {len(products)} products from {category_url}")
        return products

class HMScraper(BaseFashionScraper):
    """Scraper for H&M products"""
    
    def __init__(self):
        super().__init__(rate_limit=1.5)
        self.base_url = "https://www2.hm.com"
    
    async def scrape_category(self, category_url: str) -> List[ProductData]:
        """Scrape H&M category"""
        # Mock implementation similar to Zara
        products = []
        for i in range(5):
            product = ProductData(
                product_id=f"hm_{hashlib.md5(f'{category_url}_{i}'.encode()).hexdigest()[:8]}",
                title=f"H&M Fashion Item {i+1}",
                description=f"Trendy H&M item from category {category_url.split('/')[-1]}",
                brand="H&M",
                category="fashion",
                subcategory=category_url.split('/')[-1] if '/' in category_url else "item",
                price=19.99 + (i * 8),
                currency="USD",
                availability=True,
                colors=["red", "blue", "green"],
                sizes=["XS", "S", "M", "L"],
                materials=["cotton", "viscose"],
                image_urls=[f"https://lp2.hm.com/hmgoepprod/item_{i}.jpg"],
                product_url=f"{category_url}/item-{i}",
                style_tags=["trendy", "affordable"],
                season="spring"
            )
            products.append(product)
        
        logger.info(f"Scraped {len(products)} H&M products")
        return products

class FashionScrapingOrchestrator:
    """Orchestrates scraping from multiple fashion sites"""
    
    def __init__(self):
        self.scrapers = {
            'zara': ZaraScraper(),
            'hm': HMScraper()
        }
        self.data_dir = Path("data/raw_products")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    async def scrape_all_sites(self) -> List[ProductData]:
        """Scrape products from all configured sites"""
        all_products = []
        
        for site_name, scraper in self.scrapers.items():
            logger.info(f"Starting scraping for {site_name}")
            async with scraper:
                if hasattr(scraper, 'get_category_urls'):
                    categories = await scraper.get_category_urls()
                    for category_url in categories:
                        products = await scraper.scrape_category(category_url)
                        all_products.extend(products)
                else:
                    # For scrapers without category enumeration
                    mock_categories = ["/women", "/men", "/kids"]
                    for cat in mock_categories:
                        products = await scraper.scrape_category(f"{scraper.base_url}{cat}")
                        all_products.extend(products)
        
        logger.info(f"Total products scraped: {len(all_products)}")
        return all_products
    
    def save_raw_data(self, products: List[ProductData], filename: str = None):
        """Save scraped data to JSON file"""
        if not filename:
            timestamp = int(time.time())
            filename = f"fashion_products_{timestamp}.json"
        
        filepath = self.data_dir / filename
        
        # Convert dataclass to dict for JSON serialization
        products_dict = [
            {
                'product_id': p.product_id,
                'title': p.title,
                'description': p.description,
                'brand': p.brand,
                'category': p.category,
                'subcategory': p.subcategory,
                'price': p.price,
                'currency': p.currency,
                'availability': p.availability,
                'colors': p.colors,
                'sizes': p.sizes,
                'materials': p.materials,
                'image_urls': p.image_urls,
                'product_url': p.product_url,
                'sku': p.sku,
                'rating': p.rating,
                'review_count': p.review_count,
                'style_tags': p.style_tags,
                'season': p.season,
                'collection': p.collection
            }
            for p in products
        ]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(products_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(products)} products to {filepath}")
        return filepath

# Example usage
async def main():
    orchestrator = FashionScrapingOrchestrator()
    
    # Scrape products
    products = await orchestrator.scrape_all_sites()
    
    # Save raw data
    filepath = orchestrator.save_raw_data(products)
    print(f"Scraped and saved {len(products)} products to {filepath}")

if __name__ == "__main__":
    asyncio.run(main())
