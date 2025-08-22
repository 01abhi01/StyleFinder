import requests
import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
import logging
from urllib.parse import quote
import json

logger = logging.getLogger(__name__)

class ShoppingAPI:
    """Base class for shopping API integrations."""
    
    async def search_products(self, query: str, category: str = None, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for products based on query."""
        raise NotImplementedError
    
    async def get_product_details(self, product_id: str) -> Dict[str, Any]:
        """Get detailed product information."""
        raise NotImplementedError


class MockShoppingAPI(ShoppingAPI):
    """Mock shopping API for demonstration purposes."""
    
    def __init__(self):
        self.mock_data = {
            "dress": [
                {
                    "id": "dress_001",
                    "title": "Floral Summer Midi Dress",
                    "brand": "Zara",
                    "price": "$49.99",
                    "original_price": "$79.99",
                    "discount": "38% off",
                    "rating": 4.5,
                    "reviews": 234,
                    "image_url": "https://via.placeholder.com/300x400/FF6B6B/FFFFFF?text=Floral+Dress",
                    "merchant": "Zara",
                    "available_sizes": ["XS", "S", "M", "L", "XL"],
                    "colors": ["Floral Print", "Navy Blue", "Black"],
                    "url": "https://www.zara.com/dress_001"
                },
                {
                    "id": "dress_002", 
                    "title": "Elegant Evening Dress",
                    "brand": "H&M",
                    "price": "$34.99",
                    "original_price": "$59.99",
                    "discount": "42% off",
                    "rating": 4.2,
                    "reviews": 156,
                    "image_url": "https://via.placeholder.com/300x400/4ECDC4/FFFFFF?text=Evening+Dress",
                    "merchant": "H&M",
                    "available_sizes": ["S", "M", "L"],
                    "colors": ["Black", "Navy", "Burgundy"],
                    "url": "https://www2.hm.com/dress_002"
                },
                {
                    "id": "dress_003",
                    "title": "Casual Maxi Dress",
                    "brand": "UNIQLO",
                    "price": "$29.90",
                    "original_price": "$39.90",
                    "discount": "25% off",
                    "rating": 4.7,
                    "reviews": 89,
                    "image_url": "https://via.placeholder.com/300x400/95E1D3/FFFFFF?text=Maxi+Dress",
                    "merchant": "UNIQLO",
                    "available_sizes": ["XS", "S", "M", "L", "XL", "XXL"],
                    "colors": ["White", "Black", "Beige", "Navy"],
                    "url": "https://www.uniqlo.com/dress_003"
                }
            ],
            "shirt": [
                {
                    "id": "shirt_001",
                    "title": "Classic White Cotton Shirt",
                    "brand": "COS",
                    "price": "$79.00",
                    "original_price": "$99.00",
                    "discount": "20% off",
                    "rating": 4.6,
                    "reviews": 342,
                    "image_url": "https://via.placeholder.com/300x400/F38BA8/FFFFFF?text=White+Shirt",
                    "merchant": "COS",
                    "available_sizes": ["XS", "S", "M", "L", "XL"],
                    "colors": ["White", "Light Blue", "Pink"],
                    "url": "https://www.cosstores.com/shirt_001"
                },
                {
                    "id": "shirt_002",
                    "title": "Striped Button-Down Shirt",
                    "brand": "Mango",
                    "price": "$45.99",
                    "original_price": "$65.99",
                    "discount": "30% off",
                    "rating": 4.3,
                    "reviews": 198,
                    "image_url": "https://via.placeholder.com/300x400/A8DADC/FFFFFF?text=Striped+Shirt",
                    "merchant": "Mango",
                    "available_sizes": ["S", "M", "L", "XL"],
                    "colors": ["Navy Stripe", "Black Stripe", "Blue Stripe"],
                    "url": "https://shop.mango.com/shirt_002"
                }
            ],
            "pants": [
                {
                    "id": "pants_001",
                    "title": "High-Waisted Wide Leg Trousers",
                    "brand": "&Other Stories",
                    "price": "$89.00",
                    "original_price": "$119.00",
                    "discount": "25% off",
                    "rating": 4.4,
                    "reviews": 276,
                    "image_url": "https://via.placeholder.com/300x400/457B9D/FFFFFF?text=Wide+Leg+Pants",
                    "merchant": "&Other Stories",
                    "available_sizes": ["XS", "S", "M", "L", "XL"],
                    "colors": ["Black", "Navy", "Beige", "Gray"],
                    "url": "https://www.stories.com/pants_001"
                },
                {
                    "id": "pants_002",
                    "title": "Straight Leg Jeans",
                    "brand": "Everlane",
                    "price": "$68.00",
                    "original_price": "$88.00",
                    "discount": "23% off",
                    "rating": 4.8,
                    "reviews": 512,
                    "image_url": "https://via.placeholder.com/300x400/1D3557/FFFFFF?text=Straight+Jeans",
                    "merchant": "Everlane",
                    "available_sizes": ["24", "25", "26", "27", "28", "29", "30", "31", "32"],
                    "colors": ["Dark Wash", "Light Wash", "Black", "White"],
                    "url": "https://www.everlane.com/pants_002"
                }
            ],
            "jacket": [
                {
                    "id": "jacket_001",
                    "title": "Oversized Blazer",
                    "brand": "Massimo Dutti",
                    "price": "$195.00",
                    "original_price": "$259.00",
                    "discount": "25% off",
                    "rating": 4.5,
                    "reviews": 87,
                    "image_url": "https://via.placeholder.com/300x400/E63946/FFFFFF?text=Oversized+Blazer",
                    "merchant": "Massimo Dutti",
                    "available_sizes": ["XS", "S", "M", "L", "XL"],
                    "colors": ["Black", "Navy", "Camel", "Gray"],
                    "url": "https://www.massimodutti.com/jacket_001"
                }
            ],
            "shoes": [
                {
                    "id": "shoes_001",
                    "title": "Classic Leather Loafers",
                    "brand": "Cole Haan",
                    "price": "$150.00",
                    "original_price": "$200.00",
                    "discount": "25% off",
                    "rating": 4.6,
                    "reviews": 423,
                    "image_url": "https://via.placeholder.com/300x400/F77F00/FFFFFF?text=Leather+Loafers",
                    "merchant": "Cole Haan",
                    "available_sizes": ["6", "6.5", "7", "7.5", "8", "8.5", "9", "9.5", "10"],
                    "colors": ["Black", "Brown", "Tan", "Navy"],
                    "url": "https://www.colehaan.com/shoes_001"
                },
                {
                    "id": "shoes_002",
                    "title": "White Sneakers",
                    "brand": "Adidas",
                    "price": "$85.00",
                    "original_price": "$100.00",
                    "discount": "15% off",
                    "rating": 4.7,
                    "reviews": 1024,
                    "image_url": "https://via.placeholder.com/300x400/FCBF49/FFFFFF?text=White+Sneakers",
                    "merchant": "Adidas",
                    "available_sizes": ["6", "6.5", "7", "7.5", "8", "8.5", "9", "9.5", "10", "10.5", "11"],
                    "colors": ["White", "White/Black", "White/Blue"],
                    "url": "https://www.adidas.com/shoes_002"
                }
            ]
        }
    
    async def search_products(self, query: str, category: str = None, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for products in mock data."""
        logger.info(f"Searching for products: query='{query}', category='{category}'")
        
        # Simulate API delay
        await asyncio.sleep(0.5)
        
        results = []
        
        # Search in specific category if provided
        if category and category.lower() in self.mock_data:
            results.extend(self.mock_data[category.lower()])
        else:
            # Search across all categories
            query_lower = query.lower()
            for cat_products in self.mock_data.values():
                for product in cat_products:
                    if (query_lower in product['title'].lower() or 
                        query_lower in product['brand'].lower() or
                        any(query_lower in color.lower() for color in product['colors'])):
                        results.append(product)
        
        # Limit results
        return results[:max_results]
    
    async def get_product_details(self, product_id: str) -> Dict[str, Any]:
        """Get detailed product information from mock data."""
        await asyncio.sleep(0.2)
        
        for cat_products in self.mock_data.values():
            for product in cat_products:
                if product['id'] == product_id:
                    # Add extra details for detailed view
                    detailed_product = product.copy()
                    detailed_product.update({
                        "description": f"High-quality {product['title'].lower()} from {product['brand']}. Perfect for any occasion.",
                        "material": "Premium cotton blend",
                        "care_instructions": "Machine wash cold, tumble dry low",
                        "shipping": "Free shipping on orders over $50",
                        "return_policy": "30-day returns",
                        "sustainability": "Made with sustainable materials"
                    })
                    return detailed_product
        
        return {}


class RealShoppingAPI(ShoppingAPI):
    """Integration with real shopping APIs (placeholder for future implementation)."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.session = None
    
    async def search_products(self, query: str, category: str = None, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for products using real shopping APIs."""
        # Placeholder for real API integration
        # Could integrate with:
        # - Google Shopping API
        # - Amazon Product Advertising API
        # - eBay API
        # - Shopify Partner API
        # - Fashion-specific APIs
        
        logger.info("Real shopping API integration not implemented yet, falling back to mock data")
        mock_api = MockShoppingAPI()
        return await mock_api.search_products(query, category, max_results)


class ShoppingRecommendationEngine:
    """Enhanced shopping recommendation engine with multiple data sources."""
    
    def __init__(self, use_real_api: bool = False, api_key: str = None):
        if use_real_api:
            self.shopping_api = RealShoppingAPI(api_key)
        else:
            self.shopping_api = MockShoppingAPI()
    
    async def get_fashion_recommendations(self, 
                                        analysis_result: Dict[str, Any], 
                                        max_items_per_category: int = 3) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get shopping recommendations based on fashion analysis.
        
        Args:
            analysis_result: Result from fashion analysis
            max_items_per_category: Maximum items to return per category
            
        Returns:
            Dictionary with categorized product recommendations
        """
        recommendations = {}
        
        # Extract categories and attributes from analysis
        detected_items = analysis_result.get('detected_items', [])
        style_attributes = analysis_result.get('style_attributes', {})
        colors = analysis_result.get('colors', [])
        
        # Define search queries based on analysis
        search_queries = []
        
        # Add detected items as search queries
        for item in detected_items:
            item_type = item.get('category', '').lower()
            if item_type:
                search_queries.append({
                    'query': item_type,
                    'category': item_type,
                    'confidence': item.get('confidence', 0.5)
                })
        
        # Add style-based queries
        if style_attributes:
            style = style_attributes.get('overall_style', '')
            if style:
                search_queries.append({
                    'query': f"{style} fashion",
                    'category': None,
                    'confidence': 0.8
                })
        
        # Add color-based queries for complementary items
        if colors:
            dominant_color = colors[0] if colors else 'neutral'
            search_queries.append({
                'query': f"{dominant_color} accessories",
                'category': 'accessories',
                'confidence': 0.6
            })
        
        # Default categories to ensure we always show some recommendations
        default_categories = ['dress', 'shirt', 'pants', 'shoes', 'jacket']
        for category in default_categories:
            if not any(q['category'] == category for q in search_queries):
                search_queries.append({
                    'query': category,
                    'category': category,
                    'confidence': 0.3
                })
        
        # Execute searches for each query
        for query_info in search_queries[:5]:  # Limit to top 5 queries
            try:
                products = await self.shopping_api.search_products(
                    query=query_info['query'],
                    category=query_info['category'],
                    max_results=max_items_per_category
                )
                
                if products:
                    category_name = query_info['category'] or 'similar_items'
                    if category_name not in recommendations:
                        recommendations[category_name] = []
                    
                    # Add confidence score to products
                    for product in products:
                        product['recommendation_confidence'] = query_info['confidence']
                        if product not in recommendations[category_name]:
                            recommendations[category_name].append(product)
                    
                    # Limit items per category
                    recommendations[category_name] = recommendations[category_name][:max_items_per_category]
                    
            except Exception as e:
                logger.error(f"Error searching for {query_info['query']}: {e}")
        
        # Sort recommendations by confidence
        for category in recommendations:
            recommendations[category].sort(
                key=lambda x: x.get('recommendation_confidence', 0), 
                reverse=True
            )
        
        return recommendations
    
    async def get_outfit_recommendations(self, 
                                       analysis_result: Dict[str, Any],
                                       occasion: str = "casual") -> List[Dict[str, Any]]:
        """
        Get complete outfit recommendations based on analysis and occasion.
        
        Args:
            analysis_result: Result from fashion analysis
            occasion: Type of occasion (casual, formal, business, etc.)
            
        Returns:
            List of complete outfit recommendations
        """
        outfits = []
        
        # Define outfit templates based on occasion
        outfit_templates = {
            "casual": [
                {"top": "shirt", "bottom": "pants", "shoes": "sneakers"},
                {"dress": "dress", "shoes": "loafers"},
                {"top": "shirt", "bottom": "jeans", "shoes": "shoes"}
            ],
            "formal": [
                {"top": "blazer", "bottom": "pants", "shoes": "loafers"},
                {"dress": "dress", "shoes": "heels", "jacket": "blazer"},
            ],
            "business": [
                {"top": "shirt", "bottom": "pants", "jacket": "blazer", "shoes": "loafers"},
                {"dress": "dress", "jacket": "jacket", "shoes": "heels"}
            ]
        }
        
        templates = outfit_templates.get(occasion, outfit_templates["casual"])
        
        for template in templates[:2]:  # Limit to 2 outfit suggestions
            outfit = {"occasion": occasion, "items": []}
            
            for item_type, category in template.items():
                try:
                    products = await self.shopping_api.search_products(
                        query=category,
                        category=category,
                        max_results=1
                    )
                    if products:
                        outfit["items"].append({
                            "type": item_type,
                            "product": products[0]
                        })
                except Exception as e:
                    logger.error(f"Error getting {item_type} for outfit: {e}")
            
            if outfit["items"]:
                # Calculate total outfit price
                total_price = 0
                for item in outfit["items"]:
                    price_str = item["product"].get("price", "$0")
                    try:
                        price = float(price_str.replace("$", "").replace(",", ""))
                        total_price += price
                    except:
                        pass
                
                outfit["total_price"] = f"${total_price:.2f}"
                outfits.append(outfit)
        
        return outfits
