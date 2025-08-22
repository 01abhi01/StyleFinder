import anthropic
from typing import List, Dict, Any, Optional, Union
import logging
import json
import base64
from PIL import Image
import io

from ..config import settings

logger = logging.getLogger(__name__)

class ClaudeFashionAnalyst:
    """Claude-based fashion analysis and recommendation system."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or settings.anthropic_api_key
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
        
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = "claude-3-5-sonnet-20241022"  # Latest Claude model
        
        # Fashion analysis prompts
        self.system_prompts = {
            "fashion_analyst": """You are a world-class fashion analyst and stylist with deep expertise in:
- Fashion history and trends
- Color theory and coordination
- Style categorization and analysis
- Brand recognition and positioning
- Seasonal appropriateness
- Occasion-based styling
- Body type and fit analysis
- Cultural and demographic fashion insights

You provide detailed, accurate, and insightful fashion analysis while being helpful and engaging.""",
            
            "style_recommender": """You are an expert fashion stylist and personal shopper. You excel at:
- Creating complete outfit recommendations
- Suggesting style alternatives and variations
- Providing styling tips and techniques
- Recommending complementary pieces
- Advising on styling for different occasions
- Understanding individual style preferences
- Budget-conscious fashion recommendations

Your recommendations are practical, stylish, and tailored to the user's needs.""",
            
            "trend_analyst": """You are a fashion trend forecaster and industry analyst. You specialize in:
- Current and emerging fashion trends
- Seasonal trend analysis
- Celebrity and influencer style impact
- Street style and cultural movements
- Brand trend analysis
- Historical fashion context
- Future trend predictions
- Market and consumer behavior insights

You provide trend insights that are current, well-researched, and actionable."""
        }
    
    def _encode_image_to_base64(self, image: Union[str, Image.Image]) -> str:
        """Convert image to base64 string for Claude API."""
        try:
            if isinstance(image, str):
                # If string, assume it's a file path
                with open(image, "rb") as image_file:
                    return base64.b64encode(image_file.read()).decode('utf-8')
            elif isinstance(image, Image.Image):
                # If PIL Image, convert to bytes
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG')
                return base64.b64encode(buffer.getvalue()).decode('utf-8')
            else:
                raise ValueError("Image must be file path or PIL Image")
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            raise
    
    def analyze_single_item(self, 
                           image: Union[str, Image.Image],
                           context: Optional[str] = None,
                           focus_areas: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analyze a single fashion item in detail."""
        try:
            # Encode image
            image_b64 = self._encode_image_to_base64(image)
            
            # Build prompt
            analysis_areas = focus_areas or [
                "category", "style", "colors", "materials", "fit", 
                "occasion", "season", "trends", "styling_tips"
            ]
            
            prompt = f"""Analyze this fashion item in detail. Provide comprehensive analysis for the following areas:
{', '.join(analysis_areas)}

Please structure your response as a JSON object with the following keys:
- category: The main fashion category (e.g., "dress", "blazer", "sneakers")
- subcategory: More specific categorization
- style: Style classification (e.g., "casual", "formal", "bohemian")
- colors: Detailed color analysis including primary, secondary, and accent colors
- materials: Apparent materials and textures
- fit: Fit characteristics and silhouette
- occasion: Appropriate occasions for wearing
- season: Seasonal appropriateness
- current_trends: How it relates to current fashion trends
- styling_suggestions: Specific styling tips and recommendations
- complementary_pieces: What items would pair well with this
- target_demographic: Who this item would appeal to most
- price_range_estimate: Estimated price range based on appearance
- brand_style_similarity: What brands or designers this resembles
- versatility_score: How versatile this piece is (1-10)
- trend_longevity: How long this style might remain relevant

{f'Additional context: {context}' if context else ''}

Provide detailed, professional analysis as if you're a fashion expert consulting for a high-end fashion magazine."""
            
            # Make API call
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                system=self.system_prompts["fashion_analyst"],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image_b64
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ]
            )
            
            # Parse response
            response_text = response.content[0].text
            
            # Try to extract JSON from response
            try:
                # Look for JSON in the response
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    json_str = response_text[start_idx:end_idx]
                    analysis = json.loads(json_str)
                else:
                    # If no JSON found, structure the response
                    analysis = {"raw_analysis": response_text}
            except json.JSONDecodeError:
                analysis = {"raw_analysis": response_text}
            
            return {
                "success": True,
                "analysis": analysis,
                "model_used": self.model
            }
            
        except Exception as e:
            logger.error(f"Error analyzing single item: {e}")
            return {
                "success": False,
                "error": str(e),
                "analysis": {}
            }
    
    def compare_items(self, 
                     images: List[Union[str, Image.Image]],
                     comparison_criteria: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare multiple fashion items."""
        try:
            if len(images) < 2:
                raise ValueError("At least 2 images required for comparison")
            
            # Encode images
            encoded_images = []
            for i, image in enumerate(images):
                image_b64 = self._encode_image_to_base64(image)
                encoded_images.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64
                    }
                })
            
            criteria = comparison_criteria or [
                "style_similarity", "color_coordination", "occasion_appropriateness",
                "trend_relevance", "versatility", "quality_comparison"
            ]
            
            prompt = f"""Compare these {len(images)} fashion items across the following criteria:
{', '.join(criteria)}

Analyze:
1. Similarities and differences in style
2. How well they coordinate together
3. Which pieces are more versatile
4. Trend relevance of each item
5. Styling combinations and outfit potential
6. Target audience for each piece
7. Seasonal and occasion appropriateness
8. Overall fashion merit and recommendation

Provide your analysis in a structured format discussing each item and their relationships."""
            
            # Create message content
            message_content = encoded_images + [
                {
                    "type": "text",
                    "text": prompt
                }
            ]
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2500,
                system=self.system_prompts["fashion_analyst"],
                messages=[
                    {
                        "role": "user",
                        "content": message_content
                    }
                ]
            )
            
            return {
                "success": True,
                "comparison": response.content[0].text,
                "items_count": len(images),
                "model_used": self.model
            }
            
        except Exception as e:
            logger.error(f"Error comparing items: {e}")
            return {
                "success": False,
                "error": str(e),
                "comparison": ""
            }
    
    def generate_outfit_recommendations(self,
                                      base_item: Union[str, Image.Image],
                                      similar_items: List[Dict[str, Any]],
                                      occasion: Optional[str] = None,
                                      style_preference: Optional[str] = None) -> Dict[str, Any]:
        """Generate complete outfit recommendations based on a base item and similar items."""
        try:
            # Encode base item image
            base_image_b64 = self._encode_image_to_base64(base_item)
            
            # Prepare similar items information
            similar_items_text = "\n".join([
                f"Item {i+1}: Category: {item.get('category', 'unknown')}, "
                f"Style: {item.get('style', 'unknown')}, "
                f"Colors: {item.get('primary_color', 'unknown')}, "
                f"Description: {item.get('description', 'No description')}"
                for i, item in enumerate(similar_items[:5])  # Limit to top 5
            ])
            
            prompt = f"""Based on this base fashion item and the following similar items from the catalog, 
create complete outfit recommendations:

SIMILAR ITEMS FROM CATALOG:
{similar_items_text}

{f'OCCASION: {occasion}' if occasion else ''}
{f'STYLE PREFERENCE: {style_preference}' if style_preference else ''}

Please provide:

1. **Complete Outfit Ideas** (3-5 different outfits):
   - List all pieces needed for each outfit
   - Explain why each combination works
   - Specify which catalog items to use

2. **Styling Instructions**:
   - How to put the outfits together
   - Specific styling tips and techniques
   - Accessories and finishing touches

3. **Occasion Appropriateness**:
   - Which outfits work for which occasions
   - Any modifications needed for different settings

4. **Color Coordination**:
   - Color theory behind the combinations
   - Alternative color options

5. **Shopping Recommendations**:
   - Which catalog items to prioritize
   - Additional pieces that might be needed
   - Budget considerations

Make your recommendations practical and achievable using the available catalog items."""
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=3000,
                system=self.system_prompts["style_recommender"],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base_image_b64
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ]
            )
            
            return {
                "success": True,
                "recommendations": response.content[0].text,
                "base_item_analyzed": True,
                "similar_items_count": len(similar_items),
                "model_used": self.model
            }
            
        except Exception as e:
            logger.error(f"Error generating outfit recommendations: {e}")
            return {
                "success": False,
                "error": str(e),
                "recommendations": ""
            }
    
    def analyze_style_trends(self,
                           items_data: List[Dict[str, Any]],
                           time_period: Optional[str] = None) -> Dict[str, Any]:
        """Analyze fashion trends from a collection of items."""
        try:
            # Prepare items summary
            items_summary = []
            categories = {}
            styles = {}
            colors = {}
            
            for item in items_data:
                metadata = item.get('metadata', {})
                
                # Count categories
                category = metadata.get('category', 'unknown')
                categories[category] = categories.get(category, 0) + 1
                
                # Count styles  
                style = metadata.get('style', 'unknown')
                styles[style] = styles.get(style, 0) + 1
                
                # Count colors
                color = metadata.get('primary_color', 'unknown')
                colors[color] = colors.get(color, 0) + 1
                
                # Add to summary
                items_summary.append(f"Category: {category}, Style: {style}, Color: {color}")
            
            items_text = "\\n".join(items_summary[:50])  # Limit for token efficiency
            
            prompt = f"""Analyze the fashion trends in this collection of {len(items_data)} items:

CATEGORY DISTRIBUTION:
{json.dumps(categories, indent=2)}

STYLE DISTRIBUTION:
{json.dumps(styles, indent=2)}

COLOR DISTRIBUTION:
{json.dumps(colors, indent=2)}

SAMPLE ITEMS:
{items_text}

{f'TIME PERIOD CONTEXT: {time_period}' if time_period else ''}

Please provide a comprehensive trend analysis including:

1. **Dominant Trends**:
   - Most popular categories and styles
   - Emerging patterns in the data
   - Color trends and palettes

2. **Market Insights**:
   - What the distribution tells us about the target market
   - Seasonal trends (if applicable)
   - Demographics and lifestyle implications

3. **Fashion Direction**:
   - Where these trends might be heading
   - Influences driving these trends
   - Comparison to current fashion landscape

4. **Business Recommendations**:
   - What categories to focus on
   - Potential gaps in the collection
   - Opportunities for expansion

5. **Styling Insights**:
   - How these trends work together
   - Key pieces for trend-conscious consumers
   - Timeless vs. trendy elements

Provide strategic insights as if you're consulting for a fashion brand or retailer."""
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2500,
                system=self.system_prompts["trend_analyst"],
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            return {
                "success": True,
                "trend_analysis": response.content[0].text,
                "items_analyzed": len(items_data),
                "categories_found": len(categories),
                "styles_found": len(styles),
                "colors_found": len(colors),
                "model_used": self.model
            }
            
        except Exception as e:
            logger.error(f"Error analyzing trends: {e}")
            return {
                "success": False,
                "error": str(e),
                "trend_analysis": ""
            }
    
    def get_styling_advice(self,
                          user_query: str,
                          context_items: Optional[List[Dict[str, Any]]] = None,
                          user_preferences: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Provide personalized styling advice based on user query."""
        try:
            context_text = ""
            if context_items:
                context_text = "RELEVANT ITEMS FROM CATALOG:\\n"
                for i, item in enumerate(context_items[:10]):
                    metadata = item.get('metadata', {})
                    context_text += f"Item {i+1}: {metadata.get('category', 'unknown')} - "
                    context_text += f"{metadata.get('style', 'unknown')} - "
                    context_text += f"{metadata.get('primary_color', 'unknown')}\\n"
            
            preferences_text = ""
            if user_preferences:
                preferences_text = f"USER PREFERENCES:\\n{json.dumps(user_preferences, indent=2)}\\n"
            
            prompt = f"""USER QUESTION: {user_query}

{context_text}

{preferences_text}

Please provide helpful, personalized styling advice that addresses the user's specific question. 
Consider their preferences and any relevant items from the catalog. Be practical, specific, 
and encouraging in your response.

Structure your advice to be actionable and easy to follow."""
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=self.system_prompts["style_recommender"],
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            return {
                "success": True,
                "advice": response.content[0].text,
                "query": user_query,
                "model_used": self.model
            }
            
        except Exception as e:
            logger.error(f"Error getting styling advice: {e}")
            return {
                "success": False,
                "error": str(e),
                "advice": "I apologize, but I'm unable to provide styling advice at the moment."
            }
