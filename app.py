import streamlit as st
import requests
import json
from PIL import Image, ImageDraw, ImageFont
import io
import base64
from typing import Dict, Any, List
import os

# Page configuration
st.set_page_config(
    page_title="Fashion Style Finder",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #FF6B6B;
    text-align: center;
    margin-bottom: 2rem;
}

.section-header {
    font-size: 1.5rem;
    color: #4ECDC4;
    margin-top: 2rem;
    margin-bottom: 1rem;
}

.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #FF6B6B;
}

.similarity-score {
    font-size: 1.2rem;
    font-weight: bold;
    color: #FF6B6B;
}

.item-card {
    border: 1px solid #e0e0e0;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 0.5rem 0;
    background-color: white;
}
</style>
""", unsafe_allow_html=True)

# Constants
# Configuration
API_BASE_URL = "http://localhost:8000"

def create_placeholder_image(category: str = "fashion", color: str = "gray") -> Image.Image:
    """Create a placeholder image for fashion items."""
    width, height = 200, 250
    
    # Color mapping
    color_map = {
        "red": "#FF6B6B",
        "blue": "#4ECDC4", 
        "green": "#45B7D1",
        "black": "#2C3E50",
        "white": "#ECF0F1",
        "gray": "#95A5A6",
        "brown": "#D2691E",
        "pink": "#FF69B4",
        "yellow": "#F1C40F",
        "purple": "#9B59B6"
    }
    
    bg_color = color_map.get(color.lower(), "#95A5A6")
    
    # Create image
    img = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    
    # Try to use default font, fall back to basic if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    # Draw fashion icon placeholder
    icon_size = 60
    icon_x = (width - icon_size) // 2
    icon_y = (height - icon_size) // 2 - 20
    
    # Simple fashion icon (rectangle with some details)
    draw.rectangle([icon_x, icon_y, icon_x + icon_size, icon_y + icon_size], 
                  outline="white", width=3)
    
    # Add category text
    category_text = category.upper()
    bbox = draw.textbbox((0, 0), category_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_x = (width - text_width) // 2
    draw.text((text_x, icon_y + icon_size + 20), category_text, 
              fill="white", font=font)
    
    # Add "PLACEHOLDER" text
    placeholder_text = "PLACEHOLDER"
    bbox = draw.textbbox((0, 0), placeholder_text, font=small_font)
    text_width = bbox[2] - bbox[0]
    text_x = (width - text_width) // 2
    draw.text((text_x, height - 30), placeholder_text, 
              fill="white", font=small_font)
    
    return img  # Adjust as needed

# Helper functions
def check_api_health():
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def upload_image_to_api(image, endpoint, **kwargs):
    """Upload image to API endpoint."""
    try:
        # Convert PIL image to bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        
        files = {"file": ("image.jpg", img_byte_arr, "image/jpeg")}
        
        response = requests.post(f"{API_BASE_URL}/{endpoint}", files=files, data=kwargs)
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}

def display_fashion_item(item_data: Dict[str, Any], rank: int = None):
    """Display a fashion item in a nice format."""
    with st.container():
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Try to display image if path is available
            image_path = item_data.get("metadata", {}).get("image_path")
            metadata = item_data.get("metadata", {})
            
            if image_path and os.path.exists(image_path):
                try:
                    img = Image.open(image_path)
                    st.image(img, width=200)
                except:
                    # Create placeholder image
                    placeholder_img = create_placeholder_image(
                        metadata.get("category", "fashion"),
                        metadata.get("primary_color", "gray")
                    )
                    st.image(placeholder_img, width=200)
            else:
                # Create placeholder image
                placeholder_img = create_placeholder_image(
                    metadata.get("category", "fashion"),
                    metadata.get("primary_color", "gray")
                )
                st.image(placeholder_img, width=200)
        
        with col2:
            if rank:
                st.write(f"**Rank #{rank}**")
            
            metadata = item_data.get("metadata", {})
            
            st.write(f"**Item ID:** {item_data.get('item_id', 'N/A')}")
            st.write(f"**Category:** {metadata.get('category', 'Unknown')}")
            st.write(f"**Style:** {metadata.get('style', 'Unknown')}")
            st.write(f"**Primary Color:** {metadata.get('primary_color', 'Unknown')}")
            
            if "similarity_score" in item_data:
                st.markdown(f"<div class='similarity-score'>Similarity: {item_data['similarity_score']:.3f}</div>", 
                           unsafe_allow_html=True)
            
            # Additional metadata
            with st.expander("View more details"):
                st.json(metadata)


def display_shopping_recommendations(recommendations: Dict[str, List[Dict[str, Any]]]):
    """Display shopping recommendations in a nice format."""
    if not recommendations:
        st.info("No shopping recommendations available.")
        return
    
    st.subheader("🛍️ Shop Similar Items")
    
    for category, items in recommendations.items():
        if items:
            st.write(f"**{category.replace('_', ' ').title()}**")
            
            # Create columns for products
            cols = st.columns(min(len(items), 3))
            
            for idx, item in enumerate(items[:3]):  # Show max 3 items per row
                with cols[idx]:
                    # Product image (placeholder)
                    if item.get('image_url'):
                        st.image(item['image_url'], width=150)
                    else:
                        st.write("🖼️")
                    
                    # Product details
                    st.write(f"**{item.get('title', 'Unknown Item')}**")
                    st.write(f"*{item.get('brand', 'Unknown Brand')}*")
                    
                    # Price information
                    price = item.get('price', 'N/A')
                    original_price = item.get('original_price')
                    discount = item.get('discount')
                    
                    if discount:
                        st.write(f"~~{original_price}~~ **{price}** ({discount})")
                    else:
                        st.write(f"**{price}**")
                    
                    # Rating
                    rating = item.get('rating', 0)
                    reviews = item.get('reviews', 0)
                    if rating:
                        stars = "⭐" * int(rating)
                        st.write(f"{stars} ({reviews} reviews)")
                    
                    # Available options
                    sizes = item.get('available_sizes', [])
                    if sizes:
                        st.write(f"Sizes: {', '.join(sizes[:4])}")
                    
                    colors = item.get('colors', [])
                    if colors:
                        st.write(f"Colors: {', '.join(colors[:3])}")
                    
                    # Merchant and link
                    merchant = item.get('merchant', 'Unknown Store')
                    url = item.get('url', '#')
                    st.write(f"**{merchant}**")
                    
                    if url != '#':
                        st.link_button("View Product", url, use_container_width=True)
                    
                    st.divider()


def display_outfit_suggestions(outfit_suggestions: List[Dict[str, Any]]):
    """Display complete outfit suggestions."""
    if not outfit_suggestions:
        return
    
    st.subheader("👗 Complete Outfit Ideas")
    
    for idx, outfit in enumerate(outfit_suggestions):
        st.write(f"**Outfit {idx + 1}: {outfit.get('occasion', 'Casual').title()} Look**")
        
        # Display outfit items in columns
        items = outfit.get('items', [])
        if items:
            cols = st.columns(len(items))
            
            for col_idx, item_info in enumerate(items):
                with cols[col_idx]:
                    item_type = item_info.get('type', 'item').title()
                    product = item_info.get('product', {})
                    
                    st.write(f"**{item_type}**")
                    
                    # Product image
                    if product.get('image_url'):
                        st.image(product['image_url'], width=120)
                    else:
                        st.write("🖼️")
                    
                    # Product details
                    st.write(f"{product.get('title', 'Item')}")
                    st.write(f"*{product.get('brand', 'Brand')}*")
                    st.write(f"**{product.get('price', 'N/A')}**")
                    
                    # Link to product
                    url = product.get('url', '#')
                    if url != '#':
                        st.link_button("Buy", url, use_container_width=True)
            
            # Total price
            total_price = outfit.get('total_price', 'N/A')
            st.write(f"**Total Outfit Price: {total_price}**")
            
        st.divider()


# Main app
def main():
    st.markdown("<h1 class='main-header'>👗 Fashion Style Finder</h1>", unsafe_allow_html=True)
    
    # Check API status
    if not check_api_health():
        st.error("⚠️ Fashion AI API is not available. Please start the API server first.")
        st.code("uvicorn src.api:app --reload --port 8000")
        return
    
    st.success("✅ Connected to Fashion AI API")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a feature:",
        [
            "🔍 Analyze Fashion Item",
            "🔎 Search Similar Items", 
            "📸 Add Item to Catalog",
            "💡 Style Advice",
            "📊 Trend Analysis",
            "📈 Collection Stats"
        ]
    )
    
    # Main content based on selected page
    if page == "🔍 Analyze Fashion Item":
        analyze_fashion_item_page()
    elif page == "🔎 Search Similar Items":
        search_similar_items_page()
    elif page == "📸 Add Item to Catalog":
        add_item_page()
    elif page == "💡 Style Advice":
        style_advice_page()
    elif page == "📊 Trend Analysis":
        trend_analysis_page()
    elif page == "📈 Collection Stats":
        collection_stats_page()

def analyze_fashion_item_page():
    """Fashion item analysis page."""
    st.markdown("<h2 class='section-header'>Analyze Fashion Item</h2>", unsafe_allow_html=True)
    st.write("Upload a fashion item image for comprehensive AI analysis.")
    
    uploaded_file = st.file_uploader(
        "Choose a fashion image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of a fashion item for analysis"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Fashion Item", width=300)
        
        # Analysis options
        st.subheader("Analysis Options")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            include_similar = st.checkbox("Find Similar Items", value=True)
        with col2:
            include_llm = st.checkbox("AI Fashion Analysis", value=True)
        with col3:
            top_k = st.slider("Number of Similar Items", 1, 20, 5)
        
        if st.button("🔍 Analyze Fashion Item", type="primary"):
            with st.spinner("Analyzing fashion item..."):
                result = upload_image_to_api(
                    image, 
                    "analyze",
                    include_similar_search=include_similar,
                    include_llm_analysis=include_llm,
                    top_k=top_k
                )
                
                if result.get("success"):
                    # Display attributes
                    st.markdown("<h3 class='section-header'>Fashion Attributes</h3>", unsafe_allow_html=True)
                    
                    attributes = result.get("attributes", {})
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        category_info = attributes.get("category", {})
                        st.metric(
                            "Category", 
                            category_info.get("category", "Unknown"),
                            f"Confidence: {category_info.get('confidence', 0):.2f}"
                        )
                    
                    with col2:
                        style_info = attributes.get("style", {})
                        st.metric(
                            "Style", 
                            style_info.get("style", "Unknown"),
                            f"Confidence: {style_info.get('confidence', 0):.2f}"
                        )
                    
                    with col3:
                        colors_info = attributes.get("colors", {})
                        st.metric(
                            "Primary Color", 
                            colors_info.get("primary_color", "Unknown"),
                            f"Secondary: {', '.join(colors_info.get('secondary_colors', []))}"
                        )
                    
                    # Similar items
                    if include_similar and result.get("similar_items"):
                        st.markdown("<h3 class='section-header'>Similar Items</h3>", unsafe_allow_html=True)
                        
                        for item in result["similar_items"][:5]:
                            with st.expander(f"Similar Item #{item.get('rank', 'N/A')} - Similarity: {item.get('similarity_score', 0):.3f}"):
                                display_fashion_item(item)
                    
                    # LLM Analysis
                    if include_llm and result.get("llm_analysis"):
                        st.markdown("<h3 class='section-header'>AI Fashion Analysis</h3>", unsafe_allow_html=True)
                        
                        llm_result = result["llm_analysis"]
                        if llm_result.get("success"):
                            analysis = llm_result.get("analysis", {})
                            
                            if "raw_analysis" in analysis:
                                st.write(analysis["raw_analysis"])
                            else:
                                # Display structured analysis
                                for key, value in analysis.items():
                                    if isinstance(value, (str, int, float)):
                                        st.write(f"**{key.replace('_', ' ').title()}:** {value}")
                        else:
                            st.error(f"LLM Analysis failed: {llm_result.get('error', 'Unknown error')}")
                    
                    # Outfit recommendations
                    if result.get("outfit_recommendations"):
                        st.markdown("<h3 class='section-header'>Outfit Recommendations</h3>", unsafe_allow_html=True)
                        
                        outfit_result = result["outfit_recommendations"]
                        if outfit_result.get("success"):
                            st.write(outfit_result.get("recommendations", "No recommendations available"))
                        else:
                            st.error(f"Outfit recommendations failed: {outfit_result.get('error', 'Unknown error')}")
                    
                    # Shopping recommendations
                    if result.get("shopping_recommendations"):
                        display_shopping_recommendations(result["shopping_recommendations"])
                    
                    # Complete outfit suggestions
                    if result.get("outfit_suggestions"):
                        display_outfit_suggestions(result["outfit_suggestions"])
                
                else:
                    st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")

def search_similar_items_page():
    """Search similar items page."""
    st.markdown("<h2 class='section-header'>Search Similar Items</h2>", unsafe_allow_html=True)
    st.write("Find similar items in the catalog based on an uploaded image.")
    
    uploaded_file = st.file_uploader(
        "Choose a fashion image to search...", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Search Query Image", width=300)
        
        # Search options
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Number of Results", 1, 50, 10)
        
        with col2:
            # Filters
            st.subheader("Filters (Optional)")
            filter_category = st.selectbox("Category", ["Any"] + [
                "tops", "bottoms", "dresses", "outerwear", "shoes", 
                "accessories", "bags", "jewelry", "swimwear", "underwear"
            ])
            filter_style = st.selectbox("Style", ["Any"] + [
                "casual", "formal", "business", "party", "vintage", 
                "bohemian", "minimalist", "streetwear", "athletic", "elegant"
            ])
        
        if st.button("🔎 Search Similar Items", type="primary"):
            # Prepare filters
            filters = {}
            if filter_category != "Any":
                filters["category"] = filter_category
            if filter_style != "Any":
                filters["style"] = filter_style
            
            with st.spinner("Searching for similar items..."):
                result = upload_image_to_api(
                    image, 
                    "search",
                    top_k=top_k,
                    filters=json.dumps(filters) if filters else None
                )
                
                if result.get("success"):
                    similar_items = result.get("similar_items", [])
                    
                    if similar_items:
                        st.success(f"Found {len(similar_items)} similar items!")
                        
                        # Display results
                        for item in similar_items:
                            with st.container():
                                st.markdown("---")
                                display_fashion_item(item, item.get("rank"))
                    else:
                        st.info("No similar items found with the current filters.")
                else:
                    st.error(f"Search failed: {result.get('error', 'Unknown error')}")

def add_item_page():
    """Add item to catalog page."""
    st.markdown("<h2 class='section-header'>Add Item to Catalog</h2>", unsafe_allow_html=True)
    st.write("Add a new fashion item to the catalog with metadata.")
    
    uploaded_file = st.file_uploader(
        "Choose a fashion image...", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Fashion Item to Add", width=300)
        
        # Item details
        col1, col2 = st.columns(2)
        
        with col1:
            item_id = st.text_input("Item ID*", help="Unique identifier for this item")
            category = st.selectbox("Category", [
                "tops", "bottoms", "dresses", "outerwear", "shoes", 
                "accessories", "bags", "jewelry", "swimwear", "underwear"
            ])
            style = st.selectbox("Style", [
                "casual", "formal", "business", "party", "vintage", 
                "bohemian", "minimalist", "streetwear", "athletic", "elegant"
            ])
        
        with col2:
            brand = st.text_input("Brand (Optional)")
            price = st.number_input("Price (Optional)", min_value=0.0, step=0.01)
            description = st.text_area("Description (Optional)")
        
        # Additional metadata
        with st.expander("Additional Metadata"):
            season = st.selectbox("Season", ["Any", "Spring", "Summer", "Fall", "Winter"])
            occasion = st.selectbox("Occasion", ["Any", "Casual", "Work", "Party", "Formal", "Athletic"])
            size = st.text_input("Size")
            material = st.text_input("Material")
        
        if st.button("📸 Add to Catalog", type="primary"):
            if not item_id:
                st.error("Item ID is required!")
                return
                
            # Prepare metadata
            metadata = {
                "category": category,
                "style": style,
                "brand": brand,
                "price": price if price > 0 else None,
                "description": description,
                "season": season if season != "Any" else None,
                "occasion": occasion if occasion != "Any" else None,
                "size": size,
                "material": material
            }
            
            # Remove empty values
            metadata = {k: v for k, v in metadata.items() if v}
            
            with st.spinner("Adding item to catalog..."):
                result = upload_image_to_api(
                    image,
                    "add-item",
                    item_id=item_id,
                    metadata=json.dumps(metadata)
                )
                
                if result.get("success"):
                    st.success(f"✅ Successfully added item '{item_id}' to catalog!")
                    
                    # Display extracted attributes
                    attributes = result.get("attributes", {})
                    if attributes:
                        st.subheader("Auto-detected Attributes:")
                        st.json(attributes)
                else:
                    st.error(f"Failed to add item: {result.get('error', 'Unknown error')}")

def style_advice_page():
    """Style advice page."""
    st.markdown("<h2 class='section-header'>Get Style Advice</h2>", unsafe_allow_html=True)
    st.write("Ask our AI fashion expert for personalized style advice.")
    
    # Query input
    query = st.text_area(
        "What's your fashion question?",
        placeholder="E.g., 'What should I wear to a summer wedding?' or 'How can I style a black blazer for different occasions?'",
        height=100
    )
    
    # Style preferences
    with st.expander("Style Preferences (Optional)"):
        col1, col2 = st.columns(2)
        
        with col1:
            preferred_style = st.selectbox("Preferred Style", ["Any"] + [
                "casual", "formal", "business", "party", "vintage", 
                "bohemian", "minimalist", "streetwear", "athletic", "elegant"
            ])
            budget = st.selectbox("Budget Range", ["Any", "Budget-friendly", "Mid-range", "High-end"])
        
        with col2:
            occasion = st.selectbox("Main Occasion", ["Any", "Casual", "Work", "Party", "Formal", "Athletic"])
            body_type = st.text_input("Body Type/Fit Preferences (Optional)")
    
    include_items = st.checkbox("Include relevant items from catalog", value=True)
    
    if st.button("💡 Get Style Advice", type="primary"):
        if not query.strip():
            st.error("Please enter your fashion question!")
            return
        
        # Prepare preferences
        preferences = {}
        if preferred_style != "Any":
            preferences["style"] = preferred_style
        if budget != "Any":
            preferences["budget"] = budget
        if occasion != "Any":
            preferences["occasion"] = occasion
        if body_type:
            preferences["body_type"] = body_type
        
        with st.spinner("Getting style advice..."):
            try:
                response = requests.post(f"{API_BASE_URL}/style-advice", json={
                    "query": query,
                    "style_preferences": preferences if preferences else None,
                    "include_items": include_items
                })
                
                result = response.json()
                
                if result.get("success"):
                    st.markdown("<h3 class='section-header'>Style Expert Advice</h3>", unsafe_allow_html=True)
                    st.write(result.get("advice", "No advice available"))
                    
                    # Show context info
                    if result.get("context_items_count", 0) > 0:
                        st.info(f"Advice based on {result['context_items_count']} relevant items from catalog")
                else:
                    st.error(f"Failed to get advice: {result.get('error', 'Unknown error')}")
                    
            except Exception as e:
                st.error(f"Error getting style advice: {str(e)}")

def trend_analysis_page():
    """Trend analysis page."""
    st.markdown("<h2 class='section-header'>Fashion Trend Analysis</h2>", unsafe_allow_html=True)
    st.write("Analyze current fashion trends in the catalog.")
    
    # Analysis options
    col1, col2 = st.columns(2)
    
    with col1:
        sample_size = st.slider("Sample Size", 100, 5000, 1000, step=100)
    
    with col2:
        # Filters
        st.subheader("Filters (Optional)")
        filter_category = st.selectbox("Focus Category", ["All"] + [
            "tops", "bottoms", "dresses", "outerwear", "shoes", 
            "accessories", "bags", "jewelry", "swimwear", "underwear"
        ])
    
    if st.button("📊 Analyze Trends", type="primary"):
        # Prepare filters
        filters = {}
        if filter_category != "All":
            filters["category"] = filter_category
        
        with st.spinner("Analyzing fashion trends..."):
            try:
                response = requests.post(f"{API_BASE_URL}/analyze-trends", json={
                    "filters": filters if filters else None,
                    "sample_size": sample_size
                })
                
                result = response.json()
                
                if result.get("success"):
                    # Collection stats
                    stats = result.get("collection_stats", {})
                    if stats:
                        st.markdown("<h3 class='section-header'>Collection Overview</h3>", unsafe_allow_html=True)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Items", stats.get("total_items", 0))
                        with col2:
                            st.metric("Categories", len(stats.get("categories", {})))
                        with col3:
                            st.metric("Styles", len(stats.get("styles", {})))
                        
                        # Category distribution
                        if stats.get("categories"):
                            st.subheader("Category Distribution")
                            st.bar_chart(stats["categories"])
                        
                        # Style distribution
                        if stats.get("styles"):
                            st.subheader("Style Distribution")
                            st.bar_chart(stats["styles"])
                        
                        # Color distribution
                        if stats.get("colors"):
                            st.subheader("Color Distribution")
                            st.bar_chart(stats["colors"])
                    
                    # Trend analysis
                    trend_analysis = result.get("trend_analysis", {})
                    if trend_analysis and trend_analysis.get("success"):
                        st.markdown("<h3 class='section-header'>AI Trend Analysis</h3>", unsafe_allow_html=True)
                        st.write(trend_analysis.get("trend_analysis", "No analysis available"))
                    
                    st.info(f"Analysis based on {result.get('items_analyzed', 0)} items")
                    
                else:
                    st.error(f"Trend analysis failed: {result.get('error', 'Unknown error')}")
                    
            except Exception as e:
                st.error(f"Error analyzing trends: {str(e)}")

def collection_stats_page():
    """Collection statistics page."""
    st.markdown("<h2 class='section-header'>Collection Statistics</h2>", unsafe_allow_html=True)
    st.write("View detailed statistics about your fashion catalog.")
    
    if st.button("📈 Refresh Stats", type="primary"):
        with st.spinner("Loading collection statistics..."):
            try:
                response = requests.get(f"{API_BASE_URL}/collection-stats")
                stats = response.json()
                
                if "error" not in stats:
                    # Main metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Items", stats.get("total_items", 0))
                    with col2:
                        st.metric("Categories", len(stats.get("categories", {})))
                    with col3:
                        st.metric("Styles", len(stats.get("styles", {})))
                    with col4:
                        st.metric("Colors", len(stats.get("colors", {})))
                    
                    # Detailed breakdowns
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if stats.get("categories"):
                            st.subheader("Categories")
                            for category, count in sorted(stats["categories"].items(), key=lambda x: x[1], reverse=True):
                                st.write(f"**{category.title()}:** {count} items")
                    
                    with col2:
                        if stats.get("styles"):
                            st.subheader("Styles")
                            for style, count in sorted(stats["styles"].items(), key=lambda x: x[1], reverse=True):
                                st.write(f"**{style.title()}:** {count} items")
                    
                    # Charts
                    if stats.get("categories"):
                        st.subheader("Category Distribution")
                        st.bar_chart(stats["categories"])
                    
                    if stats.get("colors"):
                        st.subheader("Color Distribution")
                        st.bar_chart(stats["colors"])
                    
                    # Export option
                    st.markdown("---")
                    if st.button("💾 Export Collection Data"):
                        try:
                            export_response = requests.post(f"{API_BASE_URL}/export-collection")
                            export_result = export_response.json()
                            
                            if export_result.get("success"):
                                st.success(f"✅ Collection exported to: {export_result.get('export_path')}")
                            else:
                                st.error(f"Export failed: {export_result.get('error')}")
                        except Exception as e:
                            st.error(f"Export error: {str(e)}")
                    
                else:
                    st.error(f"Failed to load stats: {stats.get('error', 'Unknown error')}")
                    
            except Exception as e:
                st.error(f"Error loading collection stats: {str(e)}")

if __name__ == "__main__":
    main()
