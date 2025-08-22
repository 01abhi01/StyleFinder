import os
import logging
from typing import Dict, List, Any, Optional, Union, Tuple
from PIL import Image
import numpy as np
from datetime import datetime
import json

from .vision.encoders import MultiModalEncoder, FashionAttributeExtractor
from .vector_store.chroma_store import ChromaFashionStore
from .vector_store.faiss_store import FAISSFashionStore
from .llm.claude_client import ClaudeFashionAnalyst
from .shopping.shopping_api import ShoppingRecommendationEngine
from .config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FashionRAG:
    """
    Complete Multimodal RAG System for Fashion Analysis
    
    This system combines:
    - Computer Vision: Multi-modal feature extraction from fashion images
    - Vector Similarity Search: Efficient retrieval of similar fashion items
    - LLM Analysis: Detailed fashion insights using Claude API
    """
    
    def __init__(self,
                 vector_store_type: str = "chroma",  # "chroma" or "faiss"
                 use_multimodal_encoder: bool = True,
                 anthropic_api_key: str = None):
        """
        Initialize the Fashion RAG system.
        
        Args:
            vector_store_type: Type of vector store to use ("chroma" or "faiss")
            use_multimodal_encoder: Whether to use multimodal encoding
            anthropic_api_key: API key for Claude (optional, can be set in .env)
        """
        self.vector_store_type = vector_store_type
        self.use_multimodal_encoder = use_multimodal_encoder
        
        logger.info("Initializing Fashion RAG System...")
        
        # Initialize components
        self._init_encoders()
        self._init_vector_store()
        self._init_llm(anthropic_api_key)
        self._init_shopping_api()
        
        logger.info("Fashion RAG System initialized successfully!")
    
    def _init_encoders(self):
        """Initialize vision encoders."""
        logger.info("Loading vision encoders...")
        
        if self.use_multimodal_encoder:
            self.encoder = MultiModalEncoder(use_clip=True, use_fashion_model=True)
        else:
            from .vision.encoders import CLIPEncoder
            self.encoder = CLIPEncoder()
        
        # Initialize attribute extractor
        self.attribute_extractor = FashionAttributeExtractor()
        
        logger.info("Vision encoders loaded successfully")
    
    def _init_vector_store(self):
        """Initialize vector store."""
        logger.info(f"Initializing {self.vector_store_type} vector store...")
        
        if self.vector_store_type.lower() == "chroma":
            self.vector_store = ChromaFashionStore()
        elif self.vector_store_type.lower() == "faiss":
            self.vector_store = FAISSFashionStore()
        else:
            raise ValueError(f"Unsupported vector store type: {self.vector_store_type}")
        
        logger.info("Vector store initialized successfully")
    
    def _init_llm(self, api_key: str = None):
        """Initialize Claude LLM client."""
        logger.info("Initializing Claude LLM client...")
        
        try:
            self.llm = ClaudeFashionAnalyst(api_key=api_key)
            logger.info("Claude LLM client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Claude client: {e}")
            self.llm = None
    
    def _init_shopping_api(self):
        """Initialize shopping recommendation engine."""
        logger.info("Initializing shopping recommendation engine...")
        
        try:
            self.shopping_engine = ShoppingRecommendationEngine(use_real_api=False)
            logger.info("Shopping recommendation engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize shopping engine: {e}")
            self.shopping_engine = None
    
    def add_fashion_item(self,
                        item_id: str,
                        image_path: str,
                        metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Add a fashion item to the knowledge base.
        
        Args:
            item_id: Unique identifier for the item
            image_path: Path to the fashion item image
            metadata: Additional metadata about the item
            
        Returns:
            Dict containing success status and extracted information
        """
        try:
            logger.info(f"Adding fashion item {item_id}...")
            
            # Load and process image
            image = Image.open(image_path).convert("RGB")
            
            # Extract visual features
            embedding = self.encoder.encode_image(image)
            
            # Extract fashion attributes
            attributes = self.attribute_extractor.extract_all_attributes(image)
            
            # Prepare metadata
            item_metadata = metadata.copy() if metadata else {}
            item_metadata.update({
                "image_path": image_path,
                "category": attributes["category"]["category"],
                "category_confidence": attributes["category"]["confidence"],
                "style": attributes["style"]["style"],
                "style_confidence": attributes["style"]["confidence"],
                "primary_color": attributes["colors"]["primary_color"],
                "secondary_colors": attributes["colors"]["secondary_colors"],
                "added_timestamp": datetime.now().isoformat()
            })
            
            # Add to vector store
            self.vector_store.add_item(
                item_id=item_id,
                embedding=embedding,
                metadata=item_metadata,
                image_path=image_path
            )
            
            logger.info(f"Successfully added item {item_id}")
            
            return {
                "success": True,
                "item_id": item_id,
                "attributes": attributes,
                "metadata": item_metadata
            }
            
        except Exception as e:
            logger.error(f"Error adding item {item_id}: {e}")
            return {
                "success": False,
                "error": str(e),
                "item_id": item_id
            }
    
    def add_fashion_items_batch(self,
                               items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Add multiple fashion items to the knowledge base.
        
        Args:
            items: List of item dictionaries with 'id', 'image_path', and optional 'metadata'
            
        Returns:
            Dict containing batch processing results
        """
        try:
            logger.info(f"Adding batch of {len(items)} fashion items...")
            
            successful_items = []
            failed_items = []
            
            # Process items
            item_ids = []
            embeddings = []
            metadatas = []
            image_paths = []
            
            for item in items:
                try:
                    item_id = item["id"]
                    image_path = item["image_path"]
                    metadata = item.get("metadata", {})
                    
                    # Load and process image
                    image = Image.open(image_path).convert("RGB")
                    
                    # Extract features and attributes
                    embedding = self.encoder.encode_image(image)
                    attributes = self.attribute_extractor.extract_all_attributes(image)
                    
                    # Prepare metadata
                    item_metadata = metadata.copy()
                    item_metadata.update({
                        "image_path": image_path,
                        "category": attributes["category"]["category"],
                        "category_confidence": attributes["category"]["confidence"],
                        "style": attributes["style"]["style"],
                        "style_confidence": attributes["style"]["confidence"],
                        "primary_color": attributes["colors"]["primary_color"],
                        "secondary_colors": attributes["colors"]["secondary_colors"],
                        "added_timestamp": datetime.now().isoformat()
                    })
                    
                    item_ids.append(item_id)
                    embeddings.append(embedding)
                    metadatas.append(item_metadata)
                    image_paths.append(image_path)
                    
                    successful_items.append({
                        "item_id": item_id,
                        "attributes": attributes
                    })
                    
                except Exception as e:
                    logger.error(f"Error processing item {item.get('id', 'unknown')}: {e}")
                    failed_items.append({
                        "item": item,
                        "error": str(e)
                    })
            
            # Add to vector store in batch
            if item_ids:
                self.vector_store.add_items_batch(
                    item_ids=item_ids,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    image_paths=image_paths
                )
            
            logger.info(f"Batch processing complete: {len(successful_items)} successful, {len(failed_items)} failed")
            
            return {
                "success": True,
                "total_items": len(items),
                "successful_items": len(successful_items),
                "failed_items": len(failed_items),
                "successful_details": successful_items,
                "failed_details": failed_items
            }
            
        except Exception as e:
            logger.error(f"Error in batch processing: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_items": len(items)
            }
    
    def search_similar_items(self,
                           image_path: str,
                           top_k: int = None,
                           filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Search for similar fashion items.
        
        Args:
            image_path: Path to query image
            top_k: Number of similar items to return
            filters: Metadata filters to apply
            
        Returns:
            Dict containing similar items and their details
        """
        try:
            logger.info("Searching for similar fashion items...")
            
            # Process query image
            image = Image.open(image_path).convert("RGB")
            query_embedding = self.encoder.encode_image(image)
            
            # Extract query attributes for context
            query_attributes = self.attribute_extractor.extract_all_attributes(image)
            
            # Search in vector store
            search_results = self.vector_store.search_similar(
                query_embedding=query_embedding,
                top_k=top_k,
                filter_metadata=filters
            )
            
            # Format results
            similar_items = []
            for i, (item_id, distance, similarity, metadata) in enumerate(zip(
                search_results["ids"],
                search_results["distances"],
                search_results["similarities"],
                search_results["metadatas"]
            )):
                similar_items.append({
                    "rank": i + 1,
                    "item_id": item_id,
                    "similarity_score": similarity,
                    "distance": distance,
                    "metadata": metadata
                })
            
            logger.info(f"Found {len(similar_items)} similar items")
            
            return {
                "success": True,
                "query_attributes": query_attributes,
                "similar_items": similar_items,
                "total_found": len(similar_items)
            }
            
        except Exception as e:
            logger.error(f"Error searching similar items: {e}")
            return {
                "success": False,
                "error": str(e),
                "similar_items": []
            }
    
    def analyze_image(self,
                     image_path: str,
                     include_similar_search: bool = True,
                     include_llm_analysis: bool = True,
                     top_k: int = 5) -> Dict[str, Any]:
        """
        Complete fashion analysis of an image.
        
        Args:
            image_path: Path to the image to analyze
            include_similar_search: Whether to search for similar items
            include_llm_analysis: Whether to include Claude LLM analysis
            top_k: Number of similar items to find
            
        Returns:
            Comprehensive analysis results
        """
        try:
            logger.info(f"Performing complete analysis of {image_path}...")
            
            # Load image
            image = Image.open(image_path).convert("RGB")
            
            # Extract attributes
            attributes = self.attribute_extractor.extract_all_attributes(image)
            
            results = {
                "success": True,
                "image_path": image_path,
                "attributes": attributes,
                "timestamp": datetime.now().isoformat()
            }
            
            # Search for similar items
            if include_similar_search:
                search_results = self.search_similar_items(
                    image_path=image_path,
                    top_k=top_k
                )
                results["similar_items"] = search_results.get("similar_items", [])
            
            # LLM analysis
            if include_llm_analysis and self.llm:
                # Single item analysis
                llm_analysis = self.llm.analyze_single_item(
                    image=image,
                    context=f"Detected attributes: Category: {attributes['category']['category']}, "
                           f"Style: {attributes['style']['style']}, "
                           f"Primary Color: {attributes['colors']['primary_color']}"
                )
                results["llm_analysis"] = llm_analysis
                
                # Generate outfit recommendations if similar items found
                if include_similar_search and results.get("similar_items"):
                    outfit_recommendations = self.llm.generate_outfit_recommendations(
                        base_item=image,
                        similar_items=results["similar_items"][:5],
                        style_preference=attributes['style']['style']
                    )
                    results["outfit_recommendations"] = outfit_recommendations
            
            # Add shopping recommendations
            if self.shopping_engine:
                try:
                    # Prepare analysis result for shopping API
                    shopping_analysis = {
                        'detected_items': [{'category': attributes['category']['category'], 'confidence': attributes['category']['confidence']}],
                        'style_attributes': {'overall_style': attributes['style']['style']},
                        'colors': [attributes['colors']['primary_color']]
                    }
                    
                    # Get shopping recommendations
                    import asyncio
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    
                    shopping_recommendations = loop.run_until_complete(
                        self.shopping_engine.get_fashion_recommendations(shopping_analysis)
                    )
                    results["shopping_recommendations"] = shopping_recommendations
                    
                    # Get complete outfit suggestions
                    outfit_suggestions = loop.run_until_complete(
                        self.shopping_engine.get_outfit_recommendations(shopping_analysis, "casual")
                    )
                    results["outfit_suggestions"] = outfit_suggestions
                    
                    loop.close()
                    
                except Exception as e:
                    logger.error(f"Error getting shopping recommendations: {e}")
                    results["shopping_recommendations"] = {}
                    results["outfit_suggestions"] = []
            
            logger.info("Complete analysis finished successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error in complete analysis: {e}")
            return {
                "success": False,
                "error": str(e),
                "image_path": image_path
            }
    
    def get_style_recommendations(self,
                                user_query: str,
                                style_preferences: Dict[str, Any] = None,
                                include_items: bool = True) -> Dict[str, Any]:
        """
        Get personalized style recommendations based on user query.
        
        Args:
            user_query: User's style question or request
            style_preferences: User's style preferences
            include_items: Whether to include relevant items from catalog
            
        Returns:
            Style recommendations and advice
        """
        try:
            logger.info("Generating style recommendations...")
            
            if not self.llm:
                return {
                    "success": False,
                    "error": "LLM client not available",
                    "advice": ""
                }
            
            context_items = []
            
            # If including items, try to find relevant ones based on query
            if include_items:
                try:
                    # Use text encoding to find relevant items
                    if hasattr(self.encoder, 'encode_text'):
                        query_embedding = self.encoder.encode_text(user_query)
                        search_results = self.vector_store.search_similar(
                            query_embedding=query_embedding,
                            top_k=10
                        )
                        context_items = search_results.get("metadatas", [])
                except Exception as e:
                    logger.warning(f"Could not search for context items: {e}")
            
            # Get LLM advice
            advice_result = self.llm.get_styling_advice(
                user_query=user_query,
                context_items=context_items,
                user_preferences=style_preferences
            )
            
            return {
                "success": True,
                "query": user_query,
                "advice": advice_result.get("advice", ""),
                "context_items_count": len(context_items),
                "preferences_used": style_preferences is not None
            }
            
        except Exception as e:
            logger.error(f"Error generating style recommendations: {e}")
            return {
                "success": False,
                "error": str(e),
                "advice": ""
            }
    
    def analyze_collection_trends(self,
                                filters: Dict[str, Any] = None,
                                sample_size: int = 1000) -> Dict[str, Any]:
        """
        Analyze fashion trends in the collection.
        
        Args:
            filters: Metadata filters to apply
            sample_size: Maximum number of items to analyze
            
        Returns:
            Trend analysis results
        """
        try:
            logger.info("Analyzing collection trends...")
            
            # Get collection statistics
            stats = self.vector_store.get_collection_stats()
            
            # Get sample items for trend analysis
            if hasattr(self.vector_store, 'search_by_filters'):
                sample_results = self.vector_store.search_by_filters(
                    filter_metadata=filters or {},
                    limit=sample_size
                )
                items_data = [
                    {"metadata": metadata}
                    for metadata in sample_results.get("metadatas", [])
                ]
            else:
                # For FAISS, we'll use the metadata store directly
                items_data = [
                    {"metadata": metadata}
                    for metadata in list(self.vector_store.metadata_store.values())[:sample_size]
                ]
            
            results = {
                "success": True,
                "collection_stats": stats,
                "items_analyzed": len(items_data),
                "timestamp": datetime.now().isoformat()
            }
            
            # LLM trend analysis
            if self.llm and items_data:
                trend_analysis = self.llm.analyze_style_trends(
                    items_data=items_data,
                    time_period="current"
                )
                results["trend_analysis"] = trend_analysis
            
            logger.info("Trend analysis completed")
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing trends: {e}")
            return {
                "success": False,
                "error": str(e),
                "collection_stats": {}
            }
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the fashion collection."""
        try:
            return self.vector_store.get_collection_stats()
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    def export_collection(self, export_path: str) -> Dict[str, Any]:
        """Export the fashion collection."""
        try:
            if hasattr(self.vector_store, 'export_collection'):
                self.vector_store.export_collection(export_path)
            elif hasattr(self.vector_store, 'export_data'):
                self.vector_store.export_data(export_path)
            else:
                raise NotImplementedError("Export not supported for this vector store")
            
            return {
                "success": True,
                "export_path": export_path,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error exporting collection: {e}")
            return {
                "success": False,
                "error": str(e)
            }
