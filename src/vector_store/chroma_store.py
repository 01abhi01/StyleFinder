import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
import os
import json
from datetime import datetime

from ..config import settings

logger = logging.getLogger(__name__)

class ChromaFashionStore:
    """ChromaDB-based vector store for fashion items."""
    
    def __init__(self, persist_directory: str = None, collection_name: str = "fashion_items"):
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name
        
        # Ensure directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
        logger.info(f"Initialized ChromaDB store at {self.persist_directory}")
    
    def _get_or_create_collection(self):
        """Get existing collection or create new one."""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
        except Exception:
            # Collection doesn't exist, create it
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Fashion items vector store", "hnsw:space": "cosine"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
        
        return collection
    
    def add_item(self, 
                 item_id: str,
                 embedding: Union[np.ndarray, List[float]],
                 metadata: Dict[str, Any],
                 image_path: Optional[str] = None) -> None:
        """Add a fashion item to the store."""
        try:
            # Convert numpy array to list if needed
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()
            
            # Prepare metadata
            metadata_copy = metadata.copy()
            metadata_copy["added_at"] = datetime.now().isoformat()
            if image_path:
                metadata_copy["image_path"] = image_path
            
            # Add to collection
            self.collection.add(
                embeddings=[embedding],
                metadatas=[metadata_copy],
                ids=[item_id]
            )
            
            logger.debug(f"Added item {item_id} to ChromaDB")
            
        except Exception as e:
            logger.error(f"Error adding item {item_id}: {e}")
            raise
    
    def add_items_batch(self,
                       item_ids: List[str],
                       embeddings: Union[np.ndarray, List[List[float]]],
                       metadatas: List[Dict[str, Any]],
                       image_paths: Optional[List[str]] = None) -> None:
        """Add multiple fashion items to the store."""
        try:
            # Convert numpy array to list if needed
            if isinstance(embeddings, np.ndarray):
                embeddings = embeddings.tolist()
            
            # Prepare metadatas
            processed_metadatas = []
            for i, metadata in enumerate(metadatas):
                metadata_copy = metadata.copy()
                metadata_copy["added_at"] = datetime.now().isoformat()
                if image_paths and i < len(image_paths):
                    metadata_copy["image_path"] = image_paths[i]
                processed_metadatas.append(metadata_copy)
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                metadatas=processed_metadatas,
                ids=item_ids
            )
            
            logger.info(f"Added {len(item_ids)} items to ChromaDB")
            
        except Exception as e:
            logger.error(f"Error adding batch items: {e}")
            raise
    
    def search_similar(self,
                      query_embedding: Union[np.ndarray, List[float]],
                      top_k: int = None,
                      filter_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Search for similar fashion items."""
        try:
            top_k = top_k or settings.top_k
            
            # Convert numpy array to list if needed
            if isinstance(query_embedding, np.ndarray):
                query_embedding = query_embedding.tolist()
            
            # Prepare where clause for filtering
            where_clause = None
            if filter_metadata:
                where_clause = {}
                for key, value in filter_metadata.items():
                    if isinstance(value, list):
                        where_clause[key] = {"$in": value}
                    else:
                        where_clause[key] = value
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause,
                include=["metadatas", "distances"]
            )
            
            # Format results
            formatted_results = {
                "ids": results["ids"][0] if results["ids"] else [],
                "distances": results["distances"][0] if results["distances"] else [],
                "metadatas": results["metadatas"][0] if results["metadatas"] else [],
                "similarities": [1 - d for d in (results["distances"][0] if results["distances"] else [])]
            }
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching similar items: {e}")
            raise
    
    def search_by_filters(self,
                         filter_metadata: Dict[str, Any],
                         limit: int = 100) -> Dict[str, Any]:
        """Search items by metadata filters only."""
        try:
            # Prepare where clause
            where_clause = {}
            for key, value in filter_metadata.items():
                if isinstance(value, list):
                    where_clause[key] = {"$in": value}
                else:
                    where_clause[key] = value
            
            # Get all items matching filters
            results = self.collection.get(
                where=where_clause,
                limit=limit,
                include=["metadatas"]
            )
            
            return {
                "ids": results["ids"],
                "metadatas": results["metadatas"]
            }
            
        except Exception as e:
            logger.error(f"Error searching by filters: {e}")
            raise
    
    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific item by ID."""
        try:
            results = self.collection.get(
                ids=[item_id],
                include=["metadatas"]
            )
            
            if results["ids"]:
                return {
                    "id": results["ids"][0],
                    "metadata": results["metadatas"][0]
                }
            return None
            
        except Exception as e:
            logger.error(f"Error getting item {item_id}: {e}")
            return None
    
    def update_item_metadata(self, item_id: str, metadata: Dict[str, Any]) -> None:
        """Update metadata for an existing item."""
        try:
            # Get current item
            current_item = self.get_item(item_id)
            if not current_item:
                raise ValueError(f"Item {item_id} not found")
            
            # Merge metadata
            updated_metadata = current_item["metadata"].copy()
            updated_metadata.update(metadata)
            updated_metadata["updated_at"] = datetime.now().isoformat()
            
            # Update in collection
            self.collection.update(
                ids=[item_id],
                metadatas=[updated_metadata]
            )
            
            logger.debug(f"Updated metadata for item {item_id}")
            
        except Exception as e:
            logger.error(f"Error updating item {item_id}: {e}")
            raise
    
    def delete_item(self, item_id: str) -> None:
        """Delete an item from the store."""
        try:
            self.collection.delete(ids=[item_id])
            logger.debug(f"Deleted item {item_id}")
        except Exception as e:
            logger.error(f"Error deleting item {item_id}: {e}")
            raise
    
    def delete_items_batch(self, item_ids: List[str]) -> None:
        """Delete multiple items from the store."""
        try:
            self.collection.delete(ids=item_ids)
            logger.info(f"Deleted {len(item_ids)} items")
        except Exception as e:
            logger.error(f"Error deleting batch items: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            count = self.collection.count()
            
            # Get sample of items to analyze categories
            sample_results = self.collection.get(
                limit=min(1000, count),
                include=["metadatas"]
            )
            
            # Analyze categories
            categories = {}
            styles = {}
            colors = {}
            
            for metadata in sample_results["metadatas"]:
                # Count categories
                category = metadata.get("category", "unknown")
                categories[category] = categories.get(category, 0) + 1
                
                # Count styles
                style = metadata.get("style", "unknown")
                styles[style] = styles.get(style, 0) + 1
                
                # Count colors
                color = metadata.get("primary_color", "unknown")
                colors[color] = colors.get(color, 0) + 1
            
            return {
                "total_items": count,
                "categories": categories,
                "styles": styles,
                "colors": colors,
                "collection_name": self.collection_name
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"total_items": 0, "error": str(e)}
    
    def export_collection(self, export_path: str) -> None:
        """Export collection data to JSON file."""
        try:
            # Get all items
            results = self.collection.get(include=["metadatas"])
            
            export_data = {
                "collection_name": self.collection_name,
                "export_date": datetime.now().isoformat(),
                "total_items": len(results["ids"]),
                "items": [
                    {
                        "id": item_id,
                        "metadata": metadata
                    }
                    for item_id, metadata in zip(results["ids"], results["metadatas"])
                ]
            }
            
            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"Exported collection to {export_path}")
            
        except Exception as e:
            logger.error(f"Error exporting collection: {e}")
            raise
    
    def clear_collection(self) -> None:
        """Clear all items from the collection."""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Fashion items vector store"}
            )
            logger.info(f"Cleared collection {self.collection_name}")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            raise
