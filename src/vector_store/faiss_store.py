import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
from datetime import datetime
import json

from ..config import settings

logger = logging.getLogger(__name__)

class FAISSFashionStore:
    """FAISS-based vector store for fashion items with metadata support."""
    
    def __init__(self, 
                 index_path: str = None,
                 dimension: int = None,
                 index_type: str = "IndexFlatIP"):  # Inner Product for cosine similarity
        
        self.index_path = index_path or settings.faiss_index_path
        self.dimension = dimension or settings.vector_dimension
        self.index_type = index_type
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Initialize FAISS index
        self.index = None
        self.metadata_store = {}  # Store metadata separately
        self.id_to_index_map = {}  # Map item IDs to FAISS indices
        self.index_to_id_map = {}  # Map FAISS indices to item IDs
        self.next_index = 0
        
        # Try to load existing index
        self._load_or_create_index()
        
        logger.info(f"Initialized FAISS store with dimension {self.dimension}")
    
    def _load_or_create_index(self):
        """Load existing index or create a new one."""
        index_file = f"{self.index_path}.index"
        metadata_file = f"{self.index_path}.metadata"
        mapping_file = f"{self.index_path}.mapping"
        
        if os.path.exists(index_file) and os.path.exists(metadata_file):
            try:
                # Load FAISS index
                self.index = faiss.read_index(index_file)
                
                # Load metadata
                with open(metadata_file, 'rb') as f:
                    self.metadata_store = pickle.load(f)
                
                # Load mappings
                with open(mapping_file, 'rb') as f:
                    mapping_data = pickle.load(f)
                    self.id_to_index_map = mapping_data['id_to_index']
                    self.index_to_id_map = mapping_data['index_to_id']
                    self.next_index = mapping_data['next_index']
                
                logger.info(f"Loaded existing FAISS index with {self.index.ntotal} items")
                
            except Exception as e:
                logger.error(f"Error loading index: {e}")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Create a new FAISS index."""
        if self.index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "IndexIVFFlat":
            # For larger datasets
            nlist = 100  # Number of clusters
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        logger.info(f"Created new {self.index_type} index")
    
    def _save_index(self):
        """Save the index and metadata to disk."""
        try:
            index_file = f"{self.index_path}.index"
            metadata_file = f"{self.index_path}.metadata"
            mapping_file = f"{self.index_path}.mapping"
            
            # Save FAISS index
            faiss.write_index(self.index, index_file)
            
            # Save metadata
            with open(metadata_file, 'wb') as f:
                pickle.dump(self.metadata_store, f)
            
            # Save mappings
            mapping_data = {
                'id_to_index': self.id_to_index_map,
                'index_to_id': self.index_to_id_map,
                'next_index': self.next_index
            }
            with open(mapping_file, 'wb') as f:
                pickle.dump(mapping_data, f)
            
            logger.debug("Saved FAISS index to disk")
            
        except Exception as e:
            logger.error(f"Error saving index: {e}")
            raise
    
    def add_item(self,
                 item_id: str,
                 embedding: Union[np.ndarray, List[float]],
                 metadata: Dict[str, Any]) -> None:
        """Add a fashion item to the store."""
        try:
            # Convert to numpy array and normalize for cosine similarity
            if isinstance(embedding, list):
                embedding = np.array(embedding, dtype=np.float32)
            else:
                embedding = embedding.astype(np.float32)
            
            # Normalize for cosine similarity (when using IndexFlatIP)
            if self.index_type == "IndexFlatIP":
                embedding = embedding / np.linalg.norm(embedding)
            
            # Check if item already exists
            if item_id in self.id_to_index_map:
                logger.warning(f"Item {item_id} already exists, updating...")
                self.update_item(item_id, embedding, metadata)
                return
            
            # Add embedding to FAISS index
            embedding_2d = embedding.reshape(1, -1)
            self.index.add(embedding_2d)
            
            # Store metadata and mappings
            current_index = self.next_index
            self.id_to_index_map[item_id] = current_index
            self.index_to_id_map[current_index] = item_id
            
            # Add timestamp to metadata
            metadata_copy = metadata.copy()
            metadata_copy["added_at"] = datetime.now().isoformat()
            self.metadata_store[item_id] = metadata_copy
            
            self.next_index += 1
            
            # Save periodically
            if self.next_index % 100 == 0:
                self._save_index()
            
            logger.debug(f"Added item {item_id} to FAISS index")
            
        except Exception as e:
            logger.error(f"Error adding item {item_id}: {e}")
            raise
    
    def add_items_batch(self,
                       item_ids: List[str],
                       embeddings: Union[np.ndarray, List[List[float]]],
                       metadatas: List[Dict[str, Any]]) -> None:
        """Add multiple fashion items to the store."""
        try:
            # Convert to numpy array
            if isinstance(embeddings, list):
                embeddings = np.array(embeddings, dtype=np.float32)
            else:
                embeddings = embeddings.astype(np.float32)
            
            # Normalize for cosine similarity
            if self.index_type == "IndexFlatIP":
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                embeddings = embeddings / norms
            
            # Add embeddings to FAISS index
            self.index.add(embeddings)
            
            # Store metadata and mappings
            for i, (item_id, metadata) in enumerate(zip(item_ids, metadatas)):
                current_index = self.next_index + i
                self.id_to_index_map[item_id] = current_index
                self.index_to_id_map[current_index] = item_id
                
                metadata_copy = metadata.copy()
                metadata_copy["added_at"] = datetime.now().isoformat()
                self.metadata_store[item_id] = metadata_copy
            
            self.next_index += len(item_ids)
            
            # Save to disk
            self._save_index()
            
            logger.info(f"Added {len(item_ids)} items to FAISS index")
            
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
            
            # Convert and normalize query embedding
            if isinstance(query_embedding, list):
                query_embedding = np.array(query_embedding, dtype=np.float32)
            else:
                query_embedding = query_embedding.astype(np.float32)
            
            if self.index_type == "IndexFlatIP":
                query_embedding = query_embedding / np.linalg.norm(query_embedding)
            
            query_2d = query_embedding.reshape(1, -1)
            
            # If no filters, search directly
            if not filter_metadata:
                scores, indices = self.index.search(query_2d, top_k)
                scores = scores[0]
                indices = indices[0]
                
                # Filter out invalid indices
                valid_mask = indices != -1
                scores = scores[valid_mask]
                indices = indices[valid_mask]
                
                # Get item IDs and metadata
                item_ids = [self.index_to_id_map.get(idx) for idx in indices]
                metadatas = [self.metadata_store.get(item_id, {}) for item_id in item_ids]
                
                # Convert scores to similarities (for IndexFlatIP, scores are already similarities)
                if self.index_type == "IndexFlatIP":
                    similarities = scores.tolist()
                    distances = (1 - scores).tolist()
                else:
                    distances = scores.tolist()
                    similarities = [1 / (1 + d) for d in distances]
                
                return {
                    "ids": item_ids,
                    "distances": distances,
                    "similarities": similarities,
                    "metadatas": metadatas
                }
            
            else:
                # With filters, we need to search more items and filter
                search_k = min(top_k * 10, self.index.ntotal)  # Search more to account for filtering
                scores, indices = self.index.search(query_2d, search_k)
                scores = scores[0]
                indices = indices[0]
                
                # Filter by metadata
                filtered_results = []
                for score, idx in zip(scores, indices):
                    if idx == -1:
                        continue
                    
                    item_id = self.index_to_id_map.get(idx)
                    if not item_id:
                        continue
                    
                    metadata = self.metadata_store.get(item_id, {})
                    
                    # Check if metadata matches filters
                    if self._matches_filters(metadata, filter_metadata):
                        if self.index_type == "IndexFlatIP":
                            similarity = float(score)
                            distance = 1 - similarity
                        else:
                            distance = float(score)
                            similarity = 1 / (1 + distance)
                        
                        filtered_results.append({
                            "id": item_id,
                            "distance": distance,
                            "similarity": similarity,
                            "metadata": metadata
                        })
                        
                        if len(filtered_results) >= top_k:
                            break
                
                # Extract results
                ids = [r["id"] for r in filtered_results]
                distances = [r["distance"] for r in filtered_results]
                similarities = [r["similarity"] for r in filtered_results]
                metadatas = [r["metadata"] for r in filtered_results]
                
                return {
                    "ids": ids,
                    "distances": distances,
                    "similarities": similarities,
                    "metadatas": metadatas
                }
            
        except Exception as e:
            logger.error(f"Error searching similar items: {e}")
            raise
    
    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches the given filters."""
        for key, value in filters.items():
            if key not in metadata:
                return False
            
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            else:
                if metadata[key] != value:
                    return False
        
        return True
    
    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific item by ID."""
        try:
            if item_id in self.metadata_store:
                return {
                    "id": item_id,
                    "metadata": self.metadata_store[item_id]
                }
            return None
        except Exception as e:
            logger.error(f"Error getting item {item_id}: {e}")
            return None
    
    def update_item(self,
                   item_id: str,
                   embedding: Optional[Union[np.ndarray, List[float]]] = None,
                   metadata: Optional[Dict[str, Any]] = None) -> None:
        """Update an existing item."""
        try:
            if item_id not in self.id_to_index_map:
                raise ValueError(f"Item {item_id} not found")
            
            # Update embedding if provided
            if embedding is not None:
                # For FAISS, we can't update in place, so we'd need to rebuild
                # For now, we'll just update metadata
                logger.warning("FAISS doesn't support in-place embedding updates")
            
            # Update metadata if provided
            if metadata is not None:
                current_metadata = self.metadata_store.get(item_id, {})
                current_metadata.update(metadata)
                current_metadata["updated_at"] = datetime.now().isoformat()
                self.metadata_store[item_id] = current_metadata
                
                self._save_index()
            
            logger.debug(f"Updated item {item_id}")
            
        except Exception as e:
            logger.error(f"Error updating item {item_id}: {e}")
            raise
    
    def delete_item(self, item_id: str) -> None:
        """Delete an item (marks as deleted, doesn't rebuild index)."""
        try:
            if item_id in self.id_to_index_map:
                index_pos = self.id_to_index_map[item_id]
                
                # Remove from mappings and metadata
                del self.id_to_index_map[item_id]
                del self.index_to_id_map[index_pos]
                del self.metadata_store[item_id]
                
                self._save_index()
                
                logger.debug(f"Deleted item {item_id}")
            else:
                logger.warning(f"Item {item_id} not found for deletion")
        
        except Exception as e:
            logger.error(f"Error deleting item {item_id}: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            total_items = len(self.metadata_store)
            
            # Analyze categories
            categories = {}
            styles = {}
            colors = {}
            
            for metadata in self.metadata_store.values():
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
                "total_items": total_items,
                "faiss_index_size": self.index.ntotal,
                "categories": categories,
                "styles": styles,
                "colors": colors,
                "dimension": self.dimension,
                "index_type": self.index_type
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"total_items": 0, "error": str(e)}
    
    def rebuild_index(self, new_index_type: str = None) -> None:
        """Rebuild the FAISS index (useful for optimization or index type change)."""
        try:
            # Save current data
            items_data = []
            for item_id, metadata in self.metadata_store.items():
                if item_id in self.id_to_index_map:
                    index_pos = self.id_to_index_map[item_id]
                    # Get embedding from index (this is approximate)
                    embedding = self.index.reconstruct(index_pos)
                    items_data.append((item_id, embedding, metadata))
            
            # Create new index
            if new_index_type:
                self.index_type = new_index_type
            
            self._create_new_index()
            
            # Reset mappings
            self.id_to_index_map = {}
            self.index_to_id_map = {}
            self.metadata_store = {}
            self.next_index = 0
            
            # Re-add all items
            if items_data:
                item_ids, embeddings, metadatas = zip(*items_data)
                self.add_items_batch(list(item_ids), list(embeddings), list(metadatas))
            
            logger.info(f"Rebuilt FAISS index with {len(items_data)} items")
            
        except Exception as e:
            logger.error(f"Error rebuilding index: {e}")
            raise
    
    def export_data(self, export_path: str) -> None:
        """Export all data to JSON file."""
        try:
            export_data = {
                "index_type": self.index_type,
                "dimension": self.dimension,
                "export_date": datetime.now().isoformat(),
                "total_items": len(self.metadata_store),
                "items": [
                    {
                        "id": item_id,
                        "metadata": metadata
                    }
                    for item_id, metadata in self.metadata_store.items()
                ]
            }
            
            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"Exported FAISS data to {export_path}")
            
        except Exception as e:
            logger.error(f"Error exporting data: {e}")
            raise
