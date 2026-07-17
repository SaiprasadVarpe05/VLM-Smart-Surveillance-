from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import time
import logging
from .embedding_service import EmbeddingService
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

class SemanticRetriever:
    """Service for semantic similarity search and retrieval."""
    
    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        
    def semantic_search(self, query: str, top_k: int = 10, threshold: float = 0.5,
                      filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform semantic similarity search."""
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.generate_embedding(query)
            if query_embedding is None:
                logger.error("Failed to generate query embedding")
                return []
            
            # Search vector store
            start_time = time.time()
            results = self.vector_store.similarity_search(query_embedding, top_k, threshold)
            search_time = time.time() - start_time
            
            # Apply filters if provided
            if filters:
                filtered_results = []
                for entry, similarity in results:
                    match = True
                    for key, value in filters.items():
                        if key not in entry.metadata or entry.metadata[key] != value:
                            match = False
                            break
                    if match:
                        filtered_results.append((entry, similarity))
                results = filtered_results
            
            # Format results
            formatted_results = []
            for entry, similarity in results:
                formatted_results.append({
                    "id": entry.id,
                    "similarity": similarity,
                    "metadata": entry.metadata,
                    "timestamp": entry.timestamp
                })
            
            logger.info(f"Semantic search completed: {len(formatted_results)} results in {search_time:.3f}s")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
    
    def find_similar_suspicious_activity(self, activity_description: str, 
                                       top_k: int = 5) -> List[Dict[str, Any]]:
        """Find similar suspicious activities."""
        return self.semantic_search(
            query=activity_description,
            top_k=top_k,
            filters={"event_type": "suspicious_activity"},
            threshold=0.3
        )
    
    def retrieve_recent_high_risk_events(self, hours: int = 24, top_k: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent high-risk events."""
        try:
            # Get time range
            current_time = time.time()
            start_time = current_time - (hours * 3600)
            
            # Get entries in time range
            recent_entries = self.vector_store.get_by_time_range(start_time, current_time)
            
            # Filter for high-risk events
            high_risk_entries = []
            for entry in recent_entries:
                if entry.metadata.get("risk_level") in ["high", "critical"]:
                    high_risk_entries.append(entry)
            
            # Sort by timestamp (most recent first)
            high_risk_entries.sort(key=lambda x: x.timestamp, reverse=True)
            
            # Format results
            formatted_results = []
            for entry in high_risk_entries[:top_k]:
                formatted_results.append({
                    "id": entry.id,
                    "metadata": entry.metadata,
                    "timestamp": entry.timestamp
                })
            
            logger.info(f"Retrieved {len(formatted_results)} recent high-risk events")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error retrieving recent high-risk events: {e}")
            return []
    
    def find_repeated_loitering_incidents(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """Find repeated loitering incidents."""
        return self.semantic_search(
            query="loitering suspicious activity prolonged presence",
            top_k=top_k,
            filters={"indicator_type": "loitering"},
            threshold=0.4
        )
    
    def find_similar_scene_patterns(self, scene_summary: str, 
                                  camera_id: Optional[str] = None,
                                  top_k: int = 5) -> List[Dict[str, Any]]:
        """Find similar scene patterns."""
        filters = {"event_type": "scene_analysis"}
        if camera_id:
            filters["camera_id"] = camera_id
            
        return self.semantic_search(
            query=scene_summary,
            top_k=top_k,
            filters=filters,
            threshold=0.3
        )
    
    def retrieve_by_risk_level(self, risk_level: str, hours: int = 24, 
                             top_k: int = 20) -> List[Dict[str, Any]]:
        """Retrieve events by specific risk level."""
        try:
            # Get time range
            current_time = time.time()
            start_time = current_time - (hours * 3600)
            
            # Get entries in time range
            recent_entries = self.vector_store.get_by_time_range(start_time, current_time)
            
            # Filter by risk level
            filtered_entries = []
            for entry in recent_entries:
                if entry.metadata.get("risk_level") == risk_level:
                    filtered_entries.append(entry)
            
            # Sort by timestamp (most recent first)
            filtered_entries.sort(key=lambda x: x.timestamp, reverse=True)
            
            # Format results
            formatted_results = []
            for entry in filtered_entries[:top_k]:
                formatted_results.append({
                    "id": entry.id,
                    "metadata": entry.metadata,
                    "timestamp": entry.timestamp
                })
            
            logger.info(f"Retrieved {len(formatted_results)} {risk_level} risk events")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error retrieving by risk level: {e}")
            return []
    
    def get_temporal_patterns(self, pattern_type: str, hours: int = 24) -> List[Dict[str, Any]]:
        """Get temporal patterns of specific type."""
        try:
            # Get time range
            current_time = time.time()
            start_time = current_time - (hours * 3600)
            
            # Get entries in time range
            recent_entries = self.vector_store.get_by_time_range(start_time, current_time)
            
            # Filter by pattern type
            pattern_entries = []
            for entry in recent_entries:
                if entry.metadata.get("pattern_type") == pattern_type:
                    pattern_entries.append(entry)
            
            # Sort by timestamp
            pattern_entries.sort(key=lambda x: x.timestamp)
            
            # Format results
            formatted_results = []
            for entry in pattern_entries:
                formatted_results.append({
                    "id": entry.id,
                    "metadata": entry.metadata,
                    "timestamp": entry.timestamp
                })
            
            logger.info(f"Retrieved {len(formatted_results)} {pattern_type} patterns")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error getting temporal patterns: {e}")
            return []
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval service statistics."""
        return {
            "vector_store_stats": self.vector_store.get_stats(),
            "embedding_service_stats": self.embedding_service.get_embedding_stats(),
            "service_available": self.embedding_service.is_available()
        }

# TODO: Add cross-camera semantic retrieval
# TODO: Add temporal semantic search with time-weighted similarity
# TODO: Add hybrid search combining semantic and metadata filters
# TODO: Add result ranking and relevance scoring
# TODO: Add query expansion and synonym handling
# TODO: Add semantic clustering for pattern discovery
