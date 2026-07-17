from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import uuid
import time
import logging
from dataclasses import dataclass

import os
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

@dataclass
class VectorEntry:
    """Represents a vector entry with metadata."""
    id: str
    embedding: np.ndarray
    metadata: Dict[str, Any]
    timestamp: float
    document: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "embedding": self.embedding.tolist(),
            "metadata": self.metadata,
            "timestamp": self.timestamp,
            "document": self.document
        }

class VectorStore:
    """Vector storage using ChromaDB for persistent storage."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.db_path = "data/chroma_db"
        self.client = None
        self.collection = None
        self.embedding_dim = None  # Initialize embedding dimension
        
        # Ensure data directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        # Initialize ChromaDB Persistent Client
        self._initialize_client()
        
    def _initialize_client(self):
        """Initialize ChromaDB client and collection."""
        try:
            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_or_create_collection(
                name="surveillance_events",
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
            logger.info("ChromaDB client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    def cleanup(self):
        """Clean up ChromaDB connections."""
        try:
            if self.client:
                logger.info("Closing ChromaDB connection...")
                # ChromaDB doesn't have explicit close method, but we can reset references
                self.collection = None
                self.client = None
                logger.info("ChromaDB connection closed")
        except Exception as e:
            logger.error(f"Error during ChromaDB cleanup: {e}")
        
    def add_embedding(self, embedding: np.ndarray, metadata: Dict[str, Any]) -> str:
        """Add embedding with metadata to ChromaDB."""
        try:
            # Set embedding dimension from first entry
            if self.embedding_dim is None:
                self.embedding_dim = len(embedding)
            
            # Check dimension consistency
            if len(embedding) != self.embedding_dim:
                raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
            
            # Create unique ID
            timestamp = metadata.get("timestamp", time.time())
            camera_id = metadata.get("camera_id", "unknown")
            entry_id = f"event_{int(timestamp)}_{camera_id}_{uuid.uuid4().hex[:4]}"
            
            # Document is the scene summary or description
            document = metadata.get("scene_summary", metadata.get("description", "Surveillance Event"))
            
            # Add to ChromaDB
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[document],
                metadatas=[metadata],
                ids=[entry_id]
            )
            
            logger.info(f"Added vector entry to ChromaDB: {entry_id}")
            return entry_id
            
        except Exception as e:
            logger.error(f"Error adding vector entry to ChromaDB: {e}")
            return ""
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5, 
                        threshold: float = 0.0) -> List[Tuple[VectorEntry, float]]:
        """Search for similar vectors in ChromaDB."""
        try:
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                include=["documents", "metadatas", "distances", "embeddings"]
            )
            
            formatted_results = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    # ChromaDB distances for 'cosine' space are 1 - similarity
                    distance = results["distances"][0][i]
                    similarity = 1.0 - distance
                    
                    if similarity >= threshold:
                        metadata = results["metadatas"][0][i]
                        entry = VectorEntry(
                            id=results["ids"][0][i],
                            embedding=np.array(results["embeddings"][0][i]) if results["embeddings"] else np.array([]),
                            metadata=metadata,
                            timestamp=float(metadata.get("timestamp", time.time())),
                            document=results["documents"][0][i]
                        )
                        formatted_results.append((entry, similarity))
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in ChromaDB similarity search: {e}")
            return []
    
    def get_by_metadata(self, filters: Dict[str, Any]) -> List[VectorEntry]:
        """Get entries by metadata filters from ChromaDB."""
        try:
            results = self.collection.get(
                where=filters,
                include=["documents", "metadatas", "embeddings"]
            )
            
            entries = []
            if results["ids"]:
                for i in range(len(results["ids"])):
                    metadata = results["metadatas"][i]
                    entry = VectorEntry(
                        id=results["ids"][i],
                        embedding=np.array(results["embeddings"][i]) if results["embeddings"] else np.array([]),
                        metadata=metadata,
                        timestamp=float(metadata.get("timestamp", time.time())),
                        document=results["documents"][i]
                    )
                    entries.append(entry)
            return entries
            
        except Exception as e:
            logger.error(f"Error filtering by metadata in ChromaDB: {e}")
            return []
    
    def get_by_time_range(self, start_time: float, end_time: float) -> List[VectorEntry]:
        """Get entries within time range from ChromaDB."""
        try:
            # ChromaDB supports range queries with $gte, $lte
            results = self.collection.get(
                where={
                    "$and": [
                        {"timestamp": {"$gte": start_time}},
                        {"timestamp": {"$lte": end_time}}
                    ]
                },
                include=["documents", "metadatas", "embeddings"]
            )
            
            entries = []
            if results["ids"]:
                for i in range(len(results["ids"])):
                    metadata = results["metadatas"][i]
                    entry = VectorEntry(
                        id=results["ids"][i],
                        embedding=np.array(results["embeddings"][i]) if results["embeddings"] else np.array([]),
                        metadata=metadata,
                        timestamp=float(metadata.get("timestamp", time.time())),
                        document=results["documents"][i]
                    )
                    entries.append(entry)
            return entries
            
        except Exception:
            # Fallback if complex 'where' fails (older ChromaDB versions)
            logger.warning("Complex ChromaDB where clause failed, using post-fetch filtering")
            all_entries = self.get_by_metadata({})
            return [e for e in all_entries if start_time <= e.timestamp <= end_time]
    
    def delete_by_id(self, entry_id: str) -> bool:
        """Delete entry by ID from ChromaDB."""
        try:
            self.collection.delete(ids=[entry_id])
            logger.info(f"Deleted vector entry from ChromaDB: {entry_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting entry from ChromaDB: {e}")
            return False
    
    def clear_store(self) -> None:
        """Clear all entries in collection."""
        try:
            self.client.delete_collection("surveillance_events")
            self.collection = self.client.create_collection(
                name="surveillance_events",
                metadata={"hnsw:space": "cosine"}
            )
            logger.info("Cleared ChromaDB collection")
        except Exception as e:
            logger.error(f"Error clearing ChromaDB: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get store statistics."""
        count = self.collection.count()
        return {
            "total_entries": count,
            "embedding_dimension": self.embedding_dim,
            "max_size": self.max_size,
            "db_type": "ChromaDB",
            "db_path": self.db_path
        }
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity (legacy method, now handled by ChromaDB)."""
        try:
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 == 0 or norm2 == 0: return 0.0
            return float(np.dot(vec1, vec2) / (norm1 * norm2))
        except Exception:
            return 0.0

# TODO: Add ChromaDB integration
# TODO: Add FAISS integration for faster similarity search
# TODO: Add PostgreSQL pgvector integration
# TODO: Add persistence to disk
# TODO: Add batch operations
# TODO: Add indexing for metadata queries
