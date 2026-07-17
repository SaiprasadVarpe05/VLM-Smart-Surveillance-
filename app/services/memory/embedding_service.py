from typing import List, Optional, Dict, Any
import numpy as np
import logging
import time

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.warning("sentence-transformers not available, using fallback embeddings")

logger = logging.getLogger(__name__)

class EmbeddingService:
    """Service for generating embeddings from surveillance text data."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize embedding service with sentence-transformer model."""
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Default for MiniLM-L6-v2
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model or fallback."""
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info(f"Loading embedding model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                
                # Test embedding to get dimension
                test_embedding = self.model.encode("test")
                self.embedding_dim = len(test_embedding)
                
                logger.info(f"Embedding model loaded: {self.model_name} (dim: {self.embedding_dim})")
                return
                
            except Exception as e:
                logger.error(f"Error loading embedding model: {e}")
        
        # Fallback to simple hash-based embeddings
        logger.info("Using fallback embedding generation")
        self.model = None
        self.embedding_dim = 128  # Fixed dimension for fallback
    
    def generate_embedding(self, text: str) -> Optional[np.ndarray]:
        """Generate embedding for a single text."""
        try:
            if not text or not text.strip():
                return np.zeros(self.embedding_dim)
            
            if self.model and SENTENCE_TRANSFORMERS_AVAILABLE:
                # Use sentence-transformers
                embedding = self.model.encode(text, convert_to_numpy=True)
            else:
                # Fallback: simple hash-based embedding
                embedding = self._fallback_embedding(text)
            
            # Normalize embedding for better similarity search
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    def _fallback_embedding(self, text: str) -> np.ndarray:
        """Generate fallback embedding using simple hash functions."""
        import hashlib
        
        # Create hash of text
        hash_obj = hashlib.md5(text.encode())
        hash_hex = hash_obj.hexdigest()
        
        # Convert to numeric array
        embedding = np.zeros(self.embedding_dim)
        for i, char in enumerate(hash_hex):
            if i < self.embedding_dim:
                embedding[i] = int(char, 16) / 15.0  # Normalize to 0-1
        
        # Add some text-based features
        text_features = [
            len(text) / 1000.0,  # Text length
            text.count(' ') / 100.0,  # Word count approximation
            text.count('person') / 10.0,  # Person mentions
            text.count('suspicious') / 10.0,  # Suspicious mentions
        ]
        
        # Add features to embedding
        for i, feature in enumerate(text_features):
            if i + 16 < self.embedding_dim:  # Start after hash
                embedding[i + 16] = feature
        
        return embedding
    
    def generate_batch_embeddings(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        """Generate embeddings for multiple texts (batch processing)."""
        try:
            # Generate embeddings one by one (fallback approach)
            embeddings = []
            for text in texts:
                embedding = self.generate_embedding(text)
                embeddings.append(embedding)
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            return [None] * len(texts)
    
    def generate_scene_embedding(self, scene_summary: str, context: Dict[str, Any] = None) -> Optional[np.ndarray]:
        """Generate embedding for scene summary with context."""
        try:
            # Combine scene summary with key context
            context_parts = [scene_summary]
            
            if context:
                # Add risk level
                risk_level = context.get('risk_level', '')
                if risk_level:
                    context_parts.append(f"Risk level: {risk_level}")
                
                # Add objects
                objects = context.get('objects_detected', [])
                if objects:
                    context_parts.append(f"Objects: {', '.join(objects)}")
                
                # Add activities
                activities = context.get('activities', [])
                if activities:
                    context_parts.append(f"Activities: {', '.join(activities[:3])}")
            
            combined_text = " | ".join(context_parts)
            return self.generate_embedding(combined_text)
            
        except Exception as e:
            logger.error(f"Error generating scene embedding: {e}")
            return None
    
    def generate_suspicious_indicator_embedding(self, indicator_type: str, description: str, 
                                        severity: str = "") -> Optional[np.ndarray]:
        """Generate embedding for suspicious indicator."""
        try:
            # Combine indicator components
            indicator_text = f"{indicator_type}: {description}"
            if severity:
                indicator_text += f" (severity: {severity})"
            
            return self.generate_embedding(indicator_text)
            
        except Exception as e:
            logger.error(f"Error generating suspicious indicator embedding: {e}")
            return None
    
    def generate_temporal_context_embedding(self, temporal_summary: str, 
                                      patterns: List[str] = None) -> Optional[np.ndarray]:
        """Generate embedding for temporal context summary."""
        try:
            # Combine temporal summary with patterns
            context_parts = [temporal_summary]
            
            if patterns:
                context_parts.append(f"Patterns: {', '.join(patterns[:5])}")
            
            combined_text = " | ".join(context_parts)
            return self.generate_embedding(combined_text)
            
        except Exception as e:
            logger.error(f"Error generating temporal context embedding: {e}")
            return None
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        try:
            if embedding1 is None or embedding2 is None:
                return 0.0
            
            # Ensure embeddings are normalized
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            # Compute cosine similarity
            similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def compute_batch_similarities(self, query_embedding: np.ndarray, 
                               candidate_embeddings: List[np.ndarray]) -> List[float]:
        """Compute similarities between query and multiple candidates."""
        try:
            if query_embedding is None:
                return [0.0] * len(candidate_embeddings)
            
            similarities = []
            for candidate in candidate_embeddings:
                similarity = self.compute_similarity(query_embedding, candidate)
                similarities.append(similarity)
            
            return similarities
            
        except Exception as e:
            logger.error(f"Error computing batch similarities: {e}")
            return [0.0] * len(candidate_embeddings)
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get embedding service statistics."""
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "model_loaded": self.model is not None,
            "model_device": str(self.model.device) if self.model else "unknown"
        }
    
    def is_available(self) -> bool:
        """Check if embedding service is available."""
        return self.model is not None

# TODO: Add support for different embedding models (BERT, RoBERTa, etc.)
# TODO: Add embedding caching for frequently used texts
# TODO: Add GPU acceleration support
# TODO: Add multilingual embedding support
# TODO: Add domain-specific embedding fine-tuning for surveillance
