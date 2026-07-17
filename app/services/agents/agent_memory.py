import logging
from typing import Dict, List, Any, Optional
import time
from ..reasoning.temporal_memory import TemporalMemory
from ..memory.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)

class AgentMemory:
    """Unified memory layer for Camera Agents."""
    
    def __init__(self, temporal_memory: TemporalMemory, semantic_retriever: SemanticRetriever):
        self.temporal_memory = temporal_memory
        self.semantic_retriever = semantic_retriever
        
    def get_recent_history(self, camera_id: str, window_seconds: int = 60) -> List[Dict[str, Any]]:
        """Get recent temporal events."""
        events = self.temporal_memory.get_recent_events(camera_id, window_seconds)
        return [event.to_dict() for event in events]
        
    def search_semantic_memory(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search across all stored semantic events."""
        return self.semantic_retriever.semantic_search(query, top_k=top_k)
        
    def get_risk_trend(self, camera_id: str) -> Dict[str, Any]:
        """Analyze risk trend from temporal memory."""
        return self.temporal_memory.get_risk_trend(camera_id)
        
    def get_activity_patterns(self, camera_id: str) -> Dict[str, Any]:
        """Get persistent activity patterns."""
        return self.temporal_memory.get_activity_continuity(camera_id)

    def retrieve_similar_incidents(self, description: str, camera_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find semantically similar incidents."""
        return self.semantic_retriever.find_similar_scene_patterns(description, camera_id=camera_id)
