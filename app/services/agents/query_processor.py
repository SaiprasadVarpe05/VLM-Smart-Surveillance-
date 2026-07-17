import logging
from typing import Dict, List, Any, Optional
from .agent_models import SurveillanceQuery, QueryIntent
from .agent_memory import AgentMemory

logger = logging.getLogger(__name__)

class QueryProcessor:
    """Processes natural language surveillance queries using semantic understanding."""
    
    def __init__(self, agent_memory: AgentMemory):
        self.agent_memory = agent_memory
        
    def process_query(self, query_text: str, camera_id: str) -> SurveillanceQuery:
        """Analyze query text to determine intent and retrieve context."""
        start_time = time.time()
        
        # Determine intent (simplified logic, in production this would use an LLM or intent classifier)
        intent = self._classify_intent(query_text)
        
        # Build query object
        query = SurveillanceQuery(
            query_text=query_text,
            camera_id=camera_id,
            intent=intent
        )
        
        # Semantic retrieval based on intent
        context = self._retrieve_context(query)
        query.metadata['retrieved_context'] = context
        
        latency = time.time() - start_time
        logger.info(f"Query processed in {latency:.3f}s: '{query_text}' (Intent: {intent.value})")
        
        return query

    def _classify_intent(self, text: str) -> QueryIntent:
        text = text.lower()
        if "suspicious" in text or "strange" in text or "indicator" in text:
            return QueryIntent.SUSPICIOUS_ACTIVITY
        elif "person" in text or "someone" in text or "who" in text:
            return QueryIntent.PERSON_RETRIEVAL
        elif "object" in text or "bag" in text or "backpack" in text or "car" in text:
            return QueryIntent.OBJECT_RETRIEVAL
        elif "risk" in text or "danger" in text or "threat" in text:
            return QueryIntent.RISK_SUMMARY
        elif "when" in text or "how long" in text or "history" in text or "happened" in text:
            return QueryIntent.TEMPORAL_ANALYSIS
        return QueryIntent.GENERAL

    def _retrieve_context(self, query: SurveillanceQuery) -> Dict[str, Any]:
        """Unified retrieval combining temporal and semantic memory."""
        context = {
            "semantic_matches": self.agent_memory.search_semantic_memory(query.query_text, top_k=3),
            "recent_events": self.agent_memory.get_recent_history(query.camera_id, window_seconds=300),
            "patterns": self.agent_memory.get_activity_patterns(query.camera_id)
        }
        return context

import time # Needed for latency calculation
