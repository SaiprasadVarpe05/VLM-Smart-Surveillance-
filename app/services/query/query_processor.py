import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

class QueryProcessor:
    """Processes natural language surveillance queries from operators."""

    def __init__(self):
        """Initialize query processor with keyword maps."""
        self.intent_keywords = {
            "recent_events": ["what happened", "latest", "recent", "last"],
            "risk_summary": ["risk", "threat", "alert", "danger"],
            "find_entity": ["person", "who", "someone", "vehicle", "car"],
            "location_activity": ["near", "at", "entrance", "gate", "area"]
        }

    def process_query(self, query: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Classifies the intent of a natural language query and extracts keywords.
        
        Args:
            query: The operator's natural language question.
            camera_id: Optional camera ID to scope the query.
            
        Returns:
            Dictionary containing classified intent, metadata, and extracted keywords.
        """
        query_lower = query.lower()
        classified_intent = "unknown"
        keywords_found = []

        # Simple keyword matching for intent classification
        for intent, keywords in self.intent_keywords.items():
            for kw in keywords:
                if kw in query_lower:
                    classified_intent = intent
                    if kw not in keywords_found:
                        keywords_found.append(kw)
            # Break early if we found a match (prioritize the first intent found)
            if classified_intent != "unknown":
                break

        # Log the classified intent
        logger.info(f"Query classified: '{query}' -> Intent: {classified_intent} (Camera: {camera_id or 'ALL'})")

        return {
            "intent": classified_intent,
            "camera_id": camera_id,
            "raw_query": query,
            "keywords_found": keywords_found
        }
