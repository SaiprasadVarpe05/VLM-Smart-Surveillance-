import logging
from typing import Dict, List, Any, Optional
import time
from .agent_models import AgentResponse, SurveillanceQuery, QueryIntent

logger = logging.getLogger(__name__)

class ResponseGenerator:
    """Generates structured, risk-aware responses for surveillance operators."""
    
    def generate_response(self, query: SurveillanceQuery) -> AgentResponse:
        """Synthesize retrieved context into a concise response."""
        context = query.metadata.get('retrieved_context', {})
        
        # Determine risk level from context
        risk_level = self._evaluate_context_risk(context)
        
        # Build response text based on intent
        response_text = self._build_narrative(query, context)
        
        # Extract detected objects
        objects = self._extract_objects(context)
        
        # Extract timestamps
        timestamps = self._extract_timestamps(context)
        
        # Recommendations
        recommendations = self._generate_recommendations(risk_level, query.intent)
        
        return AgentResponse(
            query=query.query_text,
            response_text=response_text,
            risk_level=risk_level,
            confidence=0.85, # Logic for confidence calculation would go here
            detected_objects=objects,
            relevant_timestamps=timestamps,
            recommended_actions=recommendations,
            metadata={"intent": query.intent.value}
        )

    def _evaluate_context_risk(self, context: Dict[str, Any]) -> str:
        recent_events = context.get('recent_events', [])
        if not recent_events:
            return "low"
        
        # Get highest risk in recent events
        risks = [e.get('risk_level', 'low') for e in recent_events]
        risk_priority = {"critical": 4, "high": 3, "medium": 2, "low": 1}
        return max(risks, key=lambda r: risk_priority.get(r, 0))

    def _build_narrative(self, query: SurveillanceQuery, context: Dict[str, Any]) -> str:
        """Generate human-readable summary based on retrieved context."""
        recent_events = context.get('recent_events', [])
        if not recent_events:
            return "I don't have enough recent surveillance data to answer that specific question accurately."
            
        latest = recent_events[-1]
        summary = f"Based on recent analysis at {time.strftime('%H:%M:%S', time.localtime(latest['timestamp']))}: {latest['scene_summary']}. "
        
        if query.intent == QueryIntent.SUSPICIOUS_ACTIVITY:
            patterns = context.get('patterns', {}).get('suspicious_patterns', {})
            if patterns:
                summary += f"I've detected ongoing patterns including: {', '.join(patterns.keys())}."
            else:
                summary += "No clear suspicious patterns are currently active."
                
        return summary

    def _extract_objects(self, context: Dict[str, Any]) -> List[str]:
        objects = set()
        for event in context.get('recent_events', []):
            for obj in event.get('objects_detected', []):
                objects.add(obj)
        return list(objects)

    def _extract_timestamps(self, context: Dict[str, Any]) -> List[float]:
        return [e.get('timestamp') for e in context.get('recent_events', [])]

    def _generate_recommendations(self, risk_level: str, intent: QueryIntent) -> List[str]:
        recommendations = ["Continue monitoring"]
        if risk_level in ["high", "critical"]:
            recommendations.extend(["Notify security supervisor", "Review recent recordings"])
        if intent == QueryIntent.SUSPICIOUS_ACTIVITY:
            recommendations.append("Track subject across adjacent cameras")
        return recommendations
