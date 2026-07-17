from typing import Dict, List, Any, Optional

class ResponseGenerator:
    """Generates operator-friendly natural language responses from surveillance query results."""

    def generate(
        self,
        query_result: Dict[str, Any],
        retrieved_events: List[Dict[str, Any]],
        live_stats: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes a human-readable response from classified queries and retrieved surveillance events.
        
        Args:
            query_result: Output from QueryProcessor containing intent and keywords.
            retrieved_events: List of event dictionaries with 'document' and 'metadata'.
            live_stats: Optional dictionary containing real-time system metrics.
            
        Returns:
            Dictionary with summary, original events, intent, and formatted response text.
        """
        intent = query_result.get("intent", "unknown")
        count = len(retrieved_events)
        
        # 1. Generate Summary
        if count == 0:
            summary = "No matching events found in the surveillance history."
        else:
            summary = f"I found {count} relevant event(s) matching your request for '{query_result.get('raw_query', '')}'."
            if live_stats:
                summary += f" The system currently monitors {live_stats.get('active_cameras', 0)} cameras with a {live_stats.get('global_risk_level', 'low')} risk level."

        # 2. Build Formatted Response Text
        response_lines = [summary]
        
        if count > 0:
            response_lines.append("\nTop 3 incidents detected:")
            for i, event in enumerate(retrieved_events[:3]):
                doc = event.get("document", "No description available")
                meta = event.get("metadata", {})
                timestamp = meta.get("timestamp", "Unknown time")
                risk = meta.get("risk_level", "unknown")
                
                response_lines.append(f"{i+1}. [{timestamp}] Risk: {risk.upper()} - {doc}")
        
        response_text = "\n".join(response_lines)

        return {
            "summary": summary,
            "events": retrieved_events,
            "intent": intent,
            "response_text": response_text
        }
