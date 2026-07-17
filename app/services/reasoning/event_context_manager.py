from typing import Dict, List, Optional, Any, Tuple
import time
import logging
from .temporal_memory import TemporalMemory, TemporalEvent
from .reasoning_models import SurveillanceIntelligence, SuspiciousIndicator, ActivitySummary

logger = logging.getLogger(__name__)

class EventContextManager:
    """Manages temporal context generation for surveillance reasoning."""
    
    def __init__(self, temporal_memory: TemporalMemory):
        self.temporal_memory = temporal_memory
        self.context_cache = {}  # camera_id -> cached context
        self.cache_ttl = 5.0  # Cache for 5 seconds
        
    def generate_temporal_context(
        self, 
        camera_id: str, 
        current_timestamp: float,
        current_intelligence: Optional[SurveillanceIntelligence] = None
    ) -> Dict[str, Any]:
        """Generate comprehensive temporal context for current frame analysis."""
        try:
            # Check cache first
            cache_key = f"{camera_id}_{int(current_timestamp)}"
            if cache_key in self.context_cache:
                cached_time, cached_context = self.context_cache[cache_key]
                if time.time() - cached_time < self.cache_ttl:
                    logger.debug(f"Using cached temporal context for {camera_id}")
                    return cached_context
            
            # Get recent events
            recent_events = self.temporal_memory.get_recent_events(camera_id, 60)
            
            if not recent_events:
                context = self._create_empty_context(camera_id, current_timestamp)
            else:
                context = self._build_comprehensive_context(
                    camera_id, current_timestamp, recent_events, current_intelligence
                )
            
            # Cache the context
            self.context_cache[cache_key] = (time.time(), context)
            
            # Clean old cache entries
            self._cleanup_cache()
            
            logger.info(f"Generated temporal context for {camera_id}: {len(recent_events)} previous events")
            return context
            
        except Exception as e:
            logger.error(f"Error generating temporal context: {e}")
            return self._create_empty_context(camera_id, current_timestamp)
    
    def _create_empty_context(self, camera_id: str, timestamp: float) -> Dict[str, Any]:
        """Create empty context when no history available."""
        return {
            "camera_id": camera_id,
            "timestamp": timestamp,
            "has_history": False,
            "previous_events": [],
            "temporal_patterns": {},
            "risk_trend": {"trend": "no_data", "current_risk": "unknown"},
            "activity_continuity": {"continuity": "no_data"},
            "context_summary": "No previous surveillance history available"
        }
    
    def _build_comprehensive_context(
        self, 
        camera_id: str, 
        current_timestamp: float,
        recent_events: List[TemporalEvent],
        current_intelligence: Optional[SurveillanceIntelligence]
    ) -> Dict[str, Any]:
        """Build comprehensive temporal context from recent events."""
        
        # Sort events by timestamp
        recent_events.sort(key=lambda x: x.timestamp)
        
        # Analyze temporal patterns
        temporal_patterns = self._analyze_temporal_patterns(recent_events)
        
        # Get risk trend
        risk_trend = self.temporal_memory.get_risk_trend(camera_id, 30)
        
        # Get activity continuity
        activity_continuity = self.temporal_memory.get_activity_continuity(camera_id)
        
        # Generate contextual narrative
        context_summary = self._generate_context_narrative(
            recent_events, temporal_patterns, risk_trend, activity_continuity
        )
        
        # Identify specific temporal reasoning points
        reasoning_points = self._extract_reasoning_points(
            recent_events, temporal_patterns, current_intelligence
        )
        
        return {
            "camera_id": camera_id,
            "timestamp": current_timestamp,
            "has_history": True,
            "previous_events": [event.to_dict() for event in recent_events[-10:]],  # Last 10 events
            "temporal_patterns": temporal_patterns,
            "risk_trend": risk_trend,
            "activity_continuity": activity_continuity,
            "context_summary": context_summary,
            "reasoning_points": reasoning_points,
            "time_span": {
                "start": recent_events[0].timestamp if recent_events else current_timestamp,
                "end": current_timestamp,
                "duration_seconds": current_timestamp - recent_events[0].timestamp if recent_events else 0
            }
        }
    
    def _analyze_temporal_patterns(self, events: List[TemporalEvent]) -> Dict[str, Any]:
        """Analyze temporal patterns in surveillance events."""
        patterns = {
            "repeated_behaviors": [],
            "prolonged_activities": [],
            "object_persistence": {},
            "location_patterns": {},
            "temporal_sequences": []
        }
        
        if len(events) < 2:
            return patterns
        
        # Analyze repeated suspicious behaviors
        suspicious_counts = {}
        for event in events:
            for indicator in event.suspicious_indicators:
                if hasattr(indicator, 'indicator_type'):
                    behavior = indicator.indicator_type
                    suspicious_counts[behavior] = suspicious_counts.get(behavior, 0) + 1
        
        for behavior, count in suspicious_counts.items():
            if count >= 2:
                patterns["repeated_behaviors"].append({
                    "behavior": behavior,
                    "count": count,
                    "frequency": count / len(events)
                })
        
        # Analyze prolonged activities
        object_timeline = {}
        for event in events:
            for obj in event.objects_detected:
                if obj not in object_timeline:
                    object_timeline[obj] = []
                object_timeline[obj].append(event.timestamp)
        
        for obj, timestamps in object_timeline.items():
            if len(timestamps) >= 3:
                duration = timestamps[-1] - timestamps[0]
                if duration > 30:  # More than 30 seconds
                    patterns["prolonged_activities"].append({
                        "object": obj,
                        "duration": duration,
                        "first_seen": timestamps[0],
                        "last_seen": timestamps[-1],
                        "appearances": len(timestamps)
                    })
                    patterns["object_persistence"][obj] = duration
        
        # Analyze temporal sequences
        for i in range(1, len(events)):
            prev_event = events[i-1]
            curr_event = events[i]
            
            time_gap = curr_event.timestamp - prev_event.timestamp
            risk_change = prev_event.risk_level != curr_event.risk_level
            
            if time_gap < 5 and risk_change:  # Quick risk escalation
                patterns["temporal_sequences"].append({
                    "type": "rapid_escalation",
                    "from_risk": prev_event.risk_level,
                    "to_risk": curr_event.risk_level,
                    "time_gap": time_gap
                })
        
        return patterns
    
    def _generate_context_narrative(
        self, 
        events: List[TemporalEvent],
        patterns: Dict[str, Any],
        risk_trend: Dict[str, Any],
        activity_continuity: Dict[str, Any]
    ) -> str:
        """Generate human-readable temporal context narrative."""
        
        if not events:
            return "No previous surveillance history available"
        
        narrative_parts = []
        
        # Start with most recent significant event
        latest_event = events[-1]
        narrative_parts.append(f"Most recent: {latest_event.scene_summary}")
        
        # Add repeated behaviors
        if patterns["repeated_behaviors"]:
            behaviors = [f"{b['behavior']} ({b['count']}x)" for b in patterns["repeated_behaviors"]]
            narrative_parts.append(f"Repeated patterns: {', '.join(behaviors)}")
        
        # Add prolonged activities
        if patterns["prolonged_activities"]:
            prolonged = [f"{p['object']} for {p['duration']:.0f}s" for p in patterns["prolonged_activities"]]
            narrative_parts.append(f"Prolonged presence: {', '.join(prolonged)}")
        
        # Add risk trend
        if risk_trend["trend"] != "stable":
            narrative_parts.append(f"Risk trend: {risk_trend['trend']}")
        
        # Add activity continuity
        if activity_continuity["continuity"] == "active":
            persistent_objs = [p["object"] for p in activity_continuity["persistent_objects"]]
            narrative_parts.append(f"Persistent objects: {', '.join(persistent_objs)}")
        
        return "; ".join(narrative_parts)
    
    def _extract_reasoning_points(
        self, 
        events: List[TemporalEvent],
        patterns: Dict[str, Any],
        current_intelligence: Optional[SurveillanceIntelligence]
    ) -> List[str]:
        """Extract specific reasoning points for current analysis."""
        reasoning_points = []
        
        # Check for loitering patterns
        loitering_objects = [p for p in patterns["prolonged_activities"] if p["duration"] > 60]
        if loitering_objects:
            reasoning_points.append(f"Loitering detected: {loitering_objects[0]['object']} present for {loitering_objects[0]['duration']:.0f} seconds")
        
        # Check for repeated suspicious behaviors
        if patterns["repeated_behaviors"]:
            for behavior in patterns["repeated_behaviors"]:
                if behavior["frequency"] > 0.5:  # More than half the events
                    reasoning_points.append(f"Repeated suspicious behavior: {behavior['behavior']} ({behavior['count']} times)")
        
        # Check for rapid escalation
        rapid_escalations = [s for s in patterns["temporal_sequences"] if s["type"] == "rapid_escalation"]
        if rapid_escalations:
            reasoning_points.append("Recent rapid risk escalation detected")
        
        # Check for object abandonment (object present then disappears)
        if len(events) >= 2:
            prev_objects = set(events[-2].objects_detected)
            curr_objects = set(events[-1].objects_detected) if current_intelligence else set()
            abandoned_objects = prev_objects - curr_objects
            if abandoned_objects:
                reasoning_points.append(f"Potential object abandonment: {', '.join(abandoned_objects)}")
        
        # Check for new objects appearing
        if current_intelligence:
            curr_intel_objects = set(obj.object_class if hasattr(obj, 'object_class') else str(obj) 
                                    for obj in current_intelligence.objects_detected)
            new_objects = curr_intel_objects - prev_objects
            if new_objects:
                reasoning_points.append(f"New objects detected: {', '.join(new_objects)}")
        
        return reasoning_points
    
    def _cleanup_cache(self) -> None:
        """Clean up expired cache entries."""
        current_time = time.time()
        expired_keys = []
        
        for key, (cached_time, _) in self.context_cache.items():
            if current_time - cached_time > self.cache_ttl:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.context_cache[key]
        
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired context cache entries")
    
    def should_trigger_inference(
        self, 
        camera_id: str, 
        current_timestamp: float,
        motion_level: str,
        detection_count: int
    ) -> bool:
        """Determine if Qwen inference should be triggered based on temporal context."""
        try:
            # Get recent events
            recent_events = self.temporal_memory.get_recent_events(camera_id, 30)
            
            # Always trigger if no recent history
            if not recent_events:
                logger.info(f"Triggering inference: no history for {camera_id}")
                return True
            
            # Trigger on high motion
            if motion_level in ["high", "critical"]:
                logger.info(f"Triggering inference: high motion ({motion_level}) for {camera_id}")
                return True
            
            # Trigger on new detections
            if detection_count > 0:
                recent_detections = sum(len(event.objects_detected) for event in recent_events[-3:])
                if detection_count > recent_detections / max(len(recent_events[-3:]), 1):
                    logger.info(f"Triggering inference: new detections for {camera_id}")
                    return True
            
            # Trigger on risk escalation
            if len(recent_events) >= 2:
                latest_risk = recent_events[-1].risk_level
                prev_risk = recent_events[-2].risk_level
                if (latest_risk in ["high", "critical"] and 
                    prev_risk in ["low", "medium"]):
                    logger.info(f"Triggering inference: risk escalation for {camera_id}")
                    return True
            
            # Trigger on repeated suspicious patterns
            suspicious_patterns = self.temporal_memory.get_suspicious_pattern_history(camera_id, "loitering")
            if len(suspicious_patterns) >= 3:
                logger.info(f"Triggering inference: repeated suspicious patterns for {camera_id}")
                return True
            
            # Default: don't trigger (optimization)
            return False
            
        except Exception as e:
            logger.error(f"Error determining inference trigger: {e}")
            return True  # Fail-safe: trigger inference
    
    def get_context_summary(self, camera_id: str) -> Dict[str, Any]:
        """Get summary of temporal context for debugging."""
        try:
            recent_events = self.temporal_memory.get_recent_events(camera_id, 60)
            risk_trend = self.temporal_memory.get_risk_trend(camera_id, 30)
            activity_continuity = self.temporal_memory.get_activity_continuity(camera_id)
            
            return {
                "camera_id": camera_id,
                "recent_event_count": len(recent_events),
                "risk_trend": risk_trend,
                "activity_continuity": activity_continuity,
                "cache_size": len(self.context_cache),
                "memory_stats": self.temporal_memory.get_memory_stats()
            }
            
        except Exception as e:
            logger.error(f"Error getting context summary: {e}")
            return {"error": str(e)}

# TODO: Add vector database memory for long-term pattern storage
# TODO: Add semantic retrieval for similar historical events
# TODO: Add cross-camera reasoning for multi-camera coordination
# TODO: Add long-term behavior analysis for threat prediction
