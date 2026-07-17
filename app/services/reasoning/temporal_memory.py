from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from collections import deque
import time
import logging
from .reasoning_models import SurveillanceIntelligence, SuspiciousIndicator, ActivitySummary

logger = logging.getLogger(__name__)

@dataclass
class TemporalEvent:
    """Represents a temporal surveillance event."""
    timestamp: float
    camera_id: str
    scene_summary: str
    risk_level: str
    suspicious_indicators: List[SuspiciousIndicator] = field(default_factory=list)
    activities: List[ActivitySummary] = field(default_factory=list)
    objects_detected: List[str] = field(default_factory=list)
    motion_level: str = "unknown"
    tracking_info: Dict[str, Any] = field(default_factory=dict)
    
    def get_age_seconds(self) -> float:
        """Get age of event in seconds."""
        return time.time() - self.timestamp
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "scene_summary": self.scene_summary,
            "risk_level": self.risk_level,
            "suspicious_indicators": [ind.to_dict() if hasattr(ind, 'to_dict') else ind for ind in self.suspicious_indicators],
            "activities": [act.to_dict() if hasattr(act, 'to_dict') else act for act in self.activities],
            "objects_detected": self.objects_detected,
            "motion_level": self.motion_level,
            "tracking_info": self.tracking_info,
            "age_seconds": self.get_age_seconds()
        }

class TemporalMemory:
    """Temporal memory for surveillance intelligence with rolling window."""
    
    def __init__(self, window_seconds: int = 60, max_events_per_camera: int = 100):
        self.window_seconds = window_seconds
        self.max_events_per_camera = max_events_per_camera
        self.memory: Dict[str, deque] = {}  # camera_id -> deque of TemporalEvent
        self.total_events_stored = 0
        
    def add_event(self, intelligence: SurveillanceIntelligence, camera_id: str, 
                  motion_level: str = "unknown", tracking_info: Dict = None) -> None:
        """Add surveillance intelligence to temporal memory."""
        try:
            # Create temporal event
            event = TemporalEvent(
                timestamp=intelligence.timestamp,
                camera_id=camera_id,
                scene_summary=intelligence.scene_summary,
                risk_level=intelligence.risk_level,
                suspicious_indicators=intelligence.suspicious_indicators,
                activities=intelligence.activities,
                objects_detected=[obj.object_class if hasattr(obj, 'object_class') else str(obj) 
                              for obj in intelligence.objects_detected],
                motion_level=motion_level,
                tracking_info=tracking_info or {}
            )
            
            # Initialize camera memory if needed
            if camera_id not in self.memory:
                self.memory[camera_id] = deque(maxlen=self.max_events_per_camera)
            
            # Add event to memory
            self.memory[camera_id].append(event)
            self.total_events_stored += 1
            
            logger.info(f"Added temporal event for {camera_id}: {intelligence.risk_level} risk")
            
        except Exception as e:
            logger.error(f"Error adding temporal event: {e}")
    
    def get_recent_events(self, camera_id: str, window_seconds: Optional[int] = None) -> List[TemporalEvent]:
        """Get recent events for a camera within time window."""
        if camera_id not in self.memory:
            return []
        
        window = window_seconds or self.window_seconds
        current_time = time.time()
        recent_events = []
        
        for event in self.memory[camera_id]:
            if current_time - event.timestamp <= window:
                recent_events.append(event)
        
        return recent_events
    
    def get_recent_event_descriptions(self, camera_id: str, window_seconds: Optional[int] = None) -> List[str]:
        """Get recent event descriptions for a camera."""
        events = self.get_recent_events(camera_id, window_seconds)
        return [event.scene_summary for event in events if event.scene_summary]

    def get_all_recent_events(self, window_seconds: Optional[int] = None) -> Dict[str, List[TemporalEvent]]:
        """Get recent events for all cameras."""
        window = window_seconds or self.window_seconds
        result = {}
        
        for camera_id in self.memory:
            result[camera_id] = self.get_recent_events(camera_id, window)
        
        return result
    
    def cleanup_old_events(self) -> None:
        """Clean up events outside the memory window."""
        try:
            current_time = time.time()
            cleaned_count = 0
            
            for camera_id, events in self.memory.items():
                # Remove events outside window
                while events and (current_time - events[0].timestamp) > self.window_seconds:
                    events.popleft()
                    cleaned_count += 1
            
            if cleaned_count > 0:
                logger.info(f"Cleaned up {cleaned_count} old temporal events")
                
        except Exception as e:
            logger.error(f"Error during temporal memory cleanup: {e}")
    
    def get_suspicious_pattern_history(self, camera_id: str, pattern_type: str = "loitering") -> List[TemporalEvent]:
        """Get history of specific suspicious patterns."""
        recent_events = self.get_recent_events(camera_id)
        pattern_events = []
        
        for event in recent_events:
            for indicator in event.suspicious_indicators:
                if hasattr(indicator, 'indicator_type') and indicator.indicator_type == pattern_type:
                    pattern_events.append(event)
                    break
        
        return pattern_events
    
    def get_risk_trend(self, camera_id: str, window_seconds: int = 30) -> Dict[str, Any]:
        """Analyze risk level trends over time window."""
        recent_events = self.get_recent_events(camera_id, window_seconds)
        
        if not recent_events:
            return {"trend": "stable", "current_risk": "unknown", "change_count": 0}
        
        risk_levels = [event.risk_level for event in recent_events]
        current_risk = risk_levels[-1] if risk_levels else "unknown"
        
        # Count risk level changes
        change_count = 0
        for i in range(1, len(risk_levels)):
            if risk_levels[i] != risk_levels[i-1]:
                change_count += 1
        
        # Determine trend
        if len(risk_levels) < 2:
            trend = "insufficient_data"
        elif change_count == 0:
            trend = "stable"
        elif risk_levels[-1] in ["high", "critical"]:
            trend = "escalating"
        elif risk_levels[-1] == "low" and any(r in ["high", "critical"] for r in risk_levels[:-1]):
            trend = "deescalating"
        else:
            trend = "fluctuating"
        
        return {
            "trend": trend,
            "current_risk": current_risk,
            "change_count": change_count,
            "event_count": len(recent_events),
            "risk_distribution": {level: risk_levels.count(level) for level in set(risk_levels)}
        }
    
    def get_activity_continuity(self, camera_id: str) -> Dict[str, Any]:
        """Analyze activity continuity and patterns."""
        recent_events = self.get_recent_events(camera_id)
        
        if not recent_events:
            return {"continuity": "no_data", "patterns": []}
        
        # Analyze object persistence
        object_timeline = {}
        for event in recent_events:
            for obj in event.objects_detected:
                if obj not in object_timeline:
                    object_timeline[obj] = []
                object_timeline[obj].append(event.timestamp)
        
        # Find persistent objects
        persistent_objects = []
        for obj, timestamps in object_timeline.items():
            if len(timestamps) >= 3:  # Object seen in 3+ events
                duration = timestamps[-1] - timestamps[0]
                persistent_objects.append({
                    "object": obj,
                    "duration": duration,
                    "first_seen": timestamps[0],
                    "last_seen": timestamps[-1],
                    "appearances": len(timestamps)
                })
        
        # Analyze suspicious indicator patterns
        suspicious_patterns = {}
        for event in recent_events:
            for indicator in event.suspicious_indicators:
                if hasattr(indicator, 'indicator_type'):
                    pattern_type = indicator.indicator_type
                    if pattern_type not in suspicious_patterns:
                        suspicious_patterns[pattern_type] = []
                    suspicious_patterns[pattern_type].append(event.timestamp)
        
        return {
            "continuity": "active" if persistent_objects else "intermittent",
            "persistent_objects": persistent_objects,
            "suspicious_patterns": {
                pattern: {
                    "count": len(timestamps),
                    "duration": timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
                }
                for pattern, timestamps in suspicious_patterns.items()
            }
        }
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory usage statistics."""
        total_events = sum(len(events) for events in self.memory.values())
        return {
            "total_cameras": len(self.memory),
            "total_events": total_events,
            "total_events_stored": self.total_events_stored,
            "window_seconds": self.window_seconds,
            "max_events_per_camera": self.max_events_per_camera,
            "camera_breakdown": {
                camera_id: len(events) for camera_id, events in self.memory.items()
            }
        }
    
    def clear_camera_memory(self, camera_id: str) -> None:
        """Clear memory for specific camera."""
        if camera_id in self.memory:
            del self.memory[camera_id]
            logger.info(f"Cleared temporal memory for {camera_id}")
    
    def clear_all_memory(self) -> None:
        """Clear all temporal memory."""
        self.memory.clear()
        self.total_events_stored = 0
        logger.info("Cleared all temporal memory")

# TODO: Add vector database memory for long-term pattern storage
# TODO: Add semantic retrieval for similar historical events
# TODO: Add cross-camera reasoning for multi-camera coordination
# TODO: Add long-term behavior analysis for threat prediction
