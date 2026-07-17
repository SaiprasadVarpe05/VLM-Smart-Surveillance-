from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from enum import Enum
import time
import numpy as np

class EventType(Enum):
    """Event types for semantic memory."""
    SCENE_ANALYSIS = "scene_analysis"
    SUSPICIOUS_ACTIVITY = "suspicious_activity"
    TEMPORAL_PATTERN = "temporal_pattern"
    RISK_ASSESSMENT = "risk_assessment"
    ACTIVITY_SUMMARY = "activity_summary"

class RiskLevel(Enum):
    """Risk levels for events."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class EventEmbedding:
    """Represents an event embedding with metadata."""
    event_id: str
    embedding: np.ndarray
    event_type: EventType
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_id": self.event_id,
            "embedding": self.embedding.tolist(),
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }

@dataclass
class SemanticEvent:
    """Represents a semantic event in memory."""
    event_id: str
    event_type: EventType
    camera_id: str
    timestamp: float
    text_content: str
    risk_level: RiskLevel
    confidence: float
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "text_content": self.text_content,
            "risk_level": self.risk_level.value,
            "confidence": self.confidence,
            "embedding": self.embedding.tolist() if self.embedding is not None else None,
            "metadata": self.metadata
        }

@dataclass
class RetrievalResult:
    """Represents a semantic retrieval result."""
    event_id: str
    similarity_score: float
    event_type: EventType
    text_content: str
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_id": self.event_id,
            "similarity_score": self.similarity_score,
            "event_type": self.event_type.value,
            "text_content": self.text_content,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }

@dataclass
class SceneAnalysisEvent(SemanticEvent):
    """Scene analysis specific event."""
    objects_detected: List[str] = field(default_factory=list)
    activities: List[str] = field(default_factory=list)
    scene_summary: str = ""
    
    def __post_init__(self):
        self.event_type = EventType.SCENE_ANALYSIS
        self.text_content = self.scene_summary

@dataclass
class SuspiciousActivityEvent(SemanticEvent):
    """Suspicious activity specific event."""
    activity_type: str = ""
    description: str = ""
    severity: RiskLevel = RiskLevel.LOW
    location: Optional[str] = None
    
    def __post_init__(self):
        self.event_type = EventType.SUSPICIOUS_ACTIVITY
        self.text_content = f"{self.activity_type}: {self.description}"

@dataclass
class TemporalPatternEvent(SemanticEvent):
    """Temporal pattern specific event."""
    pattern_type: str = ""
    duration: float = 0.0
    frequency: int = 0
    description: str = ""
    
    def __post_init__(self):
        self.event_type = EventType.TEMPORAL_PATTERN
        self.text_content = self.description

@dataclass
class MemoryStats:
    """Memory statistics."""
    total_events: int = 0
    events_by_type: Dict[str, int] = field(default_factory=dict)
    events_by_risk: Dict[str, int] = field(default_factory=dict)
    oldest_event: Optional[float] = None
    newest_event: Optional[float] = None
    embedding_dimension: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_events": self.total_events,
            "events_by_type": self.events_by_type,
            "events_by_risk": self.events_by_risk,
            "oldest_event": self.oldest_event,
            "newest_event": self.newest_event,
            "embedding_dimension": self.embedding_dimension
        }

def create_scene_analysis_event(event_id: str, camera_id: str, scene_summary: str,
                              objects: List[str], activities: List[str], risk_level: str,
                              confidence: float, timestamp: Optional[float] = None) -> SceneAnalysisEvent:
    """Create a scene analysis event."""
    return SceneAnalysisEvent(
        event_id=event_id,
        camera_id=camera_id,
        timestamp=timestamp or time.time(),
        scene_summary=scene_summary,
        objects_detected=objects,
        activities=activities,
        risk_level=RiskLevel(risk_level),
        confidence=confidence
    )

def create_suspicious_activity_event(event_id: str, camera_id: str, activity_type: str,
                                   description: str, severity: str, confidence: float,
                                   location: Optional[str] = None, timestamp: Optional[float] = None) -> SuspiciousActivityEvent:
    """Create a suspicious activity event."""
    return SuspiciousActivityEvent(
        event_id=event_id,
        camera_id=camera_id,
        timestamp=timestamp or time.time(),
        activity_type=activity_type,
        description=description,
        severity=RiskLevel(severity),
        confidence=confidence,
        location=location
    )

def create_temporal_pattern_event(event_id: str, camera_id: str, pattern_type: str,
                                 description: str, duration: float, frequency: int,
                                 risk_level: str, confidence: float,
                                 timestamp: Optional[float] = None) -> TemporalPatternEvent:
    """Create a temporal pattern event."""
    return TemporalPatternEvent(
        event_id=event_id,
        camera_id=camera_id,
        timestamp=timestamp or time.time(),
        pattern_type=pattern_type,
        description=description,
        duration=duration,
        frequency=frequency,
        risk_level=RiskLevel(risk_level),
        confidence=confidence
    )

# TODO: Add cross-camera event models
# TODO: Add event relationship models
# TODO: Add event clustering models
# TODO: Add event sequence models
# TODO: Add event anomaly detection models
