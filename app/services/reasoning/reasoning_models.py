from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
import json
import time

class RiskLevel(Enum):
    """Risk level enumeration."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class ActivityType(Enum):
    """Activity type enumeration."""
    NORMAL = "normal"
    SUSPICIOUS = "suspicious"
    ABNORMAL = "abnormal"
    THREATENING = "threatening"

@dataclass
class SuspiciousIndicator:
    """Represents a suspicious activity indicator."""
    indicator_type: str  # e.g., "loitering", "unauthorized_access", "unusual_behavior"
    description: str
    severity: RiskLevel
    confidence: float
    location: Optional[str] = None
    duration: Optional[float] = None
    associated_objects: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "indicator_type": self.indicator_type,
            "description": self.description,
            "severity": self.severity.value,
            "confidence": self.confidence,
            "location": self.location,
            "duration": self.duration,
            "associated_objects": self.associated_objects
        }

@dataclass
class ActivitySummary:
    """Summary of detected activities."""
    activity_type: ActivityType
    description: str
    participants: List[str] = field(default_factory=list)  # e.g., ["person", "vehicle"]
    risk_level: RiskLevel = RiskLevel.LOW
    confidence: float = 0.0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    location: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "activity_type": self.activity_type.value,
            "description": self.description,
            "participants": self.participants,
            "risk_level": self.risk_level.value,
            "confidence": self.confidence,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "location": self.location
        }

@dataclass
class DetectedObject:
    """Represents a detected object in the scene."""
    object_class: str
    count: int
    confidence: float
    location: Optional[str] = None
    bounding_boxes: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "object_class": self.object_class,
            "count": self.count,
            "confidence": self.confidence,
            "location": self.location,
            "bounding_boxes": self.bounding_boxes
        }

@dataclass
class SceneAnalysis:
    """Complete scene analysis result."""
    scene_summary: str
    activities: List[ActivitySummary] = field(default_factory=list)
    suspicious_indicators: List[SuspiciousIndicator] = field(default_factory=list)
    objects_detected: List[DetectedObject] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    camera_id: str = "unknown"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "scene_summary": self.scene_summary,
            "activities": [activity.to_dict() for activity in self.activities],
            "suspicious_indicators": [indicator.to_dict() for indicator in self.suspicious_indicators],
            "objects_detected": [obj.to_dict() for obj in self.objects_detected],
            "timestamp": self.timestamp,
            "camera_id": self.camera_id
        }

@dataclass
class RiskAssessment:
    """Risk assessment result."""
    numeric_score: float  # 0.0 to 1.0
    risk_level: RiskLevel
    reasoning: List[str] = field(default_factory=list)
    confidence: float = 0.0
    recommended_action: str = ""
    contributing_factors: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "numeric_score": self.numeric_score,
            "risk_level": self.risk_level.value,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "recommended_action": self.recommended_action,
            "contributing_factors": self.contributing_factors
        }

@dataclass
class SurveillanceIntelligence:
    """Complete surveillance intelligence output."""
    scene_summary: str
    risk_level: str
    scene_description: str = ""
    recommended_action: str = ""
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    activities: List[ActivitySummary] = field(default_factory=list)
    suspicious_indicators: List[SuspiciousIndicator] = field(default_factory=list)
    objects_detected: List[DetectedObject] = field(default_factory=list)
    risk_assessment: Optional[RiskAssessment] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary matching expected schema."""
        return {
            "scene_summary": self.scene_summary,
            "activities": [activity.to_dict() for activity in self.activities],
            "risk_level": self.risk_level,
            "suspicious_indicators": [indicator.to_dict() for indicator in self.suspicious_indicators],
            "objects_detected": [obj.to_dict() for obj in self.objects_detected],
            "recommended_action": self.recommended_action,
            "confidence": self.confidence,
            "timestamp": self.timestamp
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

# TODO: Add semantic memory integration for enhanced reasoning
# TODO: Add temporal reasoning models for pattern recognition
# TODO: Add vector database integration for similarity matching
# TODO: Add camera agent reasoning for multi-camera coordination
# TODO: Add behavior prediction models for proactive surveillance
