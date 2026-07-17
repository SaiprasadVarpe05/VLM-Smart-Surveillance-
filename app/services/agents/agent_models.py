from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
import time

class AlertSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class QueryIntent(Enum):
    GENERAL = "general"
    SUSPICIOUS_ACTIVITY = "suspicious_activity"
    PERSON_RETRIEVAL = "person_retrieval"
    OBJECT_RETRIEVAL = "object_retrieval"
    RISK_SUMMARY = "risk_summary"
    TEMPORAL_ANALYSIS = "temporal_analysis"

@dataclass
class CameraAgentState:
    camera_id: str
    current_activity_summary: str = "Initializing..."
    active_risk_level: str = "low"
    tracked_entities: List[str] = field(default_factory=list)
    ongoing_patterns: List[str] = field(default_factory=list)
    latest_alerts: List[str] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

@dataclass
class SurveillanceQuery:
    query_text: str
    camera_id: str
    intent: QueryIntent = QueryIntent.GENERAL
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AgentResponse:
    query: str
    response_text: str
    risk_level: str
    confidence: float
    timestamp: float = field(default_factory=time.time)
    detected_objects: List[str] = field(default_factory=list)
    relevant_timestamps: List[float] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ProactiveAlert:
    alert_id: str
    camera_id: str
    severity: AlertSeverity
    title: str
    description: str
    reasoning: List[str]
    timestamp: float = field(default_factory=time.time)
    visual_context_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AlertHistory:
    camera_id: str
    alerts: List[ProactiveAlert] = field(default_factory=list)
    last_alert_time: Dict[str, float] = field(default_factory=dict) # type -> timestamp
