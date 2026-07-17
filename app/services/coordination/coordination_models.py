from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import time
from enum import Enum

class HandoffStatus(Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    EXPIRED = "expired"

@dataclass
class GlobalEntity:
    """Represents an entity tracked across multiple cameras."""
    entity_id: str
    object_type: str
    first_seen: float
    last_seen: float
    seen_in_cameras: List[str] = field(default_factory=list)
    risk_history: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
@dataclass
class CameraHandoff:
    """Represents a potential handoff of an entity between cameras."""
    entity_id: str
    from_camera: str
    to_camera: Optional[str] = None
    handoff_time: float = field(default_factory=time.time)
    status: HandoffStatus = HandoffStatus.PENDING
    confidence: float = 0.0

@dataclass
class SystemLiveState:
    """Centralized live state of the entire surveillance system."""
    active_cameras: List[str] = field(default_factory=list)
    global_risk_level: str = "low"
    active_incidents: List[Dict[str, Any]] = field(default_factory=list)
    unresolved_alerts: List[Dict[str, Any]] = field(default_factory=list)
    camera_risk_map: Dict[str, str] = field(default_factory=dict)
    last_update: float = field(default_factory=time.time)

@dataclass
class MultiCameraSummary:
    """Aggregated summary across all cameras."""
    total_active_cameras: int
    system_risk_score: float
    active_threats_count: int
    top_risk_cameras: List[str]
    ongoing_activities: List[str]
    timestamp: float = field(default_factory=time.time)
