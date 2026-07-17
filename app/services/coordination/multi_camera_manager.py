import logging
from typing import Dict, List, Any, Optional
import time
from .coordination_models import SystemLiveState
from ..agents.camera_agent import CameraAgent

logger = logging.getLogger(__name__)

class MultiCameraManager:
    """Manages coordination between multiple camera agents."""
    
    def __init__(self):
        self.camera_agents: Dict[str, CameraAgent] = {}
        self.shared_threats: List[Dict[str, Any]] = []
        self.system_state = SystemLiveState()
        
    def register_camera(self, camera_id: str, agent: CameraAgent):
        """Register a camera agent with the manager."""
        self.camera_agents[camera_id] = agent
        if camera_id not in self.system_state.active_cameras:
            self.system_state.active_cameras.append(camera_id)
        logger.info(f"Camera registered: {camera_id}")
        
    def update_camera_state(self, camera_id: str, risk_level: str, summary: str):
        """Update the centralized state for a specific camera."""
        self.system_state.camera_risk_map[camera_id] = risk_level
        self.system_state.last_update = time.time()
        
        # Recalculate global risk
        self._update_global_risk()
        
    def broadcast_alert(self, camera_id: str, alert: Dict[str, Any]):
        """Share a significant alert with all other camera agents."""
        self.system_state.unresolved_alerts.append({
            "camera_id": camera_id,
            "alert": alert,
            "timestamp": time.time()
        })
        
        # In a real system, we might trigger adjacent cameras to look for specific patterns
        logger.info(f"Central Alert Registry: {alert.get('title')} from {camera_id}")

    def get_system_status(self) -> Dict[str, Any]:
        """Get the current aggregated status of all cameras."""
        return {
            "active_cameras": len(self.camera_agents),
            "global_risk": self.system_state.global_risk_level,
            "camera_risks": self.system_state.camera_risk_map,
            "unresolved_alerts_count": len(self.system_state.unresolved_alerts),
            "last_update": self.system_state.last_update
        }

    def _update_global_risk(self):
        risks = list(self.system_state.camera_risk_map.values())
        if not risks:
            self.system_state.global_risk_level = "low"
            return
            
        risk_priority = {"critical": 4, "high": 3, "medium": 2, "low": 1}
        max_risk = max(risks, key=lambda r: risk_priority.get(r, 0))
        self.system_state.global_risk_level = max_risk
