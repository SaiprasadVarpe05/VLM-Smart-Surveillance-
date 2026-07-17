import logging
import time
from typing import Dict, List, Any, Optional
from .multi_camera_manager import MultiCameraManager
from .cross_camera_tracker import CrossCameraTracker
from .coordination_models import MultiCameraSummary

logger = logging.getLogger(__name__)

class LiveMonitor:
    """Centralized live monitoring service for the entire surveillance system."""
    
    def __init__(self, manager: MultiCameraManager, tracker: CrossCameraTracker):
        self.manager = manager
        self.tracker = tracker
        
    def generate_system_summary(self) -> MultiCameraSummary:
        """Generate a high-level summary of the entire system state."""
        status = self.manager.get_system_status()
        active_entities = self.tracker.get_active_entities()
        
        # Determine top risk cameras
        risk_map = status.get("camera_risks", {})
        sorted_cameras = sorted(
            risk_map.items(), 
            key=lambda x: self._risk_to_int(x[1]), 
            reverse=True
        )
        top_risk_cameras = [c[0] for c in sorted_cameras[:3]]
        
        # Collect ongoing activities
        activities = []
        for agent in self.manager.camera_agents.values():
            summary = agent.get_summary()
            if summary.get("active_patterns"):
                activities.append(f"{agent.camera_id}: {', '.join(summary['active_patterns'])}")
        
        return MultiCameraSummary(
            total_active_cameras=status["active_cameras"],
            system_risk_score=float(self._risk_to_int(status["global_risk"])),
            active_threats_count=status["unresolved_alerts_count"],
            top_risk_cameras=top_risk_cameras,
            ongoing_activities=activities[:5] # Limit to top 5
        )

    def _risk_to_int(self, risk: str) -> int:
        return {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(risk, 0)

    def get_live_dashboard_data(self) -> Dict[str, Any]:
        """Consolidated data for a live monitoring dashboard."""
        summary = self.generate_system_summary()
        active_entities = self.tracker.get_active_entities()
        
        return {
            "summary": {
                "total_cameras": summary.total_active_cameras,
                "global_risk": self.manager.system_state.global_risk_level,
                "threat_count": summary.active_threats_count,
                "timestamp": summary.timestamp
            },
            "top_risk_cameras": [
                {
                    "camera_id": cam, 
                    "risk": self.manager.system_state.camera_risk_map.get(cam),
                    "activity": self.manager.camera_agents[cam].state.current_activity_summary if cam in self.manager.camera_agents else "N/A"
                }
                for cam in summary.top_risk_cameras
            ],
            "active_entities": [
                {
                    "id": ent.entity_id,
                    "type": ent.object_type,
                    "cameras": ent.seen_in_cameras,
                    "duration": int(time.time() - ent.first_seen)
                }
                for ent in active_entities
            ],
            "recent_alerts": self.manager.system_state.unresolved_alerts[-10:] # Last 10 alerts
        }

# TODO: Add real-time websocket streaming support
# TODO: Add distributed deployment synchronization
# TODO: Add edge coordination protocols
# TODO: Add PTZ camera coordination logic
