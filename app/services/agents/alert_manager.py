import logging
from typing import Dict, List, Any, Optional
import time
import uuid
from .agent_models import ProactiveAlert, AlertSeverity, AlertHistory
from ..reasoning.reasoning_models import SurveillanceIntelligence

logger = logging.getLogger(__name__)

class AlertManager:
    """Intelligent alert generation with cooldown and suppression."""
    
    def __init__(self):
        self.history = {} # camera_id -> AlertHistory
        self.cooldown_seconds = 60
        
    def analyze_and_alert(self, camera_id: str, intelligence: SurveillanceIntelligence) -> List[ProactiveAlert]:
        """Check for threat patterns and generate necessary alerts."""
        if camera_id not in self.history:
            self.history[camera_id] = AlertHistory(camera_id=camera_id)
            
        history = self.history[camera_id]
        new_alerts = []
        
        # 1. Risk Escalation Alert
        if intelligence.risk_level in ["high", "critical"]:
            alert = self._create_alert(
                camera_id, 
                AlertSeverity.HIGH if intelligence.risk_level == "high" else AlertSeverity.CRITICAL,
                f"Elevated Risk: {intelligence.risk_level.upper()}",
                intelligence.scene_summary,
                ["Real-time analysis detected significant threat level"]
            )
            if self._should_send(history, "risk_escalation", alert):
                new_alerts.append(alert)
                
        # 2. Suspicious Pattern Alerts
        for indicator in intelligence.suspicious_indicators:
            alert = self._create_alert(
                camera_id,
                AlertSeverity.MEDIUM,
                f"Suspicious Pattern: {indicator.indicator_type}",
                indicator.description,
                [f"Triggered by {indicator.indicator_type} with {indicator.confidence:.0%} confidence"]
            )
            if self._should_send(history, f"pattern_{indicator.indicator_type}", alert):
                new_alerts.append(alert)
                
        # Update history
        for alert in new_alerts:
            history.alerts.append(alert)
            # Limit history size
            if len(history.alerts) > 50: history.alerts.pop(0)
            
        return new_alerts

    def _create_alert(self, camera_id: str, severity: AlertSeverity, title: str, 
                      description: str, reasoning: List[str]) -> ProactiveAlert:
        return ProactiveAlert(
            alert_id=str(uuid.uuid4()),
            camera_id=camera_id,
            severity=severity,
            title=title,
            description=description,
            reasoning=reasoning,
            timestamp=time.time()
        )

    def _should_send(self, history: AlertHistory, alert_type: str, alert: ProactiveAlert) -> bool:
        """Apply cooldown and deduplication."""
        last_time = history.last_alert_time.get(alert_type, 0)
        if (time.time() - last_time) < self.cooldown_seconds:
            return False
            
        history.last_alert_time[alert_type] = time.time()
        logger.info(f"New Proactive Alert for {alert.camera_id}: {alert.title} ({alert.severity.value})")
        return True
