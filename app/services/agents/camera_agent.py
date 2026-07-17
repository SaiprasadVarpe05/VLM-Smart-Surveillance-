import logging
import time
from typing import Dict, List, Any, Optional
from .agent_models import CameraAgentState, SurveillanceQuery, AgentResponse, ProactiveAlert
from .agent_memory import AgentMemory
from .query_processor import QueryProcessor
from .response_generator import ResponseGenerator
from .alert_manager import AlertManager
from ..reasoning.reasoning_models import SurveillanceIntelligence

logger = logging.getLogger(__name__)

class CameraAgent:
    """Core intelligent agent for a single camera or video stream."""
    
    def __init__(self, camera_id: str, agent_memory: AgentMemory):
        self.camera_id = camera_id
        self.memory = agent_memory
        
        # Sub-components
        self.query_processor = QueryProcessor(self.memory)
        self.response_generator = ResponseGenerator()
        self.alert_manager = AlertManager()
        
        # Current State
        self.state = CameraAgentState(camera_id=camera_id)
        
    def update_state(self, intelligence: SurveillanceIntelligence) -> List[ProactiveAlert]:
        """Update agent's internal state with fresh intelligence and check for alerts."""
        start_time = time.time()
        
        # Update current state
        self.state.current_activity_summary = intelligence.scene_summary
        self.state.active_risk_level = intelligence.risk_level
        self.state.last_updated = time.time()
        
        # Track entities
        self.state.tracked_entities = [obj.object_class if hasattr(obj, 'object_class') else str(obj) 
                                      for obj in intelligence.objects_detected]
        
        # Analyze and generate alerts
        alerts = self.alert_manager.analyze_and_alert(self.camera_id, intelligence)
        
        # Update pattern list from memory
        patterns = self.memory.get_activity_patterns(self.camera_id)
        self.state.ongoing_patterns = list(patterns.get('suspicious_patterns', {}).keys())
        
        latency = time.time() - start_time
        logger.debug(f"Agent state updated for {self.camera_id} in {latency:.3f}s")
        
        return alerts

    def handle_query(self, query_text: str) -> AgentResponse:
        """Process natural language query and return agent response."""
        logger.info(f"Agent {self.camera_id} handling query: '{query_text}'")
        
        # Process query
        processed_query = self.query_processor.process_query(query_text, self.camera_id)
        
        # Generate response
        response = self.response_generator.generate_response(processed_query)
        
        return response

    def get_summary(self) -> Dict[str, Any]:
        """Get a concise summary of the agent's current state."""
        return {
            "camera_id": self.camera_id,
            "current_status": self.state.current_activity_summary,
            "risk_level": self.state.active_risk_level,
            "active_patterns": self.state.ongoing_patterns,
            "last_updated": self.state.last_updated
        }
