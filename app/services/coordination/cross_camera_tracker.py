import logging
import time
from typing import Dict, List, Any, Optional
import uuid
from .coordination_models import GlobalEntity, CameraHandoff, HandoffStatus
from ..memory.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)

class CrossCameraTracker:
    """Tracks entities across multiple camera streams."""
    
    def __init__(self, semantic_retriever: SemanticRetriever):
        self.semantic_retriever = semantic_retriever
        self.global_entities: Dict[str, GlobalEntity] = {}
        self.pending_handoffs: List[CameraHandoff] = []
        self.handoff_window_seconds = 60 # Look back 60s for handoffs
        
    def process_new_detection(self, camera_id: str, object_type: str, description: str, 
                             timestamp: float, metadata: Dict[str, Any] = None) -> str:
        """Process a new detection and check if it's a known global entity."""
        # 1. Search semantic memory for similar entities recently seen in OTHER cameras
        search_query = f"{object_type} {description}"
        similar_incidents = self.semantic_retriever.semantic_search(
            search_query, 
            top_k=5, 
            threshold=0.7,
            filters={"event_type": "scene_analysis"} # Simplified filter
        )
        
        best_match_id = None
        for incident in similar_incidents:
            inc_meta = incident.get('metadata', {})
            inc_cam = inc_meta.get('camera_id')
            inc_time = incident.get('timestamp', 0)
            
            # If seen in a different camera within the handoff window
            if inc_cam != camera_id and (timestamp - inc_time) < self.handoff_window_seconds:
                # Potential match
                best_match_id = self._find_global_entity_by_camera_timestamp(inc_cam, inc_time)
                if best_match_id:
                    logger.info(f"Entity Handoff Detected: {best_match_id} from {inc_cam} to {camera_id}")
                    self._update_global_entity(best_match_id, camera_id, timestamp, metadata)
                    return best_match_id
                    
        # 2. If no match, create new global entity
        new_id = str(uuid.uuid4())[:8]
        self.global_entities[new_id] = GlobalEntity(
            entity_id=new_id,
            object_type=object_type,
            first_seen=timestamp,
            last_seen=timestamp,
            seen_in_cameras=[camera_id],
            metadata=metadata or {}
        )
        return new_id

    def _find_global_entity_by_camera_timestamp(self, camera_id: str, timestamp: float) -> Optional[str]:
        for ent_id, ent in self.global_entities.items():
            if camera_id in ent.seen_in_cameras and abs(ent.last_seen - timestamp) < 5:
                return ent_id
        return None

    def _update_global_entity(self, entity_id: str, camera_id: str, timestamp: float, metadata: Dict[str, Any]):
        ent = self.global_entities[entity_id]
        ent.last_seen = timestamp
        if camera_id not in ent.seen_in_cameras:
            ent.seen_in_cameras.append(camera_id)
        if metadata:
            ent.metadata.update(metadata)

    def get_active_entities(self) -> List[GlobalEntity]:
        """Return entities seen within the last 5 minutes."""
        now = time.time()
        return [e for e in self.global_entities.values() if (now - e.last_seen) < 300]
