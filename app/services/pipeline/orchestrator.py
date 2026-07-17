from typing import Dict, List, Tuple
import time
import logging
from app.models.database import save_event
from app.services.ingestion.frame_extractor import extract_keyframes
from app.services.captioning.qwen_vl_service import QwenVLService
from app.services.detection.yolo_detector import YOLO11Service
from app.services.detection.object_tracker import ObjectTrackingService
from app.services.memory.embedding_service import EmbeddingService
from app.services.memory.vector_store import VectorStore
from app.services.memory.semantic_retriever import SemanticRetriever
from app.services.memory.memory_models import (
    create_scene_analysis_event, create_suspicious_activity_event,
    create_temporal_pattern_event, EventType
)
from app.services.agents.camera_agent import CameraAgent
from app.services.agents.agent_memory import AgentMemory
from app.services.coordination.multi_camera_manager import MultiCameraManager
from app.services.coordination.cross_camera_tracker import CrossCameraTracker
from app.services.coordination.live_monitor import LiveMonitor
from app.services.query.query_processor import QueryProcessor
from app.services.query.response_generator import ResponseGenerator

# Configure lightweight logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VideoOrchestrator:
    """Orchestrates the surveillance video processing pipeline."""
    
    def __init__(self):
        self.query_processor = QueryProcessor()
        self.response_generator = ResponseGenerator()
        self._services = []  # Track services for cleanup
        logger.info("VideoOrchestrator initialized with Query and Response services")
    
    def cleanup(self):
        """Clean up all services and resources."""
        try:
            logger.info("Cleaning up VideoOrchestrator services...")
            
            # Clean up tracked services
            for service in reversed(self._services):
                if hasattr(service, 'cleanup'):
                    service.cleanup()
            
            # Clean up core services
            if hasattr(self, 'qwen_service'):
                self.qwen_service.cleanup()
            if hasattr(self, 'vector_store'):
                self.vector_store.cleanup()
            
            self._services.clear()
            logger.info("VideoOrchestrator cleanup complete")
            
        except Exception as e:
            logger.error(f"Error during VideoOrchestrator cleanup: {e}")

    def process_video(self, video_path: str, video_id: str) -> Dict:
        """Process video: extract keyframes, detect objects, track, generate surveillance intelligence."""
        logger.info(f"Processing video: {video_path}")
        
        # Initialize services
        yolo_service = YOLO11Service()
        tracking_service = ObjectTrackingService()
        qwen_service = QwenVLService()
        
        # Initialize semantic memory services
        embedding_service = EmbeddingService()
        vector_store = VectorStore(max_size=5000)
        semantic_retriever = SemanticRetriever(embedding_service, vector_store)
        
        # Track services for cleanup
        self.qwen_service = qwen_service
        self.vector_store = vector_store
        self._services.extend([yolo_service, tracking_service, embedding_service, semantic_retriever])
        
        # Initialize Camera Agent
        agent_memory = AgentMemory(qwen_service.temporal_memory, semantic_retriever)
        camera_id = f"Camera-{video_id[:8]}"
        camera_agent = CameraAgent(camera_id, agent_memory)
        
        # Initialize Coordination Services (In a live system, these would be persistent singletons)
        multi_camera_manager = MultiCameraManager()
        multi_camera_manager.register_camera(camera_id, camera_agent)
        cross_camera_tracker = CrossCameraTracker(semantic_retriever)
        live_monitor = LiveMonitor(multi_camera_manager, cross_camera_tracker)
        
        logger.info("Coordination and Agent services initialized")
        
        # Extract intelligent keyframes using scoring (3 candidates per 3s, pick best 1-2)
        keyframes = extract_keyframes(video_path, interval_seconds=3)
        logger.info(f"Processing {len(keyframes)} selected keyframes...")
        
        events = []
        detection_summary = {"total_detections": 0, "by_class": {}}
        tracking_summary = None
        intelligence_summary = {"total_frames": 0, "risk_levels": {"low": 0, "medium": 0, "high": 0, "critical": 0}}
    
        for i, (timestamp, frame) in enumerate(keyframes):
            try:
                # Step 1: Object detection on keyframe only
                start_time = time.time()
                detections = yolo_service.detect_objects_in_keyframe(frame, timestamp, i)
                detection_time = time.time() - start_time
                
                # Step 2: Update tracking with detections
                tracking_results = tracking_service.process_detections(detections, timestamp)
                
                # Step 2.1: Cross-camera entity tracking
                for detection in detections:
                    global_id = cross_camera_tracker.process_new_detection(
                        camera_id=camera_id,
                        object_type=detection.object_class,
                        description=f"Confidence {detection.confidence:.2f} at {timestamp}",
                        timestamp=timestamp
                    )
                    # Attach global ID to detection for visibility
                    detection.metadata = {"global_id": global_id}
                
                # Step 3: Generate surveillance intelligence with Qwen2.5-VL
                intelligence_start = time.time()
                
                # Prepare context for Qwen2.5-VL
                detection_context = {
                    "detections": [
                        {"class": d.object_class, "confidence": d.confidence, "bbox": d.bounding_box}
                        for d in detections
                    ],
                    "total_objects": len(detections)
                }
                
                tracking_context = {
                    "active_tracks": len(tracking_results),
                    "track_types": list(set(t.object_type for t in tracking_results)),
                    "by_type": {}
                }
                for t in tracking_results:
                    tracking_context["by_type"][t.object_type] = tracking_context["by_type"].get(t.object_type, 0) + 1
                
                # Determine motion level based on detections and tracking
                motion_level = "low"
                if len(detections) > 5 or len(tracking_results) > 3:
                    motion_level = "high"
                elif len(detections) > 2 or len(tracking_results) > 1:
                    motion_level = "medium"
                
                # Prepare frame metadata
                frame_metadata = {
                    "frame_number": i,
                    "total_frames": len(keyframes),
                    "detection_count": len(detections),
                    "tracking_count": len(tracking_results)
                }
                
                # Generate structured surveillance intelligence with temporal reasoning
                intelligence = qwen_service.generate_surveillance_intelligence(
                    frame=frame,
                    timestamp=timestamp,
                    camera_id=camera_id,
                    detection_context=detection_context,
                    tracking_context=tracking_context,
                    motion_level=motion_level,
                    frame_metadata=frame_metadata,
                    force_inference=False  # Use trigger-based optimization
                )
                
                intelligence_time = time.time() - intelligence_start
                
                # Store intelligence in temporal memory
                qwen_service.temporal_memory.add_event(
                    intelligence, camera_id, motion_level or "unknown", tracking_context
                )
                logger.info(f"Intelligence stored in temporal memory for {video_id}")
                
                # Step 4: Save structured intelligence to database
                save_event(
                    video_id=video_id,
                    timestamp=timestamp,
                    caption=intelligence.scene_description if hasattr(intelligence, 'scene_description') and intelligence.scene_description else "Scene analysis unavailable",
                    event_type=intelligence.risk_level,
                    confidence=intelligence.confidence
                )
                
                # Step 5: Store high-risk events in semantic memory
                semantic_storage_start = time.time()
                
                # Store scene analysis if high risk or suspicious
                if intelligence.risk_level in ["high", "critical"] or intelligence.suspicious_indicators:
                    scene_event = create_scene_analysis_event(
                        event_id=f"scene_{video_id}_{i}_{int(timestamp)}",
                        camera_id=camera_id,
                        scene_summary=intelligence.scene_summary,
                        objects=[obj.object_class if hasattr(obj, 'object_class') else str(obj) 
                               for obj in intelligence.objects_detected],
                        activities=[act.description if hasattr(act, 'description') else str(act) 
                                  for act in intelligence.activities],
                        risk_level=intelligence.risk_level,
                        confidence=intelligence.confidence,
                        timestamp=timestamp
                    )
                    
                    # Generate embedding and store
                    scene_embedding = embedding_service.generate_scene_embedding(
                        intelligence.scene_summary,
                        {
                            "risk_level": intelligence.risk_level,
                            "objects_detected": [obj.object_class if hasattr(obj, 'object_class') else str(obj) 
                                              for obj in intelligence.objects_detected],
                            "activities": [act.description if hasattr(act, 'description') else str(act) 
                                         for act in intelligence.activities]
                        }
                    )
                    
                    if scene_embedding is not None:
                        vector_store.add_embedding(
                            scene_embedding,
                            {
                                "event_type": "scene_analysis",
                                "camera_id": camera_id,
                                "video_id": video_id,
                                "frame_index": i,
                                "timestamp": timestamp,
                                "risk_level": intelligence.risk_level,
                                "scene_summary": intelligence.scene_summary
                            }
                        )
                        logger.info(f"Stored scene analysis in semantic memory: {intelligence.risk_level} risk")
                
                # Store suspicious indicators
                for indicator in intelligence.suspicious_indicators:
                    if hasattr(indicator, 'indicator_type') and hasattr(indicator, 'description'):
                        suspicious_event = create_suspicious_activity_event(
                            event_id=f"susp_{video_id}_{i}_{int(timestamp)}_{indicator.indicator_type}",
                            camera_id=camera_id,
                            activity_type=indicator.indicator_type,
                            description=indicator.description,
                            severity=indicator.severity.value if hasattr(indicator, 'severity') else "medium",
                            confidence=indicator.confidence if hasattr(indicator, 'confidence') else 0.5,
                            timestamp=timestamp
                        )
                        
                        # Generate embedding and store
                        indicator_embedding = embedding_service.generate_suspicious_indicator_embedding(
                            indicator.indicator_type,
                            indicator.description,
                            indicator.severity.value if hasattr(indicator, 'severity') else ""
                        )
                        
                        if indicator_embedding is not None:
                            vector_store.add_embedding(
                                indicator_embedding,
                                {
                                    "event_type": "suspicious_activity",
                                    "indicator_type": indicator.indicator_type,
                                    "camera_id": camera_id,
                                    "video_id": video_id,
                                    "frame_index": i,
                                    "timestamp": timestamp,
                                    "severity": indicator.severity.value if hasattr(indicator, 'severity') else "medium",
                                    "description": indicator.description
                                }
                            )
                            logger.info(f"Stored suspicious activity in semantic memory: {indicator.indicator_type}")
                
                # Step 6: Update Camera Agent state and generate proactive alerts
                agent_alerts = camera_agent.update_state(intelligence)
                if agent_alerts:
                    logger.info(f"Agent generated {len(agent_alerts)} proactive alerts")
                    for alert in agent_alerts:
                        multi_camera_manager.broadcast_alert(camera_id, alert.__dict__)
                
                # Step 7: Update centralized multi-camera state
                multi_camera_manager.update_camera_state(
                    camera_id=camera_id,
                    risk_level=intelligence.risk_level,
                    summary=intelligence.scene_summary
                )
                
                semantic_storage_time = time.time() - semantic_storage_start
                
                # Extract risk assessment if available
                risk_assessment = None
                if hasattr(intelligence, 'risk_assessment') and intelligence.risk_assessment:
                    risk_assessment = intelligence.risk_assessment.to_dict()
                
                # Compile enhanced event data with backward compatibility
                event_data = {
                    "timestamp": float(timestamp),
                    "scene_description": str(intelligence.scene_summary),
                    "risk_level": str(intelligence.risk_level.value if hasattr(intelligence.risk_level, 'value') else intelligence.risk_level),
                    "confidence": float(intelligence.confidence),
                    "detected_objects": [obj.to_dict() if hasattr(obj, 'to_dict') else str(obj) for obj in intelligence.objects_detected],
                    "activities": [activity.to_dict() if hasattr(activity, 'to_dict') else str(activity) for activity in intelligence.activities],
                    "suspicious_indicators": [indicator.to_dict() if hasattr(indicator, 'to_dict') else str(indicator) for indicator in intelligence.suspicious_indicators],
                    "recommended_action": str(intelligence.recommended_action),
                    "agent_alerts": [
                        {
                            "alert_id": str(a.alert_id),
                            "severity": str(a.severity.value if hasattr(a.severity, 'value') else a.severity),
                            "title": str(a.title),
                            "description": str(a.description),
                            "timestamp": float(a.timestamp),
                            "reasoning": [str(r) for r in a.reasoning]
                        } for a in agent_alerts
                    ] if 'agent_alerts' in locals() else [],
                    "agent_summary": {
                        "camera_id": str(camera_agent.camera_id),
                        "current_status": str(camera_agent.state.current_activity_summary),
                        "risk_level": str(camera_agent.state.active_risk_level.value if hasattr(camera_agent.state.active_risk_level, 'value') else camera_agent.state.active_risk_level),
                        "active_patterns": [str(p) for p in camera_agent.state.ongoing_patterns],
                        "last_updated": float(camera_agent.state.last_updated)
                    },
                    "risk_assessment": risk_assessment,
                    "detections": int(len(detections)),
                    "tracks": int(len(tracking_results)),
                    "processing_time": {
                        "detection": detection_time,
                        "intelligence": intelligence_time,
                        "semantic_storage": semantic_storage_time,
                        "total": detection_time + intelligence_time + semantic_storage_time
                    }
                }
                
                # Legacy compatibility fields
                if risk_assessment:
                    event_data["risk_factors"] = risk_assessment.get("reasoning", [])
                    event_data["recommendations"] = [risk_assessment.get("recommended_action", "")]
                else:
                    event_data["risk_factors"] = []
                    event_data["recommendations"] = []
                
                events.append(event_data)
                
                # Update summaries
                detection_summary["total_detections"] += len(detections)
                for detection in detections:
                    class_name = detection.object_class
                    detection_summary["by_class"][class_name] = detection_summary["by_class"].get(class_name, 0) + 1
                
                intelligence_summary["total_frames"] += 1
                intelligence_summary["risk_levels"][intelligence.risk_level] = intelligence_summary["risk_levels"].get(intelligence.risk_level, 0) + 1
                
                # Progress update every 10 frames
                if (i + 1) % 10 == 0:
                    logger.info(f"  Progress: {i+1}/{len(keyframes)} keyframes processed")
                    
            except Exception as e:
                logger.error(f"Error processing keyframe {i+1}: {e}")
                continue
        
        # Get final tracking summary
        tracking_summary = tracking_service.get_tracking_summary()
        
        logger.info(f"Video processing complete. Total frames: {len(events)}")
        logger.info(f"Detection summary: {detection_summary}")
        logger.info(f"Tracking summary: {tracking_summary}")
        logger.info(f"Intelligence summary: {intelligence_summary}")
        
        # Get semantic memory statistics
        semantic_stats = semantic_retriever.get_retrieval_stats()
        logger.info(f"Semantic memory stats: {semantic_stats}")
        
        # Get final live monitoring summary
        live_summary_raw = live_monitor.get_live_dashboard_data()
        
        # Ensure live_summary is JSON serializable
        live_summary = {
            "summary": {
                "total_cameras": int(live_summary_raw["summary"]["total_cameras"]),
                "global_risk": str(live_summary_raw["summary"]["global_risk"]),
                "threat_count": int(live_summary_raw["summary"]["threat_count"]),
                "timestamp": float(live_summary_raw["summary"]["timestamp"])
            },
            "top_risk_cameras": [
                {
                    "camera_id": str(c["camera_id"]),
                    "risk": str(c["risk"]),
                    "activity": str(c["activity"])
                } for c in live_summary_raw["top_risk_cameras"]
            ],
            "active_entities": live_summary_raw["active_entities"],
            "recent_alerts": [
                {
                    "camera_id": str(a["camera_id"]),
                    "alert": {
                        "title": str(a["alert"].get("title", "")),
                        "severity": str(a["alert"].get("severity").value if hasattr(a["alert"].get("severity"), "value") else a["alert"].get("severity")),
                        "description": str(a["alert"].get("description", ""))
                    },
                    "timestamp": float(a["timestamp"])
                } for a in live_summary_raw["recent_alerts"]
            ]
        }
        logger.info(f"System Live Summary: {live_summary['summary']}")
        
        return {
            "video_id": video_id,
            "total_frames": len(keyframes),
            "events": events,
            "detection_summary": detection_summary,
            "tracking_summary": tracking_summary,
            "intelligence_summary": intelligence_summary,
            "semantic_memory": semantic_stats,
            "live_monitoring": live_summary,
            "performance": {
                "avg_detection_time": sum(e["processing_time"]["detection"] for e in events) / len(events) if events else 0,
                "avg_intelligence_time": sum(e["processing_time"]["intelligence"] for e in events) / len(events) if events else 0,
                "avg_semantic_time": sum(e["processing_time"]["semantic_storage"] for e in events) / len(events) if events else 0
            }
        }

# Wrapper function for backward compatibility
def process_video(video_path: str, video_id: str) -> Dict:
    orchestrator = VideoOrchestrator()
    return orchestrator.process_video(video_path, video_id)

def format_timestamp(seconds: float) -> str:
    """Format seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

# TODO: Add Qwen2.5-VL integration for improved captioning
# TODO: Add semantic reasoning for object classification
# TODO: Add vector memory for pattern recognition
# TODO: Add risk scoring for threat assessment
