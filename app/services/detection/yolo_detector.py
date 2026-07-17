import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from .detection_models import DetectionResult, YOLODetector
import time

class YOLO11Service:
    """YOLO11 object detection service."""
    
    def __init__(self):
        self.detector = YOLODetector()
        self.detection_history = []
    
    def detect_objects_in_keyframe(self, frame: np.ndarray, timestamp: float, frame_id: int) -> List[DetectionResult]:
        """Detect objects in selected keyframe only."""
        start_time = time.time()
        detections = self.detector.detect_objects(frame, timestamp, frame_id)
        detection_time = time.time() - start_time
        
        # Log detection performance
        logger.info(f"Detection completed in {detection_time:.3f}s - Found {len(detections)} objects")
        
        # Store detection history for tracking
        self.detection_history.extend(detections)
        
        return detections
    
    def get_detection_summary(self, window_seconds: float = 10.0) -> Dict:
        """Get summary of recent detections."""
        current_time = time.time()
        recent_detections = [
            d for d in self.detection_history 
            if current_time - d.timestamp <= window_seconds
        ]
        
        if not recent_detections:
            return {"total": 0, "by_class": {}}
        
        # Count detections by class
        class_counts = {}
        for detection in recent_detections:
            class_name = detection.object_class
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return {
            "total": len(recent_detections),
            "by_class": class_counts,
            "latest": recent_detections[-1] if recent_detections else None
        }

# TODO: Add semantic reasoning for object classification
# TODO: Add vector memory for detection patterns
