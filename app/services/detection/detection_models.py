import cv2
import numpy as np
import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time

@dataclass
class DetectionResult:
    """Structured detection output."""
    object_class: str
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    timestamp: float
    frame_id: int

@dataclass
class TrackingResult:
    """Structured tracking output."""
    track_id: int
    object_type: str
    trajectory: List[Tuple[float, float]]  # List of (x, y) positions
    duration: float

class YOLODetector:
    """YOLO11 object detection wrapper."""
    
    def __init__(self, model_path: str = "yolo11n.pt"):
        self.model_path = model_path
        self.model = None
        self.class_names = []
        self._load_model()
    
    def _load_model(self):
        """Load YOLO11 model."""
        try:
            # Try to load YOLO model
            # Note: This is a placeholder - actual YOLO11 implementation needed
            # self.model = cv2.dnn.readNet(self.model_path)
            self.class_names = ["person", "car", "truck", "bicycle", "motorcycle", 
                           "bus", "train", "truck", "boat", "traffic light",
                           "fire hydrant", "stop sign", "parking meter", "bench", 
                           "bird", "cat", "dog", "horse", "sheep", "cow",
                           "elephant", "bear", "zebra", "giraffe", "backpack",
                           "umbrella", "handbag", "tie", "suitcase", "frisbee",
                           "skis", "snowboard", "sports ball", "kite", "baseball bat",
                           "baseball glove", "skateboard", "surfboard", "tennis racket",
                           "bottle", "wine glass", "cup", "fork", "knife",
                           "spoon", "bowl", "banana", "apple", "sandwich",
                           "orange", "broccoli", "carrot", "hot dog", "pizza",
                           "donut", "cake", "chair", "couch", "potted plant",
                           "bed", "dining table", "toilet", "tv", "laptop",
                           "mouse", "remote", "keyboard", "cell phone", "microwave",
                           "oven", "toaster", "sink", "refrigerator", "book",
                           "clock", "vase", "scissors", "teddy bear", "hair drier",
                           "toothbrush"]
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            self.model = None
    
    def detect_objects(self, frame: np.ndarray, timestamp: float, frame_id: int) -> List[DetectionResult]:
        """Detect objects using YOLO model with proper class name extraction."""
        try:
            # Try to use actual YOLO model first
            try:
                from ultralytics import YOLO
                if os.path.exists(self.model_path):
                    yolo_model = YOLO(self.model_path)
                    results = yolo_model(frame, verbose=False)
                    
                    detections = []
                    for result in results:
                        if result.boxes is not None and len(result.boxes) > 0:
                            for i in range(len(result.boxes)):
                                # Extract class ID and confidence
                                cls_id = result.boxes.cls[i].cpu().numpy()
                                confidence = result.boxes.conf[i].cpu().numpy()
                                
                                # Use proper model.names lookup as requested
                                try:
                                    cls_name = yolo_model.names[int(cls_id)]
                                except (KeyError, IndexError):
                                    cls_name = "unknown"
                                
                                # Extract bounding box
                                x1, y1, x2, y2 = result.boxes.xyxy[i].cpu().numpy()
                                x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                                
                                detections.append(DetectionResult(
                                    object_class=cls_name,
                                    confidence=float(confidence),
                                    bounding_box=(x, y, w, h),
                                    timestamp=timestamp,
                                    frame_id=frame_id
                                ))
                    
                    logger.info(f"YOLO (ultralytics) found {len(detections)} objects")
                    return detections
                else:
                    logger.warning(f"YOLO model file not found: {self.model_path}")
            except ImportError:
                logger.warning("Ultralytics not available, falling back to robust detection")
            except Exception as yolo_error:
                logger.warning(f"YOLO detection failed: {yolo_error}, falling back to robust detection")
            
            # Fallback to robust detector
            from .robust_detector import RobustDetector
            robust_detector = RobustDetector()
            detections = robust_detector.detect_objects(frame, timestamp, frame_id)
            
            logger.info(f"Robust detection found {len(detections)} objects")
            return detections
            
        except Exception as e:
            logger.error(f"All detection methods failed: {e}")
            return []
    
    def _fallback_detection(self, frame: np.ndarray, timestamp: float, frame_id: int) -> List[DetectionResult]:
        """Fallback detection using simple methods."""
        detections = []
        
        # Simple motion-based detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Find contours
        edges = cv2.Canny(blur, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours[:5]:  # Limit to top 5 contours
            area = cv2.contourArea(contour)
            if area > 1000:  # Filter small areas
                x, y, w, h = cv2.boundingRect(contour)
                detections.append(DetectionResult(
                    object_class="motion",
                    confidence=min(area / 10000, 1.0),
                    bounding_box=(x, y, w, h),
                    timestamp=timestamp,
                    frame_id=frame_id
                ))
        
        return detections

# TODO: Add Qwen2.5-VL integration for improved object detection
# TODO: Add semantic reasoning for object classification
