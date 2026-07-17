#!/usr/bin/env python3
"""
Robust object detection using multiple methods.
"""

import cv2
import numpy as np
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

class RobustDetector:
    """Robust object detection using multiple methods."""
    
    def __init__(self):
        self.frame_count = 0
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=25, 
            detectShadows=True
        )
        
    def detect_objects(self, frame: np.ndarray, timestamp: float, frame_id: int) -> List[DetectionResult]:
        """Detect objects using multiple robust methods."""
        try:
            detections = []
            
            # Method 1: Background subtraction for motion
            fg_mask = self.background_subtractor.apply(frame)
            contours1, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Method 2: Color-based detection for bright/dark objects
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Detect bright objects (white/yellow)
            lower_bright = np.array([0, 100, 100])
            upper_bright = np.array([50, 255, 255])
            mask_bright = cv2.inRange(hsv, lower_bright, upper_bright)
            contours2, _ = cv2.findContours(mask_bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Method 3: Edge detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours3, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Combine all detection methods
            all_contours = contours1 + contours2 + contours3
            
            # Filter and process contours
            min_area = 200  # Much lower threshold
            max_area = 20000
            
            for i, contour in enumerate(all_contours):
                area = cv2.contourArea(contour)
                if min_area <= area <= max_area:
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Enhanced classification
                    aspect_ratio = float(w) / h if h > 0 else 0
                    
                    # Better classification logic
                    if aspect_ratio > 2.0:  # Very wide - likely vehicle
                        object_class = "car"
                        confidence = min(0.8, area / 5000)
                    elif aspect_ratio > 0.8 and aspect_ratio < 2.0:  # Tall - likely person
                        object_class = "person"
                        confidence = min(0.7, area / 3000)
                    elif area > 2000:  # Large object
                        object_class = "object"
                        confidence = min(0.6, area / 4000)
                    else:  # Small/medium object
                        object_class = "unknown"
                        confidence = min(0.5, area / 2000)
                    
                    detections.append(DetectionResult(
                        object_class=object_class,
                        confidence=confidence,
                        bounding_box=(x, y, w, h),
                        timestamp=timestamp,
                        frame_id=frame_id
                    ))
            
            logger.info(f"Robust detection found {len(detections)} objects")
            return detections
            
        except Exception as e:
            logger.error(f"Robust detection error: {e}")
            return []
