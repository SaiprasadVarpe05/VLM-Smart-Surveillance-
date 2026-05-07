from typing import Dict, List, Tuple
import time
import logging
from app.models.database import save_event
from app.services.ingestion.frame_extractor import extract_keyframes
from app.services.captioning.vit_gpt2_service import generate_caption
from app.services.detection.motion_detector import calculate_motion_score
from app.services.detection.yolo_detector import YOLO11Service
from app.services.detection.object_tracker import ObjectTrackingService

# Configure lightweight logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# EVENT DETECTION - Enhanced keyword-based detection from generated captions
EVENT_KEYWORDS = {
    "fire": [
        "fire", "smoke", "flame", "burning", "blaze", "inferno", "ash", "embers", 
        "charred", "scorched", "on fire", "catching fire", "smoking", "flames",
        "burning car", "car on fire", "building on fire", "fire truck"
    ],
    "accident": [
        "crash", "accident", "collision", "wreck", "impact", "smash", "hit", 
        "bump", "run into", "ram", "side-swipe", "head-on", "pile-up", "overturned",
        "flipped", "rolled", "damaged", "broken", "shattered", "car crash", "vehicle accident",
        "traffic accident", "car wreck", "smashed car", "crashed car", "collision",
        "rear-ended", "t-boned", "multi-car pileup", "debris", "glass shattered"
    ],
    "suspicious": [
        "suspicious", "running", "fighting", "weapon", "theft", "stealing", "robbery",
        "vandalism", "trespassing", "loitering", "breaking", "climbing", "hiding",
        "sneaking", "following", "stalking", "confrontation", "argument", "dispute",
        "breaking window", "breaking into", "breaking car", "suspicious person"
    ]
}

def detect_event(caption: str) -> Tuple[str, float]:
    """Detect event type from caption using enhanced keyword matching."""
    caption_lower = caption.lower()
    
    best_match = None
    best_confidence = 0.0
    
    for event_type, keywords in EVENT_KEYWORDS.items():
        keyword_count = sum(1 for keyword in keywords if keyword in caption_lower)
        
        if keyword_count > 0:
            base_confidence = 0.6  # Base confidence for any match
            keyword_bonus = min(keyword_count * 0.15, 0.35)  # Bonus for multiple keywords
            
            # Higher confidence for specific multi-word phrases
            specific_bonus = 0.0
            for keyword in keywords:
                if len(keyword.split()) > 1 and keyword in caption_lower:
                    specific_bonus += 0.1
            
            confidence = min(base_confidence + keyword_bonus + specific_bonus, 0.95)
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_match = event_type
    
    if best_match:
        return best_match, best_confidence
    else:
        return None, None

def process_video(video_path: str, video_id: str) -> Dict:
    """Process video: extract keyframes, detect objects, track, generate caption, detect events."""
    logger.info(f"Processing video: {video_path}")
    
    # Initialize detection and tracking services
    yolo_service = YOLO11Service()
    tracking_service = ObjectTrackingService()
    
    # Extract intelligent keyframes using scoring (3 candidates per 3s, pick best 1-2)
    keyframes = extract_keyframes(video_path, interval_seconds=3)
    logger.info(f"Processing {len(keyframes)} selected keyframes...")
    
    events = []
    detection_summary = {"total_detections": 0, "by_class": {}}
    tracking_summary = None
    
    for i, (timestamp, frame) in enumerate(keyframes):
        try:
            # Step 1: Object detection on keyframe only
            start_time = time.time()
            detections = yolo_service.detect_objects_in_keyframe(frame, timestamp, i)
            detection_time = time.time() - start_time
            
            # Step 2: Update tracking with detections
            tracking_results = tracking_service.process_detections(detections, timestamp)
            
            # Step 3: Generate caption from selected keyframe (unchanged)
            caption_start = time.time()
            caption = generate_caption(frame)
            caption_time = time.time() - caption_start
            
            # Step 4: Detect event from caption (unchanged)
            event_type, confidence = detect_event(caption)
            
            # Step 5: Save to database with enhanced metadata
            save_event(
                video_id=video_id,
                timestamp=timestamp,
                caption=caption,
                event_type=event_type,
                confidence=confidence
            )
            
            # Compile event data with detection and tracking info
            event_data = {
                "timestamp": timestamp,
                "caption": caption,
                "event_type": event_type,
                "confidence": confidence,
                "detections": len(detections),
                "tracks": len(tracking_results),
                "processing_time": {
                    "detection": detection_time,
                    "caption": caption_time,
                    "total": detection_time + caption_time
                }
            }
            
            events.append(event_data)
            
            # Update detection summary
            detection_summary["total_detections"] += len(detections)
            for detection in detections:
                class_name = detection.object_class
                detection_summary["by_class"][class_name] = detection_summary["by_class"].get(class_name, 0) + 1
            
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
    
    return {
        "video_id": video_id,
        "total_frames": len(keyframes),
        "events": events,
        "detection_summary": detection_summary,
        "tracking_summary": tracking_summary,
        "performance": {
            "avg_detection_time": sum(e["processing_time"]["detection"] for e in events) / len(events) if events else 0,
            "avg_caption_time": sum(e["processing_time"]["caption"] for e in events) / len(events) if events else 0
        }
    }

def format_timestamp(seconds: float) -> str:
    """Format seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

# TODO: Add Qwen2.5-VL integration for improved captioning
# TODO: Add semantic reasoning for object classification
# TODO: Add vector memory for pattern recognition
# TODO: Add risk scoring for threat assessment
