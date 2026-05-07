from typing import Dict, List, Tuple
from app.models.database import save_event
from app.services.ingestion.frame_extractor import extract_keyframes
from app.services.captioning.vit_gpt2_service import generate_caption
from app.services.detection.motion_detector import calculate_motion_score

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
    """Process video: extract intelligent keyframes, generate caption, detect events."""
    print(f"Processing video: {video_path}")
    
    # Extract intelligent keyframes using scoring (3 candidates per 3s, pick best 1-2)
    keyframes = extract_keyframes(video_path, interval_seconds=3)
    print(f"Processing {len(keyframes)} selected keyframes...")
    
    events = []
    for i, (timestamp, frame) in enumerate(keyframes):
        try:
            # Generate caption from selected keyframe
            caption = generate_caption(frame)
            
            # Detect event from caption
            event_type, confidence = detect_event(caption)
            
            # Save to database
            save_event(
                video_id=video_id,
                timestamp=timestamp,
                caption=caption,
                event_type=event_type,
                confidence=confidence
            )
            
            events.append({
                "timestamp": timestamp,
                "caption": caption,
                "event_type": event_type,
                "confidence": confidence
            })
            
            # Progress update every 10 frames
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{len(keyframes)} keyframes processed")
                
        except Exception as e:
            print(f"Error processing keyframe {i+1}: {e}")
            continue
    
    print(f"Video processing complete. Total frames: {len(events)}")
    return {
        "video_id": video_id,
        "total_frames": len(keyframes),
        "events": events
    }

def format_timestamp(seconds: float) -> str:
    """Format seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

# TODO: Add semantic memory integration for enhanced event detection
# TODO: Add tracking integration for temporal event analysis
