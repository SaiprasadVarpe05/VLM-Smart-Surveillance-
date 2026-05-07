import cv2
import os
import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from app.models.database import save_event
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# Load ViT-GPT2 model for image captioning (lightweight, suitable for low-resource systems)
print("Loading ViT-GPT2 model for captioning...")
model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
feature_extractor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

# Fix: GPT-2 tokenizer doesn't have a pad token by default
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
print(f"ViT-GPT2 model loaded on {device}")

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

# KEYFRAME SELECTION - Lightweight CPU-friendly scoring
def calculate_sharpness(frame):
    """Calculate frame sharpness using Laplacian variance (higher = sharper)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var

def calculate_histogram_diff(frame1, frame2):
    """Calculate histogram difference between two frames (0-1 range, higher = more different)."""
    hist1 = cv2.calcHist([frame1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist2 = cv2.calcHist([frame2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist1 = cv2.normalize(hist1, hist1).flatten()
    hist2 = cv2.normalize(hist2, hist2).flatten()
    correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return 1 - correlation  # Convert to difference (0 = same, 1 = completely different)

def calculate_motion_score(frames):
    """Calculate motion score between consecutive frames."""
    if len(frames) < 2:
        return 0.0
    
    motion_scores = []
    for i in range(len(frames) - 1):
        gray1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        
        # Use frame difference for motion detection
        diff = cv2.absdiff(gray1, gray2)
        motion = np.mean(diff)
        motion_scores.append(motion)
    
    return np.mean(motion_scores) if motion_scores else 0.0

def score_frame(frame, prev_frame=None):
    """Score a frame based on sharpness and histogram difference from previous."""
    sharpness = calculate_sharpness(frame)
    
    # Normalize sharpness to 0-1 range (typical range 0-1000)
    sharpness_score = min(sharpness / 500.0, 1.0)
    
    if prev_frame is not None:
        hist_diff = calculate_histogram_diff(prev_frame, frame)
        # Combine scores: sharpness (60%) + visual change (40%)
        return 0.6 * sharpness_score + 0.4 * hist_diff
    else:
        return sharpness_score

def select_keyframes(candidate_frames, timestamps, prev_keyframe=None, dynamic_threshold=30.0):
    """Select best keyframes from candidates.
    
    Args:
        candidate_frames: List of 3 frames (start, middle, end)
        timestamps: List of timestamps for each frame
        prev_keyframe: Previous selected keyframe for duplicate avoidance
        dynamic_threshold: Motion threshold to determine if scene is highly dynamic
    
    Returns:
        List of tuples (timestamp, frame) - 1 normally, 2 if highly dynamic
    """
    if not candidate_frames:
        return []
    
    # Score all candidates
    scores = []
    for i, frame in enumerate(candidate_frames):
        if prev_keyframe is not None:
            score = score_frame(frame, prev_keyframe)
        else:
            score = score_frame(frame)
        scores.append((i, score, frame, timestamps[i]))
    
    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)
    
    # Calculate motion to determine if scene is dynamic
    motion = calculate_motion_score(candidate_frames)
    is_dynamic = motion > dynamic_threshold
    
    selected = []
    
    # Always pick the best frame
    best_idx, best_score, best_frame, best_ts = scores[0]
    selected.append((best_ts, best_frame))
    
    # If highly dynamic, also pick the second best frame (if different enough)
    if is_dynamic and len(scores) > 1:
        second_idx, second_score, second_frame, second_ts = scores[1]
        
        # Check if frames are different enough (avoid duplicates)
        if prev_keyframe is not None:
            diff_from_prev = calculate_histogram_diff(prev_keyframe, second_frame)
        else:
            diff_from_prev = 1.0
        
        diff_from_best = calculate_histogram_diff(best_frame, second_frame)
        
        # Only add if different from best frame and from previous keyframe
        if diff_from_best > 0.3 and diff_from_prev > 0.2:
            selected.append((second_ts, second_frame))
    
    return selected

def extract_keyframes(video_path: str, interval_seconds: int = 3) -> List[Tuple[float, any]]:
    """Extract intelligent keyframes using motion + histogram + sharpness scoring.
    
    For each interval, extracts 3 candidate frames (start, middle, end),
    scores them, and selects the best 1 (or 2 if highly dynamic).
    
    Args:
        video_path: Path to video file
        interval_seconds: Time window in seconds (default 3 seconds)
    
    Returns:
        List of tuples (timestamp, frame) with selected keyframes
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps == 0:
        cap.release()
        return []
    
    keyframes = []
    frame_interval = int(fps * interval_seconds)
    prev_keyframe = None
    
    # Process video in intervals
    for window_start in range(0, total_frames, frame_interval):
        window_end = min(window_start + frame_interval, total_frames - 1)
        
        # Calculate positions for 3 candidate frames: start, middle, end
        middle = (window_start + window_end) // 2
        candidate_positions = [
            window_start,
            middle,
            window_end
        ]
        
        # Extract candidate frames
        candidate_frames = []
        candidate_timestamps = []
        
        for pos in candidate_positions:
            if pos < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ret, frame = cap.read()
                if ret:
                    timestamp = pos / fps
                    candidate_frames.append(frame)
                    candidate_timestamps.append(timestamp)
        
        # Select best keyframes from candidates
        if candidate_frames:
            selected = select_keyframes(
                candidate_frames, 
                candidate_timestamps, 
                prev_keyframe,
                dynamic_threshold=25.0
            )
            
            for ts, frame in selected:
                keyframes.append((ts, frame))
                prev_keyframe = frame  # Update for next interval
    
    cap.release()
    print(f"Selected {len(keyframes)} keyframes from {total_frames // frame_interval} intervals")
    return keyframes

def generate_caption(frame: any) -> str:
    """Generate a caption for a frame using ViT-GPT2 model - optimized for speed and accuracy."""
    # Convert OpenCV frame (BGR) to PIL Image (RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    
    try:
        # Extract features using ViT feature extractor
        pixel_values = feature_extractor(images=pil_image, return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            # Generate caption with ViT-GPT2
            output_ids = model.generate(
                pixel_values,
                max_length=30,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        
        # Decode the generated tokens
        caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()
        
    except Exception as e:
        print(f"Caption generation error: {e}")
        # Fallback generation
        try:
            pixel_values = feature_extractor(images=pil_image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                output_ids = model.generate(pixel_values, max_length=25)
            caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return caption.strip()
        except Exception as e2:
            print(f"Fallback caption generation error: {e2}")
            return "a scene with activity"

def generate_best_caption_from_frames(frames: List[any]) -> str:
    """Generate captions for multiple frames and return the best one.
    
    Analyzes 2 frames and selects the caption that:
    1. Is most descriptive (longest)
    2. Contains event-related keywords
    3. Best describes the scene
    """
    captions = []
    
    for i, frame in enumerate(frames):
        try:
            caption = generate_caption(frame)
            captions.append({
                'caption': caption,
                'length': len(caption.split()),
                'has_event': detect_event(caption)[0] is not None,
                'frame_index': i
            })
        except Exception as e:
            continue
    
    if not captions:
        return "Unable to generate caption for this scene"
    
    # Score each caption
    best_caption = None
    best_score = -1
    
    for cap_info in captions:
        score = 0
        # Length bonus (longer captions are more descriptive)
        score += cap_info['length'] * 2
        # Event detection bonus
        if cap_info['has_event']:
            score += 10
        # Prefer middle frames (usually more stable)
        score += abs(len(frames) // 2 - cap_info['frame_index'])
        
        if score > best_score:
            best_score = score
            best_caption = cap_info['caption']
    
    return best_caption

def detect_event(caption: str) -> Tuple[str, float]:
    """Detect event type from caption using enhanced keyword matching."""
    caption_lower = caption.lower()
    
    best_match = None
    best_confidence = 0.0
    
    for event_type, keywords in EVENT_KEYWORDS.items():
        keyword_count = 0
        for keyword in keywords:
            if keyword in caption_lower:
                keyword_count += 1
        
        if keyword_count > 0:
            # Calculate confidence based on number of matching keywords and their specificity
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
