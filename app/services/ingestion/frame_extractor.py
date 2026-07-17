import cv2
import numpy as np
from typing import List, Tuple, Optional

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
    return 1 - correlation

def score_frame(frame, prev_frame=None):
    """Score a frame based on sharpness and histogram difference from previous."""
    sharpness = calculate_sharpness(frame)
    sharpness_score = min(sharpness / 500.0, 1.0)
    
    if prev_frame is not None:
        hist_diff = calculate_histogram_diff(prev_frame, frame)
        return 0.6 * sharpness_score + 0.4 * hist_diff
    else:
        return sharpness_score

def extract_keyframes(video_path: str, interval_seconds: int = 3) -> List[Tuple[float, any]]:
    """Extract intelligent keyframes using motion + histogram + sharpness scoring."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps == 0:
        cap.release()
        return []
    
    keyframes = []
    frame_interval = int(fps * interval_seconds)
    prev_keyframe = None
    
    for window_start in range(0, total_frames, frame_interval):
        window_end = min(window_start + frame_interval, total_frames - 1)
        middle = (window_start + window_end) // 2
        candidate_positions = [window_start, middle, window_end]
        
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
        
        if candidate_frames:
            from app.services.detection.motion_detector import select_keyframes
            selected = select_keyframes(
                candidate_frames, 
                candidate_timestamps, 
                prev_keyframe,
                dynamic_threshold=25.0
            )
            
            for ts, frame in selected:
                keyframes.append((ts, frame))
                prev_keyframe = frame
    
    cap.release()
    logger.info(f"Selected {len(keyframes)} keyframes from {total_frames // frame_interval} intervals")
    return keyframes

# TODO: Add YOLO integration for object-based frame selection
