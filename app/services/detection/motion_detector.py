import numpy as np
import cv2
from typing import List, Tuple, Optional

def calculate_motion_score(frames):
    """Calculate motion score between consecutive frames."""
    if len(frames) < 2:
        return 0.0
    
    motion_scores = []
    for i in range(len(frames) - 1):
        gray1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray1, gray2)
        motion = np.mean(diff)
        motion_scores.append(motion)
    
    return np.mean(motion_scores) if motion_scores else 0.0

def select_keyframes(candidate_frames, timestamps, prev_keyframe=None, dynamic_threshold=30.0):
    """Select best keyframes from candidates."""
    if not candidate_frames:
        return []
    
    from app.services.ingestion.frame_extractor import score_frame, calculate_histogram_diff
    
    scores = []
    for i, frame in enumerate(candidate_frames):
        if prev_keyframe is not None:
            score = score_frame(frame, prev_keyframe)
        else:
            score = score_frame(frame)
        scores.append((i, score, frame, timestamps[i]))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    
    motion = calculate_motion_score(candidate_frames)
    is_dynamic = motion > dynamic_threshold
    
    selected = []
    
    best_idx, best_score, best_frame, best_ts = scores[0]
    selected.append((best_ts, best_frame))
    
    if is_dynamic and len(scores) > 1:
        second_idx, second_score, second_frame, second_ts = scores[1]
        
        if prev_keyframe is not None:
            diff_from_prev = calculate_histogram_diff(prev_keyframe, second_frame)
        else:
            diff_from_prev = 1.0
        
        diff_from_best = calculate_histogram_diff(best_frame, second_frame)
        
        if diff_from_best > 0.3 and diff_from_prev > 0.2:
            selected.append((second_ts, second_frame))
    
    return selected

# TODO: Add YOLO integration for object detection and tracking
