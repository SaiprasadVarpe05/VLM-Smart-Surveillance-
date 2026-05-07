import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
from .detection_models import TrackingResult

@dataclass
class TrackedObject:
    """Individual tracked object."""
    track_id: int
    object_type: str
    last_position: Tuple[float, float]
    last_seen: float
    trajectory: List[Tuple[float, float]]
    confidence_history: List[float]

class ByteTrackService:
    """ByteTrack-inspired tracking service."""
    
    def __init__(self, max_disappeared_frames: int = 30):
        self.max_disappeared = max_disappeared_frames
        self.tracks = {}  # track_id -> TrackedObject
        self.next_track_id = 1
        self.frame_count = 0
    
    def update_tracks(self, detections: List, current_time: float) -> List[TrackingResult]:
        """Update tracking with new detections."""
        self.frame_count += 1
        
        # Update existing tracks
        matched_tracks = []
        unmatched_detections = detections.copy()
        
        # Simple matching based on proximity
        for track_id, tracked_obj in self.tracks.items():
            best_match = None
            best_distance = float('inf')
            
            for detection in unmatched_detections:
                distance = self._calculate_distance(
                    tracked_obj.last_position, 
                    detection['position']
                )
                
                if distance < 50 and distance < best_distance:  # 50 pixel threshold
                    best_distance = distance
                    best_match = detection
            
            if best_match:
                # Update existing track
                tracked_obj.last_position = best_match['position']
                tracked_obj.last_seen = current_time
                tracked_obj.trajectory.append(best_match['position'])
                tracked_obj.confidence_history.append(best_match['confidence'])
                
                matched_tracks.append(TrackingResult(
                    track_id=track_id,
                    object_type=tracked_obj.object_type,
                    trajectory=tracked_obj.trajectory.copy(),
                    duration=current_time - tracked_obj.trajectory[0][1] if tracked_obj.trajectory else 0
                ))
                
                unmatched_detections.remove(best_match)
            else:
                # Check if track should be removed
                if current_time - tracked_obj.last_seen > self.max_disappeared:
                    del self.tracks[track_id]
        
        # Create new tracks for unmatched detections
        for detection in unmatched_detections:
            new_track = TrackedObject(
                track_id=self.next_track_id,
                object_type=detection['class'],
                last_position=detection['position'],
                last_seen=current_time,
                trajectory=[detection['position']],
                confidence_history=[detection['confidence']]
            )
            
            self.tracks[self.next_track_id] = new_track
            self.next_track_id += 1
        
        return matched_tracks
    
    def _calculate_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between positions."""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def get_active_tracks(self) -> List[TrackedObject]:
        """Get currently active tracks."""
        return list(self.tracks.values())
    
    def get_tracking_summary(self) -> Dict:
        """Get summary of all tracking data."""
        if not self.tracks:
            return {"total": 0, "by_type": {}}
        
        type_counts = {}
        durations = {}
        
        for track in self.tracks.values():
            obj_type = track.object_type
            type_counts[obj_type] = type_counts.get(obj_type, 0) + 1
            
            duration = track.last_seen - track.trajectory[0][1] if track.trajectory else 0
            durations[obj_type] = durations.get(obj_type, []) + [duration]
        
        return {
            "total": len(self.tracks),
            "by_type": type_counts,
            "avg_durations": {
                obj_type: sum(durs) / len(durs) 
                for obj_type, durs in durations.items()
            }
        }

# TODO: Add semantic reasoning for object behavior analysis
# TODO: Add vector memory for pattern recognition
