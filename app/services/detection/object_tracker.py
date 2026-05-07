from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
from .bytetrack_tracker import TrackedObject, ByteTrackService
from .detection_models import TrackingResult

@dataclass
class TrackingSummary:
    """Summary of tracking results."""
    total_tracks: int
    active_tracks: int
    by_type: Dict[str, int]
    avg_track_duration: Dict[str, float]

class ObjectTrackingService:
    """High-level object tracking service."""
    
    def __init__(self):
        self.tracker = ByteTrackService()
        self.tracking_history = []
    
    def process_detections(self, detections: List, current_time: float) -> List[TrackingResult]:
        """Process detections and update tracking."""
        # Convert detections to tracking format
        tracking_detections = []
        for detection in detections:
            if hasattr(detection, 'bounding_box'):
                x, y, w, h = detection.bounding_box
                center_x = x + w // 2
                center_y = y + h // 2
            else:
                center_x, center_y = 0, 0
            
            tracking_detections.append({
                'class': detection.object_class,
                'confidence': detection.confidence,
                'position': (center_x, center_y)
            })
        
        # Update tracks
        tracking_results = self.tracker.update_tracks(tracking_detections, current_time)
        
        # Store tracking history
        self.tracking_history.extend(tracking_results)
        
        return tracking_results
    
    def get_tracking_summary(self, window_seconds: float = 60.0) -> TrackingSummary:
        """Get summary of tracking data."""
        current_time = time.time()
        recent_tracks = [
            t for t in self.tracking_history 
            if current_time - t.duration <= window_seconds
        ]
        
        if not recent_tracks:
            return TrackingSummary(
                total_tracks=0,
                active_tracks=0,
                by_type={},
                avg_track_duration={}
            )
        
        # Count tracks by type
        type_counts = {}
        durations_by_type = {}
        
        for track in recent_tracks:
            obj_type = track.object_type
            type_counts[obj_type] = type_counts.get(obj_type, 0) + 1
            durations_by_type[obj_type] = durations_by_type.get(obj_type, []) + [track.duration]
        
        # Calculate average durations
        avg_durations = {}
        for obj_type, durations in durations_by_type.items():
            avg_durations[obj_type] = sum(durations) / len(durations)
        
        # Get active tracks
        active_tracks = self.tracker.get_active_tracks()
        
        return TrackingSummary(
            total_tracks=len(type_counts),
            active_tracks=len(active_tracks),
            by_type=type_counts,
            avg_track_duration=avg_durations
        )
    
    def get_object_trajectories(self, object_type: Optional[str] = None) -> Dict[int, List[Tuple[float, float]]]:
        """Get trajectories for tracked objects."""
        trajectories = {}
        
        for track in self.tracking_history:
            if object_type is None or track.object_type == object_type:
                if track.track_id not in trajectories:
                    trajectories[track.track_id] = []
                trajectories[track.track_id].extend(track.trajectory)
        
        return trajectories

# TODO: Add semantic reasoning for object behavior analysis
# TODO: Add vector memory for pattern recognition
