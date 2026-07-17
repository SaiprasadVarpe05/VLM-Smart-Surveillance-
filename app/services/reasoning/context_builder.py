from typing import List, Dict, Any, Optional

class ContextBuilder:
    """Builds structured surveillance context for Qwen2.5-VL reasoning."""

    def build_context(
        self,
        detected_objects: List[Dict[str, Any]],
        tracking_history: List[Dict[str, Any]],
        temporal_events: List[str],
        camera_id: str
    ) -> Dict[str, Any]:
        """
        Processes raw detection and tracking data into a structured context dictionary.
        
        Args:
            detected_objects: List of detections with 'type', 'confidence', 'track_id'.
            tracking_history: List of track data with 'track_id', 'positions', 'duration_seconds'.
            temporal_events: List of recent event strings.
            camera_id: ID of the camera source.
            
        Returns:
            Dictionary containing summarized surveillance intelligence.
        """
        # Calculate object summary (counts per type)
        object_summary = {}
        active_track_ids = []
        for obj in detected_objects:
            obj_type = obj.get("type", "unknown")
            object_summary[obj_type] = object_summary.get(obj_type, 0) + 1
            
            track_id = obj.get("track_id")
            if track_id is not None:
                active_track_ids.append(track_id)

        # Identify loitering suspects (duration > 30 seconds)
        loitering_suspects = [
            track.get("track_id") 
            for track in tracking_history 
            if track.get("duration_seconds", 0) > 30
        ]

        # Determine scene complexity
        obj_count = len(detected_objects)
        if obj_count <= 2:
            complexity = "low"
        elif obj_count <= 6:
            complexity = "medium"
        else:
            complexity = "high"

        return {
            "camera_id": camera_id,
            "object_summary": object_summary,
            "active_track_ids": active_track_ids,
            "loitering_suspects": loitering_suspects,
            "recent_event_log": temporal_events[-10:],  # Max last 10 events
            "scene_complexity": complexity
        }
