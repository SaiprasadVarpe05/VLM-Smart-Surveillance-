# Legacy video_processor.py - Refactored to use modular architecture
# All functionality moved to appropriate modules, this file now acts as a wrapper

from app.services.pipeline.orchestrator import process_video, format_timestamp

# Re-export for backward compatibility
__all__ = ['process_video', 'format_timestamp']
