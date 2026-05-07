from app.models.database import get_events_by_video_id, search_events
from typing import List, Dict

def answer_question(video_id: str, question: str) -> str:
    """Answer a question about the video using stored captions and events."""
    question_lower = question.lower()
    events = get_events_by_video_id(video_id)
    
    if not events:
        return "No events found for this video."
    
    # Question: What happened in the video?
    if "what happened" in question_lower or "summary" in question_lower:
        summary = []
        for event in events:
            time_str = f"{int(event['timestamp'] // 60):02d}:{int(event['timestamp'] % 60):02d}"
            summary.append(f"At {time_str}: {event['caption']}")
        return "Video summary:\n" + "\n".join(summary)
    
    # Question: Was any fire detected?
    elif "fire" in question_lower:
        fire_events = [e for e in events if e['event_type'] == 'fire']
        if fire_events:
            times = [f"{int(e['timestamp'] // 60):02d}:{int(e['timestamp'] % 60):02d}" for e in fire_events]
            return f"Yes, fire was detected at: {', '.join(times)}"
        return "No fire was detected in the video."
    
    # Question: Was any accident detected?
    elif "accident" in question_lower or "crash" in question_lower:
        accident_events = [e for e in events if e['event_type'] == 'accident']
        if accident_events:
            times = [f"{int(e['timestamp'] // 60):02d}:{int(e['timestamp'] % 60):02d}" for e in accident_events]
            return f"Yes, an accident was detected at: {', '.join(times)}"
        return "No accident was detected in the video."
    
    # Question: Was any suspicious activity detected?
    elif "suspicious" in question_lower:
        suspicious_events = [e for e in events if e['event_type'] == 'suspicious']
        if suspicious_events:
            times = [f"{int(e['timestamp'] // 60):02d}:{int(e['timestamp'] % 60):02d}" for e in suspicious_events]
            return f"Yes, suspicious activity was detected at: {', '.join(times)}"
        return "No suspicious activity was detected in the video."
    
    # Question: At what time did [event] happen?
    elif "at what time" in question_lower or "when" in question_lower:
        for event_type in ["fire", "accident", "suspicious"]:
            if event_type in question_lower:
                type_events = [e for e in events if e['event_type'] == event_type]
                if type_events:
                    times = [f"{int(e['timestamp'] // 60):02d}:{int(e['timestamp'] % 60):02d}" for e in type_events]
                    return f"{event_type.capitalize()} was detected at: {', '.join(times)}"
                return f"No {event_type} was detected in the video."
    
    # Generic keyword search
    else:
        # Search for keywords in captions
        matching_events = []
        for event in events:
            if any(word in event['caption'].lower() for word in question_lower.split()):
                time_str = f"{int(event['timestamp'] // 60):02d}:{int(event['timestamp'] % 60):02d}"
                matching_events.append(f"At {time_str}: {event['caption']}")
        
        if matching_events:
            return "Found relevant events:\n" + "\n".join(matching_events)
        return "I couldn't find information matching your question. Try asking about fire, accident, suspicious activity, or request a summary."
