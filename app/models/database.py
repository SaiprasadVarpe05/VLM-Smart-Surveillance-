import sqlite3
from datetime import datetime
from typing import List, Dict, Optional
import os

DATABASE_PATH = os.path.join(os.path.dirname(__file__), "../../data/incidents.db")

def init_db():
    """Initialize SQLite database with required tables."""
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS video_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            caption TEXT NOT NULL,
            event_type TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()

def get_connection():
    """Get a database connection."""
    return sqlite3.connect(DATABASE_PATH)

def save_event(video_id: str, timestamp: float, caption: str, event_type: Optional[str] = None, confidence: Optional[float] = None):
    """Save a video event to the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        # Ensure proper Python types for SQLite
        video_id_str = str(video_id)
        timestamp_float = float(timestamp)
        caption_str = str(caption)
        event_type_str = str(event_type) if event_type is not None else None
        confidence_float = float(confidence) if confidence is not None else None
        
        cursor.execute("""
            INSERT INTO video_events (video_id, timestamp, caption, event_type, confidence)
            VALUES (?, ?, ?, ?, ?)
        """, (video_id_str, timestamp_float, caption_str, event_type_str, confidence_float))
        
        conn.commit()
    except Exception as e:
        print(f"Database save error: {e}")
        print(f"Parameters: video_id={video_id}, timestamp={timestamp}, caption={caption[:50]}..., event_type={event_type}, confidence={confidence}")
        print(f"Types: video_id={type(video_id)}, timestamp={type(timestamp)}, caption={type(caption)}, event_type={type(event_type)}, confidence={type(confidence)}")
        raise
    finally:
        conn.close()

def get_events_by_video_id(video_id: str) -> List[Dict]:
    """Retrieve all events for a specific video."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT id, video_id, timestamp, caption, event_type, confidence, created_at
        FROM video_events
        WHERE video_id = ?
        ORDER BY timestamp ASC
    """, (video_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [
        {
            "id": row[0],
            "video_id": row[1],
            "timestamp": row[2],
            "caption": row[3],
            "event_type": row[4],
            "confidence": row[5],
            "created_at": row[6]
        }
        for row in rows
    ]

def get_all_events() -> List[Dict]:
    """Retrieve all events from the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT id, video_id, timestamp, caption, event_type, confidence, created_at
        FROM video_events
        ORDER BY created_at DESC
    """)
    
    rows = cursor.fetchall()
    conn.close()
    
    return [
        {
            "id": row[0],
            "video_id": row[1],
            "timestamp": row[2],
            "caption": row[3],
            "event_type": row[4],
            "confidence": row[5],
            "created_at": row[6]
        }
        for row in rows
    ]

def search_events(query: str) -> List[Dict]:
    """Search events by caption or event type."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT id, video_id, timestamp, caption, event_type, confidence, created_at
        FROM video_events
        WHERE caption LIKE ? OR event_type LIKE ?
        ORDER BY timestamp ASC
    """, (f"%{query}%", f"%{query}%"))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [
        {
            "id": row[0],
            "video_id": row[1],
            "timestamp": row[2],
            "caption": row[3],
            "event_type": row[4],
            "confidence": row[5],
            "created_at": row[6]
        }
        for row in rows
    ]
