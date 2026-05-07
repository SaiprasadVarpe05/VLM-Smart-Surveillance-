from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
import os
import uuid
import shutil
import glob
import aiofiles
from app.services.video_processor import process_video, format_timestamp
from app.services.chat_service import answer_question
from app.models.database import get_events_by_video_id, init_db

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    init_db()

@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render upload page."""
    return templates.TemplateResponse("upload.html", {"request": request})

@router.post("/upload-video")
async def upload_video(video: UploadFile = File(...)):
    """Upload and process video."""
    # Generate unique video ID
    video_id = str(uuid.uuid4())
    
    # Validate file
    if not video.filename:
        return JSONResponse(status_code=400, content={"error": "No file provided"})
    
    # Save uploaded video
    try:
        file_extension = video.filename.split(".")[-1].lower()
        if file_extension not in ['mp4', 'avi', 'mov', 'mkv', 'webm']:
            return JSONResponse(status_code=400, content={"error": f"Unsupported file format: {file_extension}"})
        
        video_path = os.path.join(UPLOAD_DIR, f"{video_id}.{file_extension}")
        
        async with aiofiles.open(video_path, 'wb') as f:
            content = await video.read()
            await f.write(content)
            
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to save video: {str(e)}"})
    
    # Process video
    try:
        print(f"Starting video processing for: {video_path}")
        result = process_video(video_path, video_id)
        print(f"Video processing completed successfully. Frames processed: {result.get('total_frames', 'unknown')}")
    except Exception as e:
        print(f"Video processing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": f"Failed to process video: {str(e)}"})
    
    # Redirect to results page
    return JSONResponse(content={
        "success": True,
        "video_id": video_id,
        "filename": video.filename,
        "total_frames": result["total_frames"]
    })

@router.get("/results/{video_id}", response_class=HTMLResponse)
async def results(request: Request, video_id: str):
    """Render results page for a video."""
    events = get_events_by_video_id(video_id)
    
    # Find video file
    video_files = glob.glob(os.path.join(UPLOAD_DIR, f"{video_id}.*"))
    video_filename = os.path.basename(video_files[0]) if video_files else None
    
    # Format events for display with raw timestamp in seconds
    formatted_events = []
    for event in events:
        formatted_events.append({
            "timestamp": format_timestamp(event["timestamp"]),
            "timestamp_seconds": event["timestamp"],
            "caption": event["caption"],
            "event_type": event["event_type"],
            "confidence": event["confidence"]
        })
    
    return templates.TemplateResponse("results.html", {
        "request": request,
        "video_id": video_id,
        "video_filename": video_filename,
        "events": formatted_events
    })

@router.get("/video/{video_id}")
async def get_video(video_id: str):
    """Serve video file for playback."""
    video_files = glob.glob(os.path.join(UPLOAD_DIR, f"{video_id}.*"))
    if not video_files:
        raise HTTPException(status_code=404, detail="Video not found")
    
    video_path = video_files[0]
    return FileResponse(video_path)

@router.post("/chat")
async def chat(video_id: str = Form(...), question: str = Form(...)):
    """Answer a question about the video."""
    answer = answer_question(video_id, question)
    return JSONResponse(content={"answer": answer})

@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}
