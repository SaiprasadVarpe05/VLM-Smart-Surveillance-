# VLM-Smart-Surveillance-# Conversational Incident Detection System

A simple web application for detecting incidents in uploaded videos using frame extraction, captioning, and event detection.

## Features

- Upload short videos for analysis
- Automatic frame extraction every 3 seconds
- Timestamped caption generation (mock implementation)
- Event detection for fire, accidents, and suspicious activity (mock implementation)
- SQLite database for storing results
- Interactive chat interface to ask questions about video content
- Clean, responsive web UI

## Tech Stack

- **Backend**: FastAPI, OpenCV, SQLite
- **Frontend**: HTML, CSS, JavaScript
- **Database**: SQLite

## Project Structure

```
project/
├── app/
│   ├── main.py              # FastAPI application entry point
│   ├── routes/
│   │   └── api.py          # API endpoints
│   ├── services/
│   │   ├── video_processor.py  # Video processing logic
│   │   └── chat_service.py      # Q&A service
│   ├── models/
│   │   └── database.py     # SQLite database setup
│   ├── templates/          # HTML templates
│   └── static/             # CSS and JavaScript
├── data/                   # SQLite database storage
├── uploads/                # Temporary video storage
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd project
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**

   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. **Start the FastAPI server**
   ```bash
   uvicorn app.main:app --reload
   ```

2. **Open your browser**
   Navigate to: `http://localhost:8000`

## Usage

1. **Upload a Video**
   - Click "Upload & Process" on the home page
   - Select a video file (MP4, AVI, MOV)
   - Wait for processing to complete

2. **View Results**
   - See the timeline of timestamped captions
   - View detected events with confidence scores
   - Events are color-coded by type (fire, accident, suspicious)

3. **Ask Questions**
   - Use the chat interface to ask about the video
   - Example questions:
     - "What happened in the video?"
     - "Was any fire detected?"
     - "At what time did an accident happen?"
     - "Was any suspicious activity detected?"

## API Endpoints

- `GET /` - Upload page
- `POST /upload-video` - Upload and process video
- `GET /results/{video_id}` - View analysis results
- `POST /chat` - Ask questions about video
- `GET /health` - Health check

## Database Schema

The SQLite database stores video events with the following fields:

- `id` - Primary key
- `video_id` - Unique identifier for the video
- `timestamp` - Time in seconds from video start
- `caption` - Generated caption for the frame
- `event_type` - Detected event type (fire, accident, suspicious)
- `confidence` - Confidence score (0-1)
- `created_at` - Timestamp of record creation

## Notes

- This is an MVP implementation using mock captioning and event detection
- For production, replace mock functions with actual VLM and detector models
- The system is designed to run on low-resource laptops
- No authentication or multi-user support in this version
- Video files are stored temporarily in the `uploads/` directory

## Limitations

- Mock captioning generates random captions from a predefined list
- Event detection uses simple keyword matching
- No real-time or live stream support
- No advanced video analysis features

## Future Enhancements

- Integrate actual VLM for caption generation
- Implement real event detection models
- Add support for RTSP/live streams
- Add user authentication
- Implement video preview in results
- Add export functionality for reports

## License

This is a final-year project MVP for educational purposes.
