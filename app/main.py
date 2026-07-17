from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.routes.api import router
from app.services.pipeline.orchestrator import VideoOrchestrator
import os
import signal
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Conversational Incident Detection System")

# Global shutdown flag and orchestrator instance
shutdown_requested = False
global_orchestrator = None

# Mount static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Include API routes
app.include_router(router)

# Templates are configured in the router

def signal_handler(signum, frame):
    """Handle Ctrl+C and other shutdown signals gracefully."""
    global shutdown_requested, global_orchestrator
    if not shutdown_requested:
        logger.info(f"Received signal {signum}. Initiating graceful shutdown...")
        shutdown_requested = True
        
        # Clean up orchestrator and all services
        if global_orchestrator:
            logger.info("Cleaning up orchestrator services...")
            global_orchestrator.cleanup()
        
        logger.info("Shutting down surveillance system...")
        sys.exit(0)

# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
signal.signal(signal.SIGTERM, signal_handler)  # Termination signal

@app.on_event("startup")
async def startup_event():
    """Initialize application resources."""
    global global_orchestrator
    logger.info("Starting Conversational Incident Detection System...")
    
    # Initialize global orchestrator for service management
    global_orchestrator = VideoOrchestrator()
    
    logger.info("System startup complete")

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up application resources."""
    global global_orchestrator
    logger.info("Shutting down system resources...")
    
    # Clean up orchestrator and all services
    if global_orchestrator:
        global_orchestrator.cleanup()
    
    logger.info("System shutdown complete")
