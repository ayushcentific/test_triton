"""
FastAPI REST API for Multi-Stream Video Processing
Run with: uvicorn multi_stream_api:app --host 0.0.0.0 --port 8000 --reload
API docs will be available at http://localhost:8000/docs

Dependencies:
pip install fastapi uvicorn pydantic
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
import threading
from contextlib import asynccontextmanager
import pandas as pd
import os
from datetime import datetime
import time
import asyncio

# Assuming multi_stream_processor.py is in the same directory
from multi_stream_processor import MultiStreamManager, StreamConfig as MSConfig
from model_stats import _export_final_stats

# Global manager instance
manager = None
manager_lock = threading.Lock()


# Pydantic models for request/response
class StreamConfigRequest(BaseModel):
    stream_id: str = Field(..., description="Unique identifier for the stream")
    source: str = Field(..., description="Video file path or RTSP URL")
    conf_thresh: float = Field(0.25, ge=0.0, le=1.0, description="Confidence threshold for detections")
    skip_frames: int = Field(0, ge=0, description="Process every Nth frame (0 = process all)")

    class Config:
        json_schema_extra = {
            "example": {
                "stream_id": "camera_1",
                "source": "/path/to/video.mp4",
                "conf_thresh": 0.25,
                "skip_frames": 0
            }
        }

class BulkStreamRequest(BaseModel):
    count: int = Field(..., description="Number of streams to add")
    base_source: str = Field(..., description="Video file path or RTSP URL")
    delay: int = Field(5, ge=0, description="Delay in seconds between each stream addition")
    conf_thresh: float = Field(0.25, ge=0.0, le=1.0, description="Confidence threshold for detections")
    skip_frames: int = Field(0, ge=0, description="Process every Nth frame (0 = process all)")


class StreamResponse(BaseModel):
    message: str
    stream_id: str


class StreamStatsResponse(BaseModel):
    stream_id: str
    status: str
    frame_count: int
    detection_count: int
    fps: float
    uptime: float


class StreamListResponse(BaseModel):
    streams: List[str]
    count: int


class HealthResponse(BaseModel):
    status: str
    service: str
    model_name: str
    active_streams: int


class MessageResponse(BaseModel):
    message: str


def get_manager():
    """Get or create the manager instance"""
    global manager
    with manager_lock:
        if manager is None:
            manager = MultiStreamManager(
                model_name="yolov5l_engine_h100",
                model_version="1",
                base_output_dir="api_stream_output"
            )
        return manager


# Lifespan context manager for startup/shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("="*60)
    print("Multi-Stream Video Processing API Starting...")
    print("="*60)
    yield
    # Shutdown
    print("\nShutting down...")
    global manager
    if manager:
        manager.stop_all()
    print("Cleanup complete")


# Initialize FastAPI app
app = FastAPI(
    title="Multi-Stream Video Processing API",
    description="REST API for managing multiple video streams with YOLO object detection",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=MessageResponse)
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Multi-Stream Video Processing API. Visit /docs for API documentation"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    mgr = get_manager()
    return {
        "status": "healthy",
        "service": "Multi-Stream Video Processor",
        "model_name": mgr.model_name,
        "active_streams": len(mgr.list_streams())
    }


@app.get("/streams", response_model=StreamListResponse)
async def list_streams():
    """List all active streams"""
    mgr = get_manager()
    streams = mgr.list_streams()
    return {
        "streams": streams,
        "count": len(streams)
    }

@app.post("/streams", response_model=StreamResponse, status_code=status.HTTP_201_CREATED)
async def add_stream(config: StreamConfigRequest):
    """
    Add a new stream to the manager
    
    - **stream_id**: Unique identifier for the stream
    - **source**: Video file path or RTSP URL
    - **conf_thresh**: Confidence threshold (0.0 to 1.0)
    - **skip_frames**: Process every Nth frame (0 = all frames)
    """
    # Create stream config
    stream_config = MSConfig(
        stream_id=config.stream_id,
        source=config.source,
        conf_thresh=config.conf_thresh,
        skip_frames=config.skip_frames
    )
    
    # Add stream
    mgr = get_manager()
    success = mgr.add_stream(stream_config)
    
    if success:
        # await _export_final_stats(mgr.get_all_stats())
        return {
            "message": f"Stream '{config.stream_id}' added successfully",
            "stream_id": config.stream_id
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Stream '{config.stream_id}' already exists"
        )

@app.post("/bulk_streams", status_code=status.HTTP_201_CREATED)
async def add_multiple_streams(request: BulkStreamRequest):
    """
    Add multiple streams (bulk addition) with n seconds delay between each addition.
    - count: number of streams to add
    - base_source: common base RTSP URL or file path
    - delay: delay in seconds between each stream addition
    """

    mgr = get_manager()
    added_streams = []
    failed_streams = []

    for i in range(request.count):
        stream_id = f"stream_{i+1}"
        source = request.base_source

        # Build config
        config = MSConfig(
            stream_id=stream_id,
            source=source,
            conf_thresh=request.conf_thresh,
            skip_frames=request.skip_frames
        )

        success = mgr.add_stream(config)

        if success:
            added_streams.append(stream_id)
            time.sleep(request.delay)
            
            _stats = mgr.get_all_stats()
            # await _export_final_stats(stats = _stats, final = False)
        else:
            failed_streams.append(stream_id)
            
    # time.sleep(180) # Wait for stats to stabilize
    # await _export_final_stats(stats = _stats, final = True)
    return {
        "message": f"Attempted to add {request.count} streams",
        "total_added": len(added_streams)
    }


@app.delete("/streams/{stream_id}", response_model=MessageResponse)
async def remove_stream(stream_id: str):
    """Remove a stream from the manager"""
    mgr = get_manager()
    success = mgr.remove_stream(stream_id)
    
    if success:
        return {
            "message": f"Stream '{stream_id}' removed successfully"
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream '{stream_id}' not found"
        )


@app.post("/streams/{stream_id}/pause", response_model=MessageResponse)
async def pause_stream(stream_id: str):
    """Pause a running stream"""
    mgr = get_manager()
    success = mgr.pause_stream(stream_id)
    
    if success:
        return {
            "message": f"Stream '{stream_id}' paused"
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream '{stream_id}' not found"
        )


@app.post("/streams/{stream_id}/resume", response_model=MessageResponse)
async def resume_stream(stream_id: str):
    """Resume a paused stream"""
    mgr = get_manager()
    success = mgr.resume_stream(stream_id)
    
    if success:
        return {
            "message": f"Stream '{stream_id}' resumed"
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream '{stream_id}' not found"
        )


@app.get("/streams/{stream_id}/stats", response_model=StreamStatsResponse)
async def get_stream_stats(stream_id: str):
    """Get statistics for a specific stream"""
    mgr = get_manager()
    stats = mgr.get_stream_stats(stream_id)
    
    if stats:
        return stats
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream '{stream_id}' not found"
        )


@app.get("/streams/stats/all", response_model=Dict[str, StreamStatsResponse])
async def get_all_stats():
    """Get statistics for all streams"""
    mgr = get_manager()
    stats = mgr.get_all_stats()
    return stats



@app.post("/shutdown", response_model=MessageResponse)
async def shutdown():
    """Shutdown the server and cleanup all streams"""
    mgr = get_manager()
    mgr.stop_all()
    
    return {
        "message": "Server shutting down, all streams stopped"
    }


if __name__ == '__main__':
    import uvicorn
    
    print("="*60)
    print("Multi-Stream Video Processing FastAPI")
    print("="*60)
    print("\nAPI Endpoints:")
    print("  GET    /                        - Root endpoint")
    print("  GET    /health                  - Health check")
    print("  GET    /docs                    - Interactive API documentation")
    print("  GET    /streams                 - List all streams")
    print("  POST   /streams                 - Add new stream")
    print("  DELETE /streams/{id}            - Remove stream")
    print("  POST   /streams/{id}/pause      - Pause stream")
    print("  POST   /streams/{id}/resume     - Resume stream")
    print("  GET    /streams/{id}/stats      - Get stream stats")
    print("  GET    /streams/stats/all       - Get all stats")
    print("  POST   /shutdown                - Shutdown server")
    print("\n" + "="*60)
    print("\nStarting API server on http://localhost:8080")
    print("API Documentation: http://localhost:8080/docs")
    print("Press Ctrl+C to stop\n")
    
    uvicorn.run(
        "multi_stream_api:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info",
        workers = 8
    )

# if __name__ == "__main__":
#     req = BulkStreamRequest(
#         count=15,
#         base_source="./sahi_test.mov",
#         delay=0,
#         conf_thresh=0.25,
#         skip_frames=0
#     )
#     # Run async endpoint manually
#     result = asyncio.run(add_multiple_streams(req))
#     print(result)