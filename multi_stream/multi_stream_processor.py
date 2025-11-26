import cv2
import numpy as np
import time
import os
import shutil
import threading
import queue
from dataclasses import dataclass
from typing import Dict, Optional
from enum import Enum
import psutil
import time
from rabbitmq_producer import AsyncRabbitMQProducer
model_config = "Yolov5m_32L_8W_FP32"
rabbit = AsyncRabbitMQProducer(
            host="localhost",
            queue_name=model_config
        )
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(6)

# import sys
# BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# sys.path.append(BASE_DIR)
from triton_inference_shared import TritonInferenceServer

class StreamStatus(Enum):
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class StreamConfig:
    stream_id: str
    source: str  # video file path or RTSP URL
    conf_thresh: float = 0.25
    output_dir: Optional[str] = None
    skip_frames: int = 0  # Process every Nth frame (0 = process all)


class StreamProcessor:
    """Handles processing for a single video stream"""
    
    def __init__(self, config: StreamConfig, triton_model: TritonInferenceServer):
        self.config = config
        self.triton_model = triton_model
        self.status = StreamStatus.STARTING
        self.thread = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.log_dir = "stream_logs"
        self.log_data = []
        self.model_config = model_config
        
        # Statistics
        self.base_fps = 0
        self.frame_count = 0
        self.detection_count = 0
        self.start_time = None
        self.fps = 0.0
        self.blank_frame_count = 0
        self.cnt_cpu_usage = 0.0
        self.cnt_gpu_usage = 0.0
        self.stat_count = 0
        
        # Setup output directory
        if config.output_dir:
            self.output_dir = os.path.join(config.output_dir, config.stream_id)
            os.makedirs(self.output_dir, exist_ok=True)
        else:
            self.output_dir = None
    
    def preprocess(self, img):
        """Convert frame to model input format"""
        img = cv2.resize(img, (256, 256))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
        return np.expand_dims(img, axis=0)
    
    def annotate_frame(self, frame, detections, blank_frame_count):
        """Draw detections on frame"""
        # print(detections)
        # print(type(detections))
        # print(detections.shape)
        h, w = frame.shape[:2]
        output0_data = detections.tolist()
        actual_det = []
        for det in output0_data:
            conf = det[4]
            if conf < self.config.conf_thresh:
                continue
            
            # x1, y1 = int(det[0] * w / 640), int(det[1] * h / 640)
            # x2, y2 = int(det[2] * w / 640), int(det[3] * h / 640)
            x1, y1 = int(det[0]), int(det[1])
            x2, y2 = int(det[2]), int(det[3])
            

            actual_det.append(det)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame,
                    f"person: {conf:.2f}",
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        
        return False, frame, actual_det
    
    def _process_loop(self):
        """Main processing loop for the stream"""
        cap = cv2.VideoCapture(self.config.source)
        
        if not cap.isOpened():
            self.status = StreamStatus.ERROR
            print(f"[{self.config.stream_id}] ERROR: Cannot open video source")
            return
        
        self.status = StreamStatus.RUNNING
        self.base_fps = cap.get(cv2.CAP_PROP_FPS)
        self.start_time = time.time()
        frame_skip_counter = 0        
        try:
            while not self.stop_event.is_set():
                # if self.frame_count > 10:
                #     break                
                # Handle pause
                if self.pause_event.is_set():
                    self.status = StreamStatus.PAUSED
                    time.sleep(0.1)
                    continue
                
                self.status = StreamStatus.RUNNING
                ret, frame = cap.read()
                
                if not ret:
                    print(f"[{self.config.stream_id}] End of stream reached")
                    break
                
                # Frame skipping logic
                if self.config.skip_frames > 0:
                    frame_skip_counter += 1
                    if frame_skip_counter % (self.config.skip_frames + 1) != 0:
                        continue
                
                # Process frame
                # input_tensor = self.preprocess(frame)
                # detections = self.triton_model.infer_sahi(frame = frame, slice_height=320 , slice_width = 320)
                
                detections = self.triton_model.infer_frame(frame)
                actual_det = []
                # unprocessed, annotated_frame, actual_det = self.annotate_frame(frame, detections, self.blank_frame_count)
                # if unprocessed:
                #     self.blank_frame_count += 1
                    
                self.frame_count += 1
                self.detection_count += len(actual_det)
                
                # Calculate FPS
                elapsed = time.time() - self.start_time
                self.fps = self.frame_count / elapsed if elapsed > 0 else 0
                
                # Save frame if output directory is specified
                
            #     if self.output_dir:
            #         frame_filename = os.path.join(
            #             self.output_dir, f"frame_{self.frame_count:06d}.jpg"
            #         )
            #         cv2.imwrite(frame_filename, annotated_frame)
                
                # # Print progress every 100 frames
                if self.frame_count % 100 == 0:
                    cpu_usage, gpu_usage = self.get_system_usage()
                    msg = {
                    "model_config": self.model_config,
                    "stream_id": self.config.stream_id,
                    "timestamp": time.time(),
                    "fps": self.fps,
                    "usage": {
                        "cpu_usage": cpu_usage,
                        "gpu_usage": gpu_usage,
                    },
                    "frame_index": self.frame_count,
                    "detections": detections
                }
                    self.stat_count +=1
                    self.cnt_cpu_usage += cpu_usage
                    self.cnt_gpu_usage += gpu_usage
                    # print(f"fps: {msg["fps"]}, cpu_usage: {msg["usage"]["cpu_usage"]}, gpu_usage: {msg["usage"]["gpu_usage"]}, detections: {detections.shape[0]}")
                    # print(f"[{self.config.stream_id}] Processed {self.frame_count} frames "
                    #       f"({self.fps:.1f} FPS, {self.detection_count} total detections)")
                else:
                    msg = {
                    "model_config": self.model_config,
                    "stream_id": self.config.stream_id,
                    "timestamp": time.time(),
                    "fps": self.fps,
                    "usage": None,
                    "frame_index": self.frame_count,
                    "detections": detections
                }

                rabbit.publish(msg)

                
            #     os.makedirs(self.log_dir, exist_ok=True)
            #     log_file_path = os.path.join(self.log_dir, f"{self.config.stream_id}.txt")

                # Write/append stats every 50 frames
                # if self.frame_count % 100 == 0:
                #     log_line = (f"[{self.config.stream_id}] Processed {self.frame_count} frames "
                #                 f"({self.fps:.1f} FPS, {self.detection_count} total detections)\n"
                #                 f"Unprocessed/ blank frames: {self.blank_frame_count}\n")
                #     print(log_line)
                    # self.log_data.append(log_line)
            # # Append the log line to the file
            # with open(log_file_path, "a") as f:
            #     f.write("".join(self.log_data))

            # self.triton_model.cleanup()
            
        
        except Exception as e:
            self.status = StreamStatus.ERROR
            # self.triton_model.cleanup()
            print(f"[{self.config.stream_id}] ERROR: {str(e)}")
        
        finally:
            print(f"[{self.config.stream_id}] Stream stopped. "
                  f"Total frames: {self.frame_count}, Avg FPS: {self.fps:.1f}"
                  f"Avg CPU: {self.cnt_cpu_usage/self.stat_count}, Avg GPU: {self.cnt_gpu_usage/self.stat_count}")
            cap.release()
            self.status = StreamStatus.STOPPED
            # self.triton_model.cleanup()
    
    def start(self):
        """Start processing the stream in a separate thread"""
        if self.thread is not None and self.thread.is_alive():
            print(f"[{self.config.stream_id}] Stream already running")
            return
        
        self.stop_event.clear()
        self.pause_event.clear()
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        print(f"[{self.config.stream_id}] Stream started")
    
    def pause(self):
        """Pause the stream processing"""
        self.pause_event.set()
        print(f"[{self.config.stream_id}] Stream paused")
    
    def resume(self):
        """Resume the stream processing"""
        self.pause_event.clear()
        print(f"[{self.config.stream_id}] Stream resumed")
    
    def stop(self):
        """Stop the stream processing"""
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        print(f"[{self.config.stream_id}] Stream stop requested")
    

    def get_system_usage(self):
        """Get current CPU and GPU usage percentages."""
        cpu_usage = psutil.cpu_percent(interval= None)
        gpu_usage = None
        try:
            gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_usage = gpu_util.gpu
        except Exception:
            gpu_usage = "N/A"

        return cpu_usage, gpu_usage
    
    def get_stats(self) -> Dict:
        """Get current stream statistics"""
        cpu_usage, gpu_usage = self.get_system_usage()
        return {
            "stream_id": self.config.stream_id,
            "base_fps": round(self.base_fps, 2),
            "status": self.status.value,
            "frame_count": self.frame_count,
            "detection_count": self.detection_count,
            "fps": round(self.fps, 2),
            "uptime": round(time.time() - self.start_time, 2) if self.start_time else 0,
            "cpu_usage": cpu_usage,
            "gpu_usage": gpu_usage
        }


class MultiStreamManager:
    """Manages multiple video streams with dynamic addition/removal"""
    
    def __init__(self, model_name: str, model_version: str, 
                 base_output_dir: str = "multi_stream_output"):
        """Initialize the multi-stream manager"""
        self.model_name = model_name
        print(f"******************Using Model {self.model_name}******************")
        self.model_version = model_version
        self.base_output_dir = base_output_dir
        
        # Initialize Triton model (shared across all streams)
        self.triton_model = TritonInferenceServer.load(
            model_name=model_name,
            model_version=model_version,
            mem_region_id=2,
            input_byte_size=4915200,  # [1, 3, 640, 640] * 4
            output_byte_size=2822400      # [1, 84, 8400] * 4
        )
        print(f"Triton model '{model_name}' loaded successfully")
        
        # Stream management
        self.streams: Dict[str, StreamProcessor] = {}
        self.lock = threading.Lock()
        
        # Setup base output directory
        os.makedirs(base_output_dir, exist_ok=True)
    
    def add_stream(self, config: StreamConfig) -> bool:
        """Add a new stream to the manager"""
        with self.lock:
            if config.stream_id in self.streams:
                print(f"Stream '{config.stream_id}' already exists")
                return False
            
            # Set output directory if not specified
            if config.output_dir is None:
                config.output_dir = self.base_output_dir
            
            # Create and start stream processor
            processor = StreamProcessor(config, self.triton_model)
            processor.start()
            
            self.streams[config.stream_id] = processor
            print(f"Stream '{config.stream_id}' added successfully")
            return True
    
    def remove_stream(self, stream_id: str) -> bool:
        """Remove a stream from the manager"""
        with self.lock:
            if stream_id not in self.streams:
                print(f"Stream '{stream_id}' not found")
                return False
            
            processor = self.streams[stream_id]
            processor.stop()
            del self.streams[stream_id]
            print(f"Stream '{stream_id}' removed successfully")
            return True
    
    def pause_stream(self, stream_id: str) -> bool:
        """Pause a specific stream"""
        with self.lock:
            if stream_id not in self.streams:
                print(f"Stream '{stream_id}' not found")
                return False
            
            self.streams[stream_id].pause()
            return True
    
    def resume_stream(self, stream_id: str) -> bool:
        """Resume a specific stream"""
        with self.lock:
            if stream_id not in self.streams:
                print(f"Stream '{stream_id}' not found")
                return False
            
            self.streams[stream_id].resume()
            return True
    
    def get_stream_stats(self, stream_id: str) -> Optional[Dict]:
        """Get statistics for a specific stream"""
        with self.lock:
            if stream_id not in self.streams:
                return None
            return self.streams[stream_id].get_stats()
    
    def get_all_stats(self) -> Dict[str, Dict]:
        """Get statistics for all streams"""
        with self.lock:
            return {sid: processor.get_stats() 
                    for sid, processor in self.streams.items()}
    
    def list_streams(self) -> list:
        """List all active stream IDs"""
        with self.lock:
            return list(self.streams.keys())
    
    def stop_all(self):
        """Stop all streams and cleanup"""
        print("Stopping all streams...")
        with self.lock:
            for stream_id in list(self.streams.keys()):
                self.streams[stream_id].stop()
            self.streams.clear()
        
        # Cleanup Triton model
        self.triton_model.cleanup()
        print("All streams stopped and cleanup complete")


# Example usage
if __name__ == "__main__":
    # Initialize the multi-stream manager
    manager = MultiStreamManager(
        model_name="yolov5l_engine_a4500",
        model_version="1",
        base_output_dir="multi_stream_output"
    )
    
    try:
        # Add first stream
        stream1_config = StreamConfig(
            stream_id="stream_1",
            source="bus_terminal.mp4",
            conf_thresh=0.25,
            skip_frames=0  # Process all frames
        )
        manager.add_stream(stream1_config)
        
        # Wait a bit, then add second stream
        time.sleep(5)
        stream2_config = StreamConfig(
            stream_id="stream_2",
            source="bus_terminal.mp4",  # Use same video or different source
            conf_thresh=0.3,
            skip_frames=2  # Process every 3rd frame
        )
        manager.add_stream(stream2_config)
        
        # Monitor streams
        while True:
            time.sleep(10)
            stats = manager.get_all_stats()
            print("\n" + "="*60)
            print("STREAM STATISTICS")
            print("="*60)
            for stream_id, stat in stats.items():
                print(f"{stream_id}: {stat}")
            
            # Check if any streams are still running
            active_streams = [s for s in stats.values() 
                            if s['status'] in ['running', 'starting', 'paused']]
            if not active_streams:
                print("\nAll streams completed")
                break
        
        # Example: Add stream dynamically
        # stream3_config = StreamConfig(
        #     stream_id="stream_3",
        #     source="rtsp://camera_url",
        #     conf_thresh=0.5
        # )
        # manager.add_stream(stream3_config)
        
        # Example: Pause/Resume
        # manager.pause_stream("stream_1")
        # time.sleep(5)
        # manager.resume_stream("stream_1")
        
        # Example: Remove stream
        # manager.remove_stream("stream_2")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        manager.stop_all()