#!/usr/bin/env python3
"""Test script to verify the API is working"""
import requests
import cv2
import numpy as np
import time
import os

# Create a test video file (small)
def create_test_video():
    """Create a small test video with 2 people"""
    output_file = "test_video.mp4"
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration = 3  # 3 seconds
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    # Create frames
    total_frames = int(fps * duration)
    for frame_num in range(total_frames):
        # Create a frame with some content
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100
        
        # Draw two circles (simple body detection)
        cv2.circle(frame, (150, 200), 50, (0, 0, 255), -1)  # Red boxer
        cv2.circle(frame, (500, 200), 50, (255, 0, 0), -1)  # Blue boxer
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {frame_num}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"[TEST] Created test video: {output_file}")
    return output_file

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    # Create test video
    video_file = create_test_video()
    
    # Test: Upload and analyze video
    print("\n[TEST] Testing POST /analyze endpoint...")
    with open(video_file, 'rb') as f:
        files = {'file': (video_file, f, 'video/mp4')}
        response = requests.post(f"{base_url}/analyze", files=files)
    
    print(f"[TEST] Response status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        job_id = data.get("job_id")
        print(f"[TEST] Job ID: {job_id}")
        
        # Wait for analysis to complete
        print("[TEST] Waiting for analysis to complete...")
        max_wait = 60  # 60 seconds max
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            status_response = requests.get(f"{base_url}/jobs/{job_id}")
            if status_response.status_code == 200:
                status = status_response.json().get("status")
                print(f"[TEST] Status: {status}")
                
                if status == "completed":
                    print("[TEST] Analysis completed!")
                    
                    # Try to download stats
                    stats_response = requests.get(f"{base_url}/download/stats/{job_id}")
                    if stats_response.status_code == 200:
                        stats = stats_response.json()
                        print("[TEST] Stats retrieved successfully!")
                        print(f"[TEST] RED boxer stats: {stats.get('red_boxer', {})}")
                        print(f"[TEST] BLUE boxer stats: {stats.get('blue_boxer', {})}")
                    break
                elif status == "failed":
                    print("[TEST] Analysis failed!")
                    error = status_response.json().get("error")
                    print(f"[TEST] Error: {error}")
                    break
            
            time.sleep(2)
    else:
        print(f"[TEST] Error: {response.text}")
    
    # Cleanup
    if os.path.exists(video_file):
        os.remove(video_file)
        print(f"[TEST] Cleaned up test video")

if __name__ == "__main__":
    test_api()
