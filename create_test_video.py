#!/usr/bin/env python3
"""Create a simple test video for boxing backend"""
import cv2
import numpy as np
import os

def create_test_boxing_video(output_path="test_boxing.mp4", duration=5):
    """Create a test video with two boxers (circles) moving"""
    
    width, height = 640, 480
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = int(fps * duration)
    
    for frame_num in range(total_frames):
        # Black background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Progress
        progress = frame_num / total_frames
        
        # Red boxer (left side) - moves right
        red_x = int(150 + 100 * progress)
        red_y = 240
        cv2.circle(frame, (red_x, red_y), 80, (0, 0, 255), -1)
        cv2.putText(frame, "RED", (red_x - 30, red_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Blue boxer (right side) - moves left
        blue_x = int(490 - 100 * progress)
        blue_y = 240
        cv2.circle(frame, (blue_x, blue_y), 80, (255, 0, 0), -1)
        cv2.putText(frame, "BLUE", (blue_x - 40, blue_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        out.write(frame)
    
    out.release()
    print(f"✓ Created test video: {output_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s ({total_frames} frames)")
    print(f"  FPS: {fps}")
    return output_path

if __name__ == "__main__":
    video_path = create_test_boxing_video()
    print(f"✓ Test video ready at: {os.path.abspath(video_path)}")
