#!/usr/bin/env python3
"""Quick test of the boxing backend API"""
import requests
import json
import time
import sys

def test_server():
    """Test if server is running"""
    try:
        response = requests.get("http://127.0.0.1:8000/jobs/test", timeout=2)
        print("✓ Server is responding")
        return True
    except:
        print("✗ Server not responding")
        return False

def check_video_file():
    """Find available video files"""
    import os
    import glob
    
    possible_locations = [
        "C:/Users/robert.mencia/OneDrive - SoftwareOne/Desktop/2break6.mp4",
        "C:/Users/robert.mencia/Desktop/2break6.mp4",
        "./2break6.mp4",
    ]
    
    for loc in possible_locations:
        if os.path.exists(loc):
            print(f"✓ Found video: {loc}")
            return loc
    
    # Try to find any mp4
    pattern = "C:/Users/robert.mencia/OneDrive - SoftwareOne/Desktop/*.mp4"
    files = glob.glob(pattern)
    if files:
        print(f"✓ Found video: {files[0]}")
        return files[0]
    
    print("✗ Video file not found")
    return None

def upload_and_analyze(video_path):
    """Upload video and check analysis"""
    print(f"\n[TEST] Uploading {video_path}")
    
    with open(video_path, 'rb') as f:
        files = {'file': (video_path, f, 'video/mp4')}
        response = requests.post("http://127.0.0.1:8000/analyze", files=files, timeout=30)
    
    if response.status_code != 200:
        print(f"✗ Upload failed: {response.status_code}")
        print(f"  Error: {response.text}")
        return None
    
    data = response.json()
    job_id = data.get("job_id")
    print(f"✓ Job created: {job_id}")
    return job_id

def wait_for_completion(job_id, max_wait=120):
    """Wait for analysis to complete"""
    print(f"\n[TEST] Waiting for analysis (max {max_wait}s)...")
    start = time.time()
    
    while time.time() - start < max_wait:
        response = requests.get(f"http://127.0.0.1:8000/jobs/{job_id}", timeout=5)
        
        if response.status_code != 200:
            print(f"✗ Status check failed: {response.status_code}")
            return False
        
        status = response.json().get("status")
        elapsed = int(time.time() - start)
        print(f"  [{elapsed}s] Status: {status}")
        
        if status == "completed":
            print("✓ Analysis completed!")
            return True
        elif status == "failed":
            error = response.json().get("error", "Unknown")
            print(f"✗ Analysis failed: {error}")
            return False
        
        time.sleep(3)
    
    print("✗ Analysis timeout")
    return False

def get_stats(job_id):
    """Get analysis stats"""
    response = requests.get(f"http://127.0.0.1:8000/download/stats/{job_id}", timeout=5)
    
    if response.status_code != 200:
        print(f"✗ Failed to get stats: {response.status_code}")
        return None
    
    stats = response.json()
    print("\n[RESULTS]")
    print(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    print("=" * 60)
    print("BOXING BACKEND TEST")
    print("=" * 60)
    
    if not test_server():
        sys.exit(1)
    
    video_file = check_video_file()
    if not video_file:
        sys.exit(1)
    
    job_id = upload_and_analyze(video_file)
    if not job_id:
        sys.exit(1)
    
    if wait_for_completion(job_id):
        get_stats(job_id)
        print("\n✓ Test successful!")
    else:
        print("\n✗ Test failed!")
        sys.exit(1)
