#!/usr/bin/env python3
import requests
import sys
import time
import json

# Find video file
video_file = r"C:\Users\robert.mencia\OneDrive - SoftwareOne\Desktop\2break6.mp4"

print(f"[TEST] Attempting to upload: {video_file}")

try:
    with open(video_file, 'rb') as f:
        files = {'file': (video_file, f, 'video/mp4')}
        print("[TEST] Sending POST request...")
        response = requests.post("http://127.0.0.1:8000/analyze", files=files, timeout=60)
        
        print(f"[TEST] Response code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            job_id = data.get("job_id")
            print(f"[TEST] Job ID: {job_id}")
            
            # Poll for status
            print("[TEST] Waiting for analysis...")
            for i in range(120):
                time.sleep(2)
                status_response = requests.get(f"http://127.0.0.1:8000/jobs/{job_id}", timeout=5)
                if status_response.status_code == 200:
                    status = status_response.json().get("status")
                    print(f"[TEST] Status ({i*2}s): {status}")
                    
                    if status == "completed":
                        print("[TEST] ✓ Analysis complete!")
                        
                        # Get stats
                        stats_response = requests.get(f"http://127.0.0.1:8000/download/stats/{job_id}", timeout=5)
                        if stats_response.status_code == 200:
                            stats = stats_response.json()
                            print("\n[RESULTS]")
                            print(json.dumps(stats, indent=2)[:500])  # Print first 500 chars
                        break
                    elif status == "failed":
                        error = status_response.json().get("error")
                        print(f"[TEST] ✗ Analysis failed: {error}")
                        break
        else:
            print(f"[TEST] Error: {response.text}")
            
except FileNotFoundError:
    print(f"[TEST] File not found: {video_file}")
    sys.exit(1)
except Exception as e:
    print(f"[TEST] Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
