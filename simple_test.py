#!/usr/bin/env python3
import requests
import json
import time

video = r"C:\Users\roberto.mencia\OneDrive - SoftwareOne\Desktop\2break6.mp4"

try:
    print("Uploading...")
    with open(video, 'rb') as f:
        r = requests.post("http://127.0.0.1:8000/analyze", files={'file': f}, timeout=300)  # 5 min timeout
    
    if r.status_code == 200:
        job_id = r.json()["job_id"]
        print(f"Job: {job_id}")
        
        for i in range(600):  # 1200 seconds max
            r2 = requests.get(f"http://127.0.0.1:8000/jobs/{job_id}", timeout=30)
            status = r2.json()["status"]
            
            if i % 10 == 0:
                print(f"{i*2}s: {status}")
            
            if status in ["completed", "failed"]:
                print(f"Final: {status}")
                if status == "completed":
                    r3 = requests.get(f"http://127.0.0.1:8000/download/stats/{job_id}")
                    print(json.dumps(r3.json(), indent=2)[:500])
                break
            
            time.sleep(2)
    else:
        print(f"Error: {r.status_code} - {r.text[:200]}")
except Exception as e:
    print(f"Exception: {e}")
