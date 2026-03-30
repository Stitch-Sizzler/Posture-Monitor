import socket
import time
import numpy as np
import pandas as pd
from collections import deque

UDP_IP = "127.0.0.1"
UDP_PORT = 5000
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
sock.settimeout(2.0)

# The 5 distinct positions to capture
poses = {
    0: "GOOD POSTURE",
    1: "SLOUCHING (Sink down)",
    2: "TURTLING (Lean face close to screen)",
    3: "LEANING LEFT",
    4: "LEANING RIGHT"
}

dataset = []
FRAMES_PER_POSE = 150 

print("--- POSTURE DATA COLLECTION v2 ---")
print("Get ready to hold specific poses when prompted.\n")

for label, pose_name in poses.items():
    print(f"\n>>> GET READY: {pose_name} <<<")
    print("Starting in 3 seconds...")
    time.sleep(3)
    print("RECORDING! Hold still...")
    
    frames_collected = 0
    buffer_x = deque(maxlen=10)
    buffer_y = deque(maxlen=10)
    buffer_w = deque(maxlen=10)
    buffer_h = deque(maxlen=10)
    
    while frames_collected < FRAMES_PER_POSE:
        try:
            data, addr = sock.recvfrom(1024)
            x, y, w, h = map(int, data.decode('utf-8').split(','))
            
            buffer_x.append(x)
            buffer_y.append(y)
            buffer_w.append(w)
            buffer_h.append(h)
            
            # Only save the data once our smoothing buffer is full
            if len(buffer_y) == 10:
                med_x = np.median(buffer_x)
                med_y = np.median(buffer_y)
                med_w = np.median(buffer_w)
                med_h = np.median(buffer_h)
                
                dataset.append({"x": med_x, "y": med_y, "width": med_w, "height": med_h, "label": label})
                frames_collected += 1
                
        except socket.timeout:
            continue

print("\n--- DATA COLLECTION COMPLETE ---")
df = pd.DataFrame(dataset)
df.to_csv("training_data.csv", index=False)
print(f"Saved {len(df)} smoothed rows to training_data.csv")
sock.close()