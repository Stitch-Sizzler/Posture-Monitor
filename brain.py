import socket
import time
import numpy as np
import pandas as pd
import joblib
from collections import deque

# Load trained Machine Learning model
print("Loading AI Model...")
model = joblib.load("posture_model.joblib")

# Network Setup
UDP_IP = "127.0.0.1"
UDP_PORT = 5000
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

# The port to send data back to C++
sock_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
CPP_ADDRESS = ("127.0.0.1", 5001)

# Map the numerical predictions back to text
status_map = {
    0: "Good Posture",
    1: "SLOUCHING (Sit up!)",
    2: "TURTLING (Pull head back!)",
    3: "LEANING LEFT (Center yourself!)",
    4: "LEANING RIGHT (Center yourself!)"
}

session_history = [] 

# Median buffers for smoothing the input data
buffer_x = deque(maxlen=10)
buffer_y = deque(maxlen=10)
buffer_w = deque(maxlen=10)
buffer_h = deque(maxlen=10)

print("\n--- AI LIVE INFERENCE STARTED ---")
print("Press Ctrl+C to stop and save session data.")

try:
    while True:
        data, addr = sock.recvfrom(1024)
        x, y, w, h = map(int, data.decode('utf-8').split(','))
        
        buffer_x.append(x)
        buffer_y.append(y)
        buffer_w.append(w)
        buffer_h.append(h)
        
        if len(buffer_y) < 10:
            continue
            
        # Get the smoothed features
        med_x = np.median(buffer_x)
        med_y = np.median(buffer_y)
        med_w = np.median(buffer_w)
        med_h = np.median(buffer_h)
        
        # Format the data as a pandas DataFrame
        features = pd.DataFrame([[med_x, med_y, med_w, med_h]], columns=['x', 'y', 'width', 'height'])
        
        probabilities = model.predict_proba(features)[0] 
        if probabilities[0] > 0.30:
            prediction = 0 
        else:
            prediction = np.argmax(probabilities)

        current_status = status_map[prediction]
        confidence = probabilities[prediction] * 100

        # Print to terminal as well
        print(f"Status: {current_status:<35} | Confidence: {confidence:.0f}%   ", end='\r')
        
        payload = f"{current_status}|{confidence:.0f}"
        sock_send.sendto(payload.encode('utf-8'), CPP_ADDRESS)
        
        session_history.append({
            "timestamp": time.time(),
            "x": med_x, "y": med_y, "width": med_w, "height": med_h,
            "status": current_status
        })

except KeyboardInterrupt:
    print("\n\n--- SESSION ENDED ---")
    df = pd.DataFrame(session_history)
    filename = f"ai_posture_session_{int(time.time())}.csv"
    df.to_csv(filename, index=False)
    print(f"Session data saved to {filename}")
    sock.close()