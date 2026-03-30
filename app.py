import subprocess
import time
import sys
import os

def print_menu():
    print("\n" + "="*40)
    print("MACHINE LEARNING POSTURE MONITOR")
    print("="*40)
    print("[1] Collect New Training Data")
    print("[2] Train the AI Model")
    print("[3] Run Live Monitor")
    print("[4] Exit")
    print("="*40)

def collect_data():
    print("\nStarting camera engine for data collection...")
    # Start the C++ sensor in the background
    sensor_process = subprocess.Popen(["./sensor"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2) # Give camera time to warm up
    
    try:
        # Run the data collection script in the foreground
        subprocess.run([sys.executable, "collect_data.py"])
    except KeyboardInterrupt:
        print("\nCollection aborted.")
    finally:
        sensor_process.terminate()
        print("Camera engine shut down.")

def train_model():
    print("\nInitializing AI Training Pipeline...")
    if not os.path.exists("training_data.csv"):
        print("Error: No training data found! Please run Option [1] first.")
        return
    # Run the training script in the foreground
    subprocess.run([sys.executable, "train_model.py"])

def run_live():
    print("\n🚀 Booting Production Environment...")
    if not os.path.exists("posture_model.joblib"):
        print("Error: No AI model found! Please run Option [2] first.")
        return
        
    try:
        print("-> Starting AI Microservice (brain.py)...")
        brain_process = subprocess.Popen([sys.executable, "brain.py"], stdout=subprocess.DEVNULL)
        time.sleep(1) 
        
        print("-> Starting C++ Vision HUD...")
        # Start the C++ sensor in the foreground (this owns the OpenCV window)
        sensor_process = subprocess.Popen(["./sensor"])
        
        # Wait for user to press 'q' in the C++ window to close it
        sensor_process.wait()
        
    except KeyboardInterrupt:
        print("\nForce quit detected.")
    finally:
        print("\nShutting down AI Microservice...")
        brain_process.terminate()
        try:
            sensor_process.terminate()
        except:
            pass
        print("Application closed safely.")


while True:
    print_menu()
    choice = input("Enter your choice (1-4): ").strip()
    
    if choice == '1':
        collect_data()
    elif choice == '2':
        train_model()
    elif choice == '3':
        run_live()
    elif choice == '4':
        print("\nExiting. Maintain good posture!")
        break
    else:
        print("\nInvalid choice. Please enter 1, 2, 3, or 4.")