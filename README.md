# Intelligent Posture Monitor & Ergonomic AI

A real-time, machine-learning posture tracking utility. This project uses a C++ computer vision engine using OpenCV to extract facial coordinates and streams them via local UDP sockets to a Python AI microservice. The AI categorizes user posture dynamically to prevent slouching and "gamer neck."

## Features
* **Two-Way Microservice Architecture:** Decoupled C++ (Sensor) and Python (AI Brain) communicating via IPC.
* **Custom Machine Learning:** Uses `scikit-learn` Random Forest to train a custom posture model tailored to your specific desk setup and body.
* **Algorithmic Smoothing:** Implements median buffers and time-gated debouncing to completely eliminate webcam jitter.
* **On-Screen HUD:** Real-time AI confidence feedback and targeting brackets rendered directly onto the C++ video feed.

## Prerequisites
* **C++ Environment:** `g++` or `clang++`
* **OpenCV:** Installed via Homebrew (`brew install opencv`) or standard package managers.
* **Python 3.8+**

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/your-repo-name.git
   cd your-repo-name
   ```

2. **Set up the Python Virtual Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install pandas numpy scikit-learn joblib
   ```

3. **Compile C++ Sensor Engine:**
   ```bash
   g++ -std=c++17 main.cpp -o sensor -I/opt/homebrew/include/opencv4 -L/opt/homebrew/lib -lopencv_core -lopencv_videoio -lopencv_imgproc -lopencv_objdetect -lopencv_highgui
   ```

## Usage

Run the master application launcher:

```bash
python app.py
```

**From the interactive menu, you can:**

* **Collect Data:** Launch the camera to record your baseline Good Posture, Slouching, Turtling, and Leaning states.
* **Train AI:** Automatically generate a personalized Random Forest `.joblib` model based on your collected data.
* **Run Live Monitor:** Launch the C++ webcam HUD and the Python AI background service for real-time tracking while you work on your computer.