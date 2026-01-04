# 🎥 Real-Time Webcam Pose Estimation with Roboflow

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/Library-OpenCV-green)
![Roboflow](https://img.shields.io/badge/API-Roboflow-purple)

## 📌 Project Overview
This project implements a real-time computer vision application that captures video from a webcam, sends frames to a hosted **Roboflow** model, and visualizes **Pose Estimation** (keypoints and skeletons) or Object Detection results instantly.

It demonstrates how to bridge local video processing (using OpenCV) with cloud-based inference APIs.

## 🚀 Features
* **Live Inference:** Captures real-time video feed from the default webcam.
* **Pose Visualization:** Automatically draws keypoints and skeleton connections on detected subjects.
* **API Integration:** Seamlessly connects to Roboflow's hosted inference engine.
* **Dynamic Feedback:** Displays prediction confidence and class labels in the console.

## 🛠 Prerequisites

1.  A **Roboflow** account with a trained Pose Estimation or Object Detection model.
2.  Python 3.x installed.
3.  A working webcam.

## 💻 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[YOUR_USERNAME]/realtime-webcam-pose-detection-roboflow.git
    cd realtime-webcam-pose-detection-roboflow
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configuration:**
    Open `main.py` and enter your Roboflow credentials:
    ```python
    API_KEY = "YOUR_ROBOFLOW_API_KEY"
    WORKSPACE_NAME = "your-workspace-name"
    PROJECT_NAME = "your-project-name"
    MODEL_VERSION = 1
    ```

4.  **Run the script:**
    ```bash
    python main.py
    ```
    *The webcam feed will open in a new window displaying the detections.*

## ⚠️ Note on Performance
This script uploads frames to an API for inference. Performance (FPS) depends heavily on your internet upload speed. For higher FPS, consider using Roboflow's local inference server (Docker) or edge deployment options.

## 🤝 Contribution
Contributions are welcome!

## 📝 License
This project is open-source and available under the MIT License.
