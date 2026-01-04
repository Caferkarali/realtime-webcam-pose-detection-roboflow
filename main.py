import requests
from roboflow import Roboflow
import json
import cv2
import matplotlib.pyplot as plt

# =================CONFIGURATION=================
# Replace these with your actual Roboflow credentials
API_KEY = "YOUR_ROBOFLOW_API_KEY"
WORKSPACE_NAME = "your-workspace-name"
PROJECT_NAME = "your-project-name"
MODEL_VERSION = 1


# ===============================================

def test_connection(url="https://detect.roboflow.com/"):
    """Tests internet connectivity to the Roboflow API."""
    try:
        response = requests.get(url)
        response.raise_for_status()
        print("Connection successful!")
        return True
    except requests.exceptions.RequestException as e:
        print(f"Connection error: {e}")
        return False


def draw_pose(image, predictions):
    """Draws keypoints and skeleton lines on the image based on predictions."""
    for pred in predictions:
        # Check if the model returned keypoints (pose estimation)
        if 'points' in pred:
            # Draw individual keypoints
            for point in pred['points']:
                x, y = point['x'], point['y']
                cv2.circle(image, (int(x), int(y)), 5, (0, 255, 0), -1)

            # Define skeleton connections (Standard COCO format example)
            # Adjust this list based on your specific model's keypoints
            skeleton = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16)
            ]

            for (i, j) in skeleton:
                # Ensure indices are within the range of detected points
                if i < len(pred['points']) and j < len(pred['points']):
                    pt1 = (int(pred['points'][i]['x']), int(pred['points'][i]['y']))
                    pt2 = (int(pred['points'][j]['x']), int(pred['points'][j]['y']))
                    cv2.line(image, pt1, pt2, (0, 255, 0), 2)

    return image


def main():
    # 1. Connection Check
    if not test_connection():
        print("Cannot connect to Roboflow API. Please check your internet connection.")
        return

    # 2. Load Model
    try:
        rf = Roboflow(api_key=API_KEY)
        workspace = rf.workspace(WORKSPACE_NAME)
        project = workspace.project(PROJECT_NAME)
        model = project.version(MODEL_VERSION).model
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 3. Initialize Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting video stream... Press Ctrl+C in terminal to stop.")

    # Interactive mode for Matplotlib
    plt.ion()
    fig, ax = plt.subplots()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # Save temporary frame for API upload
            # (Note: For production, consider encoding to base64 in memory to speed up)
            temp_image_path = 'temp_frame.jpg'
            cv2.imwrite(temp_image_path, frame)

            try:
                # Send frame to Roboflow API
                prediction = model.predict(temp_image_path, confidence=20, overlap=30).json()
                predictions = prediction['predictions']

                if predictions:
                    # Sort by confidence
                    predictions.sort(key=lambda x: x['confidence'], reverse=True)

                    top_prediction = predictions[0]
                    predicted_class = top_prediction['class']
                    confidence = top_prediction['confidence']

                    print(f"Class: {predicted_class} | Confidence: {confidence:.2f}")

                    # Draw visual feedback
                    frame_with_pose = draw_pose(frame, predictions)

                    # Update Plot
                    ax.clear()
                    # Convert BGR to RGB for Matplotlib
                    ax.imshow(cv2.cvtColor(frame_with_pose, cv2.COLOR_BGR2RGB))
                    plt.draw()
                    plt.pause(0.001)
                else:
                    print("No predictions.")

            except Exception as e:
                print(f"Prediction error: {e}")

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.release()
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()