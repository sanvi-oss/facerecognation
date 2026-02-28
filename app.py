"""
Flask Web Interface for Face Recognition
========================================
This module provides a web interface for real-time face recognition.

Usage:
    python app.py

The web interface will be available at: http://localhost:5000

Features:
    - Real-time face detection using OpenCV Haar Cascade
    - Face recognition using OpenCV LBPH recognizer
    - MJPEG video streaming to web browser
    - Display person's name and confidence score
    - Show "Unknown" for unrecognized faces

Author: AI Face Recognition System
"""

import os
import pickle
import cv2
import numpy as np
from flask import Flask, render_template_string, Response, request
from datetime import datetime
import pandas as pd
import threading
import time


app = Flask(__name__)


class FaceRecognizer:
    """Handles real-time face detection and recognition."""
    
    def __init__(self, 
                 model_file='face_model.yml',
                 label_file='label_names.pkl',
                 camera_index=0,
                 confidence_threshold=100,
                 attendance_file='attendance.csv'):
        """
        Initialize the face recognizer.
        
        Args:
            model_file: Path to the trained model file
            label_file: Path to the label names file
            camera_index: Index of the camera (0 = default webcam)
            confidence_threshold: Maximum distance for recognition (lower = stricter)
            attendance_file: Path to save attendance CSV
        """
        self.model_file = model_file
        self.label_file = label_file
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.attendance_file = attendance_file
        
        self.recognizer = None
        self.label_names = {}
        self.video_capture = None
        self.face_cascade = None
        
        # Attendance data
        self.attendance_today = set()
        
    def load_model(self):
        """Load the trained face recognition model and labels."""
        if not os.path.exists(self.model_file):
            print(f"[ERROR] Model file not found: {self.model_file}")
            print("[INFO] Please run train.py first to train the model")
            return False
        
        if not os.path.exists(self.label_file):
            print(f"[ERROR] Label file not found: {self.label_file}")
            print("[INFO] Please run train.py first to train the model")
            return False
        
        try:
            # Load the LBPH recognizer
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(self.model_file)
            
            # Load label names
            with open(self.label_file, 'rb') as f:
                label_data = pickle.load(f)
            
            self.label_names = label_data['label_names']
            
            print(f"[INFO] Model loaded successfully")
            print(f"[INFO] Known persons: {list(self.label_names.values())}")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to load model: {str(e)}")
            return False
    
    def initialize_camera(self):
        """Initialize the webcam."""
        # Try different backends for Windows compatibility
        backends = [
            (cv2.CAP_ANY, "Default"),
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_VFW, "VFW")
        ]
        
        for backend, name in backends:
            self.video_capture = cv2.VideoCapture(self.camera_index, backend)
            if self.video_capture.isOpened():
                print(f"[INFO] Camera opened with {name} backend")
                break
            else:
                self.video_capture = None
        
        if not self.video_capture or not self.video_capture.isOpened():
            # Try without backend specification
            self.video_capture = cv2.VideoCapture(self.camera_index)
            
        if not self.video_capture.isOpened():
            print("[ERROR] Unable to access the camera")
            return False
        
        # Set camera properties for better quality
        self.video_capture.set(3, 640)  # Width
        self.video_capture.set(4, 480)  # Height
        self.video_capture.set(10, 150)  # Brightness
        
        # Allow camera to warm up
        print("[INFO] Warming up camera...")
        for _ in range(10):
            self.video_capture.read()
        
        print("[INFO] Camera initialized successfully")
        return True
    
    def initialize_detector(self):
        """Initialize the face detector using OpenCV Haar Cascade."""
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("[ERROR] Failed to load Haar Cascade classifier")
            return False
        
        print("[INFO] Face detector loaded successfully")
        return True
    
    def detect_faces_haar(self, gray_frame):
        """Detect faces using Haar Cascade."""
        faces = self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def recognize_face(self, face_region):
        """Recognize a face using the trained model."""
        face_resized = cv2.resize(face_region, (200, 200))
        label, confidence = self.recognizer.predict(face_resized)
        name = self.label_names.get(label, "Unknown")
        
        if confidence < self.confidence_threshold:
            confidence_pct = max(0, 100 - confidence)
            return name, confidence_pct
        else:
            return "Unknown", 0
    
    def recognize_faces(self, gray_frame, face_locations):
        """Recognize faces using the trained model."""
        results = []
        
        if len(face_locations) == 0:
            return results
        
        for (x, y, w, h) in face_locations:
            face_region = gray_frame[y:y + h, x:x + w]
            name, confidence = self.recognize_face(face_region)
            results.append((name, confidence, (x, y, w, h)))
        
        return results
    
    def save_attendance(self, name, confidence):
        """Save attendance for a recognized face."""
        if name == "Unknown":
            return
        
        date_key = datetime.now().strftime('%Y-%m-%d')
        
        if name not in self.attendance_today:
            self.attendance_today.add(name)
            
            record = {
                'Name': name,
                'Date': datetime.now().strftime('%Y-%m-%d'),
                'Time': datetime.now().strftime('%H:%M:%S'),
                'Confidence': f"{confidence:.2f}%"
            }
            
            if os.path.exists(self.attendance_file):
                try:
                    df = pd.read_csv(self.attendance_file)
                except:
                    df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Confidence'])
            else:
                df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Confidence'])
            
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            df.to_csv(self.attendance_file, index=False)
            
            print(f"[ATTENDANCE] {name} marked present at {record['Time']}")
    
    def draw_results(self, frame, results):
        """Draw bounding boxes and names on the frame."""
        for name, confidence, (x, y, w, h) in results:
            if name == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for known
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            label_height = 30
            cv2.rectangle(frame, (x, y + h - label_height), 
                        (x + w, y + h), color, cv2.FILLED)
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, name, (x + 5, y + h - 8), 
                       font, 0.6, (255, 255, 255), 2)
            
            if name != "Unknown":
                conf_text = f"{confidence:.1f}%"
                cv2.putText(frame, conf_text, (x + 5, y + h + 15), 
                           font, 0.5, (0, 255, 0), 1)
            
            if name != "Unknown":
                self.save_attendance(name, confidence)
        
        return frame
    
    def show_info_panel(self, frame):
        """Show information panel on the frame."""
        panel_height = 80
        cv2.rectangle(frame, (0, 0), (300, panel_height), (50, 50, 50), cv2.FILLED)
        
        cv2.putText(frame, "FACE RECOGNITION SYSTEM", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        cv2.putText(frame, "Press 'q' to quit (in terminal)", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        known_count = len(self.label_names)
        cv2.putText(frame, f"Known faces: {known_count}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        return frame


# Global recognizer instance
recognizer = None
frame_lock = threading.Lock()
current_frame = None


def generate_frames():
    """Generator function to yield video frames as MJPEG stream."""
    global current_frame
    
    while True:
        if recognizer and recognizer.video_capture:
            ret, frame = recognizer.video_capture.read()
            
            if not ret:
                break
            
            # Create a copy for processing
            display_frame = frame.copy()
            
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            face_locations = recognizer.detect_faces_haar(gray)
            
            # Recognize faces
            results = recognizer.recognize_faces(gray, face_locations)
            
            # Draw results
            display_frame = recognizer.draw_results(display_frame, results)
            
            # Show info panel
            display_frame = recognizer.show_info_panel(display_frame)
            
            # Store current frame for other uses
            with frame_lock:
                current_frame = display_frame
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', display_frame)
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            
            # Yield frame in MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.03)  # ~30 FPS


def initialize_recognizer():
    """Initialize the face recognizer."""
    global recognizer
    
    MODEL_FILE = 'face_model.yml'
    LABEL_FILE = 'label_names.pkl'
    CAMERA_INDEX = 0
    CONFIDENCE_THRESHOLD = 100
    ATTENDANCE_FILE = 'attendance.csv'
    
    recognizer = FaceRecognizer(
        model_file=MODEL_FILE,
        label_file=LABEL_FILE,
        camera_index=CAMERA_INDEX,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        attendance_file=ATTENDANCE_FILE
    )
    
    # Load model
    if not recognizer.load_model():
        return False
    
    # Initialize camera
    if not recognizer.initialize_camera():
        return False
    
    # Initialize detector
    if not recognizer.initialize_detector():
        recognizer.video_capture.release()
        return False
    
    return True


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Face Recognition System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 20px;
        }
        
        h1 {
            color: #00ff88;
            margin-bottom: 10px;
            text-shadow: 0 0 10px rgba(0, 255, 136, 0.5);
        }
        
        .info {
            color: #888;
            margin-bottom: 20px;
        }
        
        .video-container {
            background: #0f0f23;
            border-radius: 15px;
            padding: 10px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
            border: 2px solid #00ff88;
        }
        
        img {
            display: block;
            border-radius: 10px;
            max-width: 100%;
            height: auto;
        }
        
        .status {
            margin-top: 20px;
            padding: 15px 30px;
            background: #0f0f23;
            border-radius: 10px;
            color: #00ff88;
            font-size: 14px;
        }
        
        .controls {
            margin-top: 20px;
            display: flex;
            gap: 10px;
        }
        
        button {
            padding: 10px 20px;
            background: #00ff88;
            color: #1a1a2e;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-weight: bold;
            transition: all 0.3s;
        }
        
        button:hover {
            background: #00cc6a;
            transform: translateY(-2px);
        }
    </style>
</head>
<body>
    <h1>🎯 Face Recognition System</h1>
    <p class="info">Real-time face recognition running on localhost</p>
    
    <div class="video-container">
        <img src="{{ url_for('video_feed') }}" alt="Video Feed" />
    </div>
    
    <div class="status">
        <strong>Status:</strong> Running | 
        <strong>Stream:</strong> MJPEG | 
        <strong>Port:</strong> 5000
    </div>
    
    <div class="controls">
        <button onclick="location.reload()">Refresh Feed</button>
    </div>
</body>
</html>
"""


@app.route('/')
def index():
    """Render the main page."""
    return render_template_string(HTML_TEMPLATE)


@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("   FACE RECOGNITION WEB INTERFACE")
    print("=" * 50)
    
    # Initialize recognizer
    if not initialize_recognizer():
        print("[ERROR] Failed to initialize face recognizer")
        exit(1)
    
    print("\n[INFO] Starting web server...")
    print("[INFO] Open your browser and go to: http://localhost:5000")
    print("[INFO] Press Ctrl+C to stop the server")
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
