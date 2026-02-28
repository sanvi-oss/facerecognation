"""
Real-time Face Recognition Module
=================================
This module performs real-time face detection and recognition using webcam.

Usage:
    python recognize.py

Controls:
    - Press 'q' to quit
    - Press 's' to save attendance for current recognized faces

Features:
    - Real-time face detection using OpenCV Haar Cascade
    - Face recognition using OpenCV LBPH recognizer
    - Display person's name and confidence score
    - Show "Unknown" for unrecognized faces
    - Save attendance to CSV file
    - Adjustable confidence threshold

Author: AI Face Recognition System
"""

import os
import pickle
import cv2
import numpy as np
from datetime import datetime
import pandas as pd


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
        """
        Load the trained face recognition model and labels.
        
        Returns:
            bool: True if model loaded successfully
        """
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
        """
        Initialize the webcam.
        
        Returns:
            bool: True if camera initialized successfully
        """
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
        """
        Initialize the face detector using OpenCV Haar Cascade.
        
        Returns:
            bool: True if detector initialized successfully
        """
        # Load Haar Cascade classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("[ERROR] Failed to load Haar Cascade classifier")
            return False
        
        print("[INFO] Face detector loaded successfully")
        return True
    
    def detect_faces_haar(self, gray_frame):
        """
        Detect faces using Haar Cascade.
        
        Args:
            gray_frame: Grayscale video frame
            
        Returns:
            list: List of face bounding boxes (x, y, w, h)
        """
        faces = self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces
    
    def recognize_face(self, face_region):
        """
        Recognize a face using the trained model.
        
        Args:
            face_region: Grayscale face image region
            
        Returns:
            tuple: (name, confidence)
        """
        # Resize to match training size
        face_resized = cv2.resize(face_region, (200, 200))
        
        # Predict
        label, confidence = self.recognizer.predict(face_resized)
        
        # Convert label ID to name
        name = self.label_names.get(label, "Unknown")
        
        # LBPH confidence is actually the distance (lower is better)
        # We'll invert it to show as a percentage (higher = better)
        # Typical confidence values range from 0 to around 100
        if confidence < self.confidence_threshold:
            # Convert to a confidence-like percentage
            confidence_pct = max(0, 100 - confidence)
            return name, confidence_pct
        else:
            return "Unknown", 0
    
    def recognize_faces(self, gray_frame, face_locations):
        """
        Recognize faces using the trained model.
        
        Args:
            gray_frame: Grayscale video frame
            face_locations: List of face bounding boxes
            
        Returns:
            list: List of tuples (name, confidence)
        """
        results = []
        
        if len(face_locations) == 0:
            return results
        
        for (x, y, w, h) in face_locations:
            # Extract face region
            face_region = gray_frame[y:y + h, x:x + w]
            
            # Recognize
            name, confidence = self.recognize_face(face_region)
            
            results.append((name, confidence, (x, y, w, h)))
        
        return results
    
    def save_attendance(self, name, confidence):
        """
        Save attendance for a recognized face.
        
        Args:
            name: Name of the recognized person
            confidence: Recognition confidence percentage
        """
        if name == "Unknown":
            return
        
        # Create unique key for today
        date_key = datetime.now().strftime('%Y-%m-%d')
        
        # Only save once per person per day
        if name not in self.attendance_today:
            self.attendance_today.add(name)
            
            # Create attendance record
            record = {
                'Name': name,
                'Date': datetime.now().strftime('%Y-%m-%d'),
                'Time': datetime.now().strftime('%H:%M:%S'),
                'Confidence': f"{confidence:.2f}%"
            }
            
            # Load existing attendance or create new DataFrame
            if os.path.exists(self.attendance_file):
                try:
                    df = pd.read_csv(self.attendance_file)
                except:
                    df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Confidence'])
            else:
                df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Confidence'])
            
            # Add new record
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            
            # Save to CSV
            df.to_csv(self.attendance_file, index=False)
            
            print(f"[ATTENDANCE] {name} marked present at {record['Time']}")
    
    def draw_results(self, frame, results):
        """
        Draw bounding boxes and names on the frame.
        
        Args:
            frame: Video frame
            results: List of recognition results
            
        Returns:
            frame: Annotated frame
        """
        for name, confidence, (x, y, w, h) in results:
            # Determine color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for known
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw label background
            label_height = 30
            cv2.rectangle(frame, (x, y + h - label_height), 
                        (x + w, y + h), color, cv2.FILLED)
            
            # Draw name
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, name, (x + 5, y + h - 8), 
                       font, 0.6, (255, 255, 255), 2)
            
            # Draw confidence
            if name != "Unknown":
                conf_text = f"{confidence:.1f}%"
                cv2.putText(frame, conf_text, (x + 5, y + h + 15), 
                           font, 0.5, (0, 255, 0), 1)
            
            # Save attendance for recognized faces
            if name != "Unknown":
                self.save_attendance(name, confidence)
        
        return frame
    
    def show_info_panel(self, frame):
        """
        Show information panel on the frame.
        
        Args:
            frame: Video frame
        """
        # Info panel background
        panel_height = 100
        cv2.rectangle(frame, (0, 0), (320, panel_height), (50, 50, 50), cv2.FILLED)
        
        # Title
        cv2.putText(frame, "FACE RECOGNITION SYSTEM", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Press 'q' to quit", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Press 's' to save attendance", (10, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Known faces count
        known_count = len(self.label_names)
        cv2.putText(frame, f"Known faces: {known_count}", (10, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        return frame
    
    def run_recognition(self):
        """
        Main recognition loop.
        """
        print("\n" + "=" * 50)
        print("   REAL-TIME FACE RECOGNITION")
        print("=" * 50)
        
        # Load trained model
        if not self.load_model():
            return
        
        # Initialize camera
        if not self.initialize_camera():
            return
        
        # Initialize face detector
        if not self.initialize_detector():
            self.video_capture.release()
            return
        
        print("\n[INFO] Starting recognition...")
        print("[INFO] Press 'q' to quit")
        
        frame_count = 0
        fps = 0
        fps_start_time = datetime.now()
        
        try:
            while True:
                # Read frame from webcam
                ret, frame = self.video_capture.read()
                
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break
                
                # Create a copy for display
                display_frame = frame.copy()
                
                # Calculate FPS
                frame_count += 1
                elapsed = (datetime.now() - fps_start_time).total_seconds()
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = datetime.now()
                
                # Convert to grayscale for detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect faces using Haar Cascade
                face_locations = self.detect_faces_haar(gray)
                
                # Recognize faces
                results = self.recognize_faces(gray, face_locations)
                
                # Draw results on frame
                display_frame = self.draw_results(display_frame, results)
                
                # Show info panel
                display_frame = self.show_info_panel(display_frame)
                
                # Show FPS
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (550, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Show confidence threshold
                cv2.putText(display_frame, f"Threshold: {self.confidence_threshold}", (550, 55), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display the frame
                cv2.imshow('Face Recognition', display_frame)
                
                # Wait for key press
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("[INFO] User quit")
                    break
                    
                elif key == ord('s'):
                    # Manual attendance save
                    for name, confidence, _ in results:
                        if name != "Unknown":
                            self.save_attendance(name, confidence)
                    print("[INFO] Attendance saved for current frame")
                    
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            # Cleanup
            self.video_capture.release()
            cv2.destroyAllWindows()
            print("[INFO] Resources released")
            
            # Show attendance summary
            if len(self.attendance_today) > 0:
                print(f"\n[INFO] Attendance Today: {', '.join(self.attendance_today)}")
                print(f"[INFO] Attendance saved to: {self.attendance_file}")


def main():
    """Main entry point for the recognition module."""
    
    # Configuration
    MODEL_FILE = 'face_model.yml'
    LABEL_FILE = 'label_names.pkl'
    CAMERA_INDEX = 0  # Default webcam
    CONFIDENCE_THRESHOLD = 100  # Lower = stricter (0-200 typically)
    ATTENDANCE_FILE = 'attendance.csv'
    
    recognizer = FaceRecognizer(
        model_file=MODEL_FILE,
        label_file=LABEL_FILE,
        camera_index=CAMERA_INDEX,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        attendance_file=ATTENDANCE_FILE
    )
    
    recognizer.run_recognition()


if __name__ == "__main__":
    main()
