"""
Face Registration Module
========================
This module captures and stores face images of new users.

Usage:
    python register.py

Controls:
    - Enter person's name when prompted
    - Press 'c' to capture a face image
    - Press 'q' to quit

Author: AI Face Recognition System
"""

import cv2
import os
import numpy as np
import argparse
from pathlib import Path


class FaceRegister:
    """Handles face registration and image capture."""
    
    def __init__(self, dataset_dir='dataset'):
        """
        Initialize the face register.
        
        Args:
            dataset_dir: Directory to store face images
        """
        self.dataset_dir = dataset_dir
        self.face_cascade = None
        self.video_capture = None
        
    def initialize_camera(self, camera_index=0):
        """
        Initialize the webcam.
        
        Args:
            camera_index: Index of the camera (0 = default webcam)
            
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
            self.video_capture = cv2.VideoCapture(camera_index, backend)
            if self.video_capture.isOpened():
                print(f"[INFO] Camera opened with {name} backend")
                break
            else:
                self.video_capture = None
        
        if not self.video_capture or not self.video_capture.isOpened():
            # Try without backend specification
            self.video_capture = cv2.VideoCapture(camera_index)
            
        if not self.video_capture.isOpened():
            print("[ERROR] Unable to access the camera")
            return False
            
        # Set camera properties for better quality
        self.video_capture.set(3, 640)  # Width
        self.video_capture.set(4, 480)  # Height
        self.video_capture.set(10, 150)  # Brightness
        
        # Allow camera to warm up
        for _ in range(10):
            self.video_capture.read()
        
        return True
    
    def initialize_detector(self):
        """
        Initialize the face detector using OpenCV Haar Cascade.
        
        Returns:
            bool: True if detector initialized successfully
        """
        # Load Haar Cascade classifier for face detection
        # Using the frontal face cascade from OpenCV
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("[ERROR] Failed to load Haar Cascade classifier")
            return False
            
        print("[INFO] Face detector loaded successfully")
        return True
    
    def create_person_folder(self, person_name):
        """
        Create a folder for the person's images.
        
        Args:
            person_name: Name of the person
            
        Returns:
            str: Path to the person's folder
        """
        # Sanitize the name (remove special characters)
        folder_name = "".join(c for c in person_name if c.isalnum() or c in (' ', '_'))
        folder_name = folder_name.strip()
        
        person_dir = os.path.join(self.dataset_dir, folder_name)
        
        # Create directory if it doesn't exist
        Path(person_dir).mkdir(parents=True, exist_ok=True)
        
        return person_dir
    
    def detect_face(self, frame):
        """
        Detect face in the given frame.
        
        Args:
            frame: Video frame (numpy array)
            
        Returns:
            tuple: (x, y, w, h) coordinates of face bounding box, or None
        """
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haar Cascade
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,      # Scale factor for multi-scale detection
            minNeighbors=5,      # Minimum neighbors for detection
            minSize=(100, 100),  # Minimum face size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Return the largest face if multiple detected
        if len(faces) > 0:
            # Get the largest face (by area)
            face = max(faces, key=lambda f: f[2] * f[3])
            return face
            
        return None
    
    def capture_faces(self, person_name, num_captures=10):
        """
        Capture multiple face images for a person.
        
        Args:
            person_name: Name of the person
            num_captures: Number of images to capture
            
        Returns:
            int: Number of successfully captured images
        """
        person_dir = self.create_person_folder(person_name)
        
        print(f"\n[INFO] Capturing {num_captures} images for: {person_name}")
        print("[INFO] Press 'c' to capture, 'q' to quit early")
        
        captured_count = 0
        capture_message = ""
        
        while captured_count < num_captures:
            # Read frame from webcam
            ret, frame = self.video_capture.read()
            
            if not ret:
                print("[ERROR] Failed to read frame from camera")
                break
            
            # Create a copy for display
            display_frame = frame.copy()
            
            # Detect face in the frame
            face_coords = self.detect_face(frame)
            
            if face_coords is not None:
                x, y, w, h = face_coords
                
                # Draw rectangle around face (green)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), 
                             (0, 255, 0), 2)
                
                # Add label
                cv2.putText(display_frame, f"Face {captured_count + 1}/{num_captures}",
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 0), 2)
                
                # Save the face image
                if captured_count < num_captures:
                    # Extract face region
                    face_image = frame[y:y + h, x:x + w]
                    
                    # Resize to standard size
                    face_resized = cv2.resize(face_image, (200, 200))
                    
                    # Save image
                    image_path = os.path.join(person_dir, f"{person_name}_{captured_count + 1}.jpg")
                    cv2.imwrite(image_path, face_resized)
                    
                    captured_count += 1
                    capture_message = f"[CAPTURED] Image {captured_count}/{num_captures}"
            else:
                # Draw message if no face detected
                cv2.putText(display_frame, "No face detected - Please position your face in the frame",
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 0, 255), 2)
            
            # Show capture status
            if capture_message:
                cv2.putText(display_frame, capture_message,
                           (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.8, (0, 255, 0), 2)
            
            # Show instructions
            cv2.putText(display_frame, "Press 'c' to capture, 'q' to quit",
                       (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 255), 1)
            
            # Display the frame
            cv2.imshow('Face Registration', display_frame)
            
            # Wait for key press
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("[INFO] User quit early")
                break
                
        print(f"[INFO] Captured {captured_count} images for {person_name}")
        print(f"[INFO] Images saved to: {person_dir}")
        
        return captured_count
    
    def run_registration(self):
        """
        Main registration loop.
        """
        print("=" * 50)
        print("   FACE REGISTRATION SYSTEM")
        print("=" * 50)
        
        # Initialize camera
        if not self.initialize_camera():
            return
            
        # Initialize face detector
        if not self.initialize_detector():
            self.video_capture.release()
            return
        
        print("\n[INFO] Camera and detector initialized successfully")
        print("[INFO] Enter the person's name to register")
        
        try:
            while True:
                # Get person's name
                print("\n" + "-" * 40)
                person_name = input("Enter person's name (or 'quit' to exit): ").strip()
                
                if person_name.lower() == 'quit' or person_name.lower() == 'q':
                    print("[INFO] Exiting registration system")
                    break
                
                if not person_name:
                    print("[ERROR] Name cannot be empty")
                    continue
                
                # Ask for number of captures
                try:
                    num_captures = input("Number of images to capture [default: 10]: ").strip()
                    num_captures = int(num_captures) if num_captures else 10
                except ValueError:
                    num_captures = 10
                
                # Capture faces
                self.capture_faces(person_name, num_captures)
                
                # Ask to continue
                continue_input = input("\nRegister another person? (y/n): ").strip().lower()
                if continue_input != 'y' and continue_input != 'yes':
                    break
                    
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        
        finally:
            # Cleanup
            self.video_capture.release()
            cv2.destroyAllWindows()
            print("[INFO] Resources released")


def main():
    """Main entry point for the registration module."""
    parser = argparse.ArgumentParser(description='Face Registration Module')
    parser.add_argument('--name', type=str, help='Person name to register')
    parser.add_argument('--num', type=int, default=10, help='Number of images to capture (default: 10)')
    args = parser.parse_args()
    
    register = FaceRegister()
    
    if args.name:
        # Command-line mode: capture for specified person
        print("=" * 50)
        print("   FACE REGISTRATION SYSTEM")
        print("=" * 50)
        
        if not register.initialize_camera():
            return
        if not register.initialize_detector():
            register.video_capture.release()
            return
        
        print(f"\n[INFO] Capturing {args.num} images for: {args.name}")
        print("[INFO] Press 'q' to quit early\n")
        
        # Auto-capture mode with delay
        captured = 0
        while captured < args.num:
            ret, frame = register.video_capture.read()
            if not ret:
                break
            
            display_frame = frame.copy()
            face_coords = register.detect_face(frame)
            
            if face_coords is not None:
                x, y, w, h = face_coords
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(display_frame, f"Face {captured + 1}/{args.num}", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Auto-capture with small delay
                face_image = frame[y:y + h, x:x + w]
                face_resized = cv2.resize(face_image, (200, 200))
                
                person_dir = register.create_person_folder(args.name)
                image_path = os.path.join(person_dir, f"{args.name}_{captured + 1}.jpg")
                cv2.imwrite(image_path, face_resized)
                
                captured += 1
                print(f"[CAPTURED] Image {captured}/{args.num}")
                
                cv2.imshow('Face Registration', display_frame)
                cv2.waitKey(500)  # 500ms delay between captures
            else:
                cv2.putText(display_frame, "No face detected - Position your face in frame", 
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('Face Registration', display_frame)
                cv2.waitKey(100)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        print(f"\n[INFO] Captured {captured} images for {args.name}")
        register.video_capture.release()
        cv2.destroyAllWindows()
    else:
        # Interactive mode
        register.run_registration()


if __name__ == "__main__":
    main()
