"""
Face Recognition Model Training Module
=====================================
This module trains the face recognition model on stored face images.

Usage:
    python train.py

The training process:
1. Loads all images from the dataset folder
2. Trains using OpenCV's LBPH (Local Binary Patterns Histograms) face recognizer
3. Saves the trained model to face_model.yml

Author: AI Face Recognition System
"""

import os
import pickle
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime


class FaceTrainer:
    """Handles training of the face recognition model."""
    
    def __init__(self, dataset_dir='dataset', model_file='face_model.yml'):
        """
        Initialize the face trainer.
        
        Args:
            dataset_dir: Directory containing face images
            model_file: Path to save the trained model
        """
        self.dataset_dir = dataset_dir
        self.model_file = model_file
        self.face_cascade = None
        
        # Initialize LBPH face recognizer
        # Parameters: radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=DBL_MAX
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,
            neighbors=8,
            grid_x=8,
            grid_y=8
        )
        
        self.faces = []
        self.labels = []
        self.label_names = {}
        
    def initialize_detector(self):
        """
        Initialize the face detector using OpenCV Haar Cascade.
        
        Returns:
            bool: True if detector initialized successfully
        """
        # Load Haar Cascade classifier for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("[ERROR] Failed to load Haar Cascade classifier")
            return False
            
        print("[INFO] Face detector loaded successfully")
        return True
    
    def detect_face(self, gray_image):
        """
        Detect face in the given grayscale image.
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            tuple: (face_region, x, y, w, h) or (None, None, None, None, None)
        """
        # Detect faces with more lenient parameters
        faces = self.face_cascade.detectMultiScale(
            gray_image,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(50, 50),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) > 0:
            # Get the largest face (by area)
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_region = gray_image[y:y + h, x:x + w]
            # Resize to standard size for consistency
            face_region = cv2.resize(face_region, (200, 200))
            return face_region, x, y, w, h
            
        return None, None, None, None, None
    
    def load_dataset(self):
        """
        Load all face images from the dataset directory.
        
        The function expects the following structure:
        dataset/
            person_name_1/
                image1.jpg
                image2.jpg
            person_name_2/
                image1.jpg
                
        Returns:
            dict: Statistics about loaded data
        """
        stats = {
            'total_images': 0,
            'total_persons': 0,
            'successful_encodings': 0,
            'failed_encodings': 0,
            'persons': []
        }
        
        # Check if dataset directory exists
        if not os.path.exists(self.dataset_dir):
            print(f"[ERROR] Dataset directory not found: {self.dataset_dir}")
            print("[INFO] Please run register.py first to capture face images")
            return None
        
        # Get all person directories
        person_dirs = [d for d in os.listdir(self.dataset_dir) 
                      if os.path.isdir(os.path.join(self.dataset_dir, d))]
        
        if not person_dirs:
            print(f"[ERROR] No person folders found in {self.dataset_dir}")
            print("[INFO] Please register some faces first using register.py")
            return None
        
        stats['total_persons'] = len(person_dirs)
        stats['persons'] = person_dirs
        
        # Create label mappings
        for idx, person_name in enumerate(sorted(person_dirs)):
            self.label_names[idx] = person_name
        
        print("\n" + "=" * 50)
        print("   LOADING DATASET")
        print("=" * 50)
        print(f"[INFO] Found {len(person_dirs)} person(s) in dataset")
        print(f"[INFO] Label mappings: {self.label_names}")
        
        # Process each person's directory
        for person_name in person_dirs:
            person_dir = os.path.join(self.dataset_dir, person_name)
            
            # Get label for this person
            label = [k for k, v in self.label_names.items() if v == person_name][0]
            
            # Get all image files
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
            image_files = [f for f in os.listdir(person_dir) 
                          if f.lower().endswith(image_extensions)]
            
            print(f"\n[INFO] Processing: {person_name} ({len(image_files)} images)")
            
            person_encodings = 0
            person_failures = 0
            
            # Process each image
            for image_file in image_files:
                image_path = os.path.join(person_dir, image_file)
                stats['total_images'] += 1
                
                try:
                    # Load the image in grayscale
                    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                    
                    if image is None:
                        print(f"  [WARNING] Failed to load: {image_file}")
                        person_failures += 1
                        stats['failed_encodings'] += 1
                        continue
                    
                    # Detect face in the image
                    face_region, x, y, w, h = self.detect_face(image)
                    
                    if face_region is not None:
                        # Add face and label to training data
                        self.faces.append(face_region)
                        self.labels.append(label)
                        person_encodings += 1
                        stats['successful_encodings'] += 1
                    else:
                        print(f"  [WARNING] No face detected in: {image_file}")
                        person_failures += 1
                        stats['failed_encodings'] += 1
                        
                except Exception as e:
                    print(f"  [ERROR] Error processing {image_file}: {str(e)}")
                    person_failures += 1
                    stats['failed_encodings'] += 1
            
            print(f"  [RESULT] {person_encodings} encodings, {person_failures} failures")
        
        return stats
    
    def train(self):
        """
        Train the face recognition model.
        
        Returns:
            bool: True if training successful
        """
        print("\n" + "=" * 50)
        print("   FACE RECOGNITION MODEL TRAINING")
        print("=" * 50)
        print(f"[INFO] Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Initialize detector
        if not self.initialize_detector():
            return False
        
        # Load dataset
        stats = self.load_dataset()
        
        if stats is None or stats['successful_encodings'] == 0:
            print("\n[ERROR] No face encodings generated. Training failed.")
            return False
        
        # Print summary
        print("\n" + "-" * 50)
        print("   TRAINING SUMMARY")
        print("-" * 50)
        print(f"Total persons:      {stats['total_persons']}")
        print(f"Total images:       {stats['total_images']}")
        print(f"Successful:         {stats['successful_encodings']}")
        print(f"Failed:             {stats['failed_encodings']}")
        
        # Train the model
        print("\n[INFO] Training LBPH face recognizer...")
        try:
            # Convert to numpy arrays - LBPH requires specific dtype
            faces_array = np.array(self.faces, dtype=np.uint8)
            labels_array = np.array(self.labels, dtype=np.int32)
            
            print(f"[INFO] Training data shape: {faces_array.shape}")
            
            # Train the recognizer
            self.recognizer.train(faces_array, labels_array)
            
            # Save the model
            self.recognizer.save(self.model_file)
            
            # Also save label names
            label_data = {
                'label_names': self.label_names,
                'stats': stats,
                'timestamp': datetime.now().isoformat()
            }
            
            with open('label_names.pkl', 'wb') as f:
                pickle.dump(label_data, f)
            
            print(f"\n[SUCCESS] Model saved to: {self.model_file}")
            print(f"[SUCCESS] Label names saved to: label_names.pkl")
            print(f"[INFO] End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            return True
            
        except Exception as e:
            print(f"\n[ERROR] Failed to train model: {str(e)}")
            return False
    
    def verify_model(self):
        """
        Verify the trained model by loading it back.
        
        Returns:
            bool: True if model loads correctly
        """
        if not os.path.exists(self.model_file):
            print(f"[WARNING] Model file not found: {self.model_file}")
            return False
            
        try:
            # Load the model
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(self.model_file)
            
            # Load label names
            with open('label_names.pkl', 'rb') as f:
                label_data = pickle.load(f)
            
            print("\n" + "-" * 50)
            print("   MODEL VERIFICATION")
            print("-" * 50)
            print(f"Model loaded:      {self.model_file}")
            print(f"Label names:        {label_data['label_names']}")
            print(f"Timestamp:          {label_data.get('timestamp', 'N/A')}")
            
            # Show stats
            stats = label_data.get('stats', {})
            print(f"Total persons:      {stats.get('total_persons', 'N/A')}")
            print(f"Total images:       {stats.get('total_images', 'N/A')}")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to verify model: {str(e)}")
            return False


def main():
    """Main entry point for the training module."""
    trainer = FaceTrainer()
    
    # Train the model
    success = trainer.train()
    
    if success:
        # Verify the trained model
        trainer.verify_model()
        print("\n[INFO] Training complete! You can now run recognize.py")
    else:
        print("\n[ERROR] Training failed. Please check the errors above.")


if __name__ == "__main__":
    main()
