# Face Detection and Recognition System

A complete AI-based Face Detection and Recognition system using Python and OpenCV.

## Features

- **Static Image Detection**: Detect faces in images
- **Real-time Recognition**: Recognize faces using webcam
- **User Registration**: Capture and store new user face images
- **Model Training**: Train recognition model on stored faces
- **Attendance Tracking**: Save attendance to CSV file
- **Confidence Display**: Show recognition confidence scores
- **Unknown Detection**: Identify unrecognized faces

## Project Structure

```
facerecognition.ai/
├── dataset/                  # Store face images by person name folder
│   └── (person_name)/
│       └── image.jpg
├── train.py                  # Train recognition model
├── register.py               # Capture new faces
├── recognize.py              # Real-time recognition
├── face_model.yml            # Trained recognition model
├── label_names.pkl           # Person name labels
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Requirements

### Python Version
- Python 3.8 or higher (Windows)

### Installation Steps

1. **Install Python dependencies**:
   
```
bash
pip install -r requirements.txt
```

The required packages are:
- opencv-python>=4.8.0
- numpy>=1.24.0
- pandas>=2.0.0

Note: This version uses OpenCV's built-in LBPH (Local Binary Patterns Histograms) face recognizer instead of dlib/face_recognition, making installation much simpler without requiring CMake or Visual Studio Build Tools.

## How to Run

### Step 1: Register New Users

Run the registration script to capture face images:

```
bash
python register.py
```

- Enter the person's name when prompted
- Position your face in front of the webcam
- Press 'c' to capture multiple photos (5-10 recommended)
- Press 'q' to quit early

### Step 2: Train the Model

Train the recognition model on registered faces:

```
bash
python train.py
```

This will:
- Load all images from the dataset folder
- Train using OpenCV's LBPH face recognizer
- Save the trained model to `face_model.yml`
- Save label names to `label_names.pkl`

### Step 3: Run Face Recognition

Start real-time face recognition:

```
bash
python recognize.py
```

Controls:
- Press 'q' to quit
- Recognized faces will show green bounding boxes with name
- Unknown faces will show red bounding boxes
- Confidence score is displayed below each name

## How It Works

### Face Detection
The system uses OpenCV's Haar Cascade classifier for face detection:
- Converts image to grayscale
- Uses pre-trained cascade classifier
- Creates a bounding box around detected faces

### Face Recognition
The system uses OpenCV's LBPH (Local Binary Patterns Histograms) recognizer:
- Extracts local binary patterns from face images
- Creates histograms for each face
- Compares histograms using chi-square distance
- Lower distance = better match

### Confidence Calculation
- LBPH returns a distance value (lower is better)
- Confidence = (100 - distance)%
- Distance threshold can be adjusted in recognize.py

## Configuration

### Confidence Threshold
In `recognize.py`, modify the confidence_threshold:

```
python
CONFIDENCE_THRESHOLD = 100  # Lower = stricter, Higher = more lenient
```

### Attendance File
Attendance is saved to `attendance.csv` with:
- Name
- Date
- Timestamp
- Confidence score

## Troubleshooting

### Webcam not detected
- Check if webcam is connected
- Try changing camera index: `camera_index=1` in recognize.py

### No faces detected
- Ensure good lighting
- Face should be clearly visible
- Try different angle
- Make sure you're facing the camera directly

### Low recognition accuracy
- Capture more training images (10-20 recommended)
- Ensure images are clear and well-lit
- Capture images from different angles
- Adjust confidence_threshold in recognize.py

### Training fails with "No face detected"
- Ensure the dataset folder has proper structure:
  
```
  dataset/
      person_name/
          image1.jpg
          image2.jpg
  
```
- Make sure faces in images are clearly visible

## License

MIT License

## Author

Created for educational purposes.
