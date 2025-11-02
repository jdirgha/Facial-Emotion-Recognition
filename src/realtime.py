import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import EMOTION_LABELS

def detect_emotion_realtime(model_path='saved_models/emotion_model.h5',
                            cascade_path='src/haarcascade_frontalface_default.xml'):
    """
    Real-time emotion detection using webcam.
    
    Args:
        model_path: Path to trained emotion model
        cascade_path: Path to Haar Cascade XML file for face detection
    """
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Check if cascade file exists
    if not os.path.exists(cascade_path):
        print(f"Error: Haar Cascade file not found at {cascade_path}")
        return
    
    # Load model
    print("Loading emotion recognition model...")
    model = load_model(model_path)
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Initialize webcam
    print("Starting webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access webcam")
        return
    
    print("\nWebcam active. Press 'q' to quit.")
    
    while True:
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48)
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            
            # Preprocess for model
            face_resized = cv2.resize(face_roi, (48, 48))
            face_normalized = face_resized.astype('float32') / 255.0
            face_input = np.expand_dims(face_normalized, axis=0)
            face_input = np.expand_dims(face_input, axis=-1)
            
            # Predict emotion
            predictions = model.predict(face_input, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            emotion_label = EMOTION_LABELS[emotion_idx]
            confidence = predictions[0][emotion_idx]
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Display emotion label and confidence
            label_text = f"{emotion_label}: {confidence:.2f}"
            cv2.putText(frame, label_text, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Emotion Detection', frame)
        
        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nWebcam closed.")

if __name__ == '__main__':
    detect_emotion_realtime(
        model_path='saved_models/emotion_model.h5',
        cascade_path='src/haarcascade_frontalface_default.xml'
    )

