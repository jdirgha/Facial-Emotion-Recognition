import os
import cv2
import numpy as np
import argparse
from tensorflow.keras.models import load_model
from utils import EMOTION_LABELS, preprocess_image

def predict_emotion(image_path, model_path='saved_models/emotion_model.h5'):
    """
    Predict emotion from a single image file.
    
    Args:
        image_path: Path to input image
        model_path: Path to trained model
    """
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    # Load model
    print("Loading model...")
    model = load_model(model_path)
    
    # Load and preprocess image
    print(f"Processing image: {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        print("Error: Could not read image")
        return
    
    # Preprocess
    processed = preprocess_image(image, target_size=(48, 48))
    
    # Predict
    predictions = model.predict(processed, verbose=0)
    emotion_idx = np.argmax(predictions[0])
    emotion_label = EMOTION_LABELS[emotion_idx]
    confidence = predictions[0][emotion_idx]
    
    # Display results
    print("\nPrediction Results:")
    print("=" * 40)
    print(f"Emotion: {emotion_label}")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print("\nAll probabilities:")
    for i, label in enumerate(EMOTION_LABELS):
        prob = predictions[0][i]
        bar = "█" * int(prob * 30)
        print(f"  {label:10s} {prob:.4f} {bar}")
    
    # Show image with prediction
    display_img = cv2.imread(image_path)
    if display_img is not None:
        # Add text
        text = f"{emotion_label}: {confidence:.2f}"
        cv2.putText(display_img, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display
        cv2.imshow('Emotion Prediction', display_img)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict emotion from a single image')
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model', type=str, default='saved_models/emotion_model.h5',
                       help='Path to trained model (default: saved_models/emotion_model.h5)')
    
    args = parser.parse_args()
    
    predict_emotion(args.image_path, args.model)

