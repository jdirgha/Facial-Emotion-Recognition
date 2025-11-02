import os
import numpy as np
from tensorflow.keras.models import load_model
from train import load_fer2013
from utils import plot_confusion_matrix, print_classification_metrics

def evaluate_model(model_path='saved_models/emotion_model.h5',
                   csv_path='data/fer2013.csv'):
    """
    Evaluate trained model on validation set.
    
    Args:
        model_path: Path to trained model file
        csv_path: Path to FER-2013 CSV file
    """
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Load model
    print("Loading model...")
    model = load_model(model_path)
    
    # Load validation data
    print("Loading validation data...")
    _, X_val, _, y_val = load_fer2013(csv_path)
    
    # Get predictions
    print("\nEvaluating model...")
    y_pred_probs = model.predict(X_val, batch_size=64, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_val, axis=1)
    
    # Calculate accuracy
    accuracy = np.mean(y_pred == y_true)
    print(f"\nValidation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Print detailed metrics
    print_classification_metrics(y_true, y_pred)
    
    # Generate confusion matrix
    plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png')
    
    print("\nEvaluation complete.")
    print("Confusion matrix saved to confusion_matrix.png")

if __name__ == '__main__':
    # Check if dataset exists
    if not os.path.exists('data/fer2013.csv'):
        print("Error: data/fer2013.csv not found!")
        print("Please download FER-2013 dataset and place it in the data/ directory.")
        exit(1)
    
    # Evaluate the model
    evaluate_model(
        model_path='saved_models/emotion_model.h5',
        csv_path='data/fer2013.csv'
    )

