import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Emotion labels corresponding to class indices
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

def preprocess_image(image, target_size=(48, 48)):
    """
    Preprocess a single image for model prediction.
    
    Args:
        image: Input image (grayscale)
        target_size: Target dimensions (width, height)
    
    Returns:
        Preprocessed image ready for model input
    """
    if image.shape[:2] != target_size:
        import cv2
        image = cv2.resize(image, target_size)
    
    # Normalize pixel values to [0, 1]
    image = image.astype('float32') / 255.0
    
    # Add channel dimension if needed
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=-1)
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image

def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training and validation accuracy/loss curves.
    
    Args:
        history: Keras training history object
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """
    Generate and save confusion matrix visualization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTION_LABELS, 
                yticklabels=EMOTION_LABELS)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()

def print_classification_metrics(y_true, y_pred):
    """
    Print detailed classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    """
    print("\nClassification Report:")
    print("=" * 60)
    report = classification_report(y_true, y_pred, 
                                   target_names=EMOTION_LABELS, 
                                   digits=4)
    print(report)

def get_class_weights(y_train):
    """
    Calculate class weights for imbalanced dataset.
    
    Args:
        y_train: Training labels (one-hot encoded or integers)
    
    Returns:
        Dictionary of class weights
    """
    from sklearn.utils import class_weight
    
    # Convert one-hot to integers if needed
    if len(y_train.shape) > 1:
        y_train = np.argmax(y_train, axis=1)
    
    classes = np.unique(y_train)
    weights = class_weight.compute_class_weight('balanced', 
                                                classes=classes, 
                                                y=y_train)
    
    return dict(enumerate(weights))

