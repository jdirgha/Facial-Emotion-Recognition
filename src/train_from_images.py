import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_emotion_model
from utils import plot_training_history, EMOTION_LABELS

def load_images_from_folder(base_path):
    """
    Load images from folder structure.
    Expected structure: base_path/emotion_name/*.jpg
    
    Args:
        base_path: Path to train or test folder
    
    Returns:
        X: Array of images
        y: Array of labels
    """
    X = []
    y = []
    
    # Map folder names to label indices
    emotion_map = {
        'angry': 0,
        'disgust': 1,
        'fear': 2,
        'happy': 3,
        'sad': 4,
        'surprise': 5,
        'neutral': 6
    }
    
    print(f"Loading images from {base_path}...")
    
    for emotion_name, label in emotion_map.items():
        emotion_path = os.path.join(base_path, emotion_name)
        
        if not os.path.exists(emotion_path):
            print(f"Warning: {emotion_path} not found, skipping...")
            continue
        
        image_files = [f for f in os.listdir(emotion_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        print(f"  {emotion_name}: {len(image_files)} images")
        
        for image_file in image_files:
            image_path = os.path.join(emotion_path, image_file)
            
            try:
                # Load image in grayscale
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if image is None:
                    continue
                
                # Resize to 48x48 if needed
                if image.shape != (48, 48):
                    image = cv2.resize(image, (48, 48))
                
                X.append(image)
                y.append(label)
            
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
                continue
    
    X = np.array(X, dtype='float32')
    y = np.array(y, dtype='int32')
    
    # Normalize pixel values
    X = X / 255.0
    
    # Add channel dimension
    X = np.expand_dims(X, axis=-1)
    
    # One-hot encode labels
    y = to_categorical(y, num_classes=7)
    
    return X, y

def train_model_from_images(train_path='data/train',
                            test_path='data/test',
                            model_save_path='saved_models/emotion_model.h5',
                            epochs=50,
                            batch_size=64):
    """
    Train the emotion recognition model from image folders.
    
    Args:
        train_path: Path to training images folder
        test_path: Path to test images folder
        model_save_path: Path to save trained model
        epochs: Number of training epochs
        batch_size: Training batch size
    """
    # Load training data
    X_train, y_train = load_images_from_folder(train_path)
    print(f"\nTotal training samples: {len(X_train)}")
    
    # Load test data (use as validation)
    X_val, y_val = load_images_from_folder(test_path)
    print(f"Total validation samples: {len(X_val)}")
    
    # Build model
    print("\nBuilding model...")
    model = build_emotion_model(input_shape=(48, 48, 1), num_classes=7)
    model.summary()
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    
    # Setup callbacks
    checkpoint = ModelCheckpoint(
        model_save_path,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    callbacks = [checkpoint, early_stop, reduce_lr]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=batch_size),
        validation_data=(X_val, y_val),
        epochs=epochs,
        steps_per_epoch=len(X_train) // batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save training history plot
    plot_training_history(history, save_path='training_history.png')
    
    print(f"\nTraining complete. Best model saved to {model_save_path}")
    
    return history

if __name__ == '__main__':
    # Ensure save directory exists
    os.makedirs('saved_models', exist_ok=True)
    
    # Check if dataset exists
    if not os.path.exists('data/train'):
        print("Error: data/train folder not found!")
        print("Please extract the FER-2013 dataset to the data/ directory.")
        exit(1)
    
    # Train the model
    history = train_model_from_images(
        train_path='data/train',
        test_path='data/test',
        model_save_path='saved_models/emotion_model.h5',
        epochs=50,
        batch_size=64
    )

