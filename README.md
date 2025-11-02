# Facial Emotion Recognition

A deep learning project for real-time facial emotion recognition using Convolutional Neural Networks (CNN) and OpenCV. The model classifies facial expressions into seven emotion categories trained on the FER-2013 dataset.

## Overview

This system detects and classifies facial emotions in real-time using a webcam feed. The CNN model processes 48x48 grayscale images and identifies one of seven emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, or Neutral.

## Dataset

The project uses the FER-2013 (Facial Expression Recognition 2013) dataset from Kaggle:
- Dataset: [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Images: 35,887 grayscale images (48x48 pixels)
- Classes: 7 emotion categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- Format: Image folders organized by emotion

## Project Structure

```
facial-emotion-recognition/
├── README.md
├── requirements.txt
├── STATUS.md                    # Quick reference guide
├── data/
│   ├── train/                   # Training images (download separately)
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── surprise/
│   │   └── neutral/
│   └── test/                    # Test images (same structure)
├── saved_models/
│   └── emotion_model.h5         # Trained model (generated after training)
├── src/
│   ├── model.py                 # CNN architecture
│   ├── train_from_images.py     # Training script for image folders
│   ├── evaluate.py              # Evaluation script
│   ├── realtime.py              # Real-time webcam detection
│   ├── test_single_image.py     # Test on single images
│   ├── utils.py                 # Helper functions
│   └── haarcascade_frontalface_default.xml  # Face detection cascade
└── demo/
    └── sample_test_images/      # Optional test images
```

## Requirements

- Python 3.8+
- TensorFlow 2.11+
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Installation

1. Clone or download this repository:
```bash
cd facial-emotion-recognition
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download the FER-2013 dataset:
   - Visit https://www.kaggle.com/datasets/msambare/fer2013
   - Download the dataset (image format)
   - Extract to the `data/` directory (should create `train/` and `test/` folders)

## Usage

### Training the Model

Train the CNN model on the FER-2013 dataset:

```bash
cd src
python train_from_images.py
```

Training parameters:
- Epochs: 50 (with early stopping)
- Batch size: 64
- Optimizer: Adam (learning rate: 0.0001)
- Loss function: Categorical crossentropy

The trained model will be saved to `saved_models/emotion_model.h5`. Training typically takes 1-3 hours depending on your hardware. Expected validation accuracy is around 65-70%.

### Evaluating the Model

Evaluate the trained model and generate performance metrics:

```bash
cd src
python evaluate.py
```

This will output:
- Overall validation accuracy
- Classification report (precision, recall, F1-score per class)
- Confusion matrix (saved as `confusion_matrix.png`)

### Real-Time Emotion Detection

Run real-time emotion detection using your webcam:

```bash
cd src
python realtime.py
```

Controls:
- Press `q` to quit the application

The system will:
1. Detect faces in the video stream using Haar Cascade
2. Extract and preprocess each face
3. Predict the emotion
4. Display the emotion label and confidence on the video frame

## Model Architecture

The CNN model consists of:
- 4 convolutional blocks (each with 2 Conv2D layers, BatchNorm, MaxPooling, Dropout)
- 2 fully connected layers with BatchNorm and Dropout
- Softmax output layer for 7 classes

Total parameters: ~8.5M

Key features:
- Batch normalization for stable training
- Dropout layers to prevent overfitting
- Learning rate reduction on plateau
- Class weighting for imbalanced data

## Performance

Expected results:
- Training accuracy: ~70-75%
- Validation accuracy: ~65-70%
- Real-time inference: ~30 FPS on modern hardware

The model performs best on well-lit frontal faces. Performance may vary with lighting conditions, face angles, and partial occlusions.

## Troubleshooting

**Issue**: "ModuleNotFoundError: No module named 'tensorflow'"
- Solution: Install dependencies using `pip install -r requirements.txt`

**Issue**: "data/train folder not found"
- Solution: Download and extract the FER-2013 dataset to the `data/` directory

**Issue**: Webcam not detected
- Solution: Ensure your webcam is connected and not being used by another application

**Issue**: Low accuracy during training
- Solution: Training for more epochs or adjusting hyperparameters may help, though 65-70% is typical for this dataset

**Issue**: Slow real-time performance
- Solution: Consider using a GPU or reducing the model complexity

## License

This project is for educational purposes. The FER-2013 dataset has its own license terms on Kaggle.

## References

- FER-2013 Dataset: Goodfellow, I. J., et al. "Challenges in representation learning: A report on three machine learning contests." Neural Networks (IJCNN), 2013
- Haar Cascade: Viola-Jones object detection framework

