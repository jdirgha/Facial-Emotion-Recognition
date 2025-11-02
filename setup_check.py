#!/usr/bin/env python3
"""
Setup verification script for Facial Emotion Recognition project.
Run this to check if all dependencies and files are in place.
"""

import sys
import os

def check_dependencies():
    """Check if all required packages are installed."""
    print("Checking dependencies...")
    required_packages = [
        'tensorflow',
        'cv2',
        'numpy',
        'pandas',
        'sklearn',
        'matplotlib',
        'seaborn'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            elif package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - NOT FOUND")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\nAll dependencies installed!")
    return True

def check_files():
    """Check if all required files exist."""
    print("\nChecking project files...")
    
    required_files = [
        'requirements.txt',
        'README.md',
        'src/model.py',
        'src/train.py',
        'src/evaluate.py',
        'src/realtime.py',
        'src/utils.py',
        'src/haarcascade_frontalface_default.xml'
    ]
    
    missing = []
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} - NOT FOUND")
            missing.append(file_path)
    
    if missing:
        print(f"\nMissing files: {', '.join(missing)}")
        return False
    
    print("\nAll project files present!")
    return True

def check_dataset():
    """Check if dataset is available."""
    print("\nChecking dataset...")
    
    if os.path.exists('data/fer2013.csv'):
        file_size = os.path.getsize('data/fer2013.csv') / (1024 * 1024)
        print(f"  ✓ data/fer2013.csv ({file_size:.2f} MB)")
        return True
    else:
        print("  ✗ data/fer2013.csv - NOT FOUND")
        print("\nPlease download FER-2013 dataset:")
        print("  1. Visit https://www.kaggle.com/datasets/msambare/fer2013")
        print("  2. Download fer2013.csv")
        print("  3. Place it in the data/ directory")
        return False

def main():
    """Run all checks."""
    print("=" * 60)
    print("Facial Emotion Recognition - Setup Verification")
    print("=" * 60)
    
    deps_ok = check_dependencies()
    files_ok = check_files()
    dataset_ok = check_dataset()
    
    print("\n" + "=" * 60)
    if deps_ok and files_ok and dataset_ok:
        print("SUCCESS! All checks passed.")
        print("\nYou can now:")
        print("  1. Train the model: cd src && python train.py")
        print("  2. Evaluate model: cd src && python evaluate.py")
        print("  3. Run real-time detection: cd src && python realtime.py")
    else:
        print("INCOMPLETE! Please fix the issues above.")
        sys.exit(1)
    print("=" * 60)

if __name__ == '__main__':
    main()

