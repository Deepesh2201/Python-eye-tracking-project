#!/usr/bin/env python3
"""
Simple test script for eye tracking project
This script tests the eye tracking functionality using webcam
"""

import cv2
import numpy as np
import sys
import os

# Add current directory to path to import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import EyeTrackingLib as tracker

def test_webcam_eyetracking():
    """Test eye tracking with webcam"""
    print("Testing Eye Tracking with Webcam")
    print("Press 'q' to quit, 's' to skip eye debug windows")
    
    # Load cascade classifiers
    try:
        face_cascade = cv2.CascadeClassifier('Image_Lib/Face_Data/haarcascade_frontalface_default.xml')
        eye_cascade = cv2.CascadeClassifier('Image_Lib/Face_Data/haarcascade_eye.xml')
        
        if face_cascade.empty() or eye_cascade.empty():
            print("Error: Could not load cascade classifiers")
            return False
            
    except Exception as e:
        print(f"Error loading cascade classifiers: {e}")
        return False
    
    # Initialize camera
    try:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("Error: Could not open camera")
            return False
            
    except Exception as e:
        print(f"Error opening camera: {e}")
        return False
    
    tracker.showImage = False  # Disable debug windows initially
    
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
            
        # Resize frame for better performance
        height, width = frame.shape[:2]
        if width > 640:
            scale = 640 / width
            new_width = 640
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 3)
        
        if len(faces) > 0:
            # Get the largest face
            face_box = max(faces, key=lambda item: item[2] * item[3])
            x, y, w, h = face_box
            
            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            
            # Define eye regions
            roi_x1 = int(x + w * 0.14)  # Left eye region
            roi_y = int(y + h * 0.25)
            roi_w = int(w * 0.3)
            roi_h = int(h * 0.27)
            
            roi_x2 = x + w - roi_w - int(w * 0.13)  # Right eye region
            
            # Draw eye region rectangles
            cv2.rectangle(frame, (roi_x1, roi_y), (roi_x1 + roi_w, roi_y + roi_h), (255, 0, 0), 2)
            cv2.rectangle(frame, (roi_x2, roi_y), (roi_x2 + roi_w, roi_y + roi_h), (255, 255, 0), 2)
            
            try:
                # Find eye centers
                left_eye_roi = gray[roi_y:roi_y + roi_h, roi_x1:roi_x1 + roi_w]
                right_eye_roi = gray[roi_y:roi_y + roi_h, roi_x2:roi_x2 + roi_w]
                
                if left_eye_roi.size > 0:
                    row1, col1 = tracker.find_eye_center(left_eye_roi)
                    cv2.circle(frame, (roi_x1 + int(col1), roi_y + int(row1)), 3, (0, 255, 0), -1)
                
                if right_eye_roi.size > 0:
                    row2, col2 = tracker.find_eye_center(right_eye_roi)
                    cv2.circle(frame, (roi_x2 + int(col2), roi_y + int(row2)), 3, (0, 0, 255), -1)
                    
            except Exception as e:
                print(f"Error in eye tracking: {e}")
        else:
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Eye Tracking Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            tracker.showImage = not tracker.showImage
            print(f"Debug windows: {'ON' if tracker.showImage else 'OFF'}")
    
    camera.release()
    cv2.destroyAllWindows()
    print("Eye tracking test completed")
    return True

def test_basic_functionality():
    """Test basic functionality without camera"""
    print("Testing basic functionality...")
    
    # Create a simple test image
    test_image = np.zeros((100, 100), dtype=np.uint8)
    # Add a simple pattern
    cv2.circle(test_image, (50, 50), 20, 255, -1)
    cv2.circle(test_image, (50, 50), 10, 0, -1)
    
    print("Created test image:", test_image.shape)
    
    try:
        tracker.showImage = False
        row, col = tracker.find_eye_center(test_image)
        print(f"Eye center found at: ({row:.2f}, {col:.2f})")
        return True
    except Exception as e:
        print(f"Error in basic functionality test: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("EYE TRACKING PROJECT TEST")
    print("=" * 50)
    
    # Test basic functionality first
    if test_basic_functionality():
        print("✓ Basic functionality test passed")
        
        # Ask user if they want to test webcam
        try:
            response = input("\nDo you want to test with webcam? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                test_webcam_eyetracking()
            else:
                print("Skipping webcam test")
        except KeyboardInterrupt:
            print("\nTest interrupted by user")
    else:
        print("✗ Basic functionality test failed")
        sys.exit(1)