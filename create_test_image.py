#!/usr/bin/env python3
"""
Simple script to create a test image with a basic face drawing for eye tracking demo
"""
import cv2
import numpy as np

# Create a blank image (white background)
height, width = 400, 400
image = np.ones((height, width, 3), dtype=np.uint8) * 255

# Draw a simple face
# Face outline (circle)
cv2.circle(image, (200, 200), 150, (200, 180, 140), -1)  # Light skin color

# Eyes
left_eye_center = (160, 170)
right_eye_center = (240, 170)

# Eye whites
cv2.circle(image, left_eye_center, 25, (255, 255, 255), -1)
cv2.circle(image, right_eye_center, 25, (255, 255, 255), -1)

# Iris
cv2.circle(image, left_eye_center, 15, (100, 50, 20), -1)
cv2.circle(image, right_eye_center, 15, (100, 50, 20), -1)

# Pupils
cv2.circle(image, left_eye_center, 8, (0, 0, 0), -1)
cv2.circle(image, right_eye_center, 8, (0, 0, 0), -1)

# Nose
cv2.line(image, (200, 190), (200, 220), (150, 120, 80), 3)

# Mouth
cv2.ellipse(image, (200, 250), (30, 15), 0, 0, 180, (150, 50, 50), 2)

# Save the test image
cv2.imwrite('test_face.png', image)
print("Test face image created as 'test_face.png'")