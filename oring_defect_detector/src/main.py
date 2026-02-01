import cv2
import os
import sys
import numpy as np
import math

# Define Project Root dynamically
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

def classify_oring(filtered_contour_count, circularity):
    """
    Classifies the O-ring based on contour count and circularity.
    
    Args:
        filtered_contour_count (int): Number of contours after noise filtering.
        circularity (float): Circularity metric of the largest contour.
        
    Returns:
        str: The classification result ('Good', 'Break', 'Notch', or 'Unknown').
    """
    if filtered_contour_count == 1:
        return "Break"
    elif filtered_contour_count > 1:
        # Check circularity
        if circularity > 0.885:
            return "Good"
        else:
            return "Notch"
    else:
        return "Unknown"

def process_image(image_path, return_data=False, input_image=None):
    """
    Loads an image, prints specs, converts to grayscale, applies Otsu thresholding,
    detects contours, filters noise, calculates circularity, and classifies the O-ring.

    Args:
        image_path (str): The path to the input image.
        return_data (bool): If True, returns a dictionary of results instead of printing.
        input_image (numpy.ndarray): Optional input image directly (for Streamlit).
    """
    if input_image is not None:
        image = input_image
    else:
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"Error: File not found at {image_path}")
            return None if return_data else None

        # 1. Load image
        image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Failed to load image from {image_path}. It might not be a valid image file.")
        return None if return_data else None

    # 2. Print image specifications (only if not returning data)
    height, width, channels = image.shape
    dtype = image.dtype
    
    if not return_data:
        print("-" * 30)
        print(f"Image Specifications for: {os.path.basename(image_path) if image_path else 'Uploaded Image'}")
        print("-" * 30)
        print(f"Dimensions (Height x Width): {height} x {width}")
        print(f"Channels: {channels}")
        print(f"Data Type: {dtype}")
    
    # 3. Convert to Grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian Blur to reduce noise and smooth edges
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # 4. Otsu's Thresholding
    ret, binary_image = cv2.threshold(blurred_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Save Binary Image (only if running as script)
    if not return_data and image_path:
        output_dir = os.path.join(PROJECT_ROOT, 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        filename = os.path.basename(image_path)
        binary_filename = f"binary_{filename}"
        binary_output_path = os.path.join(output_dir, binary_filename)
        
        cv2.imwrite(binary_output_path, binary_image)
        # print(f"Binary image saved to: {binary_output_path}") # Optional: keep concise

    # 5. Contour Detection
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if not return_data:
        print("-" * 30)
        print(f"Contour Analysis:")
    
    # Filter noise contours (Area < 100)
    min_area_threshold = 100
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area_threshold]
    filtered_contour_count = len(filtered_contours)
    
    if not return_data:
        print(f"Filtered Contour Count (Area >= {min_area_threshold}): {filtered_contour_count}")
    
    largest_contour = None
    circularity = 0.0
    classification = "Unknown"

    if filtered_contour_count > 0:
        # 6. Analyze Largest Contour
        largest_contour = max(filtered_contours, key=cv2.contourArea)
        
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        # Calculate Circularity
        if perimeter > 0:
            circularity = (4 * math.pi * area) / (perimeter ** 2)
        else:
            circularity = 0.0
            
        if not return_data:
            print(f"Largest Contour Circularity: {circularity:.4f}")
        
        # 7. Classification
        classification = classify_oring(filtered_contour_count, circularity)
        if not return_data:
            print(f"Final Classification: {classification}")
        
    else:
        if not return_data:
            print("No valid contours found after filtering.")
            print("Final Classification: Unknown")
        
    if not return_data:
        print("-" * 30)
        print("\n")
    else:
        return {
            "original_image": image,
            "binary_image": binary_image,
            "filtered_contour_count": filtered_contour_count,
            "circularity": circularity,
            "classification": classification,
            "largest_contour": largest_contour
        }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/main.py <path_to_image>")
    else:
        # Process all provided image paths
        for img_path in sys.argv[1:]:
            process_image(img_path)
