import cv2
import numpy as np
import sys
import os

# -------------------------------
# Gamma Correction Function
# -------------------------------
def gamma_correction(img, gamma=0.5, c=1.0):
    return np.array(255 * (c * (img / 255.0) ** gamma), dtype='uint8')

# -------------------------------
# Enhancement Pipeline
# (Gamma + Histogram Equalization)
# -------------------------------
def enhance_image(input_path, output_path):
    # Load image (grayscale for simplicity)
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Error: Cannot read file {input_path}")
        return

    # Step 1: Gamma Correction (brighten dark regions)
    gamma_img = gamma_correction(img, gamma=0.5)

    # Step 2: Histogram Equalization (improve global contrast)
    enhanced_img = cv2.equalizeHist(gamma_img)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save enhanced image
    cv2.imwrite(output_path, enhanced_img)
    print(f"Enhanced image saved at: {output_path}")

# -------------------------------
# Main (Command-line interface)
# -------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python enhance.py <input_image> <output_image>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    enhance_image(input_path, output_path)
