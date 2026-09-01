import numpy as np
from PIL import Image

def log_transform(image_array, c=None):
    """
    Applies logarithmic transformation to enhance an image using NumPy.
    
    Formula: s = c * log(1 + r)
    where:
      r = input pixel value
      s = output pixel value
      c = scaling constant: 255 / log(1 + max(r))
    
    Works for both grayscale (2D) and color (3D) images.
    """
    # Convert image to float to prevent overflow during calculations
    img_float = image_array.astype(np.float64)
    
    max_val = np.max(img_float)
    if max_val == 0:
        return image_array.copy()
    
    # If scaling constant c is not provided, dynamically compute it to span [0, 255]
    if c is None:
        c = 255.0 / np.log1p(max_val)  # np.log1p(x) computes ln(1 + x)
    
    # Apply the logarithmic transformation
    log_transformed = c * np.log1p(img_float)
    
    # Clip values to valid range [0, 255] and convert back to uint8
    output_array = np.clip(log_transformed, 0, 255).astype(np.uint8)
    
    return output_array

def enhance_image(input_path, output_path="log_enhanced_image.png"):
    # Load image and convert to numpy array
    img = Image.open(input_path)
    img_arr = np.array(img)
    
    # Apply log transformation
    enhanced_arr = log_transform(img_arr)
    
    # Save the output image
    enhanced_img = Image.fromarray(enhanced_arr)
    enhanced_img.save(output_path)
    print(f"Log enhanced image saved to: {output_path}")
    return enhanced_img

if __name__ == "__main__":
    image_path = "image.jpg"
    try:
        enhance_image(image_path)
    except FileNotFoundError:
        print(f"Error: '{image_path}' not found. Please provide a valid image path.")
