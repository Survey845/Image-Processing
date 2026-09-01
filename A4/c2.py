import numpy as np
from PIL import Image

def power_law(input_image, gamma, c=1.0, output_image="gamma_transform.png"):
    """
    Applies Power-Law (Gamma) Transformation to an image using NumPy.
    
    Formula: s = c * (r ^ gamma)
    Normalized for 8-bit images:
      s = 255 * c * (r / 255) ^ gamma
    """
    img = Image.open(input_image).convert("L")
    gray_arr = np.array(img, dtype=np.float64)
    norm_arr = gray_arr / 255.0
    transformed_norm = c * np.power(norm_arr, gamma)
    output_arr = np.clip(transformed_norm * 255.0, 0, 255).astype(np.uint8)
    output_img = Image.fromarray(output_arr)
    output_img.save(output_image)
    print(f"Gamma transformed image saved to: {output_image}")
    return output_img


if __name__ == "__main__":
    image_path = "image.jpg"
    try:
        gamma_value = float(input("Enter gamma value (e.g. 0.5, 1.5, 2.2): "))
        if gamma_value < 0:
            print("Gamma value must be non-negative.")
        else:
            power_law(image_path, gamma=gamma_value, c=1.0)
    except ValueError:
        print("Please enter a valid numeric value for gamma.")
    except FileNotFoundError:
        print(f"Error: '{image_path}' not found. Please provide a valid image path.")
