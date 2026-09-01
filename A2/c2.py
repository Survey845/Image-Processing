import numpy as np
from PIL import Image

def rgb_to_grayscale_weighted(input_path, r, g, b,output_path="weighted_grayscale.png"):
    total_weight = r+g+b
    if not np.isclose(total_weight, 1.0):
        raise ValueError(
            print(f"The total weights provided for color channels must equal 1")
)

    img = Image.open(input_path).convert("RGB")
    rgb_array = np.array(img, dtype=np.float32)

    weights = np.array([r,g,b])
    gray_arr = np.dot(rgb_array, weights).clip(0,255).astype(np.uint8)

    gray_img = Image.fromarray(gray_arr)
    gray_img.save(output_path)
    print(f"Weighted grayscale image saved to {output_path}")
    return gray_img

if __name__ == "__main__":
    try:
        print("Enter channel weightages (Must sum to 1.0): ")
        r = float(input("Enter weightage for red channel: "))
        g = float(input("Enter weightage for green channel: "))
        b = float(input("Enter weightage for blue channel: "))
        rgb_to_grayscale_weighted("image_path.jpg", r,g,b)
    except ValueError as e:
        print(f"Error: {e}")
