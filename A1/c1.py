import numpy as np
from PIL import Image

def convert_to_binary_mean(image_path, output_path="binary_mean_output.png"):
    img = Image.open(image_path).convert("L")
    gray_arr = np.array(img)

    threshold = np.mean(gray_arr)
    print(f"Calculated mean threshold: {threshold:.2f}")

    binary_arr = (gray_arr > threshold).astype(np.uint8) * 255
    binary_img = Image.fromarray(binary_arr)
    binary_img.save(output_path)
    print(f"Binary image saved to {output_path}")
    return binary_img

if __name__ == "__main__":
    convert_to_binary_mean("input_grayscale.jpg")

