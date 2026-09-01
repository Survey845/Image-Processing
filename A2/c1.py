import numpy as np
from PIL import Image

def rgb_to_grayscale_mean(input_path, output_path="mean_grayscale.png"):
    img = Image.open(input_path).convert("RGB")
    rgb_array = np.array(img, dtype = np.float32)

    gray_arr = np.mean(rgb_array, axis=2).astype(np.uint8)

    gray_img = Image.fromarray(gray_arr)
    gray_img.save(output_path)
    print(f"Mean grayscale image saved to {output_path}")
    return gray_img

if __name__ == "__main__":
    rgb_to_grayscale_mean("image_path.jpg")
