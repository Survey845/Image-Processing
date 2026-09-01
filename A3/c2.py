import numpy as np
from PIL import Image

def image_compliment(input_path, output_path = "compliment_image.png"):
    img = Image.open(input_path).convert("L")
    gray_arr = np.array(img, dtype = np.uint8)

    comp_arr = 255-gray_arr

    comp_img = Image.fromarray(comp_arr)
    comp_img.save(output_path)
    print(f"Compliment image is saved to {output_path}")
    return comp_img


if __name__ == "__main__":
    image_compliment("image.jpg")
