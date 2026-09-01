import numpy as np
from PIL import Image

def convert_to_binary_custom(image_path, threshold_value, output_path = "binary_custom_output.png"):
    img = Image.open(image_path).convert("L")
    gray_arr = np.array(img)

    threshold = max(0, min(255, threshold_value))
    binary_arr = (gray_arr>=threshold).astype(np.uint8) * 255

    binary_img = Image.fromarray(binary_arr)
    binary_img.save(output_path)
    print(f"Binary image saved to {output_path} using threshold: {threshold}")
    return binary_img

if __name__ == "__main__":
    image_file = "input_grayscale.jpg"

    try:
        user_thresh = float(input("Enter threshold value between 0 and 255: "))
        convert_to_binary_custom(image_file, user_thresh)
    except ValueError:
        print("Enter a valid numerical value")
