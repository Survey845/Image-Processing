import numpy as np
from PIL import Image

def pad_image(input_path, border_width, fill_color, output_path = "padded_image.png"):
    img = Image.open(input_path).convert("L")
    gray_arr = np.array(img, dtype = np.uint8)

    # padded_arr = np.pad(
    #     gray_arr,
    #     pad_width = width,
    #     mode="constant",
    #     constant_values = color,
    #     )
    height, width = gray_arr.shape
    new_height = height + 2 * border_width
    new_width = width + 2 * border_width
    padded_arr = np.full((new_height, new_width), fill_value=fill_color, dtype=np.uint8)
    padded_arr[border_width : border_width + height, border_width : border_width + width] = gray_arr

    padded_img = Image.fromarray(padded_arr)
    padded_img.save(output_path)
    print(f"Padded image is saved to {output_path}")
    return padded_img

if __name__ == "__main__":
    try:
        image_path = "image.jpg"
        width = int(input("Enter the width of the border in pixels: "))
        color = int(input("Enter the color of the border lying between 0 (Black) and 255 (White): "))
        color = max(0, min(255, color))
        pad_image(image_path, width, color)
    except ValueError:
        print(f"Please enter valid integer values for width and color of border")



