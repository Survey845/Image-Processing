import numpy as np
from PIL import Image

def convolve2d(image, kernel):
    k_h, k_w = kernel.shape
    pad_h = k_h//2
    pad_w = k_w//2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode = 'edge')
    output = np.zeros_like(image, dtype = np.float32)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            output[i,j] = np.sum(padded[i:i+k_h, j:j+k_w] * kernel)

    return output

image = Image.open('input_grayscale.jpg').convert('L')
img_arr = np.array(image, dtype=np.float32)
laplacian_kernel = np.array([[1,1,1], [1, -8, 1], [1,1,1]], dtype = np.float32)
laplacian = convolve2d(img_arr, laplacian_kernel)
sharpened = np.clip(img_arr - laplacian, 0, 255)
Image.fromarray(np.uint8(sharpened)).save('output_laplacian.jpg')
print('Laplacian sharpening completed')
