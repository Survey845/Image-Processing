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
img = Image.open('input_grayscale.jpg').convert('L')
img_arr = np.array(img, dtype=np.float32)

# Gaussian Filter (5x5, sigma=3)
size = 5
sigma = 3.0
ax = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
xx, yy = np.meshgrid(ax, ax)
kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
gaussian_kernel = kernel / np.sum(kernel)

# Unsharp Masking Process
blurred = convolve2d(img_arr, gaussian_kernel)
mask = img_arr - blurred
sharpened = np.clip(img_arr + mask, 0, 255)

# Save result
Image.fromarray(np.uint8(sharpened)).save('output_unsharp_mask.jpg')
print('Unsharp masking complete.')
