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
img_arr = np.array(image, dtype = np.float32)

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype = np.float32)
sobel_y = np.array([[-1, -2, -1],[0, 0, 0], [1, 2, 1]], dtype = np.float32)

gx = convolve2d(img_arr, sobel_x)
gy = convolve2d(img_arr, sobel_y)

magnitude = np.clip(np.sqrt(gx**2 + gy**2), 0, 255)
sobel_sharpened = np.clip(img_arr+magnitude, 0, 255)

Image.fromarray(np.uint8(magnitude)).save('output_sobel_magnitude.jpg')
Image.fromarray(np.uint8(sobel_sharpened)).save('output_sobel_sharpened.jpg')

# --- Canny Edge Detector ---
# 1. Gaussian smoothing (5x5, sigma=3)
size, sigma = 5, 3.0
ax = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
xx, yy = np.meshgrid(ax, ax)
g_kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
g_kernel /= np.sum(g_kernel)
smoothed = convolve2d(img_arr, g_kernel)

# 2. Gradient magnitude and angle
Ix = convolve2d(smoothed, sobel_x)
Iy = convolve2d(smoothed, sobel_y)
mag = np.hypot(Ix, Iy)
if mag.max() > 0:
  mag = (mag / mag.max()) * 255
angle = np.arctan2(Iy, Ix) * (180 / np.pi)
angle[angle < 0] += 180

# 3. Non-maximum suppression
M, N = mag.shape
Z = np.zeros((M, N), dtype=np.float32)
for i in range(1, M - 1):
  for j in range(1, N - 1):
    q, r = 255, 255
    a = angle[i, j]
    if (0 <= a < 22.5) or (157.5 <= a <= 180):
      q, r = mag[i, j + 1], mag[i, j - 1]
    elif 22.5 <= a < 67.5:
      q, r = mag[i + 1, j - 1], mag[i - 1, j + 1]
    elif 67.5 <= a < 112.5:
      q, r = mag[i + 1, j], mag[i - 1, j]
    elif 112.5 <= a < 157.5:
      q, r = mag[i - 1, j - 1], mag[i + 1, j + 1]
    if (mag[i, j] >= q) and (mag[i, j] >= r):
      Z[i, j] = mag[i, j]

# 4. Double thresholding & Hysteresis
res = np.zeros((M, N), dtype=np.uint8)
strong, weak, low_th, high_th = 255, 75, 50, 150
res[Z >= high_th] = strong
res[(Z >= low_th) & (Z < high_th)] = weak

for i in range(1, M - 1):
  for j in range(1, N - 1):
    if res[i, j] == weak:
      if np.any(res[i - 1 : i + 2, j - 1 : j + 2] == strong):
        res[i, j] = strong
      else:
        res[i, j] = 0

Image.fromarray(res).save('output_canny.jpg')
print('Sobel and Canny edge processing complete.')


