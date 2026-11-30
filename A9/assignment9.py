import cv2
import numpy as np
 
img = cv2.imread(input("Image path: "), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit("Image not found")
k = int(input("Window size (3 or 5): "))
rng = np.random.default_rng()
 
def clip(a):
    return np.clip(a, 0, 255).astype(np.uint8)
 
# Case 1: Local binary pattern
padded = np.pad(img, 1, mode="edge")
offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
h, w = img.shape
lbp = sum((padded[i:i + h, j:j + w] >= img).astype(np.uint8) << (7 - n)
          for n, (i, j) in enumerate(offsets))
 
# Case 2: Gaussian and Speckle noise
noisy = {"Gaussian Noise": clip(img + rng.normal(0, 20, img.shape)),
         "Speckle Noise": clip(img * (1 + rng.normal(0, 0.2, img.shape)))}
 
def wiener(g):
    g = g.astype(np.float64)
    mu = cv2.blur(g, (k, k))
    var = np.maximum(cv2.blur(g * g, (k, k)) - mu * mu, 0)
    noise = var.mean()
    return clip(mu + np.maximum(var - noise, 0) / np.maximum(np.maximum(var, noise), 1e-8) * (g - mu))
 
filters = {
    # Case 3a: Wiener filter
    "Wiener": wiener,
    # Case 3b: Median filter
    "Median": lambda g: cv2.medianBlur(g, k),
    # Case 3c: Gaussian filter
    "Gaussian": lambda g: cv2.GaussianBlur(g, (k, k), 1),
    # Case 3d: Bilateral filter
    "Bilateral": lambda g: cv2.bilateralFilter(g, k, 50, 50),
}
 
cv2.imwrite("a9_lbp.png", lbp)
for noise_name, g in noisy.items():
    print(f"{noise_name}: PSNR={cv2.PSNR(img, g):.2f} dB")
    cv2.imwrite(f"a9_{noise_name}.png", g)
    for name, apply in filters.items():
        out = apply(g)
        print(f"  {name}: PSNR={cv2.PSNR(img, out):.2f} dB")
        cv2.imwrite(f"a9_{noise_name}_{name}.png", out)
 