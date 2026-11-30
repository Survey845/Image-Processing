import cv2
import numpy as np
 
img = cv2.imread(input("Image path: "), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit("Image not found")
k = int(input("Filter size (odd, >= 3): "))
sigma = float(input("Sigma for Gaussian: "))
borders = {"zero": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE,
           "reflect": cv2.BORDER_REFLECT, "wrap": cv2.BORDER_WRAP}
border = borders[input(f"Padding {list(borders)}: ").strip().lower()]
r = k // 2
y, x = np.mgrid[-r:r + 1, -r:r + 1]
 
def smooth(kernel):
    padded = cv2.copyMakeBorder(img, r, r, r, r, border, value=0)
    return cv2.filter2D(padded, -1, kernel / kernel.sum())[r:-r, r:-r]
 
kernels = {
    # Case 1: Averaging filter
    "Average": np.ones((k, k)),
    # Case 2: Weighted filter h(x,y) = max(|x|,|y|)
    "Weighted": np.maximum(np.abs(x), np.abs(y)).astype(float),
    # Case 3: Gaussian filter
    "Gaussian": np.exp(-(x**2 + y**2) / (2 * sigma**2)),
}
 
for name, kernel in kernels.items():
    cv2.imwrite(f"a6_{name}.png", smooth(kernel))
 