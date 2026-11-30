import cv2
import numpy as np
 
def read(prompt):
    img = cv2.imread(input(prompt), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("Image not found")
    return img
 
def cdf(img):
    return np.bincount(img.ravel(), minlength=256).cumsum() / img.size
 
img = read("Input image path: ")
ref = read("Reference image path: ")
 
# Case 1: Histogram equalization
equalized = np.round(255 * cdf(img)).astype(np.uint8)[img]
 
# Case 2: Histogram matching
ref_levels = np.round(255 * cdf(ref))
mapping = np.abs(ref_levels[None, :] - np.round(255 * cdf(img))[:, None]).argmin(1)
matched = mapping.astype(np.uint8)[img]
 
cv2.imwrite("a5_equalized.png", equalized)
cv2.imwrite("a5_matched.png", matched)
 