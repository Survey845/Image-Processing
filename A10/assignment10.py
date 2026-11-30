import cv2
import numpy as np
 
img = cv2.imread(input("Image path: "), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit("Image not found")
s_init = int(input("Initial window size (odd): "))
s_max = int(input("Maximum window size Smax (odd): "))
density = float(input("Salt and pepper noise density (0-1): "))
 
# Case 1: Adaptive median filter vs median filter
r = np.random.default_rng().random(img.shape)
noisy = img.copy()
noisy[r < density / 2] = 0
noisy[(r >= density / 2) & (r < density)] = 255
 
def adaptive_median(g):
    out = g.copy()
    pending = np.ones(g.shape, bool)
    for s in range(s_init, s_max + 1, 2):
        padded = np.pad(g, s // 2, mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (s, s))
        ys, xs = np.nonzero(pending)
        w = windows[ys, xs].reshape(len(ys), s * s)
        lo, med, hi = w.min(1), np.median(w, axis=1).astype(np.uint8), w.max(1)
        valid = (lo < med) & (med < hi)
        z = g[ys, xs]
        out[ys[valid], xs[valid]] = np.where((lo < z) & (z < hi), z, med)[valid]
        pending[ys[valid], xs[valid]] = False
        if s + 2 > s_max:
            out[ys[~valid], xs[~valid]] = med[~valid]
    return out
 
median = cv2.medianBlur(noisy, s_init)
adaptive = adaptive_median(noisy)
for name, out in [("Noisy", noisy), ("Median", median), ("Adaptive Median", adaptive)]:
    print(f"{name}: PSNR={cv2.PSNR(img, out):.2f} dB")
    cv2.imwrite(f"a10_{name}.png", out)
 
# Case 2: Otsu's global thresholding
p = np.bincount(img.ravel(), minlength=256) / img.size
omega = p.cumsum()
mu = (p * np.arange(256)).cumsum()
den = omega * (1 - omega)
between = np.divide((mu[-1] * omega - mu) ** 2, den, out=np.zeros(256), where=den > 1e-12)
t = int(between.argmax())
print("Otsu threshold:", t)
 
cv2.imwrite("a10_Otsu.png", np.where(img > t, 255, 0).astype(np.uint8))
 