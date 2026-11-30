import cv2
import numpy as np
 
img = cv2.imread(input("Image path: "), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit("Image not found")
shape = img.shape
rng = np.random.default_rng()
 
def U():
    return rng.random(shape)
 
def histogram(noise, lo, hi):
    h = np.histogram(noise, bins=256, range=(lo, hi))[0]
    canvas = np.full((300, 512), 255, np.uint8)
    for i, v in enumerate((280 * h / h.max()).astype(int)):
        cv2.rectangle(canvas, (2 * i, 299), (2 * i + 1, 299 - int(v)), 0, -1)
    return canvas
 
a, b = -40, 40
mean, std = 0, 25
rate, k = 0.1, 3
ra, rb = 0, 900
 
noises = {
    # Case 1: Uniform noise
    "Uniform": (a + (b - a) * U(),
                cv2.randu(np.empty(shape), a, b)),
    # Case 2: Gaussian noise (Box-Muller)
    "Gaussian": (mean + std * np.sqrt(-2 * np.log(1 - U())) * np.cos(2 * np.pi * U()),
                 cv2.randn(np.empty(shape), mean, std)),
    # Case 3: Erlang noise
    "Erlang": (-sum(np.log(1 - U()) for _ in range(k)) / rate,
               rng.gamma(k, 1 / rate, shape)),
    # Case 4: Exponential noise
    "Exponential": (-np.log(1 - U()) / rate,
                    rng.exponential(1 / rate, shape)),
    # Case 5: Rayleigh noise
    "Rayleigh": (ra + np.sqrt(-rb * np.log(1 - U())),
                 ra + rng.rayleigh(np.sqrt(rb / 2), shape)),
}
 
for name, pair in noises.items():
    lo, hi = min(n.min() for n in pair), max(n.max() for n in pair)
    print(name)
    for label, noise in zip(("Derived", "Inbuilt"), pair):
        print(f"  {label}: mean={noise.mean():.2f} var={noise.var():.2f}")
        cv2.imwrite(f"a8_{name}_{label}.png", np.clip(img + noise, 0, 255).astype(np.uint8))
        cv2.imwrite(f"a8_{name}_{label}_histogram.png", histogram(noise, lo, hi))
 