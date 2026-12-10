"""Full-reference embedding metrics on decoded 8-bit RGB and luminance."""
import numpy as np
from scipy.ndimage import gaussian_filter


def measure(original, marked):
    # Accumulate squared error one channel at a time to bound memory.
    error = 0.0
    for first, second in zip(original.convert("RGB").split(), marked.convert("RGB").split()):
        delta = np.asarray(first, dtype=np.float32) - np.asarray(second, dtype=np.float32)
        error += np.sum(delta * delta, dtype=np.float64)
    mse = error / (original.width * original.height * 3)
    psnr = float(10 * np.log10(255 ** 2 / mse)) if mse else float("inf")
    a = np.asarray(original.convert("L"), dtype=np.float64)
    b = np.asarray(marked.convert("L"), dtype=np.float64)

    def smooth(values):
        return gaussian_filter(values, sigma=1.5, truncate=3.5)

    ma, mb = smooth(a), smooth(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    lum = (2 * ma * mb + c1) / (ma * ma + mb * mb + c1)
    structure = (2 * (smooth(a*b) - ma*mb) + c2) / (smooth(a*a) - ma*ma + smooth(b*b) - mb*mb + c2)
    return psnr, float((lum * structure)[5:-5, 5:-5].mean())
