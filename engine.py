"""Block Haar-DWT and orthonormal DCT watermarking, with reference-assisted localization."""
import hashlib
import hmac

import numpy as np
from scipy.fft import dctn, idctn

TILE = 16


def analyze(image):
    pixels = np.asarray(image, dtype=float)
    height, width = pixels.shape
    padded = np.pad(pixels, ((0, -height % TILE), (0, -width % TILE)), mode="edge")
    blocks = padded.reshape(padded.shape[0] // TILE, TILE, -1, TILE).transpose(0, 2, 1, 3)
    low = blocks.reshape(*blocks.shape[:2], 8, 2, 8, 2).mean(axis=(3, 5)) * 2
    return blocks, dctn(low, axes=(-2, -1), norm="ortho")


def bits_for_source(identifier, shape):
    bits = np.unpackbits(np.frombuffer(identifier, dtype=np.uint8))
    return np.resize(bits, int(np.prod(shape))).reshape(shape)


def local_bits(key, identifier, shape):
    stream = hashlib.shake_256(hmac.digest(key, identifier, "sha256")).digest((int(np.prod(shape)) + 7) // 8)
    return np.unpackbits(np.frombuffer(stream, dtype=np.uint8))[:np.prod(shape)].reshape(shape)


def quantize(values, bits, step):
    return (2 * np.rint((values / step - bits) / 2) + bits) * step


def embed(image, identifier, key):
    blocks, coefficients = analyze(image)
    changed = coefficients.copy()
    shape = coefficients.shape[:2]
    for index, bits, step in [((2, 2), bits_for_source(identifier, shape), 100),
                              ((1, 3), local_bits(key, identifier, shape), 64)]:
        location = (..., *index)
        changed[location] = quantize(coefficients[location], bits, step)
    # Saturated tiles can lose half the modulation when one side clips.
    # Measure the surviving coefficients and correct just the two carriers.
    output = blocks
    residual = changed - coefficients
    for attempt in range(3):
        delta = idctn(residual, axes=(-2, -1), norm="ortho") / 2
        candidate = output + delta.repeat(2, axis=2).repeat(2, axis=3)
        output = np.clip(candidate, 0, 255)
        if attempt == 2 or not np.any(candidate != output):
            break
        low = output.reshape(*shape, 8, 2, 8, 2).mean(axis=(3, 5)) * 2
        actual = dctn(low, axes=(-2, -1), norm="ortho")
        residual.fill(0)
        for row, col in ((2, 2), (1, 3)):
            residual[..., row, col] = changed[..., row, col] - actual[..., row, col]
    pixels = output.transpose(0, 2, 1, 3).reshape(shape[0] * TILE, shape[1] * TILE)
    return np.clip(np.rint(pixels[:image.height, :image.width]), 0, 255).astype("uint8")


def recover(coefficients):
    votes = (np.rint(coefficients[..., 2, 2] / 100).astype(int) % 2).ravel()
    return np.packbits([votes[i::64].mean() > 0.5 for i in range(64)]).tobytes()


def features(coefficients):
    return coefficients[..., :3, :3].astype("float32")


def differences(coefficients, reference, identifier, key):
    local = np.rint(coefficients[..., 1, 3] / 64).astype(int) % 2
    drift = np.abs(features(coefficients) - reference).max(axis=(-2, -1))
    mismatch = local != local_bits(key, identifier, local.shape)
    return (drift > 45) | (mismatch & (drift > 15))
