import numpy as np


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    out = c / np.float32(12.92)
    mask = c > np.float32(0.04045)
    if np.any(mask):
        out[mask] = ((c[mask] + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)
    return out


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    out = c * np.float32(12.92)
    mask = c > np.float32(0.0031308)
    if np.any(mask):
        out[mask] = np.float32(1.055) * (c[mask] ** np.float32(1.0 / 2.4)) - np.float32(0.055)
    return np.clip(out, np.float32(0.0), np.float32(1.0))