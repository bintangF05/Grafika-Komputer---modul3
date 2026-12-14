from pathlib import Path
import numpy as np


def read_ppm(path: str | Path) -> np.ndarray:
    p = Path(path)
    data = p.read_bytes()
    idx = 0

    def next_token() -> bytes:
        nonlocal idx
        n = len(data)
        while idx < n:
            if data[idx] in b" \t\r\n":
                idx += 1
            elif data[idx] == ord("#"):
                while idx < n and data[idx] != ord("\n"):
                    idx += 1
            else:
                start = idx
                while idx < n and data[idx] not in b" \t\r\n#":
                    idx += 1
                return data[start:idx]
        raise ValueError(f"Unexpected EOF in PPM header: {p}")

    magic = next_token()
    if magic != b"P6":
        raise ValueError(f"Expected P6 PPM, got {magic!r} in {p}")
    w = int(next_token())
    h = int(next_token())
    maxval = int(next_token())
    if maxval != 255:
        raise ValueError(f"Unsupported maxval {maxval} in {p}")

    # Lewati tepat 1 whitespace byte setelah maxval
    while idx < len(data) and data[idx] not in b" \t\r\n":
        idx += 1
    if idx < len(data):
        idx += 1

    pixels = np.frombuffer(data[idx : idx + w * h * 3], dtype=np.uint8)
    if pixels.size != w * h * 3:
        raise ValueError(f"Incomplete pixel data in {p}")
    return pixels.reshape((h, w, 3)).copy()


def write_ppm(path: str | Path, img: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) image, got {arr.shape}")
    h, w, _ = arr.shape
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    p.write_bytes(header + arr.tobytes())