# compare.py
import argparse
import numpy as np
from metrics import global_ssim, psnr
from ppm_io import read_ppm, write_ppm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img_a")
    ap.add_argument("img_b")
    ap.add_argument("--diff-out", type=str, default="out/diff_amp.ppm")
    ap.add_argument("--amp", type=float, default=6.0)
    args = ap.parse_args()

    a = read_ppm(args.img_a)
    b = read_ppm(args.img_b)
    if a.shape != b.shape:
        raise ValueError(f"Size mismatch: {a.shape} vs {b.shape}")

    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    p = psnr(a, b)
    s = global_ssim(a, b)
    mean_d = float(np.mean(diff))
    max_d = float(np.max(diff))

    amp_img = np.clip(diff * args.amp, 0, 255).astype(np.uint8)
    write_ppm(args.diff_out, amp_img)

    h, w, _ = a.shape
    print(f"same size {w}x{h} PSNR: {p:.1f} dB SSIM: {s:.3f} mean |diff|: {mean_d:.2f} max |diff|: {max_d:.0f}")


if __name__ == "__main__":
    main()