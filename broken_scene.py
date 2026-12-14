import argparse
import numpy as np
from metrics import global_ssim
from ppm_io import write_ppm
from raster3d import build_mip_pyramid, rasterize_triangles
from transforms import look_at, perspective, rot_y, scale, translate


def make_scene_tris(mode: str, fix: bool = False):
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
    n = np.array([0.0, 0.0, 1.0])

    if mode == "inside-out":
        # Winding terbalik saat fix=False -> normal mengarah menjauhi kamera jika tidak diorientasi
        v = np.array([[-1.2, -0.9, -4.0], [1.2, -0.9, -4.0], [0.0, 1.1, -4.0]])
        if not fix:
            v = v[[0, 2, 1]]
        return [(v, uv, n)]

    if mode == "zfight":
        # Dua quad menyilang di kejauhan dengan near sangat kecil pada mode rusak
        q1_a = np.array([[-1.4, -1.0, -18.0], [ 1.4, -1.0, -22.0], [ 1.4,  1.0, -22.0]])
        q1_b = np.array([[-1.4, -1.0, -18.0], [ 1.4,  1.0, -22.0], [-1.4,  1.0, -18.0]])
        q2_a = np.array([[-1.4, -1.0, -22.0], [ 1.4, -1.0, -18.0], [ 1.4,  1.0, -18.0]])
        q2_b = np.array([[-1.4, -1.0, -22.0], [ 1.4,  1.0, -18.0], [-1.4,  1.0, -22.0]])
        return [(q1_a, uv, n), (q1_b, uv, n), (q2_a, uv, n), (q2_b, uv, n)]

    if mode == "stretched":
        # Urutan Scale lalu Rotate vs Rotate lalu Scale
        base = np.array([[-1.5, -0.5, -4.5], [1.5, -0.5, -4.5], [0.0, 1.0, -4.5]])
        S = scale((2.2, 0.45, 1.0))
        R = rot_y(35.0)
        M = (S @ R) if not fix else (R @ S)
        hom = np.c_[base, np.ones(3)]
        t_pos = (M @ hom.T).T[:, :3]
        return [(t_pos, uv, n)]

    raise ValueError(f"Unknown mode: {mode}")


def run_bug(mode: str, fix: bool = False):
    w, h = 256, 256
    tex = np.full((64, 64, 3), 200, dtype=np.uint8)
    tex[::8, :, :] = [70, 120, 220]
    tex[:, ::8, :] = [230, 140, 60]
    pyr = build_mip_pyramid(tex, levels=4)
    V = look_at(eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, -10.0), up=(0.0, 1.0, 0.0))

    near = 1e-3 if (mode == "zfight" and not fix) else 0.5
    P = perspective(60.0, w / h, near, 100.0)

    img, depth_vis, dbuf, _, _ = rasterize_triangles(
        make_scene_tris(mode, fix=fix), P, w, h, pyr, np.array([0.2, 0.5, 0.9]), near=near
    )
    tag = "fixed" if fix else "broken"
    write_ppm(f"out/bug_{mode}_{tag}.ppm", img)
    write_ppm(f"out/bug_{mode}_{tag}_depth.ppm", depth_vis)

    valid = dbuf[np.isfinite(dbuf)]
    hist, _ = np.histogram(valid, bins=8, range=(-1.0, 1.0)) if len(valid) else (np.zeros(8, dtype=int), None)
    print(f"[{mode} | {tag}] near={near} valid_px={len(valid)} depth_hist={hist.tolist()}")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bug", choices=["inside-out", "zfight", "stretched"])
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    modes = ["inside-out", "zfight", "stretched"] if args.all else [args.bug]
    for m in modes:
        b_img = run_bug(m, fix=False)
        f_img = run_bug(m, fix=True)
        print(f"  SSIM broken vs fixed ({m}): {global_ssim(b_img, f_img):.3f}")


if __name__ == "__main__":
    main()