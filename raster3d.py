import argparse
from pathlib import Path
import numpy as np
from objio import load_obj
from ppm_io import read_ppm, write_ppm
from srgb import linear_to_srgb, srgb_to_linear
from transforms import look_at, perspective, translate, viewport


def load_texture_capped(tex_path: Path, max_dim: int = 1024) -> np.ndarray:
    if not tex_path.exists():
        raise FileNotFoundError(f"Tekstur tidak ditemukan: {tex_path}")
    if tex_path.suffix.lower() == ".ppm":
        arr = read_ppm(tex_path)
        h, w = arr.shape[:2]
        if max(h, w) > max_dim:
            from PIL import Image

            img = Image.fromarray(arr.astype(np.uint8))
            img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return np.asarray(img, dtype=np.uint8)
        return np.asarray(arr, dtype=np.uint8)

    from PIL import Image

    img = Image.open(tex_path).convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def build_mip_pyramid(tex_u8: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    lin = srgb_to_linear(tex_u8.astype(np.float32) / np.float32(255.0))
    pyr = [lin]
    cur = lin
    for _ in range(1, levels):
        h, w, _ = cur.shape
        if h < 2 or w < 2:
            break
        nh, nw = h // 2, w // 2
        cur = cur[: nh * 2, : nw * 2, :]
        box = np.float32(0.25) * (
            cur[0::2, 0::2, :]
            + cur[0::2, 1::2, :]
            + cur[1::2, 0::2, :]
            + cur[1::2, 1::2, :]
        )
        pyr.append(box)
    return pyr


def sample_bilinear_lin(mip_lin: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w, _ = mip_lin.shape
    u_wrap = np.mod(u, 1.0)
    v_wrap = np.mod(v, 1.0)
    fx = u_wrap * (w - 1)
    fy = v_wrap * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (fx - x0)[..., None].astype(mip_lin.dtype)
    ty = (fy - y0)[..., None].astype(mip_lin.dtype)

    c00 = mip_lin[y0, x0]
    c10 = mip_lin[y0, x1]
    c01 = mip_lin[y1, x0]
    c11 = mip_lin[y1, x1]

    c0 = c00 * (1.0 - tx) + c10 * tx
    c1 = c01 * (1.0 - tx) + c11 * tx
    return c0 * (1.0 - ty) + c1 * ty


def sample_texture_lin(
    pyr: list[np.ndarray], u: np.ndarray, v: np.ndarray, mip_level: float = 0.0
) -> np.ndarray:
    if len(pyr) == 1 or mip_level <= 0.0:
        return sample_bilinear_lin(pyr[0], u, v)
    lvl = float(np.clip(mip_level, 0.0, len(pyr) - 1))
    i0 = int(np.floor(lvl))
    i1 = min(i0 + 1, len(pyr) - 1)
    frac = lvl - i0
    c0 = sample_bilinear_lin(pyr[i0], u, v)
    if i0 == i1:
        return c0
    c1 = sample_bilinear_lin(pyr[i1], u, v)
    return c0 * (1.0 - frac) + c1 * frac


def clip_triangle_near_view(v_view: np.ndarray, uv: np.ndarray, near: float = 0.1):
    # Di ruang pandang (view space), kamera menghadap ke arah -Z.
    # Titik di depan bidang near memiliki z <= -near, sehingga d = (-near) - z >= 0.
    z_near = -float(near)
    d = z_near - v_view[:, 2]
    inside = d >= 0.0
    if not np.any(inside):
        return []
    if np.all(inside):
        return [(v_view.astype(np.float64), uv.astype(np.float64))]

    out_pos: list[np.ndarray] = []
    out_uv: list[np.ndarray] = []
    for i in range(3):
        j = (i + 1) % 3
        pi, pj = v_view[i].astype(np.float64), v_view[j].astype(np.float64)
        ui, uj = uv[i].astype(np.float64), uv[j].astype(np.float64)
        di, dj = float(d[i]), float(d[j])
        if di >= 0.0 and dj >= 0.0:
            out_pos.append(pj)
            out_uv.append(uj)
        elif di >= 0.0 and dj < 0.0:
            t = di / (di - dj)
            out_pos.append(pi + t * (pj - pi))
            out_uv.append(ui + t * (uj - ui))
        elif di < 0.0 and dj >= 0.0:
            t = di / (di - dj)
            out_pos.append(pi + t * (pj - pi))
            out_uv.append(ui + t * (uj - ui))
            out_pos.append(pj)
            out_uv.append(uj)

    tris = []
    for k in range(1, len(out_pos) - 1):
        tris.append((
            np.array([out_pos[0], out_pos[k], out_pos[k + 1]], dtype=np.float64),
            np.array([out_uv[0], out_uv[k], out_uv[k + 1]], dtype=np.float64),
        ))
    return tris


def rasterize_triangles(
    view_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    P: np.ndarray,
    w: int,
    h: int,
    pyr: list[np.ndarray],
    light_dir_view: np.ndarray,
    perspective_correct: bool = True,
    backface_cull: bool = False,
    mip_level: float = 0.0,
    near: float = 0.1,
):
    color_lin = np.zeros((h, w, 3), dtype=np.float32)
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)
    filled_frags = 0
    culled_tris = 0

    ld = np.asarray(light_dir_view, dtype=np.float64)
    ld_norm = np.linalg.norm(ld)
    light_dir = ld / ld_norm if ld_norm > 1e-12 else np.array([0.0, 0.0, 1.0])

    for v_view, uv, n_view in view_tris:
        v_view = np.asarray(v_view, dtype=np.float64)
        uv = np.asarray(uv, dtype=np.float64)
        n_view = np.asarray(n_view, dtype=np.float64)

        e1 = v_view[1] - v_view[0]
        e2 = v_view[2] - v_view[0]
        face_n = np.cross(e1, e2)
        fn_norm = np.linalg.norm(face_n)
        if fn_norm < 1e-12:
            continue
        face_n = face_n / fn_norm

        to_cam = -v_view[0]
        if np.dot(face_n, to_cam) < 0.0:
            if backface_cull:
                culled_tris += 1
                continue
            face_n = -face_n

        n_eff = n_view if np.linalg.norm(n_view) > 1e-12 else face_n
        if np.dot(n_eff, to_cam) < 0.0:
            n_eff = -n_eff
        ndotl = max(0.0, float(np.dot(n_eff, light_dir)))
        shade = 0.20 + 0.80 * ndotl

        clipped = clip_triangle_near_view(v_view, uv, near=near)
        for c_pos, c_uv in clipped:
            hom = np.c_[c_pos, np.ones(3, dtype=np.float64)]
            clip = (P @ hom.T).T
            w_clip = clip[:, 3:4]
            if not np.all(np.abs(w_clip[:, 0]) > 1e-12):
                continue

            w_eye = np.maximum(-c_pos[:, 2], 1e-6)
            ndc = clip[:, :3] / w_clip
            scr = viewport(ndc, w, h)

            xs, ys, zs = scr[:, 0], scr[:, 1], scr[:, 2]
            min_x = max(0, int(np.floor(np.min(xs))))
            max_x = min(w - 1, int(np.ceil(np.max(xs))))
            min_y = max(0, int(np.floor(np.min(ys))))
            max_y = min(h - 1, int(np.ceil(np.max(ys))))
            if min_x > max_x or min_y > max_y:
                continue

            x0, y0 = float(xs[0]), float(ys[0])
            x1, y1 = float(xs[1]), float(ys[1])
            x2, y2 = float(xs[2]), float(ys[2])

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-12:
                continue

            gx, gy = np.meshgrid(
                np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5,
                np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5,
            )
            px = gx.ravel()
            py = gy.ravel()

            w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
            w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
            w2 = 1.0 - w0 - w1

            mask = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not np.any(mask):
                continue

            b0 = np.maximum(0.0, w0[mask])
            b1 = np.maximum(0.0, w1[mask])
            b2 = np.maximum(0.0, w2[mask])
            bsum = b0 + b1 + b2
            b0, b1, b2 = b0 / bsum, b1 / bsum, b2 / bsum

            ix = np.clip(np.floor(px[mask]).astype(np.int32), 0, w - 1)
            iy = np.clip(np.floor(py[mask]).astype(np.int32), 0, h - 1)
            z_frag = b0 * zs[0] + b1 * zs[1] + b2 * zs[2]

            if perspective_correct:
                inv_w = b0 / w_eye[0] + b1 / w_eye[1] + b2 / w_eye[2]
                u_frag = (
                    b0 * (c_uv[0, 0] / w_eye[0])
                    + b1 * (c_uv[1, 0] / w_eye[1])
                    + b2 * (c_uv[2, 0] / w_eye[2])
                ) / inv_w
                v_frag = (
                    b0 * (c_uv[0, 1] / w_eye[0])
                    + b1 * (c_uv[1, 1] / w_eye[1])
                    + b2 * (c_uv[2, 1] / w_eye[2])
                ) / inv_w
            else:
                u_frag = b0 * c_uv[0, 0] + b1 * c_uv[1, 0] + b2 * c_uv[2, 0]
                v_frag = b0 * c_uv[0, 1] + b1 * c_uv[1, 1] + b2 * c_uv[2, 1]

            tex_c = sample_texture_lin(pyr, u_frag, v_frag, mip_level=mip_level) * np.float32(shade)

            for k in range(len(ix)):
                yk, xk = int(iy[k]), int(ix[k])
                zf = float(z_frag[k])
                if zf < depth_buf[yk, xk]:
                    depth_buf[yk, xk] = zf
                    color_lin[yk, xk] = tex_c[k]
                    filled_frags += 1

    out_srgb = np.clip(linear_to_srgb(color_lin) * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    depth_vis = np.zeros((h, w, 3), dtype=np.uint8)
    valid = np.isfinite(depth_buf)
    if np.any(valid):
        d_min, d_max = float(np.min(depth_buf[valid])), float(np.max(depth_buf[valid]))
        span = max(d_max - d_min, 1e-8)
        norm_d = np.clip((depth_buf[valid] - d_min) / span, 0.0, 1.0)
        gray = ((1.0 - norm_d) * 255.0).astype(np.uint8)
        depth_vis[valid] = np.stack([gray, gray, gray], axis=-1)

    return out_srgb, depth_vis, depth_buf, filled_frags, culled_tris


def demo_triangle(w: int, h: int, tex_u8: np.ndarray):
    pyr = build_mip_pyramid(tex_u8, levels=4)
    P = perspective(60.0, w / h, 0.5, 50.0)
    tri = np.array([
        [-1.2, -0.8, -2.5],
        [1.3, -0.7, -5.5],
        [0.1, 1.1, -3.5],
    ], dtype=np.float64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float64)
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    img_pc, _, _, frags, _ = rasterize_triangles(
        [(tri, uv, n)], P, w, h, pyr, np.array([0.3, 0.6, 0.8]), perspective_correct=True
    )
    img_lin, _, _, _, _ = rasterize_triangles(
        [(tri, uv, n)], P, w, h, pyr, np.array([0.3, 0.6, 0.8]), perspective_correct=False
    )

    hom = np.c_[tri, np.ones(3)]
    clip = (P @ hom.T).T
    w_eye = -tri[:, 2]
    scr = viewport(clip[:, :3] / clip[:, 3:4], w, h)
    cx, cy = float(np.mean(scr[:, 0])), float(np.mean(scr[:, 1]))
    x0, y0 = scr[0, 0], scr[0, 1]
    x1, y1 = scr[1, 0], scr[1, 1]
    x2, y2 = scr[2, 0], scr[2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    lA = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / denom
    lB = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / denom
    lC = 1.0 - lA - lB

    uv_lin = lA * uv[0] + lB * uv[1] + lC * uv[2]
    inv_w = lA / w_eye[0] + lB / w_eye[1] + lC / w_eye[2]
    uv_pc = (lA * uv[0] / w_eye[0] + lB * uv[1] / w_eye[1] + lC * uv[2] / w_eye[2]) / inv_w

    Path("out").mkdir(parents=True, exist_ok=True)
    write_ppm("out/tri_raster.ppm", img_pc)
    write_ppm("out/tri_naive_linear.ppm", img_lin)
    print(f"filled fragments: {frags}")
    print(
        f"perspective-correct UV at centroid: ({uv_pc[0]:.3f}, {uv_pc[1]:.3f}) "
        f"(naive linear: ({uv_lin[0]:.3f}, {uv_lin[1]:.3f}))"
    )
    print("wrote out/tri_raster.ppm and out/tri_naive_linear.ppm")


def demo_overlap(w: int, h: int, tex_u8: np.ndarray):
    pyr = build_mip_pyramid(tex_u8, levels=4)
    P = perspective(60.0, w / h, 0.5, 50.0)
    n = np.array([0.0, 0.0, 1.0])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])

    front = np.array([[-0.6, -0.5, -3.0], [0.6, -0.5, -3.0], [0.0, 0.6, -3.0]])
    back = np.array([[-1.2, -0.9, -6.0], [1.2, -0.9, -6.0], [0.0, 1.0, -6.0]])

    _, _, db_front, _, _ = rasterize_triangles(
        [(front, uv, n)], P, w, h, pyr, np.array([0.0, 0.0, 1.0])
    )
    _, _, db_back, _, _ = rasterize_triangles(
        [(back, uv, n)], P, w, h, pyr, np.array([0.0, 0.0, 1.0])
    )
    img_both, _, db_both, _, _ = rasterize_triangles(
        [(back, uv, n), (front, uv, n)], P, w, h, pyr, np.array([0.0, 0.0, 1.0])
    )

    back_vis = np.isfinite(db_back) & ~np.isfinite(db_front)
    back_won_overlap = (
        np.isfinite(db_front) & np.isfinite(db_back) & (np.abs(db_both - db_back) < 1e-6)
    )
    Path("out").mkdir(parents=True, exist_ok=True)
    write_ppm("out/overlap.ppm", img_both)
    print(f"pixels where BACK won the z-test: {int(np.sum(back_won_overlap))}")
    print(f"pixels where BACK is visible (no overlap): {int(np.sum(back_vis))}")
    print("wrote out/overlap.ppm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="data/mymodel.obj")
    ap.add_argument("--tex", type=str, default="data/textures/apit.jpg")
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--h", type=int, default=512)
    ap.add_argument("--demo-triangle", action="store_true")
    ap.add_argument("--demo-overlap", action="store_true")
    ap.add_argument("--backface-cull", action="store_true")
    ap.add_argument("--no-persp", action="store_true")
    ap.add_argument("--mip-level", type=float, default=0.0)
    ap.add_argument("--cam-z", type=float, default=0.0)
    ap.add_argument("--fovy", type=float, default=45.0)
    ap.add_argument("--out-prefix", type=str, default="out/mymodel")
    args = ap.parse_args()

    tex_u8 = load_texture_capped(Path(args.tex), max_dim=1024)

    if args.demo_triangle:
        demo_triangle(args.w, args.h, tex_u8)
        return
    if args.demo_overlap:
        demo_overlap(args.w, args.h, tex_u8)
        return

    mesh = load_obj(args.model, flip_v=True)
    bbox_min = np.min(mesh.verts, axis=0)
    bbox_max = np.max(mesh.verts, axis=0)
    center = 0.5 * (bbox_min + bbox_max)
    radius = max(float(np.linalg.norm(bbox_max - bbox_min)) * 0.5, 1.0)
    dist = args.cam_z if args.cam_z > 0.0 else (radius / np.sin(np.radians(args.fovy) * 0.5)) * 1.25

    M = translate(-center)
    V = look_at(eye=(0.0, 0.0, dist), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    P = perspective(args.fovy, args.w / args.h, max(0.05, dist * 0.01), dist * 6.0)

    VM = V @ M
    v_hom = np.c_[mesh.verts, np.ones(len(mesh.verts), dtype=np.float64)]
    v_view_all = (VM @ v_hom.T).T[:, :3]

    view_tris = [
        (v_view_all[mesh.faces[t_idx]], mesh.uvs[t_idx], np.zeros(3))
        for t_idx in range(len(mesh.faces))
    ]

    pyr = build_mip_pyramid(tex_u8, levels=4)
    light_dir_view = np.array([0.4, 0.7, 0.6], dtype=np.float64)
    img_rgb, depth_vis, _, frags, culled = rasterize_triangles(
        view_tris,
        P,
        args.w,
        args.h,
        pyr,
        light_dir_view,
        perspective_correct=not args.no_persp,
        backface_cull=args.backface_cull,
        mip_level=args.mip_level,
        near=max(0.05, dist * 0.01),
    )

    out_parent = Path(args.out_prefix).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)
    write_ppm(f"{args.out_prefix}_raster.ppm", img_rgb)
    write_ppm(f"{args.out_prefix}_depth.ppm", depth_vis)
    print(
        f"wrote {args.out_prefix}_raster.ppm and {args.out_prefix}_depth.ppm "
        f"(frags={frags}, culled={culled})"
    )


if __name__ == "__main__":
    main()