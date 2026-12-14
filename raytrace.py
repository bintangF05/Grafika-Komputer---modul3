import argparse
from pathlib import Path
import numpy as np
from objio import load_obj
from ppm_io import write_ppm
from raster3d import build_mip_pyramid, load_texture_capped, sample_texture_lin
from srgb import linear_to_srgb
from transforms import look_at, translate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="data/mymodel.obj")
    ap.add_argument("--tex", type=str, default="data/textures/apit.jpg")
    ap.add_argument("--w", type=int, default=128)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--fovy", type=float, default=45.0)
    ap.add_argument("--cam-z", type=float, default=0.0)
    ap.add_argument("--out", type=str, default="out/mymodel_rt.ppm")
    args = ap.parse_args()

    tex_u8 = load_texture_capped(Path(args.tex), max_dim=1024)
    pyr = build_mip_pyramid(tex_u8, levels=4)
    mesh = load_obj(args.model, flip_v=True)

    bbox_min = np.min(mesh.verts, axis=0)
    bbox_max = np.max(mesh.verts, axis=0)
    center = 0.5 * (bbox_min + bbox_max)
    radius = max(float(np.linalg.norm(bbox_max - bbox_min)) * 0.5, 1.0)
    dist = args.cam_z if args.cam_z > 0.0 else (radius / np.sin(np.radians(args.fovy) * 0.5)) * 1.25

    M = translate(-center)
    V = look_at(eye=(0.0, 0.0, dist), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))

    VM = V @ M
    v_hom = np.c_[mesh.verts, np.ones(len(mesh.verts), dtype=np.float64)]
    v_view = (VM @ v_hom.T).T[:, :3]

    p0 = v_view[mesh.faces[:, 0]]
    p1 = v_view[mesh.faces[:, 1]]
    p2 = v_view[mesh.faces[:, 2]]
    uv0 = mesh.uvs[:, 0, :]
    uv1 = mesh.uvs[:, 1, :]
    uv2 = mesh.uvs[:, 2, :]

    e1 = p1 - p0
    e2 = p2 - p0
    face_n = np.cross(e1, e2)
    fn_norm = np.linalg.norm(face_n, axis=1, keepdims=True)
    face_n = np.where(fn_norm > 1e-12, face_n / np.maximum(fn_norm, 1e-12), 0.0)

    w, h = args.w, args.h
    aspect = w / h
    tan_half = np.tan(np.radians(args.fovy) * 0.5)

    px = (np.arange(w, dtype=np.float64) + 0.5) / w * 2.0 - 1.0
    py = 1.0 - (np.arange(h, dtype=np.float64) + 0.5) / h * 2.0
    gx, gy = np.meshgrid(px, py)
    rx = gx * aspect * tan_half
    ry = gy * tan_half
    rz = -np.ones_like(rx)
    ray_dirs = np.stack([rx, ry, rz], axis=-1)
    ray_dirs /= np.linalg.norm(ray_dirs, axis=-1, keepdims=True)

    color_lin = np.zeros((h, w, 3), dtype=np.float32)
    light_dir = np.array([0.4, 0.7, 0.6], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    eps = 1e-7
    for y in range(h):
        for x in range(w):
            rd = ray_dirs[y, x]

            pvec = np.cross(rd, e2)
            det = np.sum(e1 * pvec, axis=1)
            cand_idx = np.flatnonzero(np.abs(det) > eps)
            if cand_idx.size == 0:
                continue

            inv_det = 1.0 / det[cand_idx]
            tvec = -p0[cand_idx]
            u_cand = np.sum(tvec * pvec[cand_idx], axis=1) * inv_det
            keep_u = np.flatnonzero((u_cand >= -eps) & (u_cand <= 1.0 + eps))
            if keep_u.size == 0:
                continue

            cand_idx = cand_idx[keep_u]
            u_cand = u_cand[keep_u]
            inv_det = inv_det[keep_u]
            tvec = tvec[keep_u]

            qvec = np.cross(tvec, e1[cand_idx])
            v_cand = np.sum(rd * qvec, axis=1) * inv_det
            keep_v = np.flatnonzero((v_cand >= -eps) & (u_cand + v_cand <= 1.0 + eps))
            if keep_v.size == 0:
                continue

            cand_idx = cand_idx[keep_v]
            u_cand = u_cand[keep_v]
            v_cand = v_cand[keep_v]
            qvec = qvec[keep_v]
            inv_det = inv_det[keep_v]

            t_cand = np.sum(e2[cand_idx] * qvec, axis=1) * inv_det
            keep_t = np.flatnonzero(t_cand > 1e-4)
            if keep_t.size == 0:
                continue

            t_hit = t_cand[keep_t]
            min_pos = int(np.argmin(t_hit))
            sel = int(keep_t[min_pos])

            best_t = float(t_cand[sel])
            ti = int(cand_idx[sel])
            bu = float(np.clip(u_cand[sel], 0.0, 1.0))
            bv = float(np.clip(v_cand[sel], 0.0, 1.0))
            bw = max(0.0, 1.0 - bu - bv)

            hit_pos = best_t * rd
            to_cam = -hit_pos
            to_cam_norm = np.linalg.norm(to_cam)
            if to_cam_norm > 1e-12:
                to_cam = to_cam / to_cam_norm

            hn = face_n[ti].copy()
            if np.dot(hn, to_cam) < 0.0:
                hn = -hn

            uv_hit = bw * uv0[ti] + bu * uv1[ti] + bv * uv2[ti]
            ndotl = max(0.0, float(np.dot(hn, light_dir)))
            shade = np.float32(0.20 + 0.80 * ndotl)
            tex_c = sample_texture_lin(
                pyr, np.array([uv_hit[0]]), np.array([uv_hit[1]]), mip_level=0.0
            )[0]
            color_lin[y, x] = tex_c * shade

    out_srgb = np.clip(linear_to_srgb(color_lin) * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    out_parent = Path(args.out).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)
    write_ppm(args.out, out_srgb)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()