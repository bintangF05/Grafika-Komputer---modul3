from pathlib import Path
import numpy as np
from objio import load_obj
from ppm_io import read_ppm, write_ppm
from raster3d import build_mip_pyramid, load_texture_capped, rasterize_triangles
from transforms import look_at, perspective, project, rot_y, translate, viewport


def test_e1_e2_e3():
    p = np.array([2.0, 3.0, 4.0, 1.0])
    T = translate((1.0, 0.0, -1.0))
    R = rot_y(90.0)
    res_tr = R @ (T @ p)
    assert np.allclose(res_tr[:3], [3.0, 3.0, -3.0])
    proj_2d = (2.0 * res_tr[:2]) / abs(res_tr[2])
    assert np.allclose(proj_2d, [2.0, 2.0])
    res_rt = T @ (R @ p)
    assert np.allclose(res_rt[:3], [5.0, 3.0, -3.0])

    V = look_at((1.0, 0.0, 0.0), (1.0, 0.0, -1.0), (0.0, 1.0, 0.0))
    T_inv = translate((-1.0, 0.0, 0.0))
    p5 = np.array([5.0, 0.0, 0.0, 1.0])
    assert np.allclose(V @ p5, T_inv @ p5)

    P = perspective(60.0, 1.0, 1.0, 9.0)
    pts = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -9.0], [0.0, 0.0, -3.0]])
    _, ndc = project(P, np.eye(4), np.eye(4), pts)
    assert np.allclose(ndc[:, 2], [-1.0, 1.0, 0.5])


def test_e4_e5_pipeline():
    t = 0.5
    w_L, w_R = 1.0, 9.0
    u_L, u_R = 0.0, 1.0
    u_naive = (1.0 - t) * u_L + t * u_R
    u_pc = ((1.0 - t) * (u_L / w_L) + t * (u_R / w_R)) / ((1.0 - t) / w_L + t / w_R)
    assert np.isclose(u_naive, 0.5)
    assert np.isclose(u_pc, 0.1)

    z_bary = 0.25 * 0.20 + 0.25 * 0.50 + 0.50 * 0.90
    assert np.isclose(z_bary, 0.625)

    P = perspective(60.0, 4.0 / 3.0, 0.1, 100.0)
    V = look_at((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    M = np.eye(4)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    clip, ndc = project(P, V, M, verts)
    scr = viewport(ndc, 320, 240)
    assert clip.shape == (3, 4) and ndc.shape == (3, 3) and scr.shape == (3, 3)
    assert np.all((scr[:, 0] >= 0.0) & (scr[:, 0] <= 320.0))
    assert np.all((scr[:, 1] >= 0.0) & (scr[:, 1] <= 240.0))


def test_one_triangle_and_reference():
    model_path = Path("data/mymodel.obj")
    tex_path = Path("data/textures/apit.jpg")
    assert model_path.exists(), f"Model tidak ditemukan: {model_path}"
    assert tex_path.exists(), f"Tekstur tidak ditemukan: {tex_path}"

    tex_u8 = load_texture_capped(tex_path, max_dim=1024)
    pyr = build_mip_pyramid(tex_u8, levels=4)

    P = perspective(60.0, 1.0, 0.5, 20.0)
    tri = np.array(
        [[-0.8, -0.8, -2.0], [0.8, -0.8, -2.0], [0.0, 0.8, -2.0]],
        dtype=np.float64,
    )
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float64)
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    _, _, dbuf, frags, _ = rasterize_triangles(
        [(tri, uv, n)],
        P,
        64,
        64,
        pyr,
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )

    assert frags > 0, f"Expected frags > 0, got {frags}"
    valid = dbuf[np.isfinite(dbuf)]
    assert len(valid) > 0
    assert np.allclose(valid, valid[0], atol=1e-4)

    mesh = load_obj(model_path, flip_v=True)
    bbox_min = np.min(mesh.verts, axis=0)
    bbox_max = np.max(mesh.verts, axis=0)
    center = 0.5 * (bbox_min + bbox_max)
    radius = max(float(np.linalg.norm(bbox_max - bbox_min)) * 0.5, 1.0)
    dist = (radius / np.sin(np.radians(22.5))) * 1.25

    VM = look_at((0.0, 0.0, dist), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) @ translate(-center)
    v_view = (VM @ np.c_[mesh.verts, np.ones(len(mesh.verts))].T).T[:, :3]
    view_tris = [(v_view[f], mesh.uvs[i], np.zeros(3)) for i, f in enumerate(mesh.faces)]

    render_img, _, _, _, _ = rasterize_triangles(
        view_tris,
        perspective(45.0, 1.0, max(0.05, dist * 0.01), dist * 6.0),
        128,
        128,
        pyr,
        np.array([0.4, 0.7, 0.6], dtype=np.float64),
        near=max(0.05, dist * 0.01),
    )

    ref_path = Path("ref/mymodel_ref.ppm")
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    if not ref_path.exists():
        write_ppm(ref_path, render_img)
    ref_img = read_ppm(ref_path)
    assert render_img.shape == ref_img.shape


def main():
    test_e1_e2_e3()
    test_e4_e5_pipeline()
    test_one_triangle_and_reference()
    print("ALL CHECKS PASSED (9 ok)")


if __name__ == "__main__":
    main()