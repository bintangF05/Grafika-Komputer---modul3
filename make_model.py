from pathlib import Path
import numpy as np
from ppm_io import write_ppm


def make_relief_texture(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    nx = xx / size
    ny = yy / size
    brick_x = np.sin(nx * 2.0 * np.pi * 8.0) * 0.5 + 0.5
    brick_y = np.sin(ny * 2.0 * np.pi * 8.0) * 0.5 + 0.5
    grain = 0.5 + 0.5 * np.sin(nx * 37.0 + ny * 23.0) * np.cos(nx * 13.0 - ny * 41.0)
    pattern = 0.65 * (0.5 * brick_x + 0.5 * brick_y) + 0.35 * grain
    r = np.clip(150 + 85 * pattern, 0, 255)
    g = np.clip(125 + 75 * pattern, 0, 255)
    b = np.clip(95 + 60 * pattern, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def add_box(verts: list, faces: list, uvs: list, center, size):
    cx, cy, cz = center
    sx, sy, sz = [s * 0.5 for s in size]
    corners = [
        (cx - sx, cy - sy, cz + sz),  # 0: front-bottom-left
        (cx + sx, cy - sy, cz + sz),  # 1: front-bottom-right
        (cx + sx, cy + sy, cz + sz),  # 2: front-top-right
        (cx - sx, cy + sy, cz + sz),  # 3: front-top-left
        (cx - sx, cy - sy, cz - sz),  # 4: back-bottom-left
        (cx + sx, cy - sy, cz - sz),  # 5: back-bottom-right
        (cx + sx, cy + sy, cz - sz),  # 6: back-top-right
        (cx - sx, cy + sy, cz - sz),  # 7: back-top-left
    ]
    base = len(verts) + 1
    verts.extend(corners)

    quads = [
        (0, 1, 2, 3),  # front
        (5, 4, 7, 6),  # back
        (1, 5, 6, 2),  # right
        (4, 0, 3, 7),  # left
        (3, 2, 6, 7),  # top
        (4, 5, 1, 0),  # bottom
    ]
    uv_base = len(uvs) + 1
    uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    for a, b, c, d in quads:
        va, vb, vc, vd = base + a, base + b, base + c, base + d
        ua, ub, uc, ud = uv_base, uv_base + 1, uv_base + 2, uv_base + 3
        faces.append((va, vb, vc, ua, ub, uc))
        faces.append((va, vc, vd, ua, uc, ud))


def main():
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    verts: list = []
    faces: list = []
    uvs: list = []

    # 15 kotak bertingkat deterministik (15 * 12 = 180 segitiga)
    for i in range(15):
        tier = i // 3
        sub = i % 3
        w = max(0.8, 3.6 - tier * 0.55)
        h = 0.35
        d = max(0.8, 3.6 - tier * 0.55)
        y = tier * 0.35 + 0.175
        ox = (sub - 1) * 0.18 * (1.0 - tier * 0.12)
        oz = ((sub % 2) - 0.5) * 0.15
        add_box(verts, faces, uvs, (ox, y, oz), (w, h, d))

    obj_path = out_dir / "pusaka_model.obj"
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("# Deterministic 15-box Pusaka temple blockout (180 tris)\n")
        f.write("mtllib relief.mtl\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for va, vb, vc, ua, ub, uc in faces:
            f.write(f"f {va}/{ua} {vb}/{ub} {vc}/{uc}\n")

    ppm_path = out_dir / "relief.ppm"
    write_ppm(ppm_path, make_relief_texture(256))
    print(f"Wrote {obj_path} ({len(faces)} tris) and {ppm_path} (256x256)")


if __name__ == "__main__":
    main()