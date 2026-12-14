import sys
import numpy as np
from transforms import translate, rot_y, look_at, perspective, project, viewport


def get_obj_vertex(path: str, index_1based: int = 1) -> np.ndarray:
    verts = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise ValueError(f"Tidak ada vertex ('v ') ditemukan di {path}")
    if index_1based < 1 or index_1based > len(verts):
        raise IndexError(f"Indeks vertex {index_1based} di luar rentang 1..{len(verts)}")
    return np.array(verts[index_1based - 1], dtype=float)


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    obj_path = sys.argv[2] if len(sys.argv) > 2 else "data/mymodel.obj"
    w, h = 800, 600

    p_obj = get_obj_vertex(obj_path, idx)
    p_hom = np.append(p_obj, 1.0)

    # M = Ry(90) @ T(1, 0, -1): translasi dulu, lalu rotasi Y 90 deg
    T = translate((1.0, 0.0, -1.0))
    R = rot_y(90.0)
    M = R @ T

    V = look_at(eye=(0.0, 0.0, 8.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    P = perspective(60.0, w / h, 1.0, 50.0)

    p_world = M @ p_hom
    p_view = V @ p_world
    clip, ndc = project(P, V, M, p_obj[None, :])
    scr = viewport(ndc, w, h)

    np.set_printoptions(precision=6, suppress=True)
    print(f"Model        : {obj_path} (vertex ke-{idx})")
    print(f"1. Object    : {p_hom}")
    print(f"2. World     : {p_world}")
    print(f"3. View      : {p_view}")
    print(f"4. Clip      : {clip[0]}")
    print(f"5. NDC       : {ndc[0]}")
    print(f"6. Screen    : [x={scr[0, 0]:.4f}, y={scr[0, 1]:.4f}, depth_ndc={scr[0, 2]:.6f}]")


if __name__ == "__main__":
    main()