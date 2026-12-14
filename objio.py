from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Mesh:
    verts: np.ndarray  # (V, 3) float64
    uvs: np.ndarray    # (T, 3, 2) float64 per-triangle corner UVs
    faces: np.ndarray  # (T, 3) int32 vertex indices


def load_obj(path: str | Path, flip_v: bool = True) -> Mesh:
    v_list: list[list[float]] = []
    vt_list: list[list[float]] = []
    tri_v: list[list[int]] = []
    tri_uv: list[list[list[float]]] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                v_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "vt" and len(parts) >= 3:
                u = float(parts[1])
                v = float(parts[2])
                if flip_v:
                    v = 1.0 - v
                vt_list.append([u, v])
            elif tag == "f" and len(parts) >= 4:
                poly_v: list[int] = []
                poly_uv: list[list[float]] = []
                for tok in parts[1:]:
                    comps = tok.split("/")
                    vi = int(comps[0])
                    if vi < 0:
                        vi = len(v_list) + vi
                    else:
                        vi -= 1
                    poly_v.append(vi)

                    if len(comps) >= 2 and comps[1] != "" and vt_list:
                        vti = int(comps[1])
                        if vti < 0:
                            vti = len(vt_list) + vti
                        else:
                            vti -= 1
                        poly_uv.append(vt_list[vti])
                    else:
                        poly_uv.append([0.0, 0.0])

                # Fan triangulation
                for k in range(1, len(poly_v) - 1):
                    tri_v.append([poly_v[0], poly_v[k], poly_v[k + 1]])
                    tri_uv.append([poly_uv[0], poly_uv[k], poly_uv[k + 1]])

    verts = np.asarray(v_list, dtype=np.float64) if v_list else np.zeros((0, 3), dtype=np.float64)
    faces = np.asarray(tri_v, dtype=np.int32) if tri_v else np.zeros((0, 3), dtype=np.int32)
    uvs = np.asarray(tri_uv, dtype=np.float64) if tri_uv else np.zeros((0, 3, 2), dtype=np.float64)
    return Mesh(verts=verts, uvs=uvs, faces=faces)