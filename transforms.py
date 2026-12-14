import numpy as np

# CONVENTIONS (pinned): column vectors, pre-multiply (p' = M @ p), right-to-left
# right-handed, camera looks down -z, NDC in [-1, 1]^3 with near at z = -1, viewport flips y


def translate(t):
    M = np.eye(4, dtype=float)
    M[:3, 3] = np.asarray(t, dtype=float)
    return M


def scale(s):
    sx, sy, sz = [float(x) for x in s]
    return np.diag([sx, sy, sz, 1.0])


def rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c,  -s,   0.0],
        [0.0, s,   c,   0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def rot_y(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [ c,  0.0, s,   0.0],
        [ 0.0, 1.0, 0.0, 0.0],
        [-s,  0.0, c,   0.0],
        [ 0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def rot_z(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c,  -s,   0.0, 0.0],
        [s,   c,   0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def look_at(eye, target, up):
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)

    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)

    V = np.eye(4, dtype=float)
    V[0, :3] = s
    V[1, :3] = u
    V[2, :3] = -f
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    M = np.zeros((4, 4), dtype=float)
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = (2.0 * far * near) / (near - far)
    M[3, 2] = -1.0
    return M


def project(P, V, M, verts):
    verts = np.asarray(verts, dtype=float)
    p_hom = np.c_[verts, np.ones(len(verts), dtype=float)]
    clip = (P @ V @ M @ p_hom.T).T
    ndc = clip[:, :3] / clip[:, 3:4]
    return clip, ndc


def viewport(ndc, w, h):
    ndc = np.asarray(ndc, dtype=float)
    x = (ndc[:, 0] * 0.5 + 0.5) * w
    y = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
    return np.c_[x, y, ndc[:, 2]]