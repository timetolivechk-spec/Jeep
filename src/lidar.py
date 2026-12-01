"""'What the lidar sees' renderer: simulated 64-channel spinning lidar point cloud, rendered with numpy/OpenCV.

usage: python lidar.py GEO.npz OUTDIR FPS W H SEGMENT [SEGMENT ...]
SEGMENT = name:t0:t1   (name selects the camera: A, B or S5d)
"""
import sys, os, math
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
import cv2
import terrain as T
import bpy  # noqa: F401  (provides mathutils)
from mathutils import Vector, Matrix, Quaternion
import scene as SC

LIDAR_LOCAL = np.array([SC.LX, 0.0, 1.95])
ELEV = np.radians(np.linspace(-24.9, 2.0, 64))
NAZ = 800
RANGE = 120.0

# ---------------------------------------------------------------- height grid (bilinear lookup)
GX0, GY0, GS = -230.0, -170.0, 0.25
_gx = np.arange(GX0, 250.0, GS); _gy = np.arange(GY0, 170.0, GS)
_HG = T.height(_gx[:, None], _gy[None, :]).astype(np.float32)


def hlook(x, y):
    fx = (x - GX0) / GS; fy = (y - GY0) / GS
    ix = np.clip(fx.astype(np.int32), 0, _HG.shape[0] - 2); iy = np.clip(fy.astype(np.int32), 0, _HG.shape[1] - 2)
    tx = np.clip(fx - ix, 0, 1); ty = np.clip(fy - iy, 0, 1)
    h00 = _HG[ix, iy]; h10 = _HG[ix + 1, iy]; h01 = _HG[ix, iy + 1]; h11 = _HG[ix + 1, iy + 1]
    return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty


STEPS = 0.25 * 1.034 ** np.arange(185)
STEPS = STEPS[STEPS < RANGE]


def scan(t, geo, rng):
    """one full revolution of the lidar at time t -> world points (N,3), kind (0 ground,1 object)."""
    M, s, yaw = SC.jeep_matrix(t)
    Mn = np.array(M)
    O = Mn[:3, :3] @ LIDAR_LOCAL + Mn[:3, 3]
    az = np.linspace(0, 2 * np.pi, NAZ, endpoint=False) + rng.uniform(0, 2 * np.pi / NAZ)
    ce, se = np.cos(ELEV), np.sin(ELEV)
    d_loc = np.stack([np.outer(ce, np.cos(az)), np.outer(ce, np.sin(az)), np.repeat(se[:, None], NAZ, 1)], -1).reshape(-1, 3)
    D = d_loc @ Mn[:3, :3].T
    n = len(D)
    t_hit = np.full(n, np.inf, np.float32)
    # heightfield march (chunked)
    for c0 in range(0, n, 8000):
        Dc = D[c0:c0 + 8000]
        P = O[None, None, :] + Dc[:, None, :] * STEPS[None, :, None]
        hz = hlook(P[..., 0], P[..., 1])
        below = P[..., 2] < hz
        any_b = below.any(1)
        k = np.argmax(below, 1)
        k1 = np.maximum(k - 1, 0)
        ii = np.arange(len(Dc))
        za, zb = P[ii, k1, 2] - hz[ii, k1], P[ii, k, 2] - hz[ii, k]
        f = np.clip(za / np.maximum(za - zb, 1e-6), 0, 1)
        th = STEPS[k1] + f * (STEPS[k] - STEPS[k1])
        t_hit[c0:c0 + 8000] = np.where(any_b & (k > 0), th, np.inf)
    kind = np.zeros(n, np.int8)
    # vertical cylinders
    for (cx, cy, z0, r, h) in geo['cyl']:
        if (cx - O[0]) ** 2 + (cy - O[1]) ** 2 > (RANGE + 5) ** 2:
            continue
        ox, oy = O[0] - cx, O[1] - cy
        a = D[:, 0] ** 2 + D[:, 1] ** 2
        b = 2 * (ox * D[:, 0] + oy * D[:, 1])
        c = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * c
        ok = disc > 0
        tt = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-9), np.inf)
        zz = O[2] + D[:, 2] * tt
        ok &= (tt > 0) & (zz > z0) & (zz < z0 + h) & (tt < t_hit)
        t_hit = np.where(ok, tt, t_hit); kind = np.where(ok, 1, kind)
    for (cx, cy, cz, r) in geo['sph']:
        oc = O - np.array([cx, cy, cz])
        if np.linalg.norm(oc) > RANGE + r:
            continue
        b = D @ oc
        c = oc @ oc - r * r
        disc = b * b - c
        ok = disc > 0
        tt = np.where(ok, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        ok &= (tt > 0) & (tt < t_hit)
        t_hit = np.where(ok, tt, t_hit); kind = np.where(ok, 1, kind)
    hit = np.isfinite(t_hit) & (t_hit > 1.2)
    P = O + D[hit] * t_hit[hit, None]
    kind = kind[hit]
    # dry grass returns: scatter ground hits upward in grass areas
    g = kind == 0
    dd = np.abs(P[g, 1] - T.road_y(P[g, 0]))
    dens = T.smoothstep(2.7, 3.9, dd)
    P[g, 2] += rng.random(g.sum()) * 0.38 * dens
    noise = rng.normal(0, 0.012, P.shape)
    return (P + noise).astype(np.float32), kind, O


def turbo(v):
    v = np.clip(v, 0, 1)
    r = 0.13572138 + v * (4.61539260 + v * (-42.66032258 + v * (132.13108234 + v * (-152.94239396 + v * 59.28637943))))
    g = 0.09140261 + v * (2.19418839 + v * (4.84296658 + v * (-14.18503333 + v * (4.27729857 + v * 2.82956604))))
    b = 0.10667330 + v * (12.64194608 + v * (-60.58204836 + v * (110.36276771 + v * (-89.90310912 + v * 27.34824973))))
    return np.clip(np.stack([r, g, b], -1), 0, 1)


def seg_camera(name, t, t0, t1):
    u = (t - t0) / (t1 - t0)
    M, s, yaw = SC.jeep_matrix(t)
    if name == 'S5d':
        p, q, _ = SC.cam_at('S5d_rear', t)
        return p, q, 35.0
    if name == 'A':
        ang = math.radians(SC.lerp(200, 290, SC.sm(u)))
        r = SC.lerp(13, 10, u)
        pl = Vector((r * math.cos(ang), r * math.sin(ang), SC.lerp(7.0, 5.0, u)))
        tl = Vector((4.0, 0, 0.5))
        p = M @ pl; tg = M @ tl
        return p, SC.look_rot(p, tg), 28.0
    if name == 'B':
        pl = Vector((SC.lerp(-6, -2, u), SC.lerp(3, 0.5, u), SC.lerp(10, 20, SC.sm(u))))
        tl = Vector((SC.lerp(6, 3, u), 0, 0))
        p = M @ pl; tg = M @ tl
        return p, SC.look_rot(p, tg, roll=math.radians(SC.lerp(0, -25, u))), 26.0
    raise KeyError(name)


def render_frame(t, scans, geo, cam, W, H, beat_t):
    p, q, lens = cam
    R = np.array(q.to_matrix())
    pc0 = np.array(p)
    f_px = lens / 36.0 * max(W, H)
    acc = np.zeros((H, W, 3), np.float32)

    def splat(P, col, size=1):
        X = (P - pc0) @ R
        z = -X[:, 2]
        ok = z > 0.3
        X, col, z = X[ok], col[ok], z[ok]
        u = (W / 2 + f_px * X[:, 0] / z).astype(np.int32)
        v = (H / 2 - f_px * X[:, 1] / z).astype(np.int32)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, col = u[ok], v[ok], col[ok]
        idx = v * W + u
        flat = acc.reshape(-1, 3)
        for ch in range(3):
            np.add.at(flat[:, ch], idx, col[:, ch])
        return u, v

    M, s, yaw = SC.jeep_matrix(t)
    Mn = np.array(M)
    jz = Mn[2, 3]
    jxy = Mn[:2, 3]
    # beat ripple radius
    since = (t - T.D0) % T.BEAT
    ripple_r = since * 55.0
    for (ts, P, kind) in scans:
        age = t - ts
        if age < 0 or age > 0.6:
            continue
        fade = (1 - age / 0.6) ** 1.3
        h = (P[:, 2] - jz + 1.0) / 8.0
        col = turbo(0.18 + 0.75 * h)
        col[kind == 1] = turbo(0.62 + 0.3 * np.clip(h[kind == 1], 0, 1))
        dist = np.linalg.norm(P[:, :2] - jxy, axis=1)
        rip = np.exp(-((dist - ripple_r) / 1.6) ** 2) * 2.0 * math.exp(-since * 2.0)
        inten = (0.16 + 0.5 * rip) * fade * np.where(age < 0.04, 2.0, 1.0)
        splat(P, col * inten[:, None])
    # the jeep itself
    J = geo['jeep'] @ Mn[:3, :3].T + Mn[:3, 3]
    jc = np.where(geo['jeep_tag'][:, None] == 2, np.array([[1.0, 0.55, 0.15]]), np.array([[0.55, 0.85, 1.0]]))
    splat(J.astype(np.float32), jc.astype(np.float32) * 0.10)
    img = cv2.GaussianBlur(acc, (0, 0), 0.8 * W / 1080)
    glow = cv2.GaussianBlur(acc, (0, 0), 7.0 * W / 1080)
    img = img * 1.3 + glow * 1.4
    # laser beams from the lidar head sweeping with the head rotation
    head_ang = 2 * math.pi * (t - T.D0) / T.BEAT
    O = Mn[:3, :3] @ LIDAR_LOCAL + Mn[:3, 3]
    beams = np.zeros_like(img)
    newest = scans[-1] if scans else None
    for (ts, P, kind) in scans[-1:]:
        rel = P[:, :2] - O[:2]
        ang = np.arctan2(rel[:, 1], rel[:, 0]) - yaw
        dang = np.angle(np.exp(1j * (ang - head_ang)))
        sel = np.where(np.abs(dang) < 0.05)[0][::3]
        X0 = (O - pc0) @ R
        for i in sel[:160]:
            X1 = (P[i] - pc0) @ R
            if -X0[2] < 0.3 or -X1[2] < 0.3:
                continue
            u0 = W / 2 + f_px * X0[0] / -X0[2]; v0 = H / 2 - f_px * X0[1] / -X0[2]
            u1 = W / 2 + f_px * X1[0] / -X1[2]; v1 = H / 2 - f_px * X1[1] / -X1[2]
            cv2.line(beams, (int(u0), int(v0)), (int(u1), int(v1)), (0.05, 0.10, 0.35), 1, cv2.LINE_AA)
    img = img + cv2.GaussianBlur(beams, (0, 0), 1.2) * 1.5
    # background: deep blue-black gradient
    yy = np.linspace(0, 1, H)[:, None, None]
    bg = (np.array([0.004, 0.006, 0.014]) * (1 - yy) + np.array([0.010, 0.012, 0.022]) * yy).astype(np.float32)
    img = img + bg
    img = img / (1 + img)                      # soft tonemap
    img = np.clip(img, 0, 1) ** (1 / 2.2)
    out = (img * 255 + 0.5).astype(np.uint8)
    return out[:, :, ::-1]                     # RGB -> BGR for cv2


def main():
    geo_path, outdir, fps, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    segs = sys.argv[6:]
    os.makedirs(outdir, exist_ok=True)
    g = np.load(geo_path)
    geo = {k: g[k] for k in g.files}
    rng = np.random.default_rng(1)
    for sg in segs:
        name, t0, t1 = sg.split(':'); t0 = float(t0); t1 = float(t1)
        frames = [f for f in range(int(math.floor(t0 * fps)), int(math.ceil(t1 * fps)) + 1)]
        scan_dt = 1.0 / 30.0
        scans = []
        ts = t0 - 0.62
        for f in frames:
            t = f / fps
            while ts <= t + 1e-6:
                P, kind, O = scan(ts, geo, rng)
                scans.append((ts, P, kind))
                ts += scan_dt
            scans = [s for s in scans if t - s[0] <= 0.65]
            out = os.path.join(outdir, 'L%s_%05d.png' % (name, f))
            if os.path.exists(out):
                continue
            img = render_frame(t, scans, geo, seg_camera(name, t, t0, t1), W, H, None)
            cv2.imwrite(out, img)
            print('LIDAR', name, f, flush=True)


if __name__ == '__main__':
    main()
