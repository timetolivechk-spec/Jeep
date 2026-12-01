"""Grade Cycles EXR frames + lidar frames into the final edit and encode with the music.

usage: python post.py PLAN.json EXR_DIR LIDAR_DIR OUT_DIR OUT_W OUT_H FPS SKY_ND
SKY_ND: 1 = darken visible sky in post (renders made with full-strength sky), 0 = sky already dimmed in render
"""
import sys, os, json, math
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
import cv2
import OpenEXR
import terrain as T

HAZE = np.array([1.0, 0.80, 0.58], np.float32)


def load_exr(path):
    with OpenEXR.File(path) as e:
        c = None; m = None
        for part in e.parts:
            for k, ch in part.channels.items():
                if k.endswith('Combined'):
                    c = ch.pixels
                elif 'Mist' in k:
                    m = ch.pixels
    rgb = np.ascontiguousarray(c[..., :3], dtype=np.float32)
    return rgb, np.asarray(m, np.float32)


def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def aces(x):
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


_rng = np.random.default_rng(3)


def grade(rgb, mist, sky_nd=True, exposure=1.2, flash=0.0):
    H, W = rgb.shape[:2]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if not sky_nd:
        # final renders: mist depth 7000 m quadratic -> distance; visible sky already dimmed in the render
        dist = 15.0 + 7000.0 * np.sqrt(np.clip(mist, 0, 1))
        sky = (mist >= 0.9999).astype(np.float32)
        skyb = cv2.GaussianBlur(sky, (0, 0), 1.0)
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        grad = ss(0.80, 0.10, yy)
        tint = (np.array([1.06, 0.97, 0.86], np.float32) * (1 - grad[..., None]) +
                np.array([0.90, 0.97, 1.08], np.float32) * grad[..., None])
        rgb = rgb * (1 + (tint - 1) * skyb[..., None])
        f = ((1 - np.exp(-dist / 2500.0)) * 0.55 * (1 - sky))[..., None]
        rgb = rgb * (1 - f) + HAZE * float(np.median(lum[sky > 0.5])) * 0.9 * f if sky.sum() > 50 else rgb
    sky = (mist >= 0.999).astype(np.float32) * ss(0.8, 2.5, lum)
    if sky_nd:
        # graduated highlight ND (like a filter on the lens): darkens only bright pixels, strongest at the top
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        grad = ss(0.80, 0.10, yy)
        lb = cv2.GaussianBlur(lum, (0, 0), W * 0.012)
        nd = 0.80 * grad * ss(0.3, 4.0, lb)
        rgb = rgb * (1 - nd)[..., None]
        skyb = cv2.GaussianBlur(sky, (0, 0), W * 0.01)
        tint = (np.array([1.10, 0.96, 0.80], np.float32) * (1 - grad[..., None]) +
                np.array([0.86, 0.96, 1.12], np.float32) * grad[..., None])
        rgb = rgb * (1 + (tint - 1) * skyb[..., None])
        # aerial perspective on geometry
        f = (np.clip(mist, 0, 1) ** 1.6 * 0.20 * (1 - sky))[..., None]
        rgb = rgb * (1 - f) + HAZE * 0.9 * f
    rgb = rgb * exposure
    # bloom / glare around the sun and bright highlights
    bright = np.maximum(rgb - 1.6, 0)
    bright = np.minimum(bright, 60.0)
    bl = (cv2.GaussianBlur(bright, (0, 0), W * 0.006) * 0.45 + cv2.GaussianBlur(bright, (0, 0), W * 0.03) * 0.35 +
          cv2.GaussianBlur(bright, (0, 0), W * 0.10) * 0.20)
    streak = cv2.GaussianBlur(np.minimum(np.maximum(rgb - 8.0, 0), 400.0), (0, 0), sigmaX=W * 0.18, sigmaY=1.2)
    rgb = rgb + bl * 0.10 + streak * np.array([0.020, 0.016, 0.012], np.float32)
    rgb = rgb + flash
    x = aces(rgb * 0.85)
    x = x + 0.35 * (x * x * (3 - 2 * x) - x)          # gentle S-curve
    # split toning: cool shadows, warm highlights
    l = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sh = (1 - l) ** 3
    x = x + sh[..., None] * np.array([-0.012, 0.004, 0.022], np.float32)
    x = x * (1 + (l ** 2)[..., None] * np.array([0.07, 0.025, -0.06], np.float32))
    # saturation
    l = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    x = l[..., None] + (x - l[..., None]) * 1.12
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    # vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 * 0.7 + ((yy - H / 2) / (H / 2)) ** 2
    x = x * (1 - 0.22 * np.clip(r2 - 0.25, 0, None))[..., None]
    # film grain
    g = _rng.normal(0, 0.010, (H, W)).astype(np.float32)
    x = np.clip(x + g[..., None] * (0.6 + 0.4 * (1 - x)), 0, 1)
    return (x[..., ::-1] * 255 + 0.5).astype(np.uint8)


def main():
    plan, exr_dir, lidar_dir, out_dir = sys.argv[1:5]
    OW, OH, FPS, SKY_ND = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8] == '1'
    os.makedirs(out_dir, exist_ok=True)
    edl = json.load(open(plan))['edl']
    drop = T.D(7)
    last = None
    shard = os.environ.get('SHARD')
    if shard:
        k, n = map(int, shard.split('/'))
        edl = [e for e in edl if e['i'] % n == k]
    for e in edl:
        out = os.path.join(out_dir, 'f_%05d.png' % e['i'])
        if os.path.exists(out):
            continue
        t = e['t']
        if e['kind'] == 'real':
            p = os.path.join(exr_dir, '%s_%04d.exr' % (e['shot'], e['bf']))
            if not os.path.exists(p):
                print('MISSING', p); img = last
            else:
                rgb, mist = load_exr(p)
                flash = 0.0
                if drop <= t < drop + 0.25:
                    flash = 1.8 * math.exp(-(t - drop) / 0.06)
                img = grade(rgb, mist, SKY_ND, flash=flash)
        else:
            p = os.path.join(lidar_dir, 'L%s_%05d.png' % (e['seg'], e['lf']))
            img = cv2.imread(p) if os.path.exists(p) else last
            if img is None:
                print('MISSING', p)
        if img is None:
            continue
        img = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_LANCZOS4 if img.shape[1] < OW else cv2.INTER_AREA)
        cv2.imwrite(out, img)
        last = img
    print('POST DONE', flush=True)


if __name__ == '__main__':
    main()
