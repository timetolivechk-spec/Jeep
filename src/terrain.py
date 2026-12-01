"""Pure-numpy terrain, road and timeline definitions (shared by Blender scene and the lidar renderer)."""
import numpy as np

# beat grid measured from the first 30 s of Fatboy Slim - Ya Mama (librosa beat track + kick phase)
BEAT = 0.5061169            # 118.55 BPM
BAR = 4 * BEAT
D0 = 0.063                  # first downbeat
T_TOTAL = 30.0


def D(n):
    """time of the n-th bar downbeat."""
    return D0 + n * BAR
CREST_S = 152.0
ROAD_HALF = 2.4


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def road_y(s):
    s = np.asarray(s, float)
    return 6.0 * np.sin(s / 55.0) + 2.5 * np.sin(s / 23.0 + 0.7)


def road_dy(s):
    s = np.asarray(s, float)
    return 6.0 / 55.0 * np.cos(s / 55.0) + 2.5 / 23.0 * np.cos(s / 23.0 + 0.7)


def road_ddy(s):
    s = np.asarray(s, float)
    return -6.0 / 55.0 ** 2 * np.sin(s / 55.0) - 2.5 / 23.0 ** 2 * np.sin(s / 23.0 + 0.7)


def road_h(s):
    s = np.asarray(s, float)
    h = 2.2 * np.sin(s / 70.0) + 1.2 * np.sin(s / 29.0 + 1.0)
    h = h + 3.2 * np.exp(-((s - CREST_S) / 38.0) ** 2)
    h = h - 14.0 * smoothstep(CREST_S + 12, CREST_S + 90, s)
    return h


_rng = np.random.default_rng(7)
_WAVES = []
for k in range(14):
    f = 0.012 * (1.75 ** (k * 0.55))
    a = 1.0 / (1.0 + k * 0.9)
    th = _rng.uniform(0, 2 * np.pi)
    _WAVES.append((f * np.cos(th), f * np.sin(th), a, _rng.uniform(0, 2 * np.pi)))


def fbm(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    v = np.zeros(np.broadcast(x, y).shape)
    for fx, fy, a, ph in _WAVES:
        v += a * np.sin(2 * np.pi * (fx * x + fy * y) + ph)
    return v / 3.0


def bump(s):
    """small road surface undulation for suspension motion."""
    s = np.asarray(s, float)
    return 0.025 * np.sin(s * 1.9) + 0.018 * np.sin(s * 3.7 + 1.3) + 0.012 * np.sin(s * 7.1 + 0.4)


def height(x, y):
    """terrain height at world (x, y). Road runs along x with centre y = road_y(x)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    d = y - road_y(x)
    ad = np.abs(d)
    base = road_h(x)
    nat = base + 0.05 * np.maximum(ad - 3.0, 0) * np.where(d > 0, 1.0, 0.4)
    amp = 0.25 + 5.5 * smoothstep(6.0, 90.0, ad)
    nat = nat + amp * fbm(x, y) + 9.0 * smoothstep(60, 260, ad) * (0.5 + 0.5 * np.sin(x / 90.0 + d / 70.0))
    bed = base - 0.035 * (d / ROAD_HALF) ** 2 + 0.03
    w = smoothstep(ROAD_HALF, ROAD_HALF + 2.2, ad)
    return bed * (1 - w) + nat * w


# ------------------------------------------------------------------ timeline of the jeep
def speed(t):
    """m/s as a function of time: cruise, push the tempo, then slow to a stop on the crest."""
    t = np.asarray(t, float)
    v = 8.5 + 2.5 * smoothstep(D(6), D(7), t) + 4.5 * smoothstep(D(7), D(8), t)
    v = v * (1 - smoothstep(D(12), D(14), t))
    return v


def _cum():
    tt = np.linspace(0, T_TOTAL + 2, 20001)
    v = speed(tt)
    s = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))])
    return tt, s


_TT, _SS = _cum()
S_END = CREST_S - 4.0
S0 = S_END - float(np.interp(T_TOTAL, _TT, _SS))


def s_at(t):
    return S0 + np.interp(t, _TT, _SS)


def jeep_pose(t):
    """returns position (x,y,z), heading yaw, pitch, roll, travelled distance s."""
    s = float(s_at(t))
    x = s
    y = float(road_y(s))
    yaw = float(np.arctan(road_dy(s)))
    hf = float(road_h(s + 1.345 * np.cos(yaw))) + float(bump(s + 1.345))
    hr = float(road_h(s - 1.345 * np.cos(yaw))) + float(bump(s - 1.345))
    z = 0.5 * (hf + hr) + 0.03
    pitch = float(np.arctan2(hf - hr, 2.69))
    roll = 0.012 * np.sin(s * 0.9) + 0.006 * np.sin(s * 2.3)
    return (x, y, z), yaw, pitch, roll, s
