"""Edit decision list: which source (cycles shot frame / lidar segment frame) every output frame uses."""
import sys, math, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import terrain as T

D = T.D
REAL = [('S1_hero', 0.0, D(2)), ('S2_drone', D(2), D(4)), ('S3_side', D(4), D(6)), ('S5a_front', D(7), D(8)),
        ('S5b_wheel', D(8), D(9)), ('S5c_top', D(9), D(10)), ('S5d_rear', D(10), D(11)), ('S6_crest', D(12), T.T_TOTAL)]
LIDAR = [('A', D(6), D(7)), ('S5d', D(10), D(11)), ('B', D(11), D(12))]


def source(t):
    if D(10) <= t < D(11):
        k = int((t - D(10)) // T.BEAT)
        return ('lidar', 'S5d') if k % 2 == 1 else ('real', 'S5d_rear')
    for n, a, b in LIDAR:
        if n != 'S5d' and a <= t < b:
            return ('lidar', n)
    for n, a, b in REAL:
        if a <= t < b:
            return ('real', n)
    return ('real', 'S6_crest')


def edl(fps):
    out = []
    for i in range(int(round(T.T_TOTAL * fps))):
        t = i / fps
        kind, name = source(t)
        if kind == 'real':
            out.append(dict(i=i, t=t, kind=kind, shot=name, bf=int(round(t * 30)) + 1))
        else:
            out.append(dict(i=i, t=t, kind=kind, seg=name, lf=i))
    return out


if __name__ == '__main__':
    fps = int(sys.argv[1])
    e = edl(fps)
    jobs = {}
    for x in e:
        if x['kind'] == 'real':
            jobs.setdefault(x['shot'], []).append(x['bf'])
    json.dump(dict(edl=e, jobs=jobs), open(sys.argv[2], 'w'))
    print({k: len(v) for k, v in jobs.items()}, 'total real', sum(len(v) for v in jobs.values()),
          'lidar', sum(1 for x in e if x['kind'] == 'lidar'))
