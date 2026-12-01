"""Build the full scene, animate the jeep, lidar, wheels, steering wheel and the shot cameras; save .blend.

usage: python scene.py FPS OUT.blend
"""
import sys, math
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
import bpy
from mathutils import Vector, Matrix, Euler, Quaternion
import terrain as T

B = T.BAR


def jeep_matrix(t):
    (x, y, z), yaw, pitch, roll, s = T.jeep_pose(t)
    return Matrix.Translation((x, y, z)) @ Euler((roll, -pitch, yaw), 'XYZ').to_matrix().to_4x4(), s, yaw


def look_rot(cam_pos, target, roll=0.0, up=Vector((0, 0, 1))):
    d = (Vector(target) - Vector(cam_pos)).normalized()
    q = d.to_track_quat('-Z', 'Y')
    if roll:
        q = q @ Quaternion((0, 0, 1), roll)
    return q


# ------------------------------------------------------------------ shot definitions (time ranges in seconds)
def lerp(a, b, t):
    return a + (b - a) * t


def sm(t):
    t = float(min(max(t, 0.0), 1.0))
    return t * t * (3 - 2 * t)


LX = -0.95
LIDAR_C = Vector((LX, 0.0, 1.95))


def hero_local(u):
    """camera around the lidar, u in [0,1] (S1)."""
    az = math.radians(lerp(198, 152, u))
    r = lerp(1.10, 0.92, u)
    hgt = lerp(2.12, 2.26, u)
    p = Vector((LX + r * math.cos(az), r * math.sin(az), hgt))
    tgt = LIDAR_C + Vector((0.45, 0.0, 0.02))
    return p, tgt


D = T.D
SHOTS = [
    # name, t0, t1, lens, fstop (0 = no dof)   -- cuts on bar downbeats of the track
    ('S1_hero', 0.0, D(2), 32, 2.8),
    ('S2_drone', D(2), D(4), 40, 0),
    ('S3_side', D(4), D(6), 32, 2.8),
    # D(6)..D(7): lidar point-cloud view (numpy renderer), drop at D(7)
    ('S5a_front', D(7), D(8), 24, 0),
    ('S5b_wheel', D(8), D(9), 32, 2.8),
    ('S5c_top', D(9), D(10), 30, 0),
    ('S5d_rear', D(10), D(11), 35, 0),      # alternates with lidar view on every beat
    # D(11)..D(12): lidar view
    ('S6_crest', D(12), T.T_TOTAL, 32, 2.8),
]


def _cam_base(name, t):
    """returns world position, world rotation quaternion, focus distance for a shot at time t."""
    t = float(t)
    M, s, yaw = jeep_matrix(t)
    t0 = [x for x in SHOTS if x[0] == name][0][1]
    t1 = [x for x in SHOTS if x[0] == name][0][2]
    u = (t - t0) / (t1 - t0)
    if name == 'S1_hero':
        pl, tl = hero_local(sm(u) * 0.8 + 0.2 * u)
        p, tg = M @ pl, M @ tl
        return p, look_rot(p, tg), (p - M @ LIDAR_C).length
    if name == 'S2_drone':
        ahead = lerp(15.0, 8.5, sm(u)); up = lerp(7.5, 3.0, sm(u)); side = lerp(3.0, 1.2, u)
        sa = s + ahead
        p = Vector((sa, float(T.road_y(sa)) + side, float(T.road_h(sa)) + up))
        tg = M @ Vector((0.4, 0, 1.0))
        return p, look_rot(p, tg), (p - tg).length
    if name == 'S3_side':
        pl = Vector((lerp(3.4, 2.7, u), lerp(4.3, 4.0, u), 1.30)); tl = Vector((lerp(0.2, -0.1, u), 0.25, 1.05))
        p = M @ pl; tg = M @ tl
        # keep camera above local ground
        gz = float(T.height(p.x, p.y)); p.z = max(p.z, gz + 1.0)
        return p, look_rot(p, tg), (p - M @ Vector((0.4, 0.8, 1.1))).length
    if name == 'S5a_front':
        pl = Vector((lerp(5.2, 4.3, u), lerp(-0.9, -0.5, u), 0.62)); tl = Vector((0.9, 0, 0.95))
        p = M @ pl; tg = M @ tl
        return p, look_rot(p, tg, roll=math.radians(lerp(-3, 2, u))), (p - tg).length
    if name == 'S5b_wheel':
        pl = Vector((lerp(2.95, 2.55, u), lerp(2.45, 2.25, u), 0.50)); tl = Vector((1.30, 0.70, 0.42))
        p = M @ pl; tg = M @ tl
        return p, look_rot(p, tg), (p - M @ Vector((1.345, 0.86, 0.36))).length
    if name == 'S5c_top':
        p = M @ Vector((-0.5, 0.0, 15.0))
        rot = Euler((0, 0, yaw + math.radians(lerp(-90, -78, u))), 'XYZ').to_quaternion()
        return p, rot, 15.0
    if name == 'S5d_rear':
        pl = Vector((-6.8, lerp(2.4, 1.6, u), 1.55)); tl = Vector((0.5, 0, 1.25))
        p = M @ pl; tg = M @ tl
        return p, look_rot(p, tg), (p - M @ Vector((-1.0, 0, 1.2))).length
    if name == 'S6_crest':
        # chase from behind-left, then crane in to the lidar hero framing (= S1 start -> seamless loop)
        a = Vector((-7.5, 2.8, 1.9)); at = Vector((0.4, 0, 1.2))
        hp, ht = hero_local(0.0)
        k = sm((u - 0.15) / 0.85)
        mid = Vector((-3.6, 2.6, 3.4))
        # quadratic bezier for position
        pl = (1 - k) ** 2 * a + 2 * (1 - k) * k * mid + k * k * hp
        tl = at.lerp(ht, sm(k))
        p = M @ pl; tg = M @ tl
        return p, look_rot(p, tg), (p - M @ LIDAR_C).length * k + (p - M @ Vector((0, 0, 1.0))).length * (1 - k)
    raise KeyError(name)


# ------------------------------------------------------------------ natural camera motion
SHAKE = {  # pos amplitude (m), rot amplitude (deg), kind
    'S1_hero': (0.006, 0.30, 'car'), 'S2_drone': (0.06, 0.35, 'drone'), 'S3_side': (0.015, 0.45, 'car'),
    'S5a_front': (0.012, 0.55, 'car'), 'S5b_wheel': (0.010, 0.60, 'car'), 'S5c_top': (0.08, 0.30, 'drone'),
    'S5d_rear': (0.014, 0.45, 'car'), 'S6_crest': (0.010, 0.35, 'car')}
_FREQ = {'car': ((1.13, 0.45), (2.71, 0.30), (7.93, 0.17), (13.3, 0.08)),
         'drone': ((0.17, 0.55), (0.41, 0.30), (0.93, 0.15))}


def _wobble(seed, t, kind):
    rng = np.random.default_rng(seed)
    out = np.zeros(6)
    for f, w in _FREQ[kind]:
        ph = rng.uniform(0, 2 * np.pi, 6)
        fr = f * rng.uniform(0.85, 1.15, 6)
        out += w * np.sin(2 * np.pi * fr * t + ph)
    return out


def cam_at(name, t):
    p, q, fd = _cam_base(name, t)
    if name not in SHAKE:
        return p, q, fd
    A, Rdeg, kind = SHAKE[name]
    w = _wobble(sum(map(ord, name)), float(t), kind)
    if kind == 'car':
        k = 0.25 + float(T.speed(t)) / 11.0
        A, Rdeg = A * k, Rdeg * k
    R = q.to_matrix()
    p = p + R @ Vector((w[0] * A, w[1] * A, w[2] * A * 0.6))
    e = Euler((math.radians(w[3] * Rdeg), math.radians(w[4] * Rdeg), math.radians(w[5] * Rdeg * 0.7)), 'XYZ')
    return p, q @ e.to_quaternion(), fd


# ------------------------------------------------------------------ keyframe helpers
def keys(obj, path, index, frames, values):
    if obj.animation_data is None:
        obj.animation_data_create()
    act = obj.animation_data.action
    if act is None:
        act = bpy.data.actions.new(obj.name + 'Action')
        obj.animation_data.action = act
    # Blender 5: layered actions; use the legacy-compatible fcurve_ensure helper
    try:
        fc = act.fcurve_ensure_for_datablock(obj, path, index=index)
    except Exception:
        fc = act.fcurves.new(path, index=index)
    fc.keyframe_points.add(len(frames))
    co = np.empty(2 * len(frames), np.float32); co[0::2] = frames; co[1::2] = values
    fc.keyframe_points.foreach_set('co', co)
    fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), 1, np.int32))  # LINEAR
    fc.update()


def main(fps, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import jeep, env, world
    sc = bpy.context.scene
    world.setup_world(sc)
    world.setup_render(sc, 1080, 1920, spp=8, fps=fps)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5
    env.build()
    root, head, sw, wheels, M = jeep.build()
    nfr = int(round(T.T_TOTAL * fps)) + 1
    sc.frame_start = 1; sc.frame_end = nfr
    frames = np.arange(1, nfr + 2, dtype=np.float32)
    ts = (frames - 1) / fps
    # jeep root
    loc = np.zeros((len(ts), 3)); rot = np.zeros((len(ts), 3)); svals = np.zeros(len(ts)); curv = np.zeros(len(ts))
    for i, t in enumerate(ts):
        (x, y, z), yaw, pitch, roll, s = T.jeep_pose(t)
        loc[i] = (x, y, z); rot[i] = (roll, -pitch, yaw); svals[i] = s
        curv[i] = float(T.road_ddy(s)) / (1 + float(T.road_dy(s)) ** 2) ** 1.5
    root.rotation_mode = 'XYZ'
    for k in range(3):
        keys(root, 'location', k, frames, loc[:, k])
        keys(root, 'rotation_euler', k, frames, rot[:, k])
    # wheels: spin about local Y; front wheels steer
    steer = np.arctan(2.69 * curv)
    for i, w in enumerate(wheels):
        w.rotation_mode = 'XYZ'
        keys(w, 'rotation_euler', 1, frames, svals / jeep.RW)
        if i < 2:
            keys(w, 'rotation_euler', 2, frames, steer)
    # steering wheel turns by itself (ratio 16:1 plus small corrections)
    corr = 0.10 * np.sin(ts * 2.1) + 0.05 * np.sin(ts * 5.3 + 1)
    sw.rotation_mode = 'XYZ'
    sw_rest = sw.rotation_euler.copy()
    # rotate around the column: column axis is the STEER empty's local Z
    sw.rotation_mode = 'QUATERNION'
    base_q = sw_rest.to_quaternion()
    wq = np.zeros((len(ts), 4))
    for i in range(len(ts)):
        q = base_q @ Quaternion((0, 0, 1), -(16 * steer[i] + corr[i]))
        wq[i] = (q.w, q.x, q.y, q.z)
    for k in range(4):
        keys(sw, 'rotation_quaternion', k, frames, wq[:, k])
    # lidar head: one revolution per beat while driving; slows a little at the end but keeps spinning
    rate = 2 * np.pi / T.BEAT * (1.0 - 0.35 * T.smoothstep(T.D(13), T.T_TOTAL, ts))
    ang = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(ts))])
    ang = ang - 2 * np.pi * T.D0 / T.BEAT
    head.rotation_mode = 'XYZ'
    keys(head, 'rotation_euler', 2, frames, ang)

    # cameras
    for (name, t0, t1, lens, fstop) in SHOTS:
        cd = bpy.data.cameras.new(name)
        cd.lens = lens; cd.sensor_width = 36; cd.sensor_fit = 'AUTO'; cd.clip_start = 0.05; cd.clip_end = 12000
        cam = bpy.data.objects.new(name, cd); sc.collection.objects.link(cam)
        cam.rotation_mode = 'QUATERNION'
        f0 = int(math.floor(t0 * fps)) + 1; f1 = int(math.ceil(t1 * fps)) + 2
        fr = np.arange(f0, f1 + 1, dtype=np.float32)
        P = np.zeros((len(fr), 3)); Q = np.zeros((len(fr), 4)); FD = np.zeros(len(fr))
        prev = None
        for i, f in enumerate(fr):
            t = (f - 1) / fps
            p, q, fd = cam_at(name, t)
            if prev is not None and prev.dot(q) < 0:
                q = -q
            prev = q
            P[i] = p; Q[i] = (q.w, q.x, q.y, q.z); FD[i] = fd
        for k in range(3):
            keys(cam, 'location', k, fr, P[:, k])
        for k in range(4):
            keys(cam, 'rotation_quaternion', k, fr, Q[:, k])
        if fstop:
            cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop
            cd.animation_data_create()
            act = bpy.data.actions.new(name + 'DOF'); cd.animation_data.action = act
            try:
                fc = act.fcurve_ensure_for_datablock(cd, 'dof.focus_distance')
            except Exception:
                fc = act.fcurves.new('dof.focus_distance')
            fc.keyframe_points.add(len(fr))
            co = np.empty(2 * len(fr), np.float32); co[0::2] = fr; co[1::2] = FD
            fc.keyframe_points.foreach_set('co', co); fc.update()
        cam['t0'] = t0; cam['t1'] = t1
    sc.camera = bpy.data.objects['S2_drone']
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)
    print('SAVED', out, 'frames', nfr)


if __name__ == '__main__':
    main(int(sys.argv[-2]), sys.argv[-1])
