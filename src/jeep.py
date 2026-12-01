"""Procedural model of an old 1998 Jeep Grand Cherokee ZJ 5.9 Limited (dark green, gold trim) built from the
reference photos, with a homemade roof lidar rig.

Local frame: +X forward, +Y left, +Z up, origin on the ground between the axles.
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler
from nx import NB, simple

WB = 2.69
XF, XR = WB / 2, -WB / 2
# dimensions from the factory drawing: L 4550 (bumper to bumper), W 1800, H 1645 (rails), WB 2690, track 1473
NOSE, TAIL = 1.995, -2.304   # front fascia / rear lamp plane (bumpers stick out to 2.167 / -2.383)
RW = 0.36              # 225/70R16
TRACK = 1.473
ZB = 0.345             # sill bottom
BELT = 1.068           # beltline / cowl
ROOF = 1.552
A_LOW = 0.895
GH_AB, GH_AR = 0.845, 0.69
COWL = 0.58
WS_RUN = 0.47
ARCH_R = 0.435
LIDAR_X = -0.95
CLAD_TOP = 0.666       # top of ribbed lower cladding / gold molding
PIN_Z = 1.030          # beltline gold pinstripe

ALL = []
DEBUG = {}


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    ALL.append(obj)
    return obj


def mesh_obj(name, verts, faces, mat=None, smooth=True, parent=None, sharp_angle=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    if smooth:
        me.shade_smooth()
        if sharp_angle:
            me.set_sharp_from_angle(angle=math.radians(sharp_angle))
    ob = bpy.data.objects.new(name, me)
    if mat:
        me.materials.append(mat)
    return link(ob, parent)


def sgnpow(v, p):
    return np.sign(v) * np.abs(v) ** p


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


# ---------------------------------------------------------------- body shape
def corner(x, edge, r, m=2.4):
    if edge > 0:
        u = np.clip((x - (edge - r)) / r, 0, 1)
    else:
        u = np.clip(((edge + r) - x) / r, 0, 1)
    return (1 - u ** m) ** (1 / m)


def low_a(x):
    return A_LOW - 0.13 * (1 - corner(x, NOSE, 0.13)) - 0.10 * (1 - corner(x, TAIL, 0.10))


def low_top(x):
    t = np.clip((x - COWL) / (NOSE - COWL), 0, 1)
    zt = BELT - 0.075 * t ** 1.4
    return zt - 0.05 * (1 - corner(x, NOSE, 0.05)) - 0.03 * (1 - corner(x, TAIL, 0.03))


def low_bot(x):
    return ZB + 0.03 * (1 - corner(x, NOSE, 0.04)) + 0.03 * (1 - corner(x, TAIL, 0.04))


def ws_line(x):
    return BELT + (COWL - x) * ((ROOF - BELT) / WS_RUN)


def rear_line(x):
    return BELT + (x - (TAIL + 0.012)) * ((ROOF - BELT) / 0.09)


def gh_top(x):
    z = smin(np.full_like(np.asarray(x, float), ROOF), ws_line(x), 0.05)
    return smin(z, rear_line(x), 0.035)


def low_half_width(x, z):
    a = float(low_a(np.array(x))); zb = float(low_bot(np.array(x))); zt = float(low_top(np.array(x)))
    zc = 0.5 * (zb + zt); b = 0.5 * (zt - zb)
    v = (z - zc) / b
    n = 12.0 if v > 0 else 5.0
    return a * max(0.0, 1 - abs(v) ** n) ** (1 / n)


def low_ring(x, nring):
    a = low_a(x); zb = low_bot(x); zt = low_top(x)
    zc = 0.5 * (zb + zt); b = 0.5 * (zt - zb)
    t = np.linspace(0, 2 * np.pi, nring, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    n = np.where(s > 0, 12.0, 5.0)
    y = a * sgnpow(c, 2 / n)
    z = zc + b * sgnpow(s, 2 / n)
    y = y * (1 + 0.006 * np.exp(-((z - 0.90) / 0.14) ** 2))
    return np.stack([np.full(nring, x), y, z], 1)


def gh_ring(x, nring):
    z0 = BELT - 0.03
    zt = float(gh_top(np.array([x]))[0])
    t = np.linspace(0, 2 * np.pi, nring, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    n = np.where(s > 0, 10.0, 4.0)
    u = sgnpow(c, 2 / n)
    v = sgnpow(s, 2 / n)
    vv = (v + 1) / 2
    hw = GH_AB + (GH_AR - GH_AB) * vv
    return np.stack([np.full(nring, x), u * hw, z0 + vv * (zt - z0)], 1)


def loft(name, stations, ring_fn, nring, mat, parent):
    verts = []
    for x in stations:
        verts.extend(ring_fn(x, nring).tolist())
    faces = []
    ns = len(stations)
    for i in range(ns - 1):
        for j in range(nring):
            a = i * nring + j; b = i * nring + (j + 1) % nring
            faces.append((a, b, b + nring, a + nring))
    for i in (0, ns - 1):
        ring = np.array(verts[i * nring:(i + 1) * nring])
        verts.append(ring.mean(0).tolist())
        ci = len(verts) - 1
        for j in range(nring):
            faces.append((i * nring + j, i * nring + (j + 1) % nring, ci))
    return mesh_obj(name, verts, faces, mat, True, parent, sharp_angle=35)


def stations_between(x0, x1, end_dense=0.010, mid=0.03, dense_len=0.25):
    xs = [x0]
    x = x0
    while x < x1:
        d = min(x - x0, x1 - x)
        x = min(x + (end_dense if d < dense_len else mid), x1)
        xs.append(x)
    return np.array(xs)


# ---------------------------------------------------------------- materials
GOLD = (0.52, 0.37, 0.13, 1)


def aged_paint(nb, x, y, z, nxx, nyy, nzz, lower=True):
    """dark green pearl, sun-faded clear coat, dust film, rare chips."""
    up = nb.ss(0.30, 0.85, nzz)
    cn = nb.noise(1.6, 5, 0.62)
    cc_fail = nb.mul(up, nb.ss(0.50, 0.58, cn))
    base = (0.0065, 0.022, 0.014, 1)
    col = nb.mixc(nb.mul(cc_fail, 0.85), base, (0.030, 0.050, 0.040, 1))
    rough = nb.mixf(cc_fail, 0.22, 0.62)
    coat = nb.mixf(cc_fail, 0.8, 0.0)
    dn = nb.noise(4.5, 4, 0.55)
    dn2 = nb.noise(28.0, 3, 0.6)
    dust = nb.mul(up, nb.add(0.12, nb.mul(dn, 0.30)))
    if lower:
        dl = nb.mul(nb.ss(0.66, 0.43, z), nb.add(0.15, nb.mul(dn, 0.45)), clamp=True)
        dust = nb.mx(dust, dl)
    dust = nb.mul(dust, nb.add(0.75, nb.mul(dn2, 0.5)), clamp=True)
    dcol = nb.mixc(dn2, (0.15, 0.13, 0.105, 1), (0.21, 0.18, 0.145, 1))
    col = nb.mixc(dust, col, dcol)
    rough = nb.mixf(dust, rough, 0.95)
    coat = nb.mixf(dust, coat, 0.0)
    chip = nb.voronoi(55.0)
    chipn = nb.noise(3.0, 2, 0.5)
    chipm = nb.mul(nb.ss(0.035, 0.015, chip), nb.ss(0.62, 0.70, chipn))
    col = nb.mixc(chipm, col, (0.16, 0.07, 0.03, 1))
    rough = nb.mixf(chipm, rough, 0.85)
    height = nb.mul(chipm, -0.3)
    return col, rough, coat, height, dust


def paint_mat(name, part='lower'):
    """part: lower (main body), cabin (greenhouse), trim (bumpers/flares/mirrors)."""
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    x, y, z = nb.obj_xyz()
    nxx, nyy, nzz = nb.normal_xyz()
    ay = nb.ab(y)
    side = nb.ss(0.55, 0.8, nb.ab(nyy))
    col, rough, coat, height, dust = aged_paint(nb, x, y, z, nxx, nyy, nzz, lower=(part == 'lower'))
    if part in ('lower', 'trim'):
        clad = nb.mul(side, nb.band(z, ZB + 0.02, CLAD_TOP - 0.03, 0.004))
        rib = nb.ss(0.75, 0.95, nb.m('SINE', nb.mul(z, 2 * math.pi / 0.026)))
        height = nb.add(height, nb.mul(nb.mul(clad, rib), -0.8))
        col = nb.mixc(nb.mul(nb.mul(clad, rib), 0.6), col, (0.002, 0.006, 0.004, 1))
    if part == 'lower':
        pin = nb.add(nb.line(z, PIN_Z, 0.0016, 0.0006), nb.line(z, PIN_Z - 0.008, 0.0009, 0.0005))
        pin = nb.mul(nb.mul(pin, side), nb.band(x, TAIL + 0.08, NOSE - 0.10, 0.01))
        col = nb.mixc(pin, col, GOLD)
        rough = nb.mixf(pin, rough, 0.4)
        sl = nb.add(nb.add(nb.line(x, 0.56, 0.0022), nb.line(x, -0.35, 0.0022)), nb.line(x, -1.10, 0.0022))
        sl = nb.mul(sl, nb.mul(side, nb.ss(ZB + 0.03, ZB + 0.06, z)))
        hood = nb.mul(nb.ss(0.5, 0.8, nzz), nb.add(
            nb.mul(nb.line(x, COWL + 0.012, 0.0022), nb.ss(0.86, 0.84, ay)),
            nb.mul(nb.line(ay, 0.82, 0.0022), nb.ss(COWL, COWL + 0.02, x))))
        rearf = nb.mul(nb.ss(-0.55, -0.8, nxx), nb.add(nb.mul(nb.line(ay, 0.73, 0.0022), nb.ss(0.60, 0.62, z)),
                                                       nb.mul(nb.line(z, 0.605, 0.0022), nb.ss(0.75, 0.73, ay))))
        seam = nb.m('ADD', nb.add(sl, hood), rearf, clamp=True)
        col = nb.mixc(seam, col, (0.003, 0.004, 0.003, 1))
        onhood = nb.mul(nb.mul(nb.ss(0.6, 0.85, nzz), nb.ss(COWL, COWL + 0.03, x)), nb.ss(NOSE - 0.02, NOSE - 0.12, x))
        strip = nb.band(ay, 0.0, 0.06, 0.012)
        plateau = nb.band(ay, 0.0, 0.31, 0.022)
        crease = nb.line(ay, 0.63, 0.004, 0.012)
        height = nb.add(height, nb.mul(onhood, nb.add(nb.add(strip, nb.mul(plateau, 1.2)), nb.mul(crease, 0.6))))
        # fuel filler door on the left rear quarter
        fcomb = nb.new('ShaderNodeCombineXYZ')
        nb.set(fcomb.inputs[0], nb.add(x, 1.90)); nb.set(fcomb.inputs[2], nb.sub(z, 0.90))
        fl = nb.new('ShaderNodeVectorMath', operation='LENGTH'); nb.set(fl.inputs[0], fcomb.outputs[0])
        fuel = nb.mul(nb.mul(nb.line(fl.outputs['Value'], 0.085, 0.0018), side), nb.ss(0.0, 0.2, y))
        height = nb.sub(height, fuel)
        col = nb.mixc(fuel, col, (0.003, 0.004, 0.003, 1))
        height = nb.add(height, nb.mul(seam, -1.0))
        normal = nb.bump(height, 0.35, 0.003)
        paint = nb.principled(color=col, rough=rough, metal=0.08, coat=nb.mul(coat, 0.7), coat_rough=0.08, normal=normal)
        inner = nb.mul(nb.mul(nb.ss(0.85, 0.95, nzz), nb.ss(COWL - 0.01, COWL - 0.03, x)),
                       nb.mul(nb.ss(BELT - 0.03, BELT - 0.01, z), nb.ss(0.83, 0.79, ay)))
        dark = nb.principled(color=(0.10, 0.095, 0.09, 1), rough=0.8)
        nb.output(nb.mixs(inner, paint, dark))
        return mat
    if part == 'trim':
        normal = nb.bump(height, 0.35, 0.003)
        nb.output(nb.principled(color=col, rough=rough, metal=0.08, coat=nb.mul(coat, 0.7), coat_rough=0.08, normal=normal))
        return mat

    # ---- greenhouse: glass masks, black B/C pillars and window trim
    roofm = nb.mul(nb.ss(0.90, 0.97, nzz), nb.band(x, -2.10, -0.08, 0.03))
    ribs = nb.add(nb.add(nb.line(ay, 0.15, 0.008, 0.012), nb.line(ay, 0.33, 0.008, 0.012)), nb.line(ay, 0.50, 0.008, 0.012))
    height = nb.sub(height, nb.mul(nb.mul(roofm, ribs), 0.9))
    normal = nb.bump(height, 0.35, 0.003)
    paint = nb.principled(color=col, rough=rough, metal=0.08, coat=nb.mul(coat, 0.7), coat_rough=0.08, normal=normal)
    slope = (ROOF - BELT) / WS_RUN
    zr = nb.band(z, BELT + 0.035, ROOF - 0.05, 0.003)
    ws_e = nb.add(nb.add(z, nb.mul(x, slope)), -(BELT + COWL * slope) + 0.068)
    front_ok = nb.ss(0.004, -0.004, ws_e)
    rear_e = nb.sub(nb.sub(z, BELT), nb.mul(nb.sub(x, TAIL + 0.012), (ROOF - BELT) / 0.09))
    rear_ok = nb.ss(0.004, -0.004, nb.add(rear_e, 0.06))
    xm = nb.add(nb.add(nb.band(x, -0.315, COWL, 0.003), nb.band(x, -1.06, -0.385, 0.003)),
                nb.band(x, -1.99, -1.15, 0.003))
    side_glass = nb.mul(nb.mul(nb.mul(side, zr), nb.mul(xm, front_ok)), rear_ok)
    tumble = nb.sub(0.755, nb.mul(nb.sub(z, BELT), 0.32))
    fw = nb.ss(0.22, 0.42, nxx)
    wsg = nb.mul(nb.mul(fw, nb.ss(0.004, -0.004, nb.sub(ay, tumble))), nb.band(z, BELT + 0.02, ROOF - 0.06, 0.003))
    rw = nb.ss(-0.25, -0.45, nxx)
    rg = nb.mul(nb.mul(rw, nb.ss(0.004, -0.004, nb.sub(ay, 0.60))), nb.band(z, BELT + 0.05, ROOF - 0.06, 0.003))
    glass_m = nb.m('ADD', nb.add(side_glass, wsg), rg, clamp=True)
    zr2 = nb.band(z, BELT + 0.02, ROOF - 0.036, 0.003)
    xm2 = nb.band(x, -2.02, COWL + 0.01, 0.003)
    trim_side = nb.mul(nb.mul(side, zr2), nb.mul(xm2, nb.mul(nb.ss(0.004, -0.004, nb.sub(ws_e, 0.018)),
                                                                nb.ss(0.004, -0.004, nb.add(rear_e, 0.045)))))
    wst = nb.mul(nb.mul(fw, nb.ss(0.004, -0.004, nb.sub(ay, nb.add(tumble, 0.022)))), nb.band(z, BELT + 0.005, ROOF - 0.045, 0.003))
    rgt = nb.mul(nb.mul(rw, nb.ss(0.004, -0.004, nb.sub(ay, 0.62))), nb.band(z, BELT + 0.035, ROOF - 0.045, 0.003))
    vent = nb.mul(nb.mul(side, zr), nb.line(x, -0.88, 0.009, 0.002))
    trim = nb.m('ADD', nb.add(nb.add(trim_side, wst), rgt), vent, clamp=True)
    glass_m = nb.mul(glass_m, nb.inv(vent))
    DEBUG.update(nb=nb, glass_m=glass_m)

    # thin-wall principled glass (denoises cleanly), darker privacy tint at the rear
    tint = nb.mixc(nb.ss(-0.30, -0.50, x), (0.62, 0.68, 0.66, 1), (0.30, 0.33, 0.32, 1))
    gl = nb.new('ShaderNodeBsdfPrincipled')
    nb.set(gl.inputs['Base Color'], tint)
    nb.set(gl.inputs['Transmission Weight'], 1.0)
    nb.set(gl.inputs['Roughness'], nb.add(0.03, nb.mul(nb.mul(nb.ss(0.3, 0.8, nzz), nb.noise(6, 3, 0.6)), 0.12)))
    nb.set(gl.inputs['IOR'], 1.52)
    gl.inputs['Thin Wall'].default_value = True
    glass = gl.outputs[0]
    black = nb.principled(color=(0.008, 0.008, 0.008, 1), rough=0.5, coat=0.3, coat_rough=0.2)
    sh = nb.mixs(trim, paint, black)
    sh = nb.mixs(glass_m, sh, glass)
    nb.output(sh)
    return mat


def gold_mat(name='gold'):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    n = nb.noise(18, 3, 0.6)
    col = nb.mixc(nb.mul(nb.ss(0.4, 0.7, n), 0.6), GOLD, (0.30, 0.25, 0.18, 1))
    nb.output(nb.principled(color=col, metal=0.85, rough=nb.add(0.30, nb.mul(n, 0.25))))
    return mat


def tire_mat():
    mat = bpy.data.materials.new('tire')
    nb = NB(mat)
    x, y, z = nb.obj_xyz()
    r = nb.m('SQRT', nb.add(nb.mul(x, x), nb.mul(z, z)))
    ang = nb.m('ARCTAN2', z, x)
    tread = nb.ss(RW - 0.030, RW - 0.016, r)
    a1 = nb.m('SINE', nb.mul(ang, 38))
    a2 = nb.m('SINE', nb.add(nb.mul(ang, 38), 1.6))
    lat = nb.m('SINE', nb.mul(y, 55))
    blocks = nb.mixf(nb.ss(-0.1, 0.1, lat), nb.ss(-0.3, 0.3, a1), nb.ss(-0.3, 0.3, a2))
    groove = nb.ss(0.05, 0.12, nb.ab(nb.m('SINE', nb.mul(y, 27.5))))
    h = nb.mul(tread, nb.mul(blocks, groove))
    sipe = nb.mul(tread, nb.ss(0.97, 1.0, nb.m('SINE', nb.mul(ang, 190))))
    h = nb.sub(h, nb.mul(sipe, 0.4))
    dn = nb.noise(7, 4, 0.55)
    dust = nb.mul(nb.add(nb.mul(tread, 0.35), 0.12), nb.add(0.35, nb.mul(dn, 0.7)), clamp=True)
    col = nb.mixc(dust, (0.014, 0.014, 0.014, 1), (0.15, 0.13, 0.10, 1))
    col = nb.mixc(nb.mul(nb.inv(h), nb.mul(tread, 0.5)), col, (0.010, 0.010, 0.010, 1))
    nb.output(nb.principled(color=col, rough=nb.mixf(dust, 0.72, 0.98), normal=nb.bump(h, 0.9, 0.012), spec=0.35))
    return mat


def lattice_rim_mat():
    """gold 'snowflake' lattice wheel face with real holes (transparent) on a disc mesh."""
    mat = bpy.data.materials.new('rim_lattice')
    nb = NB(mat)
    x, y, z = nb.obj_xyz()
    r = nb.m('SQRT', nb.add(nb.mul(x, x), nb.mul(z, z)))
    ang = nb.m('ARCTAN2', z, x)
    u = nb.mul(ang, 10 / (2 * math.pi))
    k = 1.0 / 0.095
    a = nb.add(u, nb.mul(r, k)); b = nb.sub(u, nb.mul(r, k))
    da = nb.ab(nb.sub(nb.m('FRACT', nb.add(a, 0.5)), 0.5))
    db = nb.ab(nb.sub(nb.m('FRACT', nb.add(b, 0.5)), 0.5))
    w = nb.add(0.10, nb.mul(nb.ss(0.17, 0.09, r), 0.05))
    web = nb.mx(nb.ss(nb.add(w, 0.025), w, da), nb.ss(nb.add(w, 0.025), w, db))
    ring = nb.line(r, 0.128, 0.006, 0.003)
    hole = nb.mul(nb.inv(nb.m('ADD', web, ring, clamp=True)), nb.band(r, 0.082, 0.172, 0.004))
    DEBUG['hole'] = hole
    dn = nb.noise(10, 4, 0.6)
    dust = nb.mul(nb.add(dn, -0.45), 1.2, clamp=True)
    col = nb.mixc(nb.mul(dust, 0.7), GOLD, (0.16, 0.12, 0.08, 1))
    lip = nb.ss(0.176, 0.182, r)
    col = nb.mixc(lip, col, (0.55, 0.50, 0.42, 1))
    gold = nb.principled(color=col, metal=nb.mixf(dust, 0.85, 0.3), rough=nb.mixf(dust, 0.32, 0.8),
                         normal=nb.bump(nb.sub(1.0, hole), 0.6, 0.006))
    tr = nb.new('ShaderNodeBsdfTransparent')
    nb.output(nb.mixs(hole, gold, tr.outputs[0]))
    return mat


def plastic_mat(name='plastic', c=0.022):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    _, _, nzz = nb.normal_xyz()
    f = nb.mul(nb.ss(0.2, 0.9, nzz), nb.noise(4, 3, 0.6))
    col = nb.mixc(f, (c, c, c, 1), (0.14, 0.13, 0.12, 1))
    nb.output(nb.principled(color=col, rough=nb.mixf(f, 0.55, 0.85), normal=nb.bump(nb.noise(120, 2, 0.5), 0.08, 0.002)))
    return mat


def rusty_steel_mat():
    mat = bpy.data.materials.new('rack_steel')
    nb = NB(mat)
    rn = nb.noise(9, 4, 0.65)
    rust = nb.ss(0.46, 0.60, rn)
    col = nb.mixc(rust, (0.025, 0.025, 0.027, 1), (0.30, 0.11, 0.035, 1))
    nb.output(nb.principled(color=col, metal=nb.mixf(rust, 0.6, 0.0), rough=nb.mixf(rust, 0.45, 0.9),
                            normal=nb.bump(nb.mul(rust, nb.noise(50, 3, 0.6)), 0.4, 0.002)))
    return mat


def lidar_window_mat():
    mat = bpy.data.materials.new('lidar_window')
    nb = NB(mat)
    lw = nb.new('ShaderNodeLayerWeight'); nb.set(lw.inputs['Blend'], 0.35)
    col = nb.mixc(lw.outputs['Facing'], (0.02, 0.01, 0.03, 1), (0.25, 0.08, 0.35, 1))
    nb.output(nb.principled(color=col, rough=0.06, coat=1.0, coat_rough=0.02, spec=0.8))
    return mat


def lens_mat(name, tint, haze=0.08, flutes=0.0):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    x, y, z = nb.obj_xyz()
    gl = nb.new('ShaderNodeBsdfGlossy'); nb.set(gl.inputs['Roughness'], haze)
    if flutes:
        fl = nb.m('SINE', nb.mul(y, flutes))
        nb.set(gl.inputs['Normal'], nb.bump(fl, 0.15, 0.002))
    tr = nb.new('ShaderNodeBsdfTransparent'); nb.set(tr.inputs['Color'], (*tint, 1))
    fres = nb.new('ShaderNodeFresnel'); nb.set(fres.inputs['IOR'], 1.5)
    dustm = nb.mul(nb.noise(9, 3, 0.6), 0.18)
    nb.output(nb.mixs(nb.add(fres.outputs[0], dustm), tr.outputs[0], gl.outputs[0]))
    return mat


# ---------------------------------------------------------------- primitives (geometry baked in parent space)
def _finish(name, bm, mat, parent, bevel, segs, loc, rot, sharp=45):
    me = bpy.data.meshes.new(name)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Euler(rot).to_matrix())
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector(loc))
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    if mat:
        me.materials.append(mat)
    link(ob, parent)
    if bevel > 0:
        md = ob.modifiers.new('bev', 'BEVEL'); md.width = bevel; md.segments = segs; md.limit_method = 'NONE'
    me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(sharp))
    return ob


def box(name, size, loc, mat, parent, bevel=0.0, rot=(0, 0, 0), segs=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    return _finish(name, bm, mat, parent, bevel, segs, loc, rot, sharp=50 if bevel else 30)


def cyl(name, r, h, loc, mat, parent, axis='Z', segs=48, rot=None, bevel=0.0, r2=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r if r2 is None else r2, depth=h)
    if rot is None:
        rot = {'Z': (0, 0, 0), 'Y': (math.pi / 2, 0, 0), 'X': (0, math.pi / 2, 0)}[axis]
    return _finish(name, bm, mat, parent, bevel, 2, loc, rot, sharp=40)


def revolve(name, profile, segs, mat, parent, axis='Y'):
    verts = []
    n = len(profile)
    for i in range(segs):
        a = 2 * math.pi * i / segs
        for (r, h) in profile:
            verts.append((r * math.cos(a), h, r * math.sin(a)) if axis == 'Y' else (r * math.cos(a), r * math.sin(a), h))
    faces = []
    for i in range(segs):
        i2 = (i + 1) % segs
        for j in range(n - 1):
            faces.append((i * n + j, i * n + j + 1, i2 * n + j + 1, i2 * n + j))
    return mesh_obj(name, verts, faces, mat, True, parent, sharp_angle=50)


def disc(name, r0, r1, dish, mat, parent, segs=96, rings=12, y=0.0, sy=1):
    verts, faces = [], []
    for i in range(segs):
        a = 2 * math.pi * i / segs
        for j in range(rings + 1):
            r = r0 + (r1 - r0) * j / rings
            verts.append((r * math.cos(a), y - sy * dish * (1 - (r - r0) / (r1 - r0)), r * math.sin(a)))
    for i in range(segs):
        i2 = (i + 1) % segs
        for j in range(rings):
            faces.append((i * (rings + 1) + j, i * (rings + 1) + j + 1, i2 * (rings + 1) + j + 1, i2 * (rings + 1) + j))
    return mesh_obj(name, verts, faces, mat, True, parent)


def frame_from(xa, ya, za):
    return Matrix((xa, ya, za)).transposed().to_euler()


def text_obj(name, body, size, loc, rot, mat, parent, align='CENTER', extrude=0.0012, shear=0.0):
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body; cu.size = size; cu.extrude = extrude; cu.align_x = align; cu.align_y = 'CENTER'
    cu.bevel_depth = 0.0003
    cu.shear = shear
    ob = bpy.data.objects.new(name, cu)
    ob.location = loc; ob.rotation_euler = rot
    cu.materials.append(mat)
    return link(ob, parent)


def curve_tube(name, pts, r, mat, parent, res=12):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = r; cu.bevel_resolution = 3; cu.resolution_u = res
    sp = cu.splines.new('BEZIER'); sp.bezier_points.add(len(pts) - 1)
    for bp, p in zip(sp.bezier_points, pts):
        bp.co = p; bp.handle_left_type = bp.handle_right_type = 'AUTO'
    ob = bpy.data.objects.new(name, cu)
    cu.materials.append(mat)
    return link(ob, parent)


# ---------------------------------------------------------------- build
def build():
    root = bpy.data.objects.new('JEEP', None)
    link(root)
    M = {}
    M['paint'] = paint_mat('paint_body', 'lower')
    M['cabin'] = paint_mat('paint_cabin', 'cabin')
    M['trim'] = paint_mat('paint_trim', 'trim')
    M['gold'] = gold_mat()
    M['liner'] = simple('liner', (0.010, 0.010, 0.010), rough=0.9)
    M['chrome'] = simple('chrome', (0.78, 0.78, 0.78), rough=0.12, metal=1.0)
    M['plastic'] = plastic_mat()
    M['rubber'] = plastic_mat('rubber', 0.012)
    M['grille'] = simple('grille', (0.006, 0.012, 0.009), rough=0.45, coat=0.1)
    M['tire'] = tire_mat(); M['rim'] = lattice_rim_mat()
    M['alu'] = simple('alu', (0.70, 0.70, 0.72), rough=0.32, metal=1.0)
    M['lw'] = lidar_window_mat()
    M['steel'] = rusty_steel_mat()
    M['strap'] = simple('strap', (0.75, 0.20, 0.02), rough=0.8)
    M['tape'] = simple('duct_tape', (0.42, 0.42, 0.41), rough=0.45, metal=0.3)
    M['cable'] = simple('cable', (0.015, 0.015, 0.015), rough=0.55)
    M['seat'] = simple('leather', (0.20, 0.19, 0.17), rough=0.55)
    M['dash'] = simple('dash', (0.035, 0.035, 0.034), rough=0.7)
    M['lens'] = lens_mat('head_lens', (0.92, 0.92, 0.90), haze=0.05, flutes=260)
    M['lens_old'] = lens_mat('head_lens_old', (0.80, 0.74, 0.58), haze=0.28, flutes=260)
    M['amber'] = lens_mat('amber_lens', (0.95, 0.40, 0.04), haze=0.08, flutes=300)
    M['red'] = lens_mat('tail_lens', (0.55, 0.02, 0.01), haze=0.1, flutes=200)
    M['reflector'] = simple('reflector', (0.85, 0.85, 0.85), rough=0.08, metal=1.0)
    M['amber_in'] = simple('amber_in', (0.9, 0.35, 0.02), rough=0.3, emit=(1.0, 0.45, 0.05), emit_str=0.3)
    M['red_in'] = simple('red_in', (0.5, 0.02, 0.01), rough=0.3, emit=(1.0, 0.05, 0.02), emit_str=0.4)
    M['bulb'] = simple('bulb', (0.9, 0.85, 0.7), emit=(1.0, 0.84, 0.60), emit_str=1.5)
    M['bulb_dim'] = simple('bulb_dim', (0.9, 0.85, 0.7), emit=(1.0, 0.70, 0.40), emit_str=0.3)
    M['mesh'] = simple('blackmesh', (0.008, 0.008, 0.008), rough=0.7)
    M['clear'] = lens_mat('clear_lens', (0.85, 0.85, 0.83), haze=0.12, flutes=200)
    M['white_in'] = simple('white_in', (0.7, 0.7, 0.68), rough=0.25, metal=0.6)
    M['exhaust'] = simple('exhaust', (0.06, 0.045, 0.035), rough=0.6, metal=0.5)

    # ---- body
    lb = loft('body_lower', stations_between(TAIL, NOSE), low_ring, 144, M['paint'], root)
    for i, xc in enumerate((XF, XR)):
        cut = cyl('archcut%d' % i, ARCH_R, 2.4, (xc, 0, RW + 0.01), M['liner'], None, axis='Y', segs=96)
        cut.hide_render = True; cut.hide_viewport = True
        md = lb.modifiers.new('arch%d' % i, 'BOOLEAN'); md.object = cut; md.operation = 'DIFFERENCE'
        md.solver = 'EXACT'; md.material_mode = 'TRANSFER'
    # bake the arch cuts into the mesh (cutters are not parented: must not be re-evaluated while driving)
    dg = bpy.context.evaluated_depsgraph_get()
    baked = bpy.data.meshes.new_from_object(lb.evaluated_get(dg))
    old = lb.data
    lb.modifiers.clear()
    lb.data = baked
    bpy.data.meshes.remove(old)
    for i in range(2):
        bpy.data.objects.remove(bpy.data.objects['archcut%d' % i])
    loft('body_cabin', stations_between(TAIL + 0.03, COWL, 0.007, 0.022, 0.2), gh_ring, 144, M['cabin'], root)

    # ---- wheel-arch lips (subtle flares, body colour)
    for xc, big in ((XF, 0.030), (XR, 0.040)):
        for sy in (1, -1):
            verts, faces = [], []
            na, nc = 72, 10
            for i in range(na):
                th = math.radians(4 + 172 * i / (na - 1))
                cx, cz = math.cos(th), math.sin(th)
                for j in range(nc):
                    ph = 2 * math.pi * j / nc
                    rr = ARCH_R + 0.012 + big * 0.45 * math.cos(ph)
                    yy = sy * (A_LOW - 0.006 + big * 0.40 * math.sin(ph))
                    verts.append((xc + rr * cx, yy, RW + 0.01 + rr * cz))
            for i in range(na - 1):
                for j in range(nc):
                    a = i * nc + j; b = i * nc + (j + 1) % nc
                    faces.append((a, b, b + nc, a + nc))
            mesh_obj('arch_lip', verts, faces, M['trim'], True, root)

    # ---- front bumper with gold stripe and black guards, lower valance
    box('bumper_f', (0.24, 1.80, 0.30), (NOSE + 0.05, 0, 0.505), M['trim'], root, bevel=0.06, segs=4)
    box('bumper_f_stripe', (0.004, 1.62, 0.011), (NOSE + 0.171, 0, 0.600), M['gold'], root)
    for sy in (1, -1):
        box('bumper_stripe_wrap', (0.24, 0.004, 0.011), (NOSE + 0.03, sy * 0.902, 0.600), M['gold'], root)
        box('bumper_guard', (0.07, 0.11, 0.16), (NOSE + 0.19, sy * 0.40, 0.505), M['rubber'], root, bevel=0.025)
    box('valance_f', (0.18, 1.62, 0.06), (NOSE + 0.04, 0, 0.365), M['plastic'], root, bevel=0.02)
    box('bumper_intake', (0.012, 0.86, 0.075), (NOSE + 0.168, 0, 0.435), M['mesh'], root, bevel=0.01)
    box('plate_recess', (0.010, 0.50, 0.11), (NOSE + 0.169, 0, 0.525), M['trim'], root, bevel=0.006)
    for sy in (1, -1):
        box('fog_housing', (0.02, 0.17, 0.075), (NOSE + 0.165, sy * 0.66, 0.44), M['mesh'], root, bevel=0.01)
        box('fog_refl', (0.01, 0.15, 0.06), (NOSE + 0.172, sy * 0.66, 0.44), M['reflector'], root, bevel=0.008)
        box('fog_lens', (0.008, 0.155, 0.064), (NOSE + 0.180, sy * 0.66, 0.44), M['lens_old'], root, bevel=0.006)

    # ---- grille (7 slots) and lamps
    gz0, gz1 = 0.700, 0.905
    gw = 1.00
    box('grille_frame', (0.05, gw + 0.04, gz1 - gz0 + 0.03), (NOSE - 0.01, 0, 0.5 * (gz0 + gz1)), M['grille'], root, bevel=0.012)
    box('grille_hole', (0.05, gw - 0.02, gz1 - gz0 - 0.03), (NOSE + 0.005, 0, 0.5 * (gz0 + gz1)), M['mesh'], root)
    for k in range(8):
        yy = -0.5 * (gw - 0.05) + k * (gw - 0.05) / 7
        box('grille_bar', (0.06, 0.036, gz1 - gz0), (NOSE + 0.022, yy, 0.5 * (gz0 + gz1)), M['grille'], root, bevel=0.012)
    for zz in (gz0 + 0.008, gz1 - 0.008):
        box('grille_rail', (0.06, gw, 0.022), (NOSE + 0.022, 0, zz), M['grille'], root, bevel=0.008)
    for sy in (1, -1):
        hy = sy * 0.655
        box('head_housing', (0.06, 0.29, 0.15), (NOSE - 0.012, hy, 0.835), M['reflector'], root, bevel=0.01)
        cyl('bulb', 0.014, 0.03, (NOSE + 0.02, hy, 0.835), M['bulb'] if sy > 0 else M['bulb_dim'], root, axis='X', segs=12)
        box('head_lens', (0.012, 0.28, 0.14), (NOSE + 0.034, hy, 0.835), M['lens'] if sy > 0 else M['lens_old'], root, bevel=0.004)
        box('amber_in', (0.03, 0.27, 0.055), (NOSE + 0.005, hy, 0.728), M['amber_in'], root, bevel=0.006)
        box('amber_lens', (0.012, 0.285, 0.062), (NOSE + 0.030, hy, 0.728), M['amber'], root, bevel=0.004)
        box('amber_side', (0.13, 0.012, 0.062), (NOSE - 0.04, sy * 0.885, 0.728), M['amber'], root, bevel=0.004)
        box('amber_side_in', (0.12, 0.01, 0.055), (NOSE - 0.04, sy * 0.875, 0.728), M['amber_in'], root)
        box('marker', (0.04, 0.006, 0.028), (XF - 0.58, sy * (A_LOW + 0.002), 0.71), M['amber'], root, bevel=0.008)
        box('marker_in', (0.035, 0.004, 0.022), (XF - 0.58, sy * (A_LOW - 0.001), 0.71), M['amber_in'], root)
    # hood louvers (5.9 Limited heat extractors)
    for sy in (1, -1):
        for k in range(9):
            xx = 1.38 + k * 0.034
            zz = float(low_top(np.array(xx))) + 0.004
            box('louver', (0.011, 0.24, 0.008), (xx, sy * 0.40, zz), M['trim'], root, rot=(0, -0.45, 0))
        zz0 = float(low_top(np.array(1.516)))
        box('louver_recess', (0.32, 0.25, 0.004), (1.516, sy * 0.40, zz0 + 0.0008), M['mesh'], root, rot=(0, 0.05, 0))
    for sy in (1, -1):
        box('wiper', (0.010, 0.52, 0.010), (COWL - 0.03, sy * 0.22 - 0.06, BELT + 0.04), M['plastic'], root,
            rot=(0, -0.80, 0.06 * sy))
    for sy in (1, -1):
        box('mirror', (0.11, 0.075, 0.17), (0.48, sy * 1.0, 1.15), M['trim'], root, bevel=0.03, segs=4)
        box('mirror_glass', (0.005, 0.07, 0.14), (0.43, sy * 1.0, 1.15), M['reflector'], root, bevel=0.01)
        box('mirror_arm', (0.08, 0.12, 0.05), (0.50, sy * 0.92, 1.12), M['trim'], root, bevel=0.015)
    for sy in (1, -1):
        for xx in (-0.17, -1.00):
            yy = low_half_width(xx, 0.995) + 0.004
            box('handle', (0.17, 0.028, 0.038), (xx, sy * yy, 0.995), M['plastic'], root, bevel=0.009)
    # side moldings with gold insert at the top of the ribbed cladding
    for sy in (1, -1):
        for (xa, xb) in ((XF - ARCH_R - 0.04, XR + ARCH_R + 0.05), (XR - ARCH_R - 0.06, TAIL + 0.05),
                         (NOSE - 0.05, XF + ARCH_R + 0.04)):
            L = xa - xb; xm = 0.5 * (xa + xb)
            yy = low_half_width(xm, CLAD_TOP)
            box('molding', (L, 0.016, 0.034), (xm, sy * (yy + 0.004), CLAD_TOP), M['trim'], root, bevel=0.006)
            box('molding_gold', (L - 0.01, 0.004, 0.009), (xm, sy * (yy + 0.0125), CLAD_TOP + 0.002), M['gold'], root)
    for sy in (1, -1):
        # banded tail lamp: red / amber / white (reverse), wrapping round the corner
        for (z0, z1, lm, im) in ((0.925, 1.04, M['red'], M['red_in']), (0.865, 0.925, M['amber'], M['amber_in']),
                                 (0.78, 0.865, M['clear'], M['white_in'])):
            zc, hz = 0.5 * (z0 + z1), z1 - z0
            box('tail_in', (0.03, 0.14, hz - 0.006), (TAIL + 0.012, sy * 0.80, zc), im, root, bevel=0.004)
            box('tail_lens', (0.012, 0.15, hz - 0.002), (TAIL - 0.006, sy * 0.80, zc), lm, root, bevel=0.003)
            box('tail_side', (0.12, 0.012, hz - 0.002), (TAIL + 0.07, sy * 0.885, zc), lm, root, bevel=0.003)
            box('tail_side_in', (0.11, 0.01, hz - 0.006), (TAIL + 0.07, sy * 0.875, zc), im, root)
    box('bumper_r', (0.18, 1.78, 0.28), (TAIL + 0.011, 0, 0.50), M['trim'], root, bevel=0.05, segs=4)
    box('bumper_r_stripe', (0.004, 1.60, 0.010), (TAIL - 0.081, 0, 0.585), M['gold'], root)
    box('step_pad', (0.11, 1.10, 0.018), (TAIL - 0.03, 0, 0.642), M['rubber'], root, bevel=0.006)
    box('plate_recess_r', (0.01, 0.40, 0.17), (TAIL - 0.004, 0, 0.80), M['plastic'], root, bevel=0.01)
    box('liftgate_handle', (0.016, 0.16, 0.04), (TAIL - 0.008, 0, 0.675), M['plastic'], root, bevel=0.01)
    cyl('exhaust', 0.032, 0.34, (TAIL + 0.08, -0.52, 0.31), M['exhaust'], root, axis='X', segs=20)
    cyl('exhaust_in', 0.026, 0.02, (TAIL - 0.085, -0.52, 0.31), M['liner'], root, axis='X', segs=20)
    # mast antenna on the right front fender
    cyl('antenna_base', 0.012, 0.03, (0.66, -0.80, float(low_top(np.array(0.66))) + 0.012), M['plastic'], root, segs=12)
    cyl('antenna', 0.0025, 0.78, (0.62, -0.80, float(low_top(np.array(0.66))) + 0.40), M['chrome'], root, segs=8,
        rot=(0, -0.10, 0))

    # ---- badges (gold, factory)
    Xr = frame_from((0, -1, 0), (0, 0, 1), (-1, 0, 0))
    text_obj('badge_gc_r', 'Grand Cherokee', 0.052, (TAIL - 0.004, 0.46, 0.72), Xr, M['gold'], root, shear=0.18)
    text_obj('badge_59_r', '5.9 LIMITED', 0.040, (TAIL - 0.004, -0.47, 0.72), Xr, M['gold'], root)
    for sy in (1, -1):
        R = frame_from((-sy, 0, 0), (0, 0, 1), (0, sy, 0))
        yy = low_half_width(0.95, 0.89) + 0.003
        text_obj('badge_gc', 'Grand Cherokee', 0.046, (0.95, sy * yy, 0.905), R, M['gold'], root, shear=0.18)
        text_obj('badge_lim', '5.9 LIMITED', 0.022, (0.95, sy * yy, 0.872), R, M['gold'], root)
    hz = float(low_top(np.array(NOSE - 0.05)))
    Rj = (Matrix.Rotation(math.radians(55), 4, 'Y') @ Matrix.Rotation(math.pi / 2, 4, 'Z')).to_euler()
    text_obj('badge_jeep', 'Jeep', 0.062, (NOSE - 0.028, 0, hz - 0.012), Rj, M['gold'], root)

    # ---- roof rails & crossbars (black)
    for sy in (1, -1):
        box('rail', (1.70, 0.032, 0.026), (-1.07, sy * 0.58, ROOF + 0.060), M['plastic'], root, bevel=0.008)
        for xx in (-0.24, -1.90):
            box('rail_foot', (0.09, 0.05, 0.07), (xx, sy * 0.58, ROOF + 0.028), M['plastic'], root, bevel=0.012)
    for xx in (-0.62, -1.55):
        box('crossbar', (0.045, 1.20, 0.024), (xx, 0, ROOF + 0.086), M['plastic'], root, bevel=0.008)

    # ---- homemade lidar rack
    rz = ROOF + 0.118
    for sy in (1, -1):
        box('rack_tube', (1.16, 0.04, 0.04), (-1.08, sy * 0.20, rz), M['steel'], root)
        for xx in (-0.62, -1.55):
            for dx in (-0.032, 0.032):
                cyl('ubolt', 0.006, 0.12, (xx + dx, sy * 0.20, rz - 0.035), M['steel'], root)
    box('rack_plate', (0.34, 0.34, 0.008), (LIDAR_X, 0, rz + 0.024), M['alu'], root, bevel=0.003)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl('bolt', 0.009, 0.012, (LIDAR_X + sx * 0.14, sy * 0.14, rz + 0.033), M['steel'], root, segs=6)
    for sy in (1, -1):
        for xx in (LIDAR_X + 0.12, LIDAR_X - 0.12):
            p0 = Vector((xx, sy * 0.17, rz + 0.03)); p1 = Vector((xx + 0.05, sy * 0.58, ROOF + 0.075))
            d = p1 - p0; mid = (p0 + p1) / 2
            box('strap', (d.length, 0.035, 0.003), mid, M['strap'], root, rot=d.to_track_quat('X', 'Z').to_euler())
        box('ratchet', (0.06, 0.07, 0.03), (LIDAR_X + 0.12, sy * 0.41, ROOF + 0.105), M['alu'], root, bevel=0.005)
    lz = rz + 0.03
    unit = bpy.data.objects.new('LIDAR_UNIT', None)
    unit.location = (LIDAR_X, 0, lz); unit.scale = (1.3, 1.3, 1.3)
    link(unit, root)
    cyl('lidar_base', 0.10, 0.08, (0, 0, 0.04), M['alu'], unit, segs=64, bevel=0.004)
    for k in range(5):
        cyl('lidar_fin', 0.104, 0.006, (0, 0, 0.012 + k * 0.014), M['alu'], unit, segs=64)
    head = bpy.data.objects.new('LIDAR_HEAD', None)
    head.location = (0, 0, 0.08)
    link(head, unit)
    cyl('lidar_drum', 0.098, 0.20, (0, 0, 0.10), M['alu'], head, segs=64, bevel=0.003)
    for k, ang in enumerate((0.0, math.pi)):
        verts, faces = [], []
        na = 24
        for i in range(na):
            a = ang - 0.95 + 1.9 * i / (na - 1)
            for zz in (0.025, 0.175):
                verts.append((0.1005 * math.cos(a), 0.1005 * math.sin(a), zz))
        for i in range(na - 1):
            faces.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
        mesh_obj('lidar_lens%d' % k, verts, faces, M['lw'], True, head)
    cyl('lidar_cap', 0.10, 0.018, (0, 0, 0.209), M['alu'], head, segs=64, bevel=0.005)
    box('lidar_mark', (0.012, 0.03, 0.15), (0.0, 0.0985, 0.10), M['strap'], head)
    cpts = [(LIDAR_X - 0.07, 0.10, lz + 0.04), (LIDAR_X + 0.1, 0.22, rz + 0.025), (-0.45, 0.40, ROOF + 0.012),
            (-0.05, 0.60, ROOF + 0.006), (0.16, 0.70, ROOF - 0.05), (0.33, 0.78, 1.33), (0.40, 0.84, 1.22)]
    curve_tube('lidar_cable', cpts, 0.0055, M['cable'], root)
    for p in ((-0.30, 0.47, ROOF + 0.01), (0.0, 0.62, ROOF + 0.003), (0.22, 0.73, 1.45)):
        cyl('tape', 0.014, 0.05, p, M['tape'], root, axis='X', segs=16)

    # ---- interior seen through glass
    box('dash', (0.28, 1.50, 0.09), (0.30, 0, BELT + 0.015), M['dash'], root, bevel=0.03)
    for sy in (1, -1):
        box('seat_back', (0.11, 0.50, 0.62), (-0.45, sy * 0.37, BELT + 0.08), M['seat'], root, bevel=0.045, rot=(0, -0.26, 0))
        box('headrest', (0.08, 0.26, 0.17), (-0.55, sy * 0.37, BELT + 0.43), M['seat'], root, bevel=0.035)
    box('rear_bench', (0.12, 1.36, 0.55), (-1.45, 0, BELT + 0.05), M['seat'], root, bevel=0.045, rot=(0, -0.2, 0))
    for sy in (1, -1):
        box('rear_headrest', (0.08, 0.24, 0.14), (-1.52, sy * 0.40, BELT + 0.37), M['seat'], root, bevel=0.03)
    sw = bpy.data.objects.new('STEER', None)
    sw.location = (0.10, 0.37, BELT + 0.10)
    sw.rotation_euler = (0, math.radians(-62), 0)
    link(sw, root)
    ring, tf = [], []
    for i in range(48):
        a = 2 * math.pi * i / 48
        for j in range(10):
            b = 2 * math.pi * j / 10
            rr = 0.19 + 0.017 * math.cos(b)
            ring.append((rr * math.cos(a), rr * math.sin(a), 0.017 * math.sin(b)))
    for i in range(48):
        for j in range(10):
            a = i * 10 + j; b2 = i * 10 + (j + 1) % 10; c = ((i + 1) % 48) * 10 + (j + 1) % 10; d = ((i + 1) % 48) * 10 + j
            tf.append((a, b2, c, d))
    mesh_obj('steer_ring', ring, tf, M['dash'], True, sw)
    for ang in (0.0, 2.2, -2.2):
        box('steer_spoke', (0.17, 0.035, 0.02), (0.085 * math.cos(ang), 0.085 * math.sin(ang), 0), M['dash'], sw, rot=(0, 0, ang))
    cyl('steer_hub', 0.055, 0.05, (0, 0, -0.01), M['dash'], sw)

    # ---- wheels: AT tyre + gold lattice rim
    wheels = []
    prof = [(0.203, -0.100), (0.214, -0.114), (0.29, -0.121), (0.338, -0.114), (0.354, -0.096), (0.360, -0.06),
            (0.361, 0.0), (0.360, 0.06), (0.354, 0.096), (0.338, 0.114), (0.29, 0.121), (0.214, 0.114),
            (0.203, 0.100)]
    for i, (xc, sy) in enumerate(((XF, 1), (XF, -1), (XR, 1), (XR, -1))):
        w = bpy.data.objects.new('WHEEL%d' % i, None)
        w.location = (xc, sy * TRACK / 2, RW)
        link(w, root)
        revolve('tire%d' % i, prof, 112, M['tire'], w)
        fy = sy * 0.080
        disc('rim_face%d' % i, 0.050, 0.186, 0.035, M['rim'], w, y=fy, sy=sy)
        revolve('rim_barrel%d' % i, [(0.186, fy), (0.198, fy - sy * 0.004), (0.203, fy - sy * 0.012),
                                     (0.203, -fy * 0.95), (0.19, -fy)], 72, M['rim'], w)
        cyl('brake_disc%d' % i, 0.165, 0.025, (0, sy * 0.01, 0), M['liner'], w, axis='Y', segs=48)
        cyl('hub_cap%d' % i, 0.050, 0.03, (0, fy - sy * 0.028, 0), M['rim'], w, axis='Y', segs=32, bevel=0.008)
        for k in range(5):
            a = 2 * math.pi * k / 5 + 0.3
            cyl('lug', 0.011, 0.025, (0.066 * math.cos(a), fy - sy * 0.025, 0.066 * math.sin(a)), M['chrome'], w,
                axis='Y', segs=6)
        wheels.append(w)
    box('chassis', (3.6, 1.20, 0.10), (0, 0, 0.31), M['liner'], root)
    for xc in (XF, XR):
        cyl('axle', 0.05, 1.36, (xc, 0, RW), M['liner'], root, axis='Y', segs=16)
        box('diff', (0.25, 0.30, 0.22), (xc, 0.1, RW), M['liner'], root, bevel=0.04)
    return root, head, sw, wheels, M
