"""Dawn steppe environment: terrain with dirt road, dry grass, power poles, lone trees, distant mountains."""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from nx import NB, simple
import terrain as T

POLE_D = 7.0
POLE_STEP = 44.0
TREES = [(-60, 44, 1.1), (-28, -58, 1.3), (40, 62, 1.6), (88, -48, 1.0), (125, 52, 1.2), (170, -56, 1.5),
         (210, 28, 1.4), (-120, -30, 1.2), (60, -90, 1.8), (150, 95, 2.0), (230, -70, 1.7), (-20, 120, 2.0)]
ROCKS = [(-30, -4.5, 0.5), (12, 5.0, 0.35), (55, -4.2, 0.6), (98, 4.6, 0.4), (133, -5.0, 0.55), (147, 4.4, 0.45),
         (-70, 4.8, 0.4), (75, 6.0, 0.7)]


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def ground_mat(name='ground', far=False):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    attr = nb.new('ShaderNodeAttribute', attribute_name='roadd')
    rd = attr.outputs['Fac']
    x, y, z = nb.obj_xyz()
    n1 = nb.noise(0.05 if far else 0.12, 4, 0.55)
    n2 = nb.noise(0.6, 4, 0.6)
    n3 = nb.noise(6.0, 3, 0.6)
    straw = (0.40, 0.31, 0.15, 1); olive = (0.13, 0.15, 0.06, 1); soil = (0.20, 0.14, 0.09, 1)
    c = nb.mixc(nb.ss(0.40, 0.62, n1), straw, olive)
    c = nb.mixc(nb.mul(nb.ss(0.55, 0.75, n2), 0.7), c, soil)
    c = nb.mixc(nb.mul(nb.ss(0.3, 0.7, n3), 0.25), c, (0.48, 0.40, 0.24, 1))
    rough = 0.95
    if not far:
        ad = nb.ab(rd)
        edge_n = nb.noise(0.8, 3, 0.6)
        road = nb.ss(T.ROAD_HALF + 0.5, T.ROAD_HALF - 0.4, nb.add(ad, nb.mul(nb.sub(edge_n, 0.5), 1.2)))
        rutw = 0.25
        ruts = nb.add(nb.line(rd, 0.74, rutw, 0.12), nb.line(rd, -0.74, rutw, 0.12))
        hump = nb.line(rd, 0.0, 0.35, 0.25)
        rn = nb.noise(2.0, 4, 0.6)
        rn2 = nb.noise(11.0, 4, 0.6)
        rc = nb.mixc(nb.mul(ruts, 0.75), (0.34, 0.27, 0.20, 1), (0.19, 0.145, 0.105, 1))
        rc = nb.mixc(nb.mul(nb.ss(0.42, 0.72, rn), 0.55), rc, (0.44, 0.37, 0.28, 1))
        rc = nb.mixc(nb.mul(nb.ss(0.35, 0.65, rn2), 0.35), rc, (0.26, 0.21, 0.16, 1))
        rc = nb.mixc(nb.mul(hump, nb.mul(nb.ss(0.5, 0.7, rn2), 0.4)), rc, (0.30, 0.30, 0.14, 1))
        pebble = nb.voronoi(32.0)
        peb2 = nb.voronoi(90.0)
        pm = nb.mul(nb.ss(0.10, 0.03, pebble), nb.ss(0.45, 0.6, nb.noise(4.0, 2, 0.5)))
        rc = nb.mixc(nb.mul(pm, 0.8), rc, (0.52, 0.48, 0.42, 1))
        rc = nb.mixc(nb.mul(nb.ss(0.08, 0.02, peb2), 0.35), rc, (0.15, 0.12, 0.09, 1))
        c = nb.mixc(road, c, rc)
        h = nb.add(nb.mul(nb.mul(ruts, road), -0.9), nb.mul(n3, 0.4))
        h = nb.add(h, nb.mul(nb.mul(pm, road), 0.9))
        h = nb.add(h, nb.mul(nb.mul(nb.ss(0.08, 0.0, peb2), road), 0.4))
        normal = nb.bump(h, 0.6, 0.04)
        nb.output(nb.principled(color=c, rough=rough, normal=normal, spec=0.3))
    else:
        nb.output(nb.principled(color=c, rough=rough, spec=0.2))
    return mat


def build_terrain():
    # grid in (s, d): x = s, y = road_y(s) + d
    s = np.arange(-240.0, 300.0 + 1e-6, 0.6)
    d_pos = np.concatenate([np.arange(0, 12, 0.3), np.arange(12, 60, 1.5), np.arange(60, 320, 8.0)])
    d = np.concatenate([-d_pos[::-1][:-1], d_pos])
    S, D = np.meshgrid(s, d, indexing='ij')
    X = S
    Y = T.road_y(S) + D
    Z = T.height(X, Y)
    ns, nd = S.shape
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ii, jj = np.meshgrid(np.arange(ns - 1), np.arange(nd - 1), indexing='ij')
    a = (ii * nd + jj).ravel()
    faces = np.stack([a, a + nd, a + nd + 1, a + 1], 1)
    me = bpy.data.meshes.new('terrain')
    me.vertices.add(len(verts)); me.vertices.foreach_set('co', verts.astype(np.float32).ravel())
    me.loops.add(faces.size); me.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set('loop_start', (np.arange(len(faces)) * 4).astype(np.int32))
    me.update(calc_edges=True)
    me.shade_smooth()
    rd = me.attributes.new('roadd', 'FLOAT', 'POINT'); rd.data.foreach_set('value', D.ravel().astype(np.float32))
    # grass density: none on road, dense on shoulders, fading far away, limited to the filmed stretch
    ad = np.abs(D)
    dens = T.smoothstep(T.ROAD_HALF + 0.3, T.ROAD_HALF + 1.4, ad) * (1 - T.smoothstep(16, 30, ad))
    dens = dens * T.smoothstep(-170, -150, S) * (1 - T.smoothstep(175, 190, S))
    dens = dens * (0.55 + 0.45 * T.fbm(S * 3.1, D * 2.7))
    gd = me.attributes.new('grass', 'FLOAT', 'POINT'); gd.data.foreach_set('value', np.clip(dens, 0, 1).ravel().astype(np.float32))
    ob = bpy.data.objects.new('terrain', me)
    me.materials.append(ground_mat())
    link(ob)

    # distant hills / mountains ring
    r = np.concatenate([np.linspace(330, 900, 30), np.linspace(900, 6000, 40)[1:]])
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    R, TH = np.meshgrid(r, th, indexing='ij')
    X = 30 + R * np.cos(TH); Y = R * np.sin(TH)
    sun_th = math.atan2(math.cos(math.radians(68)), math.sin(math.radians(68)))
    rel = np.cos(TH - sun_th)
    ridge = (0.55 + 0.45 * np.sin(TH * 7 + 1.3) * np.sin(TH * 3.1)) + 0.35 * T.fbm(X * 0.05, Y * 0.05)
    H = T.smoothstep(330, 1600, R) * (60 + 260 * np.clip(ridge, 0, None) * (0.55 + 0.45 * rel))
    H = H + 8 * T.fbm(X * 0.4, Y * 0.4) + T.smoothstep(330, 360, R) * 0 - 4
    H = H - 30 * (1 - T.smoothstep(330, 700, R))
    nr, nt = R.shape
    verts = np.stack([X, Y, H], -1).reshape(-1, 3)
    faces = []
    for i in range(nr - 1):
        for j in range(nt):
            j2 = (j + 1) % nt
            faces.append((i * nt + j, i * nt + j2, (i + 1) * nt + j2, (i + 1) * nt + j))
    me = bpy.data.meshes.new('hills')
    me.from_pydata(verts.tolist(), [], faces); me.shade_smooth()
    hob = bpy.data.objects.new('hills', me); me.materials.append(ground_mat('ground_far', far=True))
    link(hob)
    return ob


def grass_tuft():
    rng = np.random.default_rng(3)
    verts, faces = [], []
    for b in range(16):
        ang = rng.uniform(0, 2 * np.pi)
        lean = rng.uniform(0.15, 0.6)
        hgt = rng.uniform(0.35, 0.95)
        w = rng.uniform(0.007, 0.012)
        ox, oy = rng.normal(0, 0.05, 2)
        dirv = np.array([np.cos(ang), np.sin(ang)])
        perp = np.array([-dirv[1], dirv[0]])
        base = len(verts)
        segs = 4
        for k in range(segs + 1):
            t = k / segs
            cx = ox + dirv[0] * lean * hgt * t * t * 0.5
            cy = oy + dirv[1] * lean * hgt * t * t * 0.5
            cz = hgt * t * (1 - 0.15 * lean * t)
            ww = w * (1 - t) + 0.0008
            verts.append((cx + perp[0] * ww, cy + perp[1] * ww, cz))
            verts.append((cx - perp[0] * ww, cy - perp[1] * ww, cz))
        for k in range(segs):
            i0 = base + 2 * k
            faces.append((i0, i0 + 1, i0 + 3, i0 + 2))
    me = bpy.data.meshes.new('tuft')
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new('TUFT', me)
    link(ob)
    ob.hide_render = True; ob.hide_viewport = True
    mat = bpy.data.materials.new('grass')
    nb = NB(mat)
    oi = nb.new('ShaderNodeObjectInfo')
    rnd = oi.outputs['Random']
    x, y, z = nb.obj_xyz()
    c = nb.mixc(nb.ss(0.2, 0.8, rnd), (0.42, 0.33, 0.14, 1), (0.20, 0.20, 0.07, 1))
    c = nb.mixc(nb.mul(nb.ss(0.75, 0.95, rnd), 1.0), c, (0.55, 0.46, 0.27, 1))
    c = nb.mixc(nb.ss(0.25, 0.0, z), (0.10, 0.08, 0.04, 1), c)
    pr = nb.principled(color=c, rough=0.6, spec=0.3)
    tl = nb.new('ShaderNodeBsdfTranslucent'); nb.set(tl.inputs['Color'], c)
    nb.output(nb.mixs(0.35, pr, tl.outputs[0]))
    me.materials.append(mat)
    return ob


def add_grass(terrain_ob, tuft, density=10.0):
    ng = bpy.data.node_groups.new('GrassScatter', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'grass'
    mul = N.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = density
    L.new(na.outputs['Attribute'], mul.inputs[0])
    dist = N.new('GeometryNodeDistributePointsOnFaces'); dist.distribute_method = 'RANDOM'
    L.new(gi.outputs[0], dist.inputs['Mesh'])
    L.new(mul.outputs[0], dist.inputs['Density'])
    dist.inputs['Seed'].default_value = 11
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = tuft
    rv = N.new('FunctionNodeRandomValue'); rv.data_type = 'FLOAT_VECTOR'
    rv.inputs['Min'].default_value = (-0.12, -0.12, 0.0); rv.inputs['Max'].default_value = (0.12, 0.12, 6.283)
    rs = N.new('FunctionNodeRandomValue'); rs.data_type = 'FLOAT'
    rs.inputs['Min'].default_value = 0.30; rs.inputs['Max'].default_value = 0.65
    iop = N.new('GeometryNodeInstanceOnPoints')
    L.new(dist.outputs['Points'], iop.inputs['Points'])
    L.new(oi.outputs['Geometry'], iop.inputs['Instance'])
    L.new(rv.outputs[0], iop.inputs['Rotation'])
    L.new(rs.outputs[0], iop.inputs['Scale'])
    join = N.new('GeometryNodeJoinGeometry')
    L.new(gi.outputs[0], join.inputs[0])
    L.new(iop.outputs['Instances'], join.inputs[0])
    L.new(join.outputs[0], go.inputs[0])
    md = terrain_ob.modifiers.new('grass', 'NODES'); md.node_group = ng


def wood_mat():
    mat = bpy.data.materials.new('wood')
    nb = NB(mat)
    x, y, z = nb.obj_xyz()
    n = nb.noise(3.0, 4, 0.6)
    st = nb.noise(25.0, 3, 0.6)
    c = nb.mixc(nb.ss(0.3, 0.7, n), (0.16, 0.12, 0.085, 1), (0.30, 0.25, 0.19, 1))
    c = nb.mixc(nb.mul(nb.ss(0.55, 0.7, st), 0.5), c, (0.08, 0.06, 0.045, 1))
    nb.output(nb.principled(color=c, rough=0.9, normal=nb.bump(st, 0.4, 0.01)))
    return mat


def poles_and_wires():
    wm = wood_mat()
    metal = simple('wire', (0.05, 0.05, 0.05), rough=0.4, metal=0.8)
    ins = simple('insulator', (0.55, 0.50, 0.42), rough=0.2)
    pts = []
    for s in np.arange(-200.0, 260.0, POLE_STEP):
        x = s; y = float(T.road_y(s)) + POLE_D
        z = float(T.height(x, y))
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.13, radius2=0.10, depth=8.5)
        me = bpy.data.meshes.new('pole'); bm.to_mesh(me); bm.free(); me.shade_smooth()
        ob = bpy.data.objects.new('pole', me); me.materials.append(wm)
        ob.location = (x, y, z + 4.25 - 0.4); ob.rotation_euler = (0.02 * math.sin(s), 0.03 * math.cos(s * 0.7), 0)
        link(ob)
        top = z + 7.7
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
        bmesh.ops.scale(bm, vec=Vector((0.10, 1.8, 0.10)), verts=bm.verts)
        me = bpy.data.meshes.new('arm'); bm.to_mesh(me); bm.free()
        arm = bpy.data.objects.new('arm', me); me.materials.append(wm); arm.location = (x, y, top); link(arm)
        row = []
        for dy in (-0.8, 0.0, 0.8):
            bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.05, radius2=0.035, depth=0.16)
            me = bpy.data.meshes.new('ins'); bm.to_mesh(me); bm.free(); me.shade_smooth()
            io = bpy.data.objects.new('ins', me); me.materials.append(ins)
            io.location = (x, y + dy, top + 0.13 + (0.25 if dy == 0 else 0)); link(io)
            row.append(Vector((x, y + dy, top + 0.22 + (0.25 if dy == 0 else 0))))
        pts.append(row)
    for k in range(3):
        for i in range(len(pts) - 1):
            p0, p1 = pts[i][k], pts[i + 1][k]
            cu = bpy.data.curves.new('wire', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.007
            sp = cu.splines.new('POLY'); n = 24; sp.points.add(n - 1)
            for j in range(n):
                t = j / (n - 1)
                p = p0.lerp(p1, t); p.z -= 1.1 * 4 * t * (1 - t)
                sp.points[j].co = (p.x, p.y, p.z, 1)
            ob = bpy.data.objects.new('wire', cu); cu.materials.append(metal); link(ob)


def trees_and_rocks():
    bark = simple('bark', (0.09, 0.07, 0.05), rough=0.9)
    leaf = bpy.data.materials.new('leaves')
    nb = NB(leaf)
    oi = nb.new('ShaderNodeObjectInfo')
    n = nb.noise(4.0, 3, 0.6)
    c = nb.mixc(nb.ss(0.3, 0.7, nb.add(n, nb.mul(oi.outputs['Random'], 0.3))), (0.020, 0.035, 0.010, 1), (0.075, 0.085, 0.025, 1))
    pr = nb.principled(color=c, rough=0.7)
    tl = nb.new('ShaderNodeBsdfTranslucent'); nb.set(tl.inputs['Color'], c)
    nb.output(nb.mixs(0.3, pr, tl.outputs[0]))
    rockm = simple('rock', (0.24, 0.22, 0.20), rough=0.85)
    tex = bpy.data.textures.new('leafnoise', 'CLOUDS'); tex.noise_scale = 0.12; tex.noise_depth = 3
    rtex = bpy.data.textures.new('rocknoise', 'CLOUDS'); rtex.noise_scale = 0.3
    rng = np.random.default_rng(5)
    for (s, d, sc) in TREES:
        x = s; y = float(T.road_y(s)) + d; z = float(T.height(x, y))
        h = 4.5 * sc
        bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.18 * sc, radius2=0.09 * sc, depth=h)
        me = bpy.data.meshes.new('trunk'); bm.to_mesh(me); bm.free()
        tr = bpy.data.objects.new('trunk', me); me.materials.append(bark); tr.location = (x, y, z + h / 2 - 0.2); link(tr)
        for k in range(48):
            bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
            me = bpy.data.meshes.new('crown'); bm.to_mesh(me); bm.free(); me.shade_smooth()
            cr = bpy.data.objects.new('crown', me); me.materials.append(leaf)
            off = rng.normal(0, 1.0, 3) * np.array([1.7, 1.7, 1.0]) * sc
            r = rng.uniform(0.30, 0.62) * sc
            cr.location = (x + off[0], y + off[1], z + h + 0.5 * sc + off[2]); cr.scale = (r, r, r * 0.85)
            md = cr.modifiers.new('disp', 'DISPLACE'); md.texture = tex; md.strength = 0.9 * sc; md.mid_level = 0.5
            link(cr)
    for (s, d, sc) in ROCKS:
        x = s; y = float(T.road_y(s)) + d; z = float(T.height(x, y))
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        me = bpy.data.meshes.new('rock'); bm.to_mesh(me); bm.free(); me.shade_smooth()
        ro = bpy.data.objects.new('rock', me); me.materials.append(rockm)
        ro.location = (x, y, z + 0.15 * sc); ro.scale = (sc * 1.2, sc, sc * 0.6)
        ro.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        md = ro.modifiers.new('disp', 'DISPLACE'); md.texture = rtex; md.strength = 0.35
        link(ro)


def build():
    tob = build_terrain()
    tuft = grass_tuft()
    add_grass(tob, tuft)
    poles_and_wires()
    trees_and_rocks()
    return tob
