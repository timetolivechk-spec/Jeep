"""Export simple collider primitives (poles, trees, rocks) and jeep surface points for the lidar renderer."""
import sys
import numpy as np
import bpy
from mathutils import Vector

blend, out = sys.argv[-2], sys.argv[-1]
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
sc.frame_set(1)
dg = bpy.context.evaluated_depsgraph_get()
cyl, sph = [], []
for ob in sc.objects:
    n = ob.name
    if n.startswith('pole'):
        l = ob.matrix_world.translation
        cyl.append((l.x, l.y, l.z - 4.25, 0.14, 8.5))
    elif n.startswith('trunk'):
        l = ob.matrix_world.translation
        h = ob.dimensions.z
        cyl.append((l.x, l.y, l.z - h / 2, max(ob.dimensions.x, ob.dimensions.y) / 2, h))
    elif n.startswith('crown'):
        l = ob.matrix_world.translation
        sph.append((l.x, l.y, l.z, float(ob.scale.x) * 0.95))
    elif n.startswith('rock'):
        l = ob.matrix_world.translation
        sph.append((l.x, l.y, l.z, float(sum(ob.scale)) / 3 * 0.85))

root = bpy.data.objects['JEEP']
inv = root.matrix_world.inverted()
skip = ('seat', 'headrest', 'dash', 'steer', 'rear_bench', 'rear_headrest', 'chassis', 'axle', 'diff', 'brake')
pts, tags = [], []


def under_root(o):
    while o is not None:
        if o == root:
            return True
        o = o.parent
    return False


for ob in sc.objects:
    if ob.type not in ('MESH', 'CURVE', 'FONT') or not under_root(ob) or ob.name.startswith(skip):
        continue
    ev = ob.evaluated_get(dg)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        continue
    if me is None or len(me.vertices) == 0:
        continue
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    M = np.array(inv @ ob.matrix_world, dtype=np.float32)
    w = co @ M[:3, :3].T + M[:3, 3]
    tag = 2 if ob.name.startswith('lidar') else (1 if ob.name.startswith(('tire', 'rim')) else 0)
    pts.append(w); tags.append(np.full(len(w), tag, np.int8))
    ev.to_mesh_clear()
pts = np.concatenate(pts); tags = np.concatenate(tags)
rng = np.random.default_rng(0)
if len(pts) > 70000:
    idx = rng.choice(len(pts), 70000, replace=False)
    pts, tags = pts[idx], tags[idx]
np.savez(out, cyl=np.array(cyl, np.float32), sph=np.array(sph, np.float32), jeep=pts, jeep_tag=tags)
print('EXPORT', len(cyl), 'cyl', len(sph), 'sph', len(pts), 'jeep pts')
