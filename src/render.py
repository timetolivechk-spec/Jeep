"""Render frames of shots.

usage: python render.py BLEND PLAN.json OUTDIR W H SPP [SHOT,SHOT,...]
Frames come from the plan's job list; existing files are skipped (restartable).
"""
import sys, time, os
import bpy

import json
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
blend, plan, outdir, W, H, SPP = args[0], args[1], args[2], int(args[3]), int(args[4]), int(args[5])
only = args[6].split(',') if len(args) > 6 else None
jobs = json.load(open(plan))['jobs']
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.cycles.samples = SPP
sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
sc.render.image_settings.color_depth = '16'
sc.render.image_settings.exr_codec = 'ZIP'
os.makedirs(outdir, exist_ok=True)
order = ['S1_hero', 'S2_drone', 'S3_side', 'S5a_front', 'S5b_wheel', 'S5c_top', 'S5d_rear', 'S6_crest']
for shot in order:
    if shot not in jobs or (only and shot not in only):
        continue
    sc.camera = bpy.data.objects[shot]
    for f in jobs[shot]:
        fp = os.path.join(outdir, '%s_%04d.exr' % (shot, f))
        if os.path.exists(fp):
            continue
        sc.frame_set(f)
        sc.render.filepath = fp
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print('FRAME', shot, f, round(time.time() - t, 2), flush=True)
print('ALLDONE', flush=True)
