import math
import bpy
from mathutils import Vector

SUN_EL = 7.0     # degrees above horizon (early morning)
SUN_ROT = 68.0   # sky-texture rotation: azimuth vector = (sin rot, cos rot)


def sun_dir(el=SUN_EL, rot=SUN_ROT):
    e, r = math.radians(el), math.radians(rot)
    return Vector((math.cos(e) * math.sin(r), math.cos(e) * math.cos(r), math.sin(e)))


def setup_world(scene, strength=0.42, sun_strength=7.0, cam_sky=0.32):
    w = bpy.data.worlds.new('World')
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    skies = []
    for disc in (True, False):
        s = nt.nodes.new('ShaderNodeTexSky')
        s.sky_type = 'MULTIPLE_SCATTERING'
        s.sun_elevation = math.radians(SUN_EL)
        s.sun_rotation = math.radians(SUN_ROT)
        s.sun_disc = disc
        s.sun_size = math.radians(0.9)
        s.sun_intensity = 1.0
        s.air_density = 1.2
        s.aerosol_density = 2.2
        s.ozone_density = 1.0
        skies.append(s)
    bgc = nt.nodes.new('ShaderNodeBackground'); bgc.inputs[1].default_value = strength * cam_sky
    bgl = nt.nodes.new('ShaderNodeBackground'); bgl.inputs[1].default_value = strength
    nt.links.new(skies[0].outputs[0], bgc.inputs[0])
    nt.links.new(skies[1].outputs[0], bgl.inputs[0])
    lp = nt.nodes.new('ShaderNodeLightPath')
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0])
    nt.links.new(bgl.outputs[0], mix.inputs[1])
    nt.links.new(bgc.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    w.mist_settings.start = 15
    w.mist_settings.depth = 7000
    w.mist_settings.falloff = 'QUADRATIC'

    # sun lamp aligned with the sky
    ld = bpy.data.lights.new('Sun', 'SUN')
    ld.energy = sun_strength
    ld.angle = math.radians(0.9)
    ld.color = (1.0, 0.64, 0.38)
    sun = bpy.data.objects.new('Sun', ld)
    scene.collection.objects.link(sun)
    sun.rotation_euler = sun_dir().to_track_quat('Z', 'Y').to_euler()
    return w, sun


def setup_render(scene, w=1080, h=1920, spp=16, fps=60):
    r = scene.render
    r.engine = 'CYCLES'
    c = scene.cycles
    c.device = 'CPU'
    c.samples = spp
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.04
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.denoising_prefilter = 'FAST'
    c.denoising_quality = 'BALANCED'
    c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 2
    c.transmission_bounces = 2; c.transparent_max_bounces = 8; c.volume_bounces = 0
    c.caustics_reflective = False; c.caustics_refractive = False
    c.blur_glossy = 1.0
    c.use_light_tree = False
    c.sample_clamp_direct = 8.0
    c.sample_clamp_indirect = 1.5
    r.resolution_x, r.resolution_y = w, h
    r.resolution_percentage = 100
    r.fps = fps
    r.use_persistent_data = True
    r.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast' if 'AgX - Medium High Contrast' in [
        e.identifier for e in scene.view_settings.bl_rna.properties['look'].enum_items] else 'None'
    vl = scene.view_layers[0]
    vl.use_pass_mist = True
    vl.use_pass_z = False
