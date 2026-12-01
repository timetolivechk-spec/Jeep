"""Small helper for building shader node trees from Python expressions."""
import bpy

Socket = bpy.types.NodeSocket


class NB:
    def __init__(self, mat):
        mat.use_nodes = True
        self.mat = mat
        self.nt = mat.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new('ShaderNodeOutputMaterial')
        self._tc = None

    # ---------- basics ----------
    def new(self, typ, **props):
        nd = self.nt.nodes.new(typ)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def set(self, inp, v):
        if isinstance(v, Socket):
            self.nt.links.new(v, inp)
        elif v is not None:
            try:
                inp.default_value = v
            except TypeError:
                inp.default_value = (v, v, v) if len(inp.default_value) == 3 else (v, v, v, 1)

    def inp(self, nd, name_or_idx, v):
        self.set(nd.inputs[name_or_idx], v)

    # ---------- coordinates ----------
    def tc(self):
        if self._tc is None:
            self._tc = self.new('ShaderNodeTexCoord')
        return self._tc

    def obj_xyz(self):
        if not hasattr(self, '_sep'):
            sep = self.new('ShaderNodeSeparateXYZ')
            self.set(sep.inputs[0], self.tc().outputs['Object'])
            self._sep = sep
        return self._sep.outputs['X'], self._sep.outputs['Y'], self._sep.outputs['Z']

    def normal_xyz(self):
        """Object-space normal components."""
        if not hasattr(self, '_nsep'):
            vt = self.new('ShaderNodeVectorTransform', vector_type='NORMAL',
                          convert_from='WORLD', convert_to='OBJECT')
            geo = self.new('ShaderNodeNewGeometry')
            self.set(vt.inputs['Vector'], geo.outputs['Normal'])
            sep = self.new('ShaderNodeSeparateXYZ')
            self.set(sep.inputs[0], vt.outputs[0])
            self._nsep = sep
        return self._nsep.outputs['X'], self._nsep.outputs['Y'], self._nsep.outputs['Z']

    # ---------- math ----------
    def m(self, op, a, b=None, c=None, clamp=False):
        nd = self.new('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.set(nd.inputs[0], a)
        if b is not None:
            self.set(nd.inputs[1], b)
        if c is not None:
            self.set(nd.inputs[2], c)
        return nd.outputs[0]

    def add(self, a, b): return self.m('ADD', a, b)
    def sub(self, a, b): return self.m('SUBTRACT', a, b)
    def mul(self, a, b, clamp=False): return self.m('MULTIPLY', a, b, clamp=clamp)
    def mx(self, a, b): return self.m('MAXIMUM', a, b)
    def mn(self, a, b): return self.m('MINIMUM', a, b)
    def ab(self, a): return self.m('ABSOLUTE', a)
    def inv(self, a): return self.m('SUBTRACT', 1.0, a, clamp=True)

    def ss(self, e0, e1, x):
        """smoothstep from e0 to e1 (works for e0>e1 too)."""
        nd = self.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', clamp=True)
        self.set(nd.inputs['Value'], x)
        self.set(nd.inputs['From Min'], e0)
        self.set(nd.inputs['From Max'], e1)
        self.set(nd.inputs['To Min'], 0.0)
        self.set(nd.inputs['To Max'], 1.0)
        return nd.outputs['Result']

    def band(self, x, lo, hi, soft=0.004):
        """1 inside [lo,hi] with soft edges."""
        return self.mul(self.ss(lo - soft, lo + soft, x), self.ss(hi + soft, hi - soft, x))

    def line(self, x, at, width, soft=0.0015):
        d = self.ab(self.sub(x, at))
        return self.ss(width + soft, width - soft, d)

    # ---------- textures ----------
    def noise(self, scale, detail=4.0, rough=0.5, vec=None, dist=0.0, dim='3D'):
        nd = self.new('ShaderNodeTexNoise', noise_dimensions=dim)
        self.set(nd.inputs['Vector'], vec if vec is not None else self.tc().outputs['Object'])
        self.set(nd.inputs['Scale'], scale)
        self.set(nd.inputs['Detail'], detail)
        self.set(nd.inputs['Roughness'], rough)
        if 'Distortion' in nd.inputs:
            self.set(nd.inputs['Distortion'], dist)
        return nd.outputs['Fac']

    def voronoi(self, scale, vec=None, feature='F1'):
        nd = self.new('ShaderNodeTexVoronoi', feature=feature)
        self.set(nd.inputs['Vector'], vec if vec is not None else self.tc().outputs['Object'])
        self.set(nd.inputs['Scale'], scale)
        return nd.outputs['Distance']

    # ---------- color / shaders ----------
    def mixc(self, f, a, b):
        nd = self.new('ShaderNodeMix', data_type='RGBA', clamp_factor=True)
        self.set(nd.inputs['Factor'], f)
        self.set(nd.inputs[6], a)
        self.set(nd.inputs[7], b)
        return nd.outputs[2]

    def mixf(self, f, a, b):
        nd = self.new('ShaderNodeMix', data_type='FLOAT', clamp_factor=True)
        self.set(nd.inputs['Factor'], f)
        self.set(nd.inputs[2], a)
        self.set(nd.inputs[3], b)
        return nd.outputs[0]

    def principled(self, **kw):
        nd = self.new('ShaderNodeBsdfPrincipled')
        names = {'color': 'Base Color', 'metal': 'Metallic', 'rough': 'Roughness',
                 'coat': 'Coat Weight', 'coat_rough': 'Coat Roughness', 'spec': 'Specular IOR Level',
                 'emit': 'Emission Color', 'emit_str': 'Emission Strength', 'alpha': 'Alpha',
                 'normal': 'Normal', 'trans': 'Transmission Weight', 'ior': 'IOR'}
        for k, v in kw.items():
            self.set(nd.inputs[names[k]], v)
        return nd.outputs[0]

    def mixs(self, f, a, b):
        nd = self.new('ShaderNodeMixShader')
        self.set(nd.inputs[0], f)
        self.set(nd.inputs[1], a)
        self.set(nd.inputs[2], b)
        return nd.outputs[0]

    def bump(self, height, strength=0.3, dist=0.01):
        nd = self.new('ShaderNodeBump')
        self.set(nd.inputs['Height'], height)
        self.set(nd.inputs['Strength'], strength)
        self.set(nd.inputs['Distance'], dist)
        return nd.outputs['Normal']

    def output(self, shader):
        self.set(self.out.inputs['Surface'], shader)


def simple(name, color, rough=0.5, metal=0.0, emit=None, emit_str=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    kw = dict(color=(*color, 1), rough=rough, metal=metal, coat=coat)
    if emit:
        kw.update(emit=(*emit, 1), emit_str=emit_str)
    nb.output(nb.principled(**kw))
    return mat
