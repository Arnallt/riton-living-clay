"""Render film exposures with Cycles.

    blender -b --factory-startup --python film/render.py -- [--res 1400] [--samples 64] [--only f00_0,f10_0] [--out out/film/r]

The clay is a real mesh built from the heightfield (no displacement): geometry below z=0 sits under
a shadow catcher, so the render's alpha is the clay plus its shadow on whatever page it lands on.
"""
import bpy, json, math, os, sys
import numpy as np
from mathutils import Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
FILM = os.path.join(HERE, '..', 'out', 'film')
ACG = os.path.join(HERE, '..', 'src', 'ambientcg', 'Clay009_2K-JPG_')
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
arg = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
RES, SAMPLES = int(arg('--res', 1400)), int(arg('--samples', 64))
ONLY = set(filter(None, arg('--only', '').split(',')))
OUTDIR = os.path.join(HERE, '..', arg('--out', 'out/film/r'))
os.makedirs(OUTDIR, exist_ok=True)
spec = json.load(open(os.path.join(FILM, 'film.json')))
bank = np.load(os.path.join(FILM, 'bank.npy'))
N = bank.shape[1]
S = 16.0
CELL = S / N

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
for t in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = t
        prefs.get_devices()
        if any(d.type == t for d in prefs.devices):
            break
    except Exception:
        pass
for d in prefs.devices:
    d.use = True
sc.cycles.device = 'GPU'
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.seed = 0
sc.render.film_transparent = True
sc.render.resolution_x = sc.render.resolution_y = RES
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = 'AgX - Base Contrast'
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGBA'

world = bpy.data.worlds.new('w')
sc.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.88, 0.85, 0.8, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.32

# ---- clay mesh: N x N grid, z from H -----------------------------------------------------------
ax = (np.arange(N) + 0.5) * CELL - S / 2
gx, gy = np.meshgrid(ax, ax)
co = np.zeros((N * N, 3), np.float32)
co[:, 0], co[:, 1] = gx.ravel(), gy.ravel()
idx = np.arange(N * N).reshape(N, N)
quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
me = bpy.data.meshes.new('clay')
me.vertices.add(N * N)
me.vertices.foreach_set('co', co.ravel())
me.loops.add(quads.size)
me.loops.foreach_set('vertex_index', quads.ravel().astype(np.int32))
me.polygons.add(len(quads))
me.polygons.foreach_set('loop_start', (np.arange(len(quads)) * 4).astype(np.int32))
uvl = me.uv_layers.new(name='UVMap')
uv = np.stack([(co[quads.ravel(), 0] + S / 2) / S, (co[quads.ravel(), 1] + S / 2) / S], -1)
uvl.data.foreach_set('uv', uv.ravel().astype(np.float32))
me.update(calc_edges=True)
me.polygons.foreach_set('use_smooth', np.ones(len(quads), bool))
clay = bpy.data.objects.new('clay', me)
sc.collection.objects.link(clay)
sub = clay.modifiers.new('sub', 'SUBSURF')
sub.levels, sub.render_levels = 0, 1

alb_img = bpy.data.images.new('alb', N, N, alpha=True, float_buffer=True)
alb_img.colorspace_settings.name = 'Linear Rec.709'
alb_img.alpha_mode = 'CHANNEL_PACKED'

mat = bpy.data.materials.new('clay')
nt = mat.node_tree
Nn, L = nt.nodes, nt.links
for n in list(Nn):
    Nn.remove(n)
out = Nn.new('ShaderNodeOutputMaterial')
bsdf = Nn.new('ShaderNodeBsdfPrincipled')
L.new(bsdf.outputs[0], out.inputs['Surface'])
tc = Nn.new('ShaderNodeTexCoord')
tile = Nn.new('ShaderNodeMapping')
tile.inputs['Scale'].default_value = (S / 4.5, S / 4.5, 1)
L.new(tc.outputs['UV'], tile.inputs[0])
alb = Nn.new('ShaderNodeTexImage')
alb.image = alb_img
alb.interpolation = 'Cubic'
L.new(tc.outputs['UV'], alb.inputs[0])


obj_tile = Nn.new('ShaderNodeMapping')  # box-projected in object space: no stretching on steep walls
obj_tile.inputs['Scale'].default_value = (1 / 4.5, 1 / 4.5, 1 / 4.5)
L.new(tc.outputs['Object'], obj_tile.inputs[0])


def acg(name, color=False):
    t = Nn.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(ACG + name)
    if not color:
        t.image.colorspace_settings.name = 'Non-Color'
    t.projection, t.projection_blend = 'BOX', 0.35
    L.new(obj_tile.outputs[0], t.inputs[0])
    return t


grain = acg('Color.jpg', True)
rough = acg('Roughness.jpg')
relief = acg('Displacement.jpg')
# albedo: our pigment map, modulated by a whisper of the CC0 clay's own grain (desaturated)
bw = Nn.new('ShaderNodeRGBToBW')
L.new(grain.outputs[0], bw.inputs[0])
gm = Nn.new('ShaderNodeMapRange')
gm.inputs['From Min'].default_value, gm.inputs['From Max'].default_value = 0.2, 0.6
gm.inputs['To Min'].default_value, gm.inputs['To Max'].default_value = 0.86, 1.06
L.new(bw.outputs[0], gm.inputs[0])
mul = Nn.new('ShaderNodeVectorMath'); mul.operation = 'MULTIPLY'
L.new(alb.outputs['Color'], mul.inputs[0])
L.new(gm.outputs[0], mul.inputs[1])
L.new(mul.outputs[0], bsdf.inputs['Base Color'])
# roughness: matte clay, glossier where burnished (alpha channel of the pigment map)
rr = Nn.new('ShaderNodeMapRange')
rr.inputs['To Min'].default_value, rr.inputs['To Max'].default_value = 0.6, 0.92
L.new(rough.outputs[0], rr.inputs[0])
rb = Nn.new('ShaderNodeMath'); rb.operation = 'MULTIPLY_ADD'
L.new(alb.outputs['Alpha'], rb.inputs[0]); rb.inputs[1].default_value = -0.25
L.new(rr.outputs[0], rb.inputs[2])
L.new(rb.outputs[0], bsdf.inputs['Roughness'])
bsdf.inputs['Subsurface Weight'].default_value = 0.05
bsdf.inputs['Subsurface Radius'].default_value = (0.09, 0.045, 0.03)
bsdf.inputs['Subsurface Scale'].default_value = 0.12
nm = Nn.new('ShaderNodeBump'); nm.inputs['Strength'].default_value = 0.55; nm.inputs['Distance'].default_value = 0.012
L.new(relief.outputs[0], nm.inputs['Height'])
L.new(nm.outputs[0], bsdf.inputs['Normal'])
me.materials.append(mat)

bpy.ops.mesh.primitive_plane_add(size=300, location=(0, 0, 0))
bpy.context.object.is_shadow_catcher = True

cam_data = bpy.data.cameras.new('cam')
cam_data.lens = 85
cam = bpy.data.objects.new('cam', cam_data)
sc.collection.objects.link(cam)
sc.camera = cam


def light(name, az, el, power, size, dist=60, color=(1, 0.95, 0.88)):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy, ld.size, ld.color = power, size, color
    lo = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(lo)
    a, e = math.radians(az), math.radians(el)
    lo.location = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist
    lo.rotation_euler = (-lo.location).to_track_quat('-Z', 'Y').to_euler()
    return lo


def place(lo, az, el, dist=60):
    a, e = math.radians(az), math.radians(el)
    lo.location = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist
    lo.rotation_euler = (-lo.location).to_track_quat('-Z', 'Y').to_euler()


KEY = tuple(float(v) for v in os.environ.get("CLAY_KEY", "172,35").split(","))
key = light('key', *KEY, power=42000, size=13, color=(1, 0.93, 0.84))
fill = light('fill', -50, 50, power=3500, size=60, color=(0.9, 0.94, 1.0))
cache = {}
for job in spec['jobs']:
    if ONLY and job['id'] not in ONLY:
        continue
    if job['ex'] not in cache:
        cache.clear()
        d = np.load(os.path.join(FILM, job['ex'] + '.npz'))
        cache[job['ex']] = (d['H'].astype(np.float32), d['alb'].astype(np.float32), d['B'].astype(np.float32))
    H, A, B = cache[job['ex']]
    j = job['jitter']
    inside = H > 0
    Hj = H + job['amp'] * bank[job['noise']] * inside
    if job['settle']:
        Hj = np.where(inside, Hj * (1 - job['settle']), Hj)
    co[:, 2] = Hj.ravel()
    me.vertices.foreach_set('co', co.ravel())
    me.update()
    rgba = np.concatenate([A, B[..., None]], -1).astype(np.float32)
    alb_img.pixels.foreach_set(rgba.ravel())
    alb_img.update()
    # handling: the object sits a hair differently on the board each exposure
    clay.location = (j[1] * 0.012, j[2] * 0.012, 0)
    clay.rotation_euler = Euler((0, 0, math.radians(j[0] * 0.12)))
    place(key, KEY[0] + j[3] * 0.8, KEY[1])
    c = job['cam']
    a, e = math.radians(c['az']), math.radians(c['el'])
    tgt = Vector(c['target'])
    cam.location = tgt + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * c['dist']
    cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = os.path.join(OUTDIR, job['id'] + '.png')
    bpy.ops.render.render(write_still=True)
    print('RENDERED', job['id'], flush=True)
