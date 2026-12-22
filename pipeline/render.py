"""Blender (Cycles) renderer for clay heightfields.

    blender -b --factory-startup --python render.py -- spec.json
spec: {scene, out, res:[w,h], samples, tint:[r,g,b], cam:{...}, lights:[{...}], variants:{name:{lights}}}
"""
import bpy, json, math, os, sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
spec = json.load(open(sys.argv[sys.argv.index('--') + 1]))
H = os.path.join(HERE, 'out', 'h')
meta = json.load(open(os.path.join(H, spec['scene'] + '.json')))
W_CM, H_CM = meta['size_cm']
ACG = os.path.join(HERE, 'src', 'ambientcg', 'Clay009_2K-JPG_')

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
sc.cycles.samples = spec.get('samples', 128)
sc.cycles.use_denoising = True
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = spec['res']
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = spec.get('look', 'AgX - Base Contrast')
sc.view_settings.exposure = spec.get('exposure', 0.0)
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGBA'
sc.render.image_settings.color_depth = '8'

# world: soft overcast fill so shadows never go black
world = bpy.data.worlds.new('w')
sc.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (*spec.get('ambient', (0.86, 0.84, 0.8)), 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = spec.get('ambient_strength', 0.35)

# slab mesh, micro-displaced
bpy.ops.mesh.primitive_plane_add(size=1)
slab = bpy.context.object
slab.scale = (W_CM, H_CM, 1)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.subdivide(number_cuts=48)
bpy.ops.object.mode_set(mode='OBJECT')
mod = slab.modifiers.new('sub', 'SUBSURF')
mod.subdivision_type = 'SIMPLE'
mod.use_adaptive_subdivision = True
mod.adaptive_pixel_size = spec.get('dice', 1.0)
mod.levels = mod.render_levels = 6

mat = bpy.data.materials.new('clay')
mat.displacement_method = 'BOTH'
nt = mat.node_tree
N, L = nt.nodes, nt.links
for n in list(N):
    N.remove(n)
out = N.new('ShaderNodeOutputMaterial')
bsdf = N.new('ShaderNodeBsdfPrincipled')
cut = N.new('ShaderNodeMixShader')
L.new(N.new('ShaderNodeBsdfTransparent').outputs[0], cut.inputs[1])
L.new(bsdf.outputs[0], cut.inputs[2])
L.new(cut.outputs[0], out.inputs['Surface'])
tc = N.new('ShaderNodeTexCoord')
uvmap = N.new('ShaderNodeMapping')  # tile the CC0 clay surface: ~1 tile per 9 cm
uvmap.inputs['Scale'].default_value = (W_CM / 9, H_CM / 9, 1)
L.new(tc.outputs['UV'], uvmap.inputs[0])


def img(path, noncolor=True, src='UV'):
    t = N.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(path)
    if noncolor:
        t.image.colorspace_settings.name = 'Non-Color'
    t.interpolation = 'Cubic'
    L.new((uvmap.outputs[0] if src == 'tile' else tc.outputs['UV']), t.inputs[0])
    return t


hmap = img(os.path.join(H, spec['scene'] + '_h.png'))
bmap = img(os.path.join(H, spec['scene'] + '_b.png'))
amap = img(os.path.join(H, spec['scene'] + '_a.png'))
L.new(amap.outputs[0], cut.inputs[0])
col = img(ACG + 'Color.jpg', noncolor=False, src='tile')
rough = img(ACG + 'Roughness.jpg', src='tile')
nrm = img(ACG + 'NormalGL.jpg', src='tile')
acgd = img(ACG + 'Displacement.jpg', src='tile')

# colour: CC0 clay albedo, desaturated and re-tinted toward the chosen body, darker where burnished
hsv = N.new('ShaderNodeHueSaturation')
hsv.inputs['Saturation'].default_value = spec.get('sat', 0.55)
hsv.inputs['Value'].default_value = spec.get('val', 1.0)
L.new(col.outputs[0], hsv.inputs['Color'])
tint = N.new('ShaderNodeMix'); tint.data_type = 'RGBA'; tint.blend_type = 'MULTIPLY'
tint.inputs['Factor'].default_value = 1.0
tint.inputs['B'].default_value = (*spec.get('tint', (1, 0.93, 0.86)), 1)
L.new(hsv.outputs[0], tint.inputs['A'])
burn = N.new('ShaderNodeMix'); burn.data_type = 'RGBA'; burn.blend_type = 'MULTIPLY'
L.new(bmap.outputs[0], burn.inputs['Factor'])
L.new(tint.outputs['Result'], burn.inputs['A'])
burn.inputs['B'].default_value = (0.86, 0.82, 0.78, 1)
L.new(burn.outputs['Result'], bsdf.inputs['Base Color'])

# roughness: matte, a little smoother where fingers polished it
rmix = N.new('ShaderNodeMapRange')
rmix.inputs['To Min'].default_value = 0.62
rmix.inputs['To Max'].default_value = 0.95
L.new(rough.outputs[0], rmix.inputs[0])
rb = N.new('ShaderNodeMath'); rb.operation = 'MULTIPLY_ADD'
L.new(bmap.outputs[0], rb.inputs[0]); rb.inputs[1].default_value = -0.22
L.new(rmix.outputs[0], rb.inputs[2])
L.new(rb.outputs[0], bsdf.inputs['Roughness'])
bsdf.inputs['Subsurface Weight'].default_value = 0.08
bsdf.inputs['Subsurface Radius'].default_value = (0.08, 0.04, 0.03)
bsdf.inputs['Subsurface Scale'].default_value = 0.1

nm = N.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = spec.get('acg_normal', 0.45)
L.new(nrm.outputs[0], nm.inputs['Color'])
L.new(nm.outputs[0], bsdf.inputs['Normal'])

# displacement: our heightfield + a whisper of the CC0 surface relief
disp = N.new('ShaderNodeDisplacement')
disp.inputs['Midlevel'].default_value = 0
disp.inputs['Scale'].default_value = meta['hmax']
add = N.new('ShaderNodeMath'); add.operation = 'MULTIPLY_ADD'
L.new(acgd.outputs[0], add.inputs[0]); add.inputs[1].default_value = spec.get('acg_disp', 0.012) / meta['hmax']
L.new(hmap.outputs[0], add.inputs[2])
L.new(add.outputs[0], disp.inputs['Height'])
L.new(disp.outputs[0], out.inputs['Displacement'])
slab.data.materials.append(mat)

# shadow catcher ground
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -0.04))  # below the slab plane: coplanar catchers speckle
bpy.context.object.is_shadow_catcher = True

# camera
c = spec['cam']
cam_data = bpy.data.cameras.new('cam')
cam = bpy.data.objects.new('cam', cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
if c.get('ortho'):
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = c['ortho']
else:
    cam_data.lens = c.get('lens', 85)
cam.location = Vector(c['loc'])
tgt = Vector(c.get('target', (0, 0, 0)))
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
if c.get('fstop'):
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = (tgt - cam.location).length
    cam_data.dof.aperture_fstop = c['fstop']
cam_data.clip_end = 2000


def set_lights(lights):
    for o in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    for i, l in enumerate(lights):
        ld = bpy.data.lights.new(f'l{i}', 'AREA')
        ld.energy = l['power']
        ld.size = l.get('size', 30)
        ld.color = l.get('color', (1, 0.96, 0.9))
        lo = bpy.data.objects.new(f'l{i}', ld)
        sc.collection.objects.link(lo)
        az, el, dist = math.radians(l['az']), math.radians(l['el']), l.get('dist', 120)
        lo.location = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
        lo.rotation_euler = (-lo.location).to_track_quat('-Z', 'Y').to_euler()


variants = spec.get('variants') or {'': spec['lights']}
for vname, lights in variants.items():
    set_lights(lights)
    sc.render.filepath = os.path.join(HERE, spec['out']) + (('_' + vname) if vname else '') + '.png'
    bpy.ops.render.render(write_still=True)
    print('RENDERED', sc.render.filepath)
