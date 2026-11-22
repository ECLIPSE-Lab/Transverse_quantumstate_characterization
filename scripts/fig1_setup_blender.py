"""Blender scene for Fig. 1: the 4D-STEM experiment with the MEMS vortex probe.

Top to bottom along the beam (-z): field-emission source, C2 aperture, MEMS spiral phase plate in the
C3 aperture plane, the vortex field at fractional-Fourier orders 0 < a < 1
(converging), the reconstructed specimen at a = 1 with the focused probe at one
scan position, the field at 1 < a < 2 (spreading), and the detector with the
measured frame at that position. Distances and widths are schematic.

The textures come from fig1_setup_assets_native.py (scan 1085, native detector; the first version used
fig1_setup_assets.py, stem 0036). Yellow arrows on the specimen show the raster scan of the probe (three
fast-scan arrows, one slow-scan arrow). No text is rendered; labels are added afterwards (fig1_combined.py).

Run:
    blender -b -P fig1_setup_blender.py -- [--draft] [--out PATH] [--gpu]
"""

import json
import math
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("ASSETS", os.path.join(HERE, "..", "typst", "figures", "fig1_setup"))

# Schematic geometry (Blender units). The beam travels along -z.
Z_SRC = 12.65  # apex of the field-emission tip
Z_C2 = 11.6
Z_MEMS = 9.6
Z_SPEC = 4.2
Z_DET = 0.0
W_AP = 1.0     # beam radius at the aperture plane (a = 0)
W_FOCUS = 0.32  # beam radius at the specimen (a = 1), enlarged to stay visible
W_DET = 1.25   # beam radius at the detector (a = 2)
FIELD_RMS = 0.6  # the field's rms radius as a fraction of the beam radius
WORLD_FILL = 0.35     # environment light on the hardware (background stays white)
CAM_ELEV_DEG = 28.0   # orthographic view from above the side
CAM_AZIM_DEG = -50.0
CAM_ORTHO_SCALE = 14.9  # scene height in view (portrait: the larger side)


def z_of(a):
    """Height of the plane of order a: linear in a between the planes."""
    if a <= 1.0:
        return Z_MEMS - 0.45 - (Z_MEMS - 0.45 - Z_SPEC - 0.08) * a
    return Z_SPEC - (Z_SPEC - Z_DET - 0.35) * (a - 1.0)


def w_of(a):
    """Beam radius at order a (the width of a beam through a focus)."""
    c, s = abs(math.cos(math.pi * a / 2)), abs(math.sin(math.pi * a / 2))
    return math.hypot(W_AP * c, W_FOCUS * s) if a <= 1 else math.hypot(W_DET * c, W_FOCUS * s)


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def image(name):
    return bpy.data.images.load(os.path.join(ASSETS, name), check_existing=True)


def tex_node(nodes, name):
    t = nodes.new("ShaderNodeTexImage")
    t.image = image(name)
    t.interpolation = "Cubic"
    t.extension = "CLIP"
    return t


def emissive_cutout(name, tex_name, strength=1.0):
    """Emission coloured by the texture, transparent by its alpha."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.blend_method = "BLEND"
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    tex = tex_node(nodes, tex_name)
    emi = nodes.new("ShaderNodeEmission")
    emi.inputs["Strength"].default_value = strength
    tr = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(tex.outputs["Color"], emi.inputs["Color"])
    links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    links.new(tr.outputs["BSDF"], mix.inputs[1])
    links.new(emi.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def principled(name, color, metallic=0.0, roughness=0.5, alpha_tex=None, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha
    if alpha_tex or alpha < 1.0:
        m.blend_method = "BLEND"
    if alpha_tex:
        tex = tex_node(m.node_tree.nodes, alpha_tex)
        m.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return m


def plane(name, size, z, mat, x=0.0, y=0.0):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(x, y, z))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    return ob


def c2_aperture():
    bpy.ops.mesh.primitive_cylinder_add(radius=1.7, depth=0.08, location=(0, 0, Z_C2), vertices=128)
    disc = bpy.context.active_object
    disc.name = "C2_aperture"
    bpy.ops.mesh.primitive_cylinder_add(radius=1.05, depth=0.3, location=(0, 0, Z_C2), vertices=128)
    hole = bpy.context.active_object
    mod = disc.modifiers.new("hole", "BOOLEAN")
    mod.object = hole
    mod.operation = "DIFFERENCE"
    bpy.context.view_layer.objects.active = disc
    bpy.ops.object.modifier_apply(modifier="hole")
    bpy.data.objects.remove(hole)
    disc.data.materials.append(principled("platinum", (0.95, 0.78, 0.50), 0.85, 0.16))
    bpy.ops.object.shade_smooth()


def mems_plate(meta):
    """The chip as a thin plate; the beam hole and the needle come from the data."""
    m = meta["mems"]
    size = 2 * W_AP * FIELD_RMS * m["half_px"] / m["hole_rms_px"]
    mat = principled("membrane", (1, 1, 1), 0.55, 0.3, alpha_tex="mems_mask.png")
    nodes = mat.node_tree.nodes
    mat.node_tree.links.new(
        nodes["Image Texture"].outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"]
    )
    ob = plane("MEMS_plate", size, Z_MEMS, mat)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.06
    # chip frame around the membrane
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, Z_MEMS - 0.05))
    frame = bpy.context.active_object
    frame.name = "MEMS_frame"
    frame.scale = (3.4, 3.4, 0.16)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, Z_MEMS - 0.05))
    cut = bpy.context.active_object
    cut.scale = (size * 0.98, size * 0.98, 0.5)
    mod = frame.modifiers.new("window", "BOOLEAN")
    mod.object = cut
    mod.operation = "DIFFERENCE"
    bpy.context.view_layer.objects.active = frame
    bpy.ops.object.modifier_apply(modifier="window")
    bpy.data.objects.remove(cut)
    frame.data.materials.append(principled("silicon", (0.16, 0.17, 0.22), 0.5, 0.3))
    gold = principled("gold", (0.93, 0.71, 0.30), 1.0, 0.25)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):  # bond pads on the frame
        bpy.ops.mesh.primitive_cube_add(
            size=1, location=(sx * 1.45, sy * 1.45, Z_MEMS + 0.035)
        )
        pad = bpy.context.active_object
        pad.scale = (0.32, 0.32, 0.02)
        pad.data.materials.append(gold)


def field_slices(meta):
    for o in meta["orders"]:
        a = o["a"]
        size = 2 * w_of(a) * FIELD_RMS * o["half_px"] / o["rms_px"]
        mat = emissive_cutout(f"field_{a:.1f}", f"slice_a{a:.1f}.png")
        plane(f"field_a{a:.1f}", size, z_of(a), mat)


def specimen(meta):
    """Slab textured with the object phase, shifted so the marked position is on axis."""
    side = 3.0
    u, v = meta["specimen"]["marked_uv"]
    x0, y0 = (0.5 - u) * side, (0.5 - v) * side
    mat = principled("specimen", (1, 1, 1), 0.0, 0.6)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    tex = tex_node(mat.node_tree.nodes, "specimen.png")
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    ob = plane("specimen", side, Z_SPEC, mat, x0, y0)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.05


def arrow(name, start, end, mat, r_shaft=0.022, r_head=0.065, l_head=0.16):
    """Flat-lying arrow (cylinder shaft and cone head) from start to end, both (x, y, z)."""
    import mathutils
    s, e = mathutils.Vector(start), mathutils.Vector(end)
    d = e - s; length = d.length; u = d.normalized()
    rot = u.to_track_quat("Z", "Y").to_euler()
    shaft_len = length - l_head
    bpy.ops.mesh.primitive_cylinder_add(radius=r_shaft, depth=shaft_len, vertices=24,
                                        location=s + u * (shaft_len / 2), rotation=rot)
    sh = bpy.context.active_object; sh.name = name + "_shaft"; sh.data.materials.append(mat)
    bpy.ops.mesh.primitive_cone_add(radius1=r_head, radius2=0.0, depth=l_head, vertices=24,
                                    location=s + u * (shaft_len + l_head / 2), rotation=rot)
    hd = bpy.context.active_object; hd.name = name + "_head"; hd.data.materials.append(mat)


def scan_arrows():
    """Raster scan of the probe on the specimen: fast scan along +x (three rows), slow scan along -y."""
    m = bpy.data.materials.new("scan_arrow"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Color"].default_value = (1.0, 0.62, 0.02, 1.0); emi.inputs["Strength"].default_value = 1.6
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    z = Z_SPEC + 0.06
    for k, y in enumerate((-0.25, -0.60, -0.95)):
        arrow(f"fast{k}", (-1.25, y, z), (-0.25, y, z), m)
    arrow("slow", (-1.45, -0.15, z), (-1.45, -1.05, z), m)


def source():
    """Field-emission tip (tungsten cone, apex down) with a glowing apex, and the diverging beam to the C2
    aperture, which clips it."""
    bpy.ops.mesh.primitive_cone_add(radius1=0.32, radius2=0.0, depth=1.0, vertices=64,
                                    location=(0, 0, Z_SRC + 0.5), rotation=(math.pi, 0, 0))
    tip = bpy.context.active_object; tip.name = "source_tip"
    tip.data.materials.append(principled("tungsten", (0.62, 0.63, 0.66), 0.9, 0.25))
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cylinder_add(radius=0.07, depth=0.5, vertices=32, location=(0, 0, Z_SRC + 1.2))
    wire = bpy.context.active_object; wire.name = "source_wire"
    wire.data.materials.append(principled("tungsten_wire", (0.62, 0.63, 0.66), 0.9, 0.25))
    m = bpy.data.materials.new("source_glow"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Color"].default_value = (0.75, 0.85, 1.0, 1.0); emi.inputs["Strength"].default_value = 6.0
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07, location=(0, 0, Z_SRC), segments=32, ring_count=16)
    glow = bpy.context.active_object; glow.name = "source_glow"; glow.data.materials.append(m)
    bpy.ops.mesh.primitive_cone_add(radius1=1.45, radius2=0.03, depth=Z_SRC - Z_C2 - 0.1, vertices=96,
                                    end_fill_type="NOTHING", location=(0, 0, (Z_SRC + Z_C2) / 2))
    cone = bpy.context.active_object; cone.name = "source_beam"
    cone.data.materials.append(principled("beam_src", (0.55, 0.65, 0.85), 0.0, 0.3, alpha=0.10))
    bpy.ops.object.shade_smooth()


def detector():
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, Z_DET - 0.12))
    box = bpy.context.active_object
    box.name = "detector_body"
    box.scale = (3.4, 3.4, 0.22)
    box.data.materials.append(principled("detector_body", (0.08, 0.08, 0.09), 0.2, 0.5))
    size = 2 * W_DET * 1.45
    plane("detector_frame", size, Z_DET + 0.001, emissive_cutout("frame", "detector.png"))


def beam_envelope(n_z=80, n_phi=96):
    """A faint surface of revolution through the beam radius w(a), and the
    parallel beam from the C2 aperture down to the MEMS plate."""
    verts, faces = [], []
    a_vals = [2.0 * k / (n_z - 1) for k in range(n_z)]
    profile = [(Z_C2, W_AP * 1.05), (Z_MEMS, W_AP * 1.05)]
    profile += [(z_of(a), w_of(a)) for a in a_vals]
    n_z = len(profile)
    for z, r in profile:
        for j in range(n_phi):
            p = 2 * math.pi * j / n_phi
            verts.append((r * math.cos(p), r * math.sin(p), z))
    for i in range(n_z - 1):
        for j in range(n_phi):
            j2 = (j + 1) % n_phi
            faces.append((i * n_phi + j, i * n_phi + j2, (i + 1) * n_phi + j2, (i + 1) * n_phi + j))
    me = bpy.data.meshes.new("beam")
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new("beam", me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(principled("beam", (0.55, 0.65, 0.85), 0.0, 0.3, alpha=0.10))
    for poly in me.polygons:
        poly.use_smooth = True


def lights_camera(draft):
    world = bpy.data.worlds.new("white")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = nodes["Background"]  # what the camera sees: pure white
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    fill = nodes.new("ShaderNodeBackground")  # what lights the scene: dimmer
    fill.inputs["Color"].default_value = (1, 1, 1, 1)
    fill.inputs["Strength"].default_value = WORLD_FILL
    path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(fill.outputs["Background"], mix.inputs[1])
    links.new(bg.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], nodes["World Output"].inputs["Surface"])
    bpy.ops.object.light_add(type="AREA", location=(5, -5, 12))
    key = bpy.context.active_object
    key.data.energy = 900
    key.data.size = 6
    key.rotation_euler = (math.radians(35), 0, math.radians(45))
    bpy.ops.object.light_add(type="AREA", location=(-6, 6, 14))  # rim light: metal highlight
    rim = bpy.context.active_object
    rim.data.energy = 600
    rim.data.size = 4
    rim.rotation_euler = (math.radians(-30), 0, math.radians(-135))
    target = bpy.data.objects.new("target", None)
    bpy.context.collection.objects.link(target)
    target.location = (0, 0, (Z_SRC + 1.45 + Z_DET) / 2)
    elev, azim, dist = math.radians(CAM_ELEV_DEG), math.radians(CAM_AZIM_DEG), 40.0
    loc = (
        dist * math.cos(elev) * math.cos(azim),
        dist * math.cos(elev) * math.sin(azim),
        target.location.z + dist * math.sin(elev),
    )
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = CAM_ORTHO_SCALE
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 48 if draft else 512
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "Standard"
    # 89 mm single column, portrait; 600 dpi final
    sc.render.resolution_x, sc.render.resolution_y = (700, 1150) if draft else (2102, 3450)
    sc.render.film_transparent = False


def anchors(meta, out):
    """Image position (pixels, origin top left) of the leftmost visible point of each component, for the labels."""
    from bpy_extras.object_utils import world_to_camera_view
    import mathutils
    sc = bpy.context.scene; cam = sc.camera
    bpy.context.view_layer.update()
    rx, ry = sc.render.resolution_x, sc.render.resolution_y
    u, v = meta["specimen"]["marked_uv"]; x0, y0 = (0.5 - u) * 3.0, (0.5 - v) * 3.0

    def ring(r, z, n=72, cx=0.0, cy=0.0):
        return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n), z) for k in range(n)]

    def square(h, z, cx=0.0, cy=0.0):
        return [(cx + sx * h, cy + sy * h, z) for sx in (-1, 1) for sy in (-1, 1)]
    comps = {"source": ring(0.2, Z_SRC + 0.4), "c2": ring(1.7, Z_C2), "mems": square(1.7, Z_MEMS),
             "specimen": square(1.5, Z_SPEC, x0, y0), "detector": square(1.7, Z_DET)}
    res = {}
    for k, pts in comps.items():
        px = []
        for p in pts:
            c = world_to_camera_view(sc, cam, mathutils.Vector(p))
            px.append((c.x * rx, (1 - c.y) * ry))
        res[k] = min(px)
    with open(out, "w") as f:
        json.dump({"resolution": [rx, ry], "leftmost_px": res}, f, indent=1)


def use_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                bpy.context.scene.cycles.device = "GPU"
                return kind
        except TypeError:
            continue
    return "CPU"


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    draft = "--draft" in argv
    out = argv[argv.index("--out") + 1] if "--out" in argv else os.path.join(
        ASSETS, "fig1_setup_draft.png" if draft else "fig1_setup.png"
    )
    with open(os.path.join(ASSETS, "assets.json")) as f:
        meta = json.load(f)
    clear()
    source()
    c2_aperture()
    mems_plate(meta)
    field_slices(meta)
    specimen(meta)
    scan_arrows()
    detector()
    beam_envelope()
    lights_camera(draft)
    device = use_gpu() if "--gpu" in argv else "CPU"
    sc = bpy.context.scene
    if device == "OPTIX":
        sc.cycles.denoiser = "OPTIX"
    else:  # the distro build has no OpenImageDenoise
        sc.cycles.use_denoising = False
        sc.cycles.samples *= 4
    anchors(meta, os.path.splitext(out)[0] + "_anchors.json")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.splitext(out)[0] + ".blend")
    bpy.context.scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f"rendered {out} on {device}")


if __name__ == "__main__":
    main()
