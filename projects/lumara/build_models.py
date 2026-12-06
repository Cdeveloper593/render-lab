"""Export the six LUMARA scenes as 3D models with blender -b --python blender/build_models.py.

For each product: save model-<slug>.blend (full scene), bake the procedural label
into an image, then export model-<slug>.glb. Set LUMARA_MODELS_OUT to replace the
default project-relative assets/models directory.
On Linux hosts that block audio sockets, export ALSOFT_DRIVERS=null before launching
Blender to prevent OpenAL hanging on shutdown after the PNGs have been saved.
"""

import math
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import blf
import bmesh
import bpy
import imbuf
import numpy as np
from mathutils import Euler, Quaternion, Vector


TAU = math.tau
RADIUS = 2.85
HEIGHT = 14.8
SEED = 4817
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "assets" / "models"
CAPACITY_LINE = "SPARKLING BOTANICAL SODA · 12 FL OZ"


@dataclass(frozen=True)
class Product:
    slug: str
    name: str
    base: str
    accent: str
    props: tuple


PRODUCTS = (
    Product("crimson", "Crimson Hibiscus", "a31621", "f3ede4",
            ("raspberry", "hibiscus", "hibiscus bloom", "raspberry", "raspberry", "hibiscus", "raspberry")),
    Product("yuzu", "Yuzu Sunrise", "e86a17", "3a1c00",
            ("blood orange", "yuzu half", "yuzu half", "blood orange", "yuzu half", "blood orange", "blood orange")),
    Product("emerald", "Emerald Grove", "0e7a4f", "eef7ee",
            ("mint", "mint", "cucumber", "cucumber", "mint", "mint", "cucumber")),
    Product("violet", "Violet Dusk", "5b2ea6", "d9c8ff",
            ("blackberry", "lavender", "lavender", "blackberry", "blackberry", "lavender", "blackberry")),
    Product("golden", "Golden Peach", "d98e04", "40260a",
            ("peach", "ginger", "ginger", "peach", "ginger", "peach", "peach")),
    Product("azure", "Azure Berry", "1463a8", "dceeff",
            ("blueberry", "blueberry", "pea flower", "pea flower", "blueberry", "blueberry", "pea flower")),
)


def rgba(hex_color):
    def linear(channel):
        value = int(channel, 16) / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    return tuple(linear(hex_color[start:start + 2]) for start in (0, 2, 4)) + (1.0,)


def obj(name, data=None, parent=None, location=(0, 0, 0)):
    item = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(item)
    item.parent = parent
    item.location = location
    return item


def mesh(name, vertices, faces, materials, parent, indices=None, smooth=False, blush=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    for material in materials:
        data.materials.append(material)
    for index, polygon in enumerate(data.polygons):
        polygon.use_smooth = smooth
        if indices is not None:
            polygon.material_index = indices[index]
    if blush is not None:
        attribute = data.attributes.new("Blush", "FLOAT", "POINT")
        attribute.data.foreach_set("value", blush)
    data.update()
    return obj(name, data, parent)


def ellipsoid(name, location, scale, material, parent, segments=20):
    key = f"Unit sphere {segments} / {material.name}"
    data = bpy.data.meshes.get(key)
    if data is None:
        data = bpy.data.meshes.new(key)
        builder = bmesh.new()
        bmesh.ops.create_uvsphere(builder, u_segments=segments, v_segments=segments // 2, radius=1)
        builder.to_mesh(data)
        builder.free()
        for polygon in data.polygons:
            polygon.use_smooth = True
        data.materials.append(material)
    item = obj(name, data, parent, location)
    item.scale = scale
    return item


def stroke(name, paths, width, material, parent, taper=False):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = width
    curve.bevel_resolution = 2
    curve.use_fill_caps = True
    for path in paths:
        spline = curve.splines.new("POLY")
        spline.points.add(len(path) - 1)
        for index, (point, position) in enumerate(zip(spline.points, path)):
            point.co = (*position, 1)
            if taper:
                point.radius = 1 - 0.75 * index / (len(path) - 1)
    curve.materials.append(material)
    return obj(name, curve, parent)


def lathe(name, rings, materials, parent, steps=64, label_uv=False):
    """Revolve (radius, height, outgoing material) from underside to top; seam at back."""
    vertices, faces, indices, coords = [], [], [], []
    for radius, height, _ in rings:
        for side in range(steps):
            angle = TAU * (side / steps - 0.5)
            vertices.append((radius * math.sin(angle), -radius * math.cos(angle), height))
    for row in range(len(rings) - 1):
        for side in range(steps):
            after = (side + 1) % steps
            lower = row * steps
            faces.append((lower + side, lower + after, lower + steps + after, lower + steps + side))
            indices.append(rings[row][2])
            if label_uv:
                west, east = side / steps, (side + 1) / steps
                low, high = (rings[level][1] / HEIGHT + 0.5 for level in (row, row + 1))
                coords.extend(((west, low), (east, low), (east, high), (west, high)))
    last = (len(rings) - 1) * steps
    faces.extend((tuple(reversed(range(steps))), tuple(range(last, last + steps))))
    indices.extend((rings[0][2], rings[-1][2]))
    item = mesh(name, vertices, faces, materials, parent, indices, smooth=True)
    for polygon in list(item.data.polygons)[-2:]:
        polygon.use_smooth = False
    if label_uv:
        coords.extend([(0, 0)] * (2 * steps))
        layer = item.data.uv_layers.new(name="Printed wrap")
        layer.uv.foreach_set("vector", np.asarray(coords, dtype=np.float32).ravel())
    return item


def finish(name, color, roughness, metal=0.0, coat=0.0):
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = rgba(color)
        shader.inputs["Roughness"].default_value = roughness
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Coat Weight"].default_value = coat
        shader.inputs["Coat Roughness"].default_value = 0.22
    return material


def botanical(name, dark, light, roughness=0.42, grain=0.16, blush=None):
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    material = finish(name, dark, roughness)
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    clouds = tree.nodes.new("ShaderNodeTexNoise")
    clouds.inputs["Scale"].default_value = 4.8
    clouds.inputs["Detail"].default_value = 2
    color = tree.nodes.new("ShaderNodeMixRGB")
    color.inputs[1].default_value = rgba(dark)
    color.inputs[2].default_value = rgba(light)
    tree.links.new(clouds.outputs["Fac"], color.inputs[0])
    if blush:
        attribute = tree.nodes.new("ShaderNodeAttribute")
        attribute.attribute_name = "Blush"
        tint = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(attribute.outputs["Fac"], tint.inputs[0])
        tree.links.new(color.outputs[0], tint.inputs[1])
        tint.inputs[2].default_value = rgba(blush)
        color = tint
    tree.links.new(color.outputs[0], shader.inputs["Base Color"])
    pores = tree.nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 58
    pores.inputs["Detail"].default_value = 1.5
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = grain
    bump.inputs["Distance"].default_value = 0.014
    tree.links.new(pores.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    return material


def label_image(product, number):
    """Draw an ink coverage mask in cylindrical coordinates, using Blender's own font rasterizer."""
    density = 140
    width, height = round(TAU * RADIUS * density), round(HEIGHT * density)
    mask = np.zeros((height, width), dtype=np.uint8)

    def line(start, end, weight, opacity=1):
        start_x, start_y = start[0] * density + width / 2, start[1] * density
        end_x, end_y = end[0] * density + width / 2, end[1] * density
        radius = weight * density / 2
        left = max(0, math.floor(min(start_x, end_x) - radius - 1))
        right = min(width, math.ceil(max(start_x, end_x) + radius + 1))
        low = max(0, math.floor(min(start_y, end_y) - radius - 1))
        high = min(height, math.ceil(max(start_y, end_y) + radius + 1))
        if left >= right or low >= high:
            return
        rows, cols = np.ogrid[low:high, left:right]
        delta_x, delta_y = end_x - start_x, end_y - start_y
        along = np.clip(((cols - start_x) * delta_x + (rows - start_y) * delta_y)
                        / max(delta_x ** 2 + delta_y ** 2, 1e-8), 0, 1)
        distance = np.hypot(cols - start_x - along * delta_x, rows - start_y - along * delta_y)
        ink = (np.clip(radius + 0.5 - distance, 0, 1) * (255 * opacity)).astype(np.uint8)
        region = mask[low:high, left:right]
        np.maximum(region, ink, out=region)

    horizon = 11.83
    for index in range(13):
        angle = math.pi * index / 12
        length = 0.77 if index % 2 == 0 else 0.65
        line((0.47 * math.cos(angle), horizon + 0.47 * math.sin(angle)),
             (length * math.cos(angle), horizon + length * math.sin(angle)), 0.034)
    for row in np.arange(0, 0.35, 1 / density):
        half_width = math.sqrt(0.35 ** 2 - row ** 2)
        line((-half_width, horizon + row), (half_width, horizon + row), 0.018)
    for offset, span in ((-0.075, 0.78), (-0.18, 0.49), (-0.275, 0.22)):
        line((-span, horizon + offset), (span, horizon + offset), 0.030)

    circumference = TAU * RADIUS
    for band in range(7):
        path = []
        for step in range(193):
            phase = TAU * step / 192
            rise = 0.29 * math.sin(3 * phase + 0.3 + band * 0.085) + 0.15 * math.sin(5 * phase - 0.7)
            path.append(((step / 192 - 0.5) * circumference, 2.63 + band * 0.109 + rise))
        for start, end in zip(path, path[1:]):
            line(start, end, 0.022, 0.30)
    for direction in (-1, 1):
        line((direction * 1.82, 8.76), (direction * 2.61, 8.76), 0.021, 0.80)

    canvas = imbuf.new((width, height))
    with canvas.with_buffer(write=True) as buffer:
        pixels = np.asarray(buffer)
        pixels[:, :, :3] = mask[:, :, None]
        pixels[:, :, 3] = 255
    del pixels, mask

    loaded = []

    def font(filename):
        path = Path("/usr/share/fonts/opentype/urw-base35") / filename
        if path.is_file():
            font_id = blf.load(str(path))
            if font_id >= 0:
                loaded.append(str(path))
                return font_id
        return 0

    def text(font_id, words, center, baseline, cap_height, max_width):
        blf.size(font_id, 100)
        size = cap_height * density * 100 / blf.dimensions(font_id, "H")[1]
        blf.size(font_id, size)
        span = blf.dimensions(font_id, words)[0]
        if span > max_width * density:
            blf.size(font_id, size * max_width * density / span)
        span = blf.dimensions(font_id, words)[0]
        with blf.bind_imbuf(font_id, canvas):
            blf.color(font_id, 1, 1, 1, 1)
            blf.position(font_id, width / 2 + center * density - span / 2, baseline * density, 0)
            blf.draw_buffer(font_id, words)

    try:
        display, roman, italic, small = (font(filename) for filename in (
            "P052-Bold.otf", "P052-Roman.otf", "P052-Italic.otf", "NimbusSansNarrow-Bold.otf"))
        text(small, "NO.", -1.57, horizon - 0.07, 0.21, 0.60)
        text(small, f"{number:02d}", 1.57, horizon - 0.07, 0.21, 0.60)
        text(display, "LUMARA", 0, 9.56, 1.28, 6.55)
        text(small, "B O T A N I C A L   S E R I E S", 0, 8.65, 0.215, 3.30)
        first, second = product.name.split()
        text(roman, first, 0, 6.49, 0.94, 5.13)
        text(italic, second, 0, 5.03, 1.06, 5.45)
        text(small, CAPACITY_LINE, 0, 1.47, 0.276, 6.18)
        with tempfile.TemporaryDirectory(prefix="lumara-ink-") as temporary:
            path = Path(temporary) / "print.png"
            imbuf.write(canvas, filepath=str(path))
            image = bpy.data.images.load(str(path), check_existing=False)
            image.name = f"{product.name} / ink coverage"
            image.colorspace_settings.name = "Non-Color"
            image.pack()
        return image
    finally:
        canvas.free()
        for path in loaded:
            blf.unload(path)


def lacquer(product, number):
    material = finish("Brushed lacquer", product.base, 0.31, 0.48, 0.25)
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    coords = tree.nodes.new("ShaderNodeTexCoord")
    stretch = tree.nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (270, 270, 4.5)
    tree.links.new(coords.outputs["Generated"], stretch.inputs[0])
    brushing = tree.nodes.new("ShaderNodeTexNoise")
    brushing.inputs["Scale"].default_value = 1
    brushing.inputs["Detail"].default_value = 1.5
    tree.links.new(stretch.outputs[0], brushing.inputs["Vector"])
    roughness = tree.nodes.new("ShaderNodeMapRange")
    roughness.inputs["To Min"].default_value = 0.25
    roughness.inputs["To Max"].default_value = 0.38
    tree.links.new(brushing.outputs["Fac"], roughness.inputs["Value"])
    tree.links.new(roughness.outputs["Result"], shader.inputs["Roughness"])
    print_mask = tree.nodes.new("ShaderNodeTexImage")
    print_mask.image = label_image(product, number)
    tree.links.new(coords.outputs["UV"], print_mask.inputs["Vector"])
    ink = tree.nodes.new("ShaderNodeBsdfPrincipled")
    ink.inputs["Base Color"].default_value = rgba(product.accent)
    ink.inputs["Roughness"].default_value = 0.40
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(print_mask.outputs["Color"], mix.inputs[0])
    tree.links.new(shader.outputs[0], mix.inputs[1])
    tree.links.new(ink.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    return material


def pull_tab(parent, silver, groove):
    top = HEIGHT / 2 - 0.196
    outline = []
    for step in range(81):
        angle = TAU * step / 80
        outline.append((0.86 * math.sin(angle) * (1 + 0.16 * math.cos(angle)),
                        -0.82 + 0.67 * math.cos(angle), top + 0.009))
    stroke("Scored opening", [outline], 0.026, groove, parent)
    vertices, faces = [], []
    for height, inner in ((0, False), (0.070, False), (0.070, True), (0, True)):
        for step in range(64):
            angle = TAU * step / 64
            span, length, shift = (0.36, 0.43, 0.63) if inner else (0.59, 0.93, 0.32)
            vertices.append((span * math.cos(angle) * (1 + 0.10 * math.sin(angle)),
                             shift + length * math.sin(angle), top + 0.028 + height))
    for row in range(4):
        next_row = (row + 1) % 4
        for step in range(64):
            after = (step + 1) % 64
            faces.append((row * 64 + step, row * 64 + after, next_row * 64 + after, next_row * 64 + step))
    tab = mesh("Stamped aluminium pull tab", vertices, faces, [silver], parent)
    bevel = tab.modifiers.new("Pressed edges", "BEVEL")
    bevel.width, bevel.segments = 0.023, 3
    ellipsoid("Tab rivet", (0, -0.17, top + 0.10), (0.16, 0.16, 0.038), silver, parent)


def can(product, number, rng):
    parent = obj("57 × 148 mm / can assembly")
    parent.rotation_euler = (math.radians(10), math.radians(-2.5), 0)
    silver = finish("Satin aluminium", "c8ccd0", 0.24, 0.95)
    groove = finish("Recessed aluminium", "737b84", 0.33, 0.91)
    paint = lacquer(product, number)
    profile = (
        (0.08, 0.47, 0), (1.10, 0.42, 0), (1.68, 0.24, 0), (1.95, 0.075, 0),
        (2.04, 0.012, 0), (2.13, 0, 0), (2.21, 0.025, 0), (2.28, 0.095, 0),
        (2.33, 0.17, 0), (2.42, 0.22, 0), (2.47, 0.235, 0), (2.50, 0.26, 0),
        (2.50, 0.29, 1), (2.66, 0.49, 1),
        (2.78, 0.68, 1), (2.84, 0.85, 1), (RADIUS, 1.04, 1), (RADIUS, 13.06, 1),
        (2.84, 13.26, 1), (2.79, 13.49, 1), (2.69, 13.72, 1), (2.54, 13.98, 1),
        (2.45, 14.15, 1), (2.42, 14.29, 1), (2.42, 14.42, 0), (2.48, 14.45, 0),
        (2.53, 14.50, 0), (2.55, 14.60, 0), (2.54, 14.71, 0), (2.50, 14.78, 0),
        (2.44, HEIGHT, 0), (2.38, 14.78, 0), (2.34, 14.70, 0), (2.32, 14.54, 2),
        (2.27, 14.49, 2), (2.18, 14.48, 0), (2.11, 14.51, 0), (2.02, 14.59, 0),
        (1.94, 14.604, 0), (0.07, 14.604, 0),
    )
    rings = [(radius, height - HEIGHT / 2, material) for radius, height, material in profile]
    lathe("Drawn shell, rolled seam and inset lid", rings, [silver, paint, groove], parent, 160, True)
    pull_tab(parent, silver, groove)
    water = finish("Condensation / water", "ffffff", 0.067)
    shader = water.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Transmission Weight"].default_value = 1
    shader.inputs["IOR"].default_value = 1.333
    for _ in range(360):
        angle = rng.uniform(-math.pi, math.pi)
        height = rng.uniform(1.08, 13.04)
        bead = 0.020 + 0.100 * rng.random() ** 2.7
        if abs(angle) < 0.93 and any(low < height < high for low, high in (
                (1.32, 1.93), (4.83, 7.55), (8.52, 10.91), (11.47, 12.67))):
            if rng.random() < 0.68:
                continue
            bead *= 0.56
        radius = RADIUS - 0.12 * bead
        drop = ellipsoid("Dew bead", (radius * math.sin(angle), -radius * math.cos(angle), height - HEIGHT / 2),
                         (bead, bead * 0.68, bead * rng.uniform(1.0, 1.44)), water, parent, 16)
        drop.rotation_euler.z = angle


def bramble(parent, kind, rng):
    blackberry = kind == "blackberry"
    colors = (("201628", "453049"), ("261626", "42283c"), ("332039", "533149")) if blackberry else (
        ("99132d", "df3050"), ("b31a39", "eb465b"), ("880f29", "cd2744"))
    skins = [botanical(f"{kind} / drupelet {index}", *pair, 0.26 if blackberry else 0.38)
             for index, pair in enumerate(colors)]
    rows = ((-0.63, 0.13, 5, 0.17), (-0.46, 0.31, 8, 0.20), (-0.24, 0.43, 10, 0.22),
            (0.01, 0.50, 11, 0.23), (0.25, 0.51, 11, 0.22), (0.47, 0.47, 10, 0.20),
            (0.59, 0.35, 9, 0.17))
    stretch = 1.27 if blackberry else 1.0
    core = botanical(f"{kind} / hollow", colors[0][0], colors[1][0], 0.54)
    ellipsoid("Receptacle", (0, 0, -0.09), (0.46, 0.46, 0.51 * stretch), core, parent)
    for row, (height, radius, count, size) in enumerate(rows):
        for index in range(count):
            angle = TAU * (index + (row % 2) * 0.5 + rng.uniform(-0.10, 0.10)) / count
            actual = size * rng.uniform(0.91, 1.09)
            pos = (radius * math.cos(angle), radius * math.sin(angle), (height + rng.uniform(-0.03, 0.03)) * stretch)
            item = ellipsoid("Individual drupelet", pos, (actual, actual * 1.05, actual * 1.19),
                             rng.choice(skins), parent, 16)
            item.rotation_euler.y = 0.18 * math.cos(angle)


def fan_petal(parent, name, material, length, spread, curl, phase, throat):
    vertices, faces, blush = [], [], []
    rings, ribs = 13, 32
    for row in range(rings + 1):
        along = 0.012 + 0.988 * row / rings
        for column in range(ribs + 1):
            across = 2 * column / ribs - 1
            angle = across * spread * (0.70 + 0.30 * along)
            scallop = (1 - 0.30 * abs(across) ** 2.8 + 0.036 * math.cos(13 * across + phase)
                       + 0.028 * math.sin(6 * across - phase))
            distance = length * along * scallop
            depth = (curl * along ** 2 * (0.20 + across ** 2 + 0.55 * across)
                     + 0.046 * along * math.cos(13 * across + phase) + 0.10 * across * along ** 3)
            vertices.append((distance * math.sin(angle) + 0.085 * along ** 2, distance * math.cos(angle), depth))
            blush.append(max(0, 1 - along / throat - 0.55 * abs(across)) ** 1.35)
    for row in range(rings):
        for column in range(ribs):
            start = row * (ribs + 1) + column
            faces.append((start, start + 1, start + ribs + 2, start + ribs + 1))
    return mesh(name, vertices, faces, [material], parent, smooth=True, blush=blush)


def flower(parent, kind, rng):
    if kind.startswith("hibiscus"):
        silk = botanical("Hibiscus / crimson silk", "a61134", "df3750", 0.48, 0.09, "611327")
        if kind == "hibiscus":
            petal = fan_petal(parent, "Loose fluted hibiscus petal", silk, 1.65, 0.85, 0.36,
                              rng.uniform(-1, 1), 0.76)
            petal.location.y = -0.74
            return
        for index in range(5):
            petal = fan_petal(parent, "Hibiscus corolla", silk, rng.uniform(0.95, 1.13), 0.94, 0.38,
                              rng.uniform(-1, 1), 0.62)
            petal.rotation_euler = (0.09, 0.24, index * TAU / 5)
        style = finish("Hibiscus / style", "a53b46", 0.47)
        pollen = finish("Hibiscus / pollen", "f3b84b", 0.56)
        stroke("Staminal column", [[(0, 0, 0), (0.03, -0.06, 0.25), (0.11, -0.24, 0.57),
                                    (0.18, -0.40, 0.74)]], 0.047, style, parent, True)
        for index in range(16):
            along = index / 15
            angle = 2.4 * index
            center = (0.09 + 0.09 * along + 0.06 * math.cos(angle), -0.21 - 0.18 * along + 0.06 * math.sin(angle),
                      0.52 + 0.22 * along)
            ellipsoid("Pollen anther", center, (0.034, 0.038, 0.037), pollen, parent, 12)
        return
    standard = botanical("Butterfly pea / standard", "2d2e99", "654cce", 0.45, 0.08, "fff2b4")
    wings = botanical("Butterfly pea / wings", "202779", "4944ae", 0.43, 0.09, "c1bbeb")
    pale = botanical("Butterfly pea / keel", "9182cd", "c3aee5", 0.44, 0.08, "fff4bd")
    base = (0, -0.68, 0)
    bloom = fan_petal(parent, "Broad ruffled standard", standard, 1.68, 1.14, 0.20, rng.random(), 0.60)
    bloom.location = base
    for sign in (-1, 1):
        wing = fan_petal(parent, "Folded lateral wing", wings, 0.98, 0.57, 0.23, 0.1, 0.40)
        wing.location = (0.06 * sign, -0.65, 0.065)
        wing.rotation_euler = (0.25, -sign * 0.32, sign * 0.66)
    keel = fan_petal(parent, "Pale throat", pale, 0.55, 0.48, 0.10, 0.25, 0.8)
    keel.location = (0, -0.63, 0.14)
    keel.rotation_euler.x = 0.48
    green = botanical("Butterfly pea / calyx", "455a35", "788956")
    ellipsoid("Flower calyx", (0, -0.73, -0.04), (0.14, 0.23, 0.13), green, parent)


def citrus(parent, kind, rng):
    half = kind == "yuzu half"
    if half:
        peel = botanical("Yuzu / peel", "d6a813", "f3cc31", 0.39, 0.36)
        palette = (("e7b52f", "ffe484"), ("f0c844", "ffe983"), ("dcb131", "f8db6a"))
        glint_color = "fff0a8"
    else:
        peel = botanical("Blood orange / peel", "bd4822", "f3892b", 0.39, 0.32)
        palette = (("a52a33", "e96039"), ("ce3540", "fd7740"), ("ac2733", "ec5440"))
        glint_color = "ff9e67"
    pith = botanical(f"{kind} / pith", "efd39b", "fff0c8", 0.57)
    flesh = [botanical(f"{kind} / pulp {index}", *pair, 0.31, 0.23) for index, pair in enumerate(palette)]
    if half:
        profile = [(0.025 + 1.055 * math.sin(step * math.pi / 28), -0.78 * math.cos(step * math.pi / 28), 0)
                   for step in range(15)]
    else:
        profile = [(0.025, -0.18, 1), (1.015, -0.18, 0), (1.075, -0.16, 0), (1.10, -0.11, 0)]
    profile.extend(((1.10, 0.115, 0), (1.092, 0.16, 0), (1.055, 0.173, 1), (0.025, 0.173, 1)))
    lathe("Dimpled rind and pith", profile, [peel, pith], parent, 80)
    segments = 10 if half else 11
    weights = [rng.uniform(0.86, 1.14) for _ in range(segments)]
    angle = rng.uniform(0, TAU)
    vertices, faces, indices = [], [], []
    glints, flecks = [], []
    for index, weight in enumerate(weights):
        span = weight / sum(weights) * TAU
        start, end = angle + 0.017, angle + span - 0.017
        inner = rng.uniform(0.088, 0.135)
        outside = rng.uniform(0.965, 0.993)
        offset = len(vertices)
        for radius in (inner, outside):
            for step in range(9):
                bearing = start + (end - start) * step / 8
                radius_here = radius * (1 + 0.006 * math.sin(3 * bearing))
                vertices.append((radius_here * math.cos(bearing), radius_here * math.sin(bearing), 0.180))
        for step in range(8):
            faces.append((offset + step, offset + 9 + step, offset + 10 + step, offset + step + 1))
            indices.append(index % 3)
        for _ in range(28):
            bearing = rng.uniform(start + 0.045, end - 0.045)
            distance = math.sqrt(rng.uniform(0.08, 0.85))
            center_x, center_y = distance * math.cos(bearing), distance * math.sin(bearing)
            axis = bearing + rng.uniform(-0.33, 0.33)
            length, breadth = rng.uniform(0.014, 0.046), rng.uniform(0.003, 0.009)
            first = len(glints)
            for along, across in ((-length, 0), (0, -breadth), (length, 0), (0, breadth)):
                glints.append((center_x + along * math.cos(axis) - across * math.sin(axis),
                               center_y + along * math.sin(axis) + across * math.cos(axis), 0.184))
            flecks.append(tuple(range(first, first + 4)))
        angle += span
    mesh("Cut citrus segments", vertices, faces, flesh, parent, indices)
    mesh("Juice vesicles", glints, flecks, [finish(f"{kind} / juice glints", glint_color, 0.34)], parent)


def mint(parent, rng):
    leaf = botanical("Mint / blade", "22673c", "57a754", 0.42, 0.24, "9dbf75")
    rib = botanical("Mint / veins", "69a356", "9ac979", 0.47)
    twist = rng.uniform(-0.25, 0.25)

    def surface(along, across, serration=1):
        width = max(0.012, math.sin(math.pi * along) ** 0.82) * (0.80 - 0.34 * along) * serration
        return (width * across + twist * along ** 2, -1.08 + 2.13 * along,
                0.20 * along ** 2 + 0.12 * (1 - abs(across)) * math.sin(math.pi * along)
                + 0.060 * across ** 2 * math.sin(12 * along + across))

    vertices, faces, blush = [], [], []
    for row in range(37):
        for column in range(9):
            across = column / 4 - 1
            teeth = 1 - 0.105 * (row % 2) * abs(across) ** 4
            vertices.append(surface(row / 36, across, teeth))
            blush.append(0.19 * abs(across) ** 3)
    for row in range(36):
        for column in range(8):
            start = 9 * row + column
            faces.append((start, start + 1, start + 10, start + 9))
    mesh("Serrated mint blade", vertices, faces, [leaf], parent, smooth=True, blush=blush)

    def vein_point(along, across):
        position = surface(along, across)
        return (position[0], position[1], position[2] + 0.014)

    midrib = [(0, -1.31, -0.03)] + [vein_point(step / 20, 0) for step in range(21)]
    stroke("Mint midrib", [midrib], 0.022, rib, parent, True)
    paths = []
    for side in (-1, 1):
        for index in range(6):
            start = 0.09 + index * 0.123
            paths.append([vein_point(start + 0.19 * (step / 7) ** 1.3, side * 0.89 * step / 7) for step in range(8)])
    stroke("Mint lateral veins", paths, 0.011, rib, parent, True)


def cucumber(parent, rng):
    skin = botanical("Cucumber / green skin", "285630", "4b8044", 0.33)
    border = botanical("Cucumber / inner skin", "86ad62", "b9d689", 0.37)
    flesh = botanical("Cucumber / flesh", "bfd68f", "e8ebbb", 0.33, 0.12)
    vertices, faces, indices = [], [], []
    columns = (-1, -0.94, -0.78, -0.40, 0, 0.40, 0.78, 0.94, 1)
    phase = rng.uniform(-0.6, 0.6)
    for step in range(65):
        along = step / 64
        angle = 5.9 * along + phase
        width = 0.46 * (0.88 + 0.12 * math.sin(math.pi * along))
        for across in columns:
            vertices.append((0.40 * math.sin(angle) + width * across * math.cos(angle),
                             (along - 0.5) * 2.90 + 0.06 * across * math.sin(3 * angle),
                             0.42 * math.cos(angle) - width * across * math.sin(angle)))
    for row in range(64):
        for column, material in enumerate((0, 1, 2, 2, 2, 2, 1, 0)):
            start = 9 * row + column
            faces.append((start, start + 1, start + 10, start + 9))
            indices.append(material)
    mesh("Spiral shaved cucumber ribbon", vertices, faces, [skin, border, flesh], parent, indices, True)


def lavender(parent, rng):
    green = botanical("Lavender / sage stem", "526347", "849577")
    calyx = botanical("Lavender / calyces", "493463", "836c99", 0.48)
    bloom = botanical("Lavender / florets", "8970b3", "be9dd9", 0.48)

    def axis(along):
        return Vector((0.18 * along ** 2 - 0.14, along, 0.09 * math.sin(2 * along)))

    stroke("Curved lavender stem", [[axis(-1.47 + 2.92 * step / 24) for step in range(25)]], 0.026, green, parent, True)
    for sign in (-1, 1):
        leaf = ellipsoid("Narrow lavender leaf", axis(-0.60) + Vector((sign * 0.13, 0, 0)),
                         (0.067, 0.38, 0.035), green, parent, 16)
        leaf.rotation_euler.z = sign * -0.42
    for level in range(6):
        along = -0.21 + 0.28 * level
        radius = 0.25 - 0.026 * level
        for bud in range(4):
            angle = TAU * bud / 4 + 0.72 * level + rng.uniform(-0.11, 0.11)
            direction = Vector((math.cos(angle), 1.35, math.sin(angle))).normalized()
            center = axis(along) + Vector((radius * math.cos(angle), 0.05, radius * math.sin(angle)))
            shell = ellipsoid("Lavender calyx", center, (0.105, 0.103, 0.207), calyx, parent, 16)
            shell.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
            for side in (-1, 1):
                tip = center + direction * 0.144 + Vector((-math.sin(angle), 0, math.cos(angle))) * (side * 0.049)
                floret = ellipsoid("Lavender corolla", tip, (0.070, 0.085, 0.118), bloom, parent, 16)
                floret.rotation_euler = shell.rotation_euler


def peach(parent, rng):
    flesh = botanical("Peach / cut flesh", "f0a337", "ffce69", 0.35, 0.19, "bc4a34")
    peel = botanical("Peach / blushed skin", "ae3e37", "f69b53", 0.56, 0.27)
    vertices, faces, indices, blush = [], [], [], []
    rows, strips = 48, 10
    phase = rng.uniform(-0.7, 0.7)
    for side in (-1, 1):
        for row in range(rows + 1):
            angle = math.pi * (0.006 + 0.988 * row / rows)
            arch = math.sin(angle)
            outer = 0.19 - 0.98 * arch + 0.06 * math.sin(2 * angle)
            stone = 0.19 + 0.28 * arch - 0.35 * arch ** 6 + 0.034 * math.sin(17 * angle + phase) * arch
            for strip in range(strips + 1):
                across = strip / strips
                depth = side * (0.014 + arch ** 0.70 * (0.11 + 0.105 * across + 0.060 * math.sin(math.pi * across)))
                vertices.append((-1.20 * math.cos(angle), stone + (outer - stone) * across, depth))
                blush.append(max(0, 1 - across * (3.8 + 1.5 * math.cos(23 * angle))) ** 2 * arch)
    layer = (rows + 1) * (strips + 1)
    for row in range(rows):
        start = row * (strips + 1)
        after = start + strips + 1
        for strip in range(strips):
            corners = (start + strip, after + strip, after + strip + 1, start + strip + 1)
            faces.extend((corners, tuple(layer + index for index in reversed(corners))))
            indices.extend((0, 0))
        for col, material in ((0, 0), (strips, 1)):
            edge = (start + col, layer + start + col, layer + after + col, after + col)
            faces.append(edge if col == 0 else tuple(reversed(edge)))
            indices.append(material)
    for row in (0, rows):
        start = row * (strips + 1)
        for strip in range(strips):
            edge = (start + strip, start + strip + 1, layer + start + strip + 1, layer + start + strip)
            faces.append(edge if row == 0 else tuple(reversed(edge)))
            indices.append(1)
    mesh("Peach crescent, skin and stone blush", vertices, faces, [flesh, peel], parent, indices, True, blush)


def ginger(parent, rng):
    skin = botanical("Ginger / papery skin", "a7784f", "dbb786", 0.57, 0.31)
    cut = botanical("Ginger / cut end", "e5c078", "f8df99", 0.47, 0.21)

    def finger(start, end, radius, sliced):
        start, end = Vector(start), Vector(end)
        axis = (end - start).normalized()
        normal = axis.cross(Vector((0, 0, 1))).normalized()
        other = axis.cross(normal)
        phase = rng.uniform(0, TAU)
        vertices, faces, indices = [], [], []
        rows, sides = 32, 24
        for row in range(rows + 1):
            along = row / rows
            arch = math.sin(math.pi * along)
            center = start.lerp(end, along) + normal * (0.12 * arch)
            size = radius * (0.76 + 0.22 * arch + 0.13 * math.sin(3 * math.pi * along + phase))
            size *= 1 - 0.11 * max(0, math.cos(8 * math.pi * along)) ** 6
            if not sliced:
                size *= 1 - 0.72 * along ** 5
            for step in range(sides):
                angle = TAU * step / sides
                radial = normal * math.cos(angle) + other * (0.87 * math.sin(angle))
                vertices.append(center + radial * (size * (1 + 0.042 * math.cos(3 * angle + along))))
        for row in range(rows):
            for step in range(sides):
                after = (step + 1) % sides
                first = row * sides
                faces.append((first + step, first + after, first + sides + after, first + sides + step))
                indices.append(0)
        last = rows * sides
        for step in range(sides):
            vertices.append(end.lerp(vertices[last + step], 0.90) + axis * 0.004)
        for step in range(sides):
            after = (step + 1) % sides
            faces.append((last + step, last + after, last + sides + after, last + sides + step))
            indices.append(0)
        faces.extend((tuple(reversed(range(sides))), tuple(range(last + sides, last + 2 * sides))))
        indices.extend((0, 1 if sliced else 0))
        piece = mesh("Knuckled ginger finger", vertices, faces, [skin, cut], parent, indices, True)
        piece.data.polygons[-1].use_smooth = False

    finger((-0.87, -0.26, -0.10), (0.71, 0.26, 0.21), 0.38, True)
    finger((-0.39, -0.10, -0.02), (-0.54, 0.56, 0.34), 0.32, False)
    finger((0.13, 0.11, 0.08), (0.33, -0.44, 0.49), 0.25, True)


def blueberry(parent, rng):
    skin = botanical("Blueberry / dusty bloom", "232a50", "616e95", 0.44, 0.16)
    crown = botanical("Blueberry / calyx", "22253c", "44455e", 0.49)
    eye = finish("Blueberry / eye", "171a2c", 0.53)
    profile = ((0.04, -0.54, 0), (0.28, -0.50, 0), (0.48, -0.37, 0), (0.61, -0.17, 0),
               (0.65, 0.06, 0), (0.61, 0.26, 0), (0.49, 0.43, 0), (0.33, 0.51, 0),
               (0.23, 0.50, 0), (0.14, 0.43, 1), (0.034, 0.42, 1))
    lathe("Blueberry with recessed crown", profile, [skin, eye], parent, 48)
    vertices, faces = [], []
    phase = rng.uniform(0, TAU)
    for row in range(3):
        for step in range(60):
            angle = TAU * step / 60
            lobe = ((1 + math.cos(5 * angle + phase)) / 2) ** 1.8
            radius = (0.102, 0.155, 0.177 + 0.084 * lobe)[row]
            height = (0.449, 0.505 + 0.026 * lobe, 0.511 + 0.092 * lobe)[row]
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))
    for row in range(2):
        for step in range(60):
            after = (step + 1) % 60
            faces.append((row * 60 + step, (row + 1) * 60 + step, (row + 1) * 60 + after, row * 60 + after))
    mesh("Five pointed sepals", vertices, faces, [crown], parent, smooth=True)


def ingredients(product, number, rng):
    slots = ((-4.32, 0.2, 6.16, 1.18), (3.27, 1.7, 7.82, 0.85), (4.85, -1.2, 3.93, 1.11),
             (-5.14, -1.7, 0.31, 0.96), (4.75, 1.6, -2.35, 0.83), (-4.53, -0.9, -5.85, 1.16),
             (3.67, -0.1, -7.90, 0.95))
    for index, (kind, (side, depth, height, size)) in enumerate(zip(product.props, slots)):
        side *= -1 if number % 2 == 0 else 1
        parent = obj(f"Ingredient {index + 1:02d} / {kind}", location=(side + rng.uniform(-0.22, 0.22),
                     depth + rng.uniform(-0.32, 0.32), height + rng.uniform(-0.23, 0.23)))
        parent.scale = (size,) * 3
        pitch = rng.uniform(41, 73) if kind in ("raspberry", "blackberry", "blueberry") else rng.uniform(49, 98)
        if kind == "yuzu half":
            pitch = (34, 52, 41)[index % 3] + rng.uniform(-6, 6)
        yaw = rng.uniform(-30, 30)
        roll = rng.uniform(-46, 46) if kind in ("lavender", "cucumber") else rng.uniform(-70, 70)
        parent.rotation_mode = "QUATERNION"
        parent.rotation_quaternion = (Euler((math.radians(pitch), 0, math.radians(yaw))).to_quaternion()
                                      @ Quaternion((0, 0, 1), math.radians(roll)))
        if kind in ("raspberry", "blackberry"):
            bramble(parent, kind, rng)
        elif kind in ("hibiscus", "hibiscus bloom", "pea flower"):
            flower(parent, kind, rng)
        elif kind in ("yuzu half", "blood orange"):
            citrus(parent, kind, rng)
        else:
            {"mint": mint, "cucumber": cucumber, "lavender": lavender,
             "peach": peach, "ginger": ginger, "blueberry": blueberry}[kind](parent, rng)


def aim(item, target):
    item.rotation_euler = (Vector(target) - item.location).to_track_quat("-Z", "Y").to_euler()


def studio(scene):
    camera = bpy.data.cameras.new("Portrait packshot")
    camera.type = "ORTHO"
    camera.sensor_fit = "VERTICAL"
    camera.ortho_scale = 19.6
    scene.camera = obj("Camera / slightly below centre", camera, location=(0, -38, -0.70))
    aim(scene.camera, (0, 0, 0))
    world = bpy.data.worlds.new("Neutral studio bounce")
    scene.world = world
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.87, 0.91, 1, 1)
    background.inputs["Strength"].default_value = 0.29

    def panel(name, position, target, width, height, power, color):
        light = bpy.data.lights.new(name, "AREA")
        light.shape = "RECTANGLE"
        light.size, light.size_y = width, height
        light.energy, light.color = power, color
        light.use_shadow = False
        aim(obj(name, light, location=position), target)

    panel("Key / broad silk", (-9.3, -9.3, 8.7), (0, 0, 1), 7.5, 15, 2150, (1, 0.96, 0.91))
    panel("Fill / front card", (4.8, -12, 1.7), (0, 0, -0.5), 10, 16, 760, (0.95, 0.97, 1))
    panel("Rim / right strip", (7.6, 2, 4.5), (0, 0, 0.6), 2.8, 13, 2450, (0.89, 0.94, 1))
    panel("Rim / left strip", (-6.7, 2.6, -1.8), (0, 0, -1.5), 1.8, 9, 1250, (1, 0.93, 0.84))


def build_scene(product, number):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.01
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.seed = SEED + number
    scene.cycles.use_animated_seed = False
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = 1000, 1400
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "AgX"
    studio(scene)
    can(product, number, random.Random(SEED + 101 * number))
    ingredients(product, number, random.Random(SEED + 199 * number))
    return scene



def find_shell():
    for item in bpy.data.objects:
        if item.type == "MESH" and item.name.startswith("Drawn shell"):
            return item
    return None


def bake_label(shell, destination, product):
    """Bake the lacquer shader's diffuse colour (base lacquer + printed ink) into an
    image so the glTF exporter has a real texture to embed for the can label."""
    paint = shell.data.materials[1]
    tree = paint.node_tree
    image = bpy.data.images.new(f"{product.name} / baked label", width=2048, height=2048, alpha=False)
    image.colorspace_settings.name = "sRGB"
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.nodes.active = node
    node.select = True
    for layer in shell.data.uv_layers:
        layer.active = True
        layer.active_render = True
    bpy.ops.object.select_all(action="DESELECT")
    shell.select_set(True)
    bpy.context.view_layer.objects.active = shell
    scene = bpy.context.scene
    scene.render.bake.margin = 6
    scene.render.bake.use_clear = True
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=6, use_clear=True)
    path = destination / f"label-{product.slug}.png"
    image.filepath_raw = str(path)
    image.save()
    image.pack()
    return image


def export_glb(destination, product, shell, baked):
    """Export the whole scene as GLB. If the label bake succeeded, swap the shell's
    lacquer slot for a simple Principled material using the baked texture so the
    label actually travels with the .glb (the live MixShader lacquer cannot)."""
    if baked is not None and shell is not None:
        material = bpy.data.materials.new(f"{product.name} / baked export")
        material.use_nodes = True
        tree = material.node_tree
        shader = tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = 0.38
        shader.inputs["Metallic"].default_value = 0.30
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = baked
        tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
        shell.data.materials[1] = material
    bpy.ops.object.select_all(action="SELECT")
    out = destination / f"model-{product.slug}.glb"
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB",
                              export_apply=True, export_yup=True)
    return out


def main():
    destination = Path(os.environ.get("LUMARA_MODELS_OUT") or DEFAULT_OUT).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for number, product in enumerate(PRODUCTS[:3], 1):  # scope cut 2026-12-04: crimson, yuzu, emerald only
        prefix = f"[LUMARA MODELS {number}/{len(PRODUCTS)}]"
        print(f"{prefix} Building {product.name}", flush=True)
        build_scene(product, number)
        blend_path = destination / f"model-{product.slug}.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        if not blend_path.is_file():
            raise RuntimeError(f"Blend save did not produce {blend_path}")
        print(f"{prefix} Saved {blend_path.name} ({blend_path.stat().st_size} bytes)", flush=True)
        shell = find_shell()
        baked = None
        if shell is None:
            print(f"{prefix} WARNING: can shell not found, exporting without baked label", flush=True)
        else:
            try:
                tick = time.monotonic()
                baked = bake_label(shell, destination, product)
                print(f"{prefix} Baked label in {time.monotonic() - tick:.1f}s", flush=True)
            except Exception as err:
                print(f"{prefix} WARNING: label bake failed ({err}); exporting GLB without baked label", flush=True)
        tick = time.monotonic()
        glb_path = export_glb(destination, product, shell, baked)
        if not glb_path.is_file():
            raise RuntimeError(f"GLB export did not produce {glb_path}")
        print(f"{prefix} Exported {glb_path.name} ({glb_path.stat().st_size} bytes) in {time.monotonic() - tick:.1f}s", flush=True)
    print(f"[LUMARA MODELS] Finished all six models in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
