"""
blender_to_sionna.py
====================
Step 2 of CARLA → Blender → Sionna pipeline.

Run headless in Blender to:
  1. Import CARLA OBJ meshes (buildings, roads, sidewalks, walls, ground)
  2. Assign ITU 28GHz radio materials via Blender material names
  3. Export as Mitsuba XML scene for Sionna ray-tracing

Usage (run via Blender headless):
    /path/to/blender --background --python blender_to_sionna.py -- \
        --input scene_export --output sionna_scene --scene-name town10hd

Blender's Mitsuba exporter creates XML + PLY files that Sionna can load directly.

Material naming convention (Sionna reads the material name):
  - itu_concrete  → buildings, sidewalks
  - itu_metal     → fences, vehicle bodies
  - itu_brick     → walls
  - itu_marble    → stone facades
  - itu_glass     → windows (if separated)
  - itu_asphalt   → roads (custom, added in Sionna)
"""

import sys
import os
import json
import argparse

# Parse arguments after "--" separator
argv = sys.argv
if "--" in argv:
    argv = argv[argv.index("--") + 1:]
else:
    argv = []

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Input dir with OBJ files")
parser.add_argument("--output", required=True, help="Output dir for Mitsuba scene")
parser.add_argument("--scene-name", default="town10hd")
args = parser.parse_args(argv)

import bpy
import mathutils

# Clear default scene
bpy.ops.wm.read_factory_settings(use_empty=True)

# Material definitions: category → Blender material name (which Sionna reads)
MATERIAL_MAP = {
    "buildings": "itu_concrete",
    "roads": "itu_concrete",  # will be overridden to asphalt in Sionna
    "sidewalks": "itu_concrete",
    "walls": "itu_brick",
    "fences": "itu_metal",
    "ground": "itu_concrete",
}

# Material colors for visualization
MATERIAL_COLORS = {
    "itu_concrete": (0.6, 0.6, 0.6, 1.0),
    "itu_metal": (0.8, 0.8, 0.9, 1.0),
    "itu_brick": (0.7, 0.5, 0.4, 1.0),
    "itu_marble": (0.9, 0.9, 0.85, 1.0),
    "itu_glass": (0.7, 0.85, 0.9, 1.0),
}


def create_material(name, color):
    """Create a Blender material with the given name and diffuse color."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
    return mat


def import_and_assign(obj_path, material_name):
    """Import an OBJ file and assign a material to all its objects."""
    if not os.path.exists(obj_path):
        print(f"  Skip (not found): {obj_path}")
        return 0

    # Import OBJ
    bpy.ops.wm.obj_import(filepath=obj_path)

    # Get newly imported objects
    imported = [obj for obj in bpy.context.selected_objects if obj.type == 'MESH']

    # Get or create material
    mat = bpy.data.materials.get(material_name)
    if mat is None:
        color = MATERIAL_COLORS.get(material_name, (0.5, 0.5, 0.5, 1.0))
        mat = create_material(material_name, color)

    # Assign material to all imported meshes
    for obj in imported:
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    count = len(imported)
    print(f"  Imported {obj_path}: {count} objects → material: {material_name}")
    return count


# --- Import all categories ---
print(f"\n=== Importing CARLA geometry from {args.input} ===")
total = 0
for category, mat_name in MATERIAL_MAP.items():
    obj_file = os.path.join(args.input, f"{category}.obj")
    total += import_and_assign(obj_file, mat_name)

print(f"\nTotal imported: {total} mesh objects")

# --- Export as Mitsuba XML ---
os.makedirs(args.output, exist_ok=True)
output_xml = os.path.join(args.output, f"{args.scene_name}.xml")

# Try Mitsuba export addon
try:
    # Enable Mitsuba exporter addon if available
    bpy.ops.preferences.addon_enable(module="mitsuba-blender")
    print("Mitsuba addon enabled")
except:
    print("Mitsuba addon not available, using manual XML export")

# Manual Mitsuba XML export (since addon may not be installed)
print(f"\n=== Exporting Mitsuba XML to {output_xml} ===")

xml_parts = ['<?xml version="1.0"?>\n<scene version="2.1.0">\n']

meshes_dir = os.path.join(args.output, "meshes")
os.makedirs(meshes_dir, exist_ok=True)

mesh_idx = 0
for obj in bpy.data.objects:
    if obj.type != 'MESH':
        continue

    # Get material name
    mat_name = "itu_concrete"
    if obj.data.materials and len(obj.data.materials) > 0:
        mat_name = obj.data.materials[0].name

    # Export mesh as PLY
    ply_name = f"mesh_{mesh_idx:05d}.ply"
    ply_path = os.path.join(meshes_dir, ply_name)

    # Select only this object
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Export as PLY
    bpy.ops.wm.ply_export(
        filepath=ply_path,
        export_selected_objects=True,
        forward_axis='Y',
        up_axis='Z',
    )

    # Add to XML
    color = MATERIAL_COLORS.get(mat_name, (0.5, 0.5, 0.5, 1.0))
    rgb_str = f"{color[0]:.2f} {color[1]:.2f} {color[2]:.2f}"

    xml_parts.append(f'''
    <shape type="ply">
        <string name="filename" value="meshes/{ply_name}"/>
        <bsdf type="diffuse">
            <rgb name="reflectance" value="{rgb_str}"/>
        </bsdf>
        <string name="radio_material" value="{mat_name}"/>
    </shape>
''')
    mesh_idx += 1

xml_parts.append('</scene>\n')

with open(output_xml, 'w') as f:
    f.write(''.join(xml_parts))

print(f"Exported {mesh_idx} meshes to {output_xml}")
print(f"Scene directory: {args.output}")

# Save info
info = {
    "scene_name": args.scene_name,
    "xml_file": f"{args.scene_name}.xml",
    "num_meshes": mesh_idx,
    "materials_used": list(set(
        obj.data.materials[0].name
        for obj in bpy.data.objects
        if obj.type == 'MESH' and obj.data.materials
    )),
    "source": "CARLA Town10HD via Blender",
}
with open(os.path.join(args.output, "scene_info.json"), 'w') as f:
    json.dump(info, f, indent=2)

print("\n=== Done ===")
