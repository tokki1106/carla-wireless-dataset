#!/usr/bin/env python3
"""
export_carla_geometry.py
========================
Step 1 of CARLA → Blender → Sionna pipeline.

Exports CARLA Town10HD buildings, roads, sidewalks, walls as OBJ mesh files
grouped by material category. Each object type gets its own OBJ file for
easy material assignment in Blender.

Output:
    scene_export/
        buildings.obj     ← all building meshes
        roads.obj         ← road surfaces
        sidewalks.obj     ← sidewalk meshes
        walls.obj         ← wall/fence meshes
        ground.obj        ← ground plane
        vehicles/         ← per-frame vehicle meshes (optional)
        metadata.json     ← scene info

Usage:
    python export_carla_geometry.py --output scene_export --center-x 0 --center-y 20 --radius 100
"""

import os
import json
import argparse
import numpy as np


def write_obj(filepath, vertices, faces, name="mesh"):
    """Write vertices and faces to OBJ format."""
    with open(filepath, 'w') as f:
        f.write(f"# CARLA exported mesh: {name}\n")
        f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n\n")

        for v in vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")

        f.write("\n")
        for face in faces:
            # OBJ faces are 1-indexed
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def bbox_to_mesh(center, extent, vertex_offset=0):
    """
    Convert a bounding box to vertices and triangulated faces.

    CARLA coordinate system: x-forward, y-right, z-up
    Sionna/Blender: x-right, y-forward, z-up (we flip y)

    Returns vertices (8, 3) and faces (12, 3) with global vertex indices.
    """
    cx, cy, cz = center
    ex, ey, ez = extent

    # Flip y for Sionna coordinate system
    cy = -cy

    vertices = np.array([
        [cx - ex, cy - ey, cz - ez],
        [cx + ex, cy - ey, cz - ez],
        [cx + ex, cy + ey, cz - ez],
        [cx - ex, cy + ey, cz - ez],
        [cx - ex, cy - ey, cz + ez],
        [cx + ex, cy - ey, cz + ez],
        [cx + ex, cy + ey, cz + ez],
        [cx - ex, cy + ey, cz + ez],
    ])

    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [0, 4, 7], [0, 7, 3],  # left
        [1, 2, 6], [1, 6, 5],  # right
    ]) + vertex_offset

    return vertices, faces


def export_geometry(output_dir, host='localhost', port=2000,
                    area_center=None, area_radius=100.0, min_extent=0.3):
    """
    Export CARLA environment objects as separate OBJ files per category.
    """
    import carla

    os.makedirs(output_dir, exist_ok=True)

    client = carla.Client(host, port)
    client.set_timeout(30)
    world = client.get_world()
    map_name = world.get_map().name
    print(f"Connected: {map_name}")

    categories = {
        "buildings": carla.CityObjectLabel.Buildings,
        "roads": carla.CityObjectLabel.Roads,
        "sidewalks": carla.CityObjectLabel.Sidewalks,
        "walls": carla.CityObjectLabel.Walls,
        "fences": carla.CityObjectLabel.Fences,
    }

    metadata = {
        "map": map_name,
        "area_center": list(area_center) if area_center else None,
        "area_radius": area_radius,
        "categories": {},
        "coordinate_system": "y-flipped for Sionna (CARLA y → -y)",
    }

    for cat_name, label in categories.items():
        objs = world.get_environment_objects(label)

        all_vertices = []
        all_faces = []
        vertex_offset = 0
        count = 0

        for obj in objs:
            bb = obj.bounding_box
            center = (bb.location.x, bb.location.y, bb.location.z)
            extent = (bb.extent.x, bb.extent.y, bb.extent.z)

            if max(extent) < min_extent:
                continue

            if area_center is not None:
                dx = center[0] - area_center[0]
                dy = center[1] - area_center[1]
                if dx*dx + dy*dy > area_radius*area_radius:
                    continue

            verts, faces = bbox_to_mesh(center, extent, vertex_offset)
            all_vertices.append(verts)
            all_faces.append(faces)
            vertex_offset += len(verts)
            count += 1

        if count > 0:
            all_verts = np.vstack(all_vertices)
            all_facs = np.vstack(all_faces)
            obj_path = os.path.join(output_dir, f"{cat_name}.obj")
            write_obj(obj_path, all_verts, all_facs, name=cat_name)
            print(f"  {cat_name}: {count} objects, {len(all_verts)} vertices → {obj_path}")
        else:
            print(f"  {cat_name}: 0 objects in area")

        metadata["categories"][cat_name] = {
            "count": count,
            "vertices": vertex_offset,
            "material_recommendation": {
                "buildings": "itu_concrete",
                "roads": "itu_asphalt",
                "sidewalks": "itu_concrete",
                "walls": "itu_brick",
                "fences": "itu_metal",
            }.get(cat_name, "itu_concrete"),
        }

    # Ground plane
    gs = area_radius * 2
    gx = area_center[0] if area_center else 0
    gy = -(area_center[1] if area_center else 0)  # y-flip
    ground_verts = np.array([
        [gx - gs, gy - gs, -0.01],
        [gx + gs, gy - gs, -0.01],
        [gx + gs, gy + gs, -0.01],
        [gx - gs, gy + gs, -0.01],
    ])
    ground_faces = np.array([[0, 1, 2], [0, 2, 3]])
    write_obj(os.path.join(output_dir, "ground.obj"), ground_verts, ground_faces, "ground")
    print(f"  ground: 1 plane")

    with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nExported to {output_dir}/")
    return output_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="scene_export")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--center-x", type=float, default=0)
    p.add_argument("--center-y", type=float, default=20)
    p.add_argument("--radius", type=float, default=100)
    args = p.parse_args()

    export_geometry(
        args.output, args.host, args.port,
        area_center=(args.center_x, args.center_y),
        area_radius=args.radius,
    )
