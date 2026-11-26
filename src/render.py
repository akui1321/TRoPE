"""Render mesh animations from different views with Blender."""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def load_vertices(path):
    with path.open() as stream:
        return np.array([[float(x) for x in line.split()[1:4]]
                         for line in stream if line.startswith('v ')], dtype=np.float32)


def set_device(scene, device, gpu):
    scene.cycles.device = 'CPU'
    if device == 'cpu':
        return
    preferences = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA'):
        try:
            preferences.compute_device_type = backend
            preferences.refresh_devices()
        except (TypeError, ValueError, RuntimeError):
            continue
        devices = [item for item in preferences.devices if item.type == backend]
        if devices:
            selected = devices[gpu]
            for item in preferences.devices:
                item.use = item == selected
            scene.cycles.device = 'GPU'
            return
    raise RuntimeError('No Cycles GPU found. Use --device cpu for CPU rendering.')


def setup_scene(center, extent, ground_z, args):
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    set_device(scene, args.device, args.gpu)
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.adaptive_min_samples = min(8, args.samples)
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 4
    scene.cycles.seed = 777
    scene.render.threads_mode, scene.render.threads = 'FIXED', 4
    scene.render.resolution_x = scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.ffmpeg.constant_rate_factor = 'HIGH'
    scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get('Background')
    background.inputs['Color'].default_value = (0.045, 0.052, 0.065, 1)
    background.inputs['Strength'].default_value = 0.25

    bpy.ops.mesh.primitive_plane_add(size=extent * 30, location=(*center[:2], ground_z))
    ground = bpy.context.object
    material = bpy.data.materials.new('Ground')
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (0.12, 0.135, 0.16, 1)
    shader.inputs['Roughness'].default_value = 0.82
    ground.data.materials.append(material)

    lights = [
        ('Key', (-3, -4, 5), 900, 2.4, (1.0, 0.92, 0.82)),
        ('Fill', (4, -2, 2.5), 550, 2.8, (0.78, 0.86, 1.0)),
        ('Rim', (-1, 3, 4), 1100, 2.0, (1.0, 0.97, 0.91)),
    ]
    for name, position, power, size, color in lights:
        data = bpy.data.lights.new(name, 'AREA')
        data.energy, data.size = power * (extent / 2) ** 2, extent * size
        data.shape, data.color = 'DISK', color
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = Vector(center) + Vector(position) * extent / 2
        look_at(light, center)

    camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    scene.collection.objects.link(camera)
    camera.data.type, camera.data.clip_end = 'ORTHO', extent * 100
    scene.camera = camera
    return scene, camera


def render_multiview(mesh_dir, output_dir, args):
    paths = sorted(Path(mesh_dir).glob('frame_*.obj'), key=lambda p: int(p.stem.split('_')[-1]))
    if not paths:
        raise FileNotFoundError(f'No frame_*.obj files in {mesh_dir}')
    frames = np.stack([load_vertices(path) for path in paths])
    if not np.isfinite(frames).all():
        raise ValueError('Mesh sequence contains invalid coordinates.')
    points = frames.reshape(-1, 3)
    low, high = points.min(0), points.max(0)
    center, extent = (low + high) / 2, float((high - low).max())
    scene, camera = setup_scene(center, extent, low[2] - extent * 0.01, args)

    bpy.ops.wm.obj_import(filepath=str(paths[0].resolve()), forward_axis='Y', up_axis='Z')
    obj = next(item for item in bpy.context.selected_objects if item.type == 'MESH')
    mesh = obj.data
    imported = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', imported.ravel())
    if not np.array_equal(imported, frames[0]):
        raise ValueError('OBJ vertex order changed during import.')
    for polygon in mesh.polygons:
        polygon.use_smooth = True

    def update_mesh(scene, *_):
        mesh.vertices.foreach_set('co', frames[scene.frame_current - 1].ravel())
        mesh.update()

    scene.frame_start, scene.frame_end = 1, len(frames)
    bpy.app.handlers.frame_change_pre.append(update_mesh)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for azimuth in args.views:
        angle, elevation = math.radians(azimuth), math.radians(args.elevation)
        direction = Vector((math.sin(angle) * math.cos(elevation),
                            -math.cos(angle) * math.cos(elevation), math.sin(elevation)))
        camera.location = Vector(center) + direction * extent * 2.8
        look_at(camera, center)
        right = Vector((math.cos(angle), math.sin(angle), 0))
        span = max(float(np.abs((points - center) @ np.asarray(axis)).max())
                   for axis in (right, direction.cross(right)))
        camera.data.ortho_scale = max(extent * 1.45, span * 2.2)
        scene.frame_set(1)
        update_mesh(scene)
        scene.render.filepath = str(output_dir / f'view_{azimuth:g}.mp4')
        bpy.ops.render.render(animation=True)
        print(f'Saved video to {scene.render.filepath}', flush=True)
    bpy.app.handlers.frame_change_pre.remove(update_mesh)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render a mesh animation with Blender Cycles.')
    parser.add_argument('--input', required=True, help='Directory containing frame_*.obj and material files.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--views', nargs='+', type=float, default=[-20, 70, 160, 250])
    parser.add_argument('--elevation', type=float, default=15)
    parser.add_argument('--resolution', type=int, default=1024)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--fps', type=int, default=6)
    parser.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    render_multiview(args.input, args.output, args)
