"""
BlenderRenderKit - Render single-person front-facing OBJ meshes using a Blender template.

Usage:
    ./blender-3.3.6-linux-x64/blender --background --python render_frontface.py -- \
        --blend examples/blend/scene_template.blend \
        --obj_dir output/obj_tmp/seq_name \
        --output_dir output/seq_name \
        --audio data/my_sequences/seq_name/audio.wav \
        --video --fps 25
"""

import os
import sys
import subprocess
from pathlib import Path
from argparse import ArgumentParser

try:
    import bpy
except ImportError:
    raise ImportError(
        "This script must be run from within Blender. "
        "Use: blender --background --python render_frontface.py -- [args]"
    )


# Monkey-patch argparse for Blender compatibility
def _parse_args_blender(self, args=None, namespace=None):
    if args is not None:
        return self._parse_args_original(args=args, namespace=namespace)
    try:
        idx = sys.argv.index("--")
        args = sys.argv[idx + 1:]
    except ValueError:
        args = []
    return self._parse_args_original(args=args, namespace=namespace)


ArgumentParser._parse_args_original = ArgumentParser.parse_args
ArgumentParser.parse_args = _parse_args_blender


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser():
    parser = ArgumentParser(description="BlenderRenderKit: render single-person front-facing OBJs")
    parser.add_argument("--blend", required=True, help="Path to .blend template file")
    parser.add_argument("--obj_dir", required=True, help="Directory with per-frame OBJ files")
    parser.add_argument("--output_dir", default="./output", help="Output directory")
    parser.add_argument("--audio", default=None, help="Path to audio WAV file for video muxing")
    parser.add_argument("--fps", type=int, default=25, help="Video frame rate (default: 25)")
    parser.add_argument("--res", default=None, help="Override resolution as WxH (default: 1280x720)")
    parser.add_argument("--samples", type=int, default=None, help="Override CYCLES samples")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID (default: 0)")
    parser.add_argument("--video", action="store_true", help="Compile frames into MP4 after rendering")
    parser.add_argument("--skip_existing", action="store_true", help="Skip already-rendered frames")
    parser.add_argument("--max_frames", type=int, default=None, help="Max frames to render (for testing)")
    return parser


# ---------------------------------------------------------------------------
# Blender setup
# ---------------------------------------------------------------------------

def setup_render(gpu=0, samples=None, res=None):
    """Configure CYCLES renderer with GPU and optional overrides."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.data.scenes[0].render.engine = "CYCLES"

    # GPU setup
    bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
    scene.cycles.device = "GPU"
    bpy.context.preferences.addons["cycles"].preferences.get_devices()
    for i, d in enumerate(bpy.context.preferences.addons["cycles"].preferences.devices):
        d["use"] = 1 if i == gpu else 0
        if i == gpu:
            print(f"Using GPU: {d['name']}")

    # White world background (no transparency → clean white bg in PNGs)
    scene.render.film_transparent = False
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs[1].default_value = 1.0

    # Denoising for cleaner output
    scene.cycles.use_denoising = True

    # Color management (Standard for accurate colors)
    scene.view_settings.view_transform = "Standard"
    scene.display_settings.display_device = "sRGB"

    # Default resolution: 1280x720 (16:9 for single person)
    if res is not None:
        try:
            w, h = res.split("x")
            scene.render.resolution_x = int(w)
            scene.render.resolution_y = int(h)
        except ValueError:
            print(f"Warning: invalid resolution '{res}', using 1280x720")
            scene.render.resolution_x = 1280
            scene.render.resolution_y = 720
    else:
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720

    if samples is not None:
        scene.cycles.samples = samples


def setup_camera_single():
    """Position camera for single front-facing person.

    Camera at (4.5, 0, 1.8) looking at chest height (0, 0, 0.9).
    """
    from mathutils import Vector
    import math

    cam = bpy.context.scene.camera
    if cam is None:
        for obj in bpy.context.scene.objects:
            if obj.type == "CAMERA":
                cam = obj
                bpy.context.scene.camera = obj
                break

    if cam is None:
        print("Warning: no camera found in scene")
        return

    cam.location = Vector((4.5, 0.0, 1.8))

    # Point camera at chest height
    target = Vector((0.0, 0.0, 0.9))
    direction = target - cam.location
    rot = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot.to_euler()

    print(f"Camera: location={cam.location[:]} rotation={cam.rotation_euler[:]}")


def get_material():
    """Extract material from template body mesh, or search blend data blocks."""
    keep_names = {"Plane", "Plane.001"}

    # First: try to get material from a body mesh in the scene
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name not in keep_names:
            if obj.active_material:
                mat = obj.active_material
                print(f"  Using material from template body '{obj.name}': {mat.name}")
                return mat

    # Second: search all materials in the blend file for a body-like material
    skip = {"Material", "Dots Stroke"}
    for mat in bpy.data.materials:
        if mat.name in skip or not mat.use_nodes:
            continue
        print(f"  Using material from blend data: {mat.name}")
        return mat

    # Fallback: create simple diffuse material
    print("  No suitable material found, creating default material")
    mat = bpy.data.materials.new(name="body_material")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    output = nodes.new(type="ShaderNodeOutputMaterial")
    diffuse = nodes.new(type="ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    diffuse.inputs["Roughness"].default_value = 0.127451
    links.new(diffuse.outputs["BSDF"], output.inputs["Surface"])
    return mat


def remove_template_bodies():
    """Delete all MESH objects except floor planes."""
    keep_names = {"Plane", "Plane.001"}
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name not in keep_names:
            obj.select_set(True)
    bpy.ops.object.delete()
    bpy.ops.object.select_all(action="DESELECT")


# ---------------------------------------------------------------------------
# OBJ import / cleanup
# ---------------------------------------------------------------------------

def import_obj_frontface(filepath, material):
    """Import OBJ, rotate to face camera (+X), lift to ground, shade smooth.

    Rotation (pi/2, 0, pi/2): first pi/2 around X (SMPLX Y-up → Z-up),
    then pi/2 around Z to face +X direction (toward camera).
    """
    import math
    from mathutils import Vector

    existing = set(obj.name for obj in bpy.context.scene.objects)

    bpy.ops.import_scene.obj(filepath=filepath)

    new_names = []
    for obj in bpy.context.scene.objects:
        if obj.name not in existing:
            new_names.append(obj.name)
            if obj.type == "MESH":
                obj.active_material = material

                # Rotate to face +X (toward camera)
                obj.rotation_euler = (math.pi / 2, 0, math.pi / 2)

                # Shift slightly away from camera (-X)
                obj.location.x = -0.3
                # Center at Y=0 (no offset for single person)
                obj.location.y = 0.0

                # Lift to ground
                bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                min_z = min(v.z for v in bb)
                obj.location.z -= min_z

                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.shade_smooth()
                bpy.ops.object.select_all(action="DESELECT")

    return new_names


def delete_objects(names):
    """Delete objects by name."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.name in names:
            obj.select_set(True)
    bpy.ops.object.delete()
    bpy.ops.object.select_all(action="DESELECT")


def render_frame(output_path):
    """Render current scene to output_path."""
    bpy.context.scene.render.filepath = output_path
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Video compilation with audio
# ---------------------------------------------------------------------------

def compile_video_with_audio(frames_dir, output_path, fps=25, audio_path=None):
    """Compile numbered PNG frames into MP4, optionally muxing audio."""
    pattern = os.path.join(frames_dir, "frame_%04d.png")

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", pattern,
    ]

    has_audio = audio_path and os.path.isfile(audio_path)
    if has_audio:
        cmd += ["-i", audio_path]

    cmd += [
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
    ]

    if has_audio:
        cmd += ["-c:a", "aac", "-shortest"]

    cmd.append(output_path)

    print(f"Compiling video: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"Video saved to: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    blend_path = os.path.abspath(args.blend)
    obj_dir = os.path.abspath(args.obj_dir)
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.isfile(blend_path):
        print(f"Error: blend file not found: {blend_path}")
        sys.exit(1)

    if not os.path.isdir(obj_dir):
        print(f"Error: OBJ directory not found: {obj_dir}")
        sys.exit(1)

    # Discover frames
    frames = sorted(f.name for f in Path(obj_dir).glob("*.obj"))
    if not frames:
        print(f"Error: no OBJ files found in {obj_dir}")
        sys.exit(1)

    if args.max_frames is not None:
        frames = frames[:args.max_frames]

    print(f"Frames to render: {len(frames)} ({frames[0]} - {frames[-1]})")

    # Load template scene
    bpy.ops.wm.open_mainfile(filepath=blend_path)

    # Setup
    setup_render(gpu=args.gpu, samples=args.samples, res=args.res)
    setup_camera_single()

    # Nudge floor planes slightly toward camera (+X)
    for obj in bpy.context.scene.objects:
        if obj.name in ("Plane", "Plane.001"):
            obj.location.x += 0.4

    # Extract material before removing template bodies
    material = get_material()
    remove_template_bodies()

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Render each frame
    for i, frame_file in enumerate(frames):
        frame_num = os.path.splitext(frame_file)[0]  # e.g. "0000"
        output_path = os.path.join(output_dir, f"frame_{frame_num}.png")

        if args.skip_existing and os.path.isfile(output_path):
            print(f"  [{i+1}/{len(frames)}] frame_{frame_num}.png - skipped (exists)")
            continue

        obj_path = os.path.join(obj_dir, frame_file)
        imported = import_obj_frontface(obj_path, material)

        render_frame(output_path)

        delete_objects(set(imported))

        print(f"  [{i+1}/{len(frames)}] frame_{frame_num}.png")

    # Compile video if requested
    if args.video:
        seq_name = Path(obj_dir).name
        video_path = os.path.join(output_dir, f"{seq_name}.mp4")
        compile_video_with_audio(output_dir, video_path, fps=args.fps, audio_path=args.audio)

    print("\nDone.")


if __name__ == "__main__":
    main()
