"""
BlenderRenderKit - Batch render paired speaker/listener OBJ meshes using a Blender template.

Usage:
    ./blender-2.93.18-linux-x64/blender --background --python render_dyadic.py -- \
        --blend data/V00_S2017_I00001161_seg004.blend \
        --data_dir data/dyadic_output_0304_obj \
        --output_dir output \
        --video --fps 30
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
        "Use: blender --background --python render_dyadic.py -- [args]"
    )


# Monkey-patch argparse for Blender compatibility
# Blender consumes its own args before '--'; we parse everything after '--'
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
    parser = ArgumentParser(description="BlenderRenderKit: batch render dyadic OBJ pairs")
    parser.add_argument("--blend", required=True, help="Path to .blend template file")
    parser.add_argument("--data_dir", required=True, help="Directory with speaker/listener OBJ subdirs")
    parser.add_argument("--output_dir", default="./output", help="Output directory (default: ./output)")
    parser.add_argument("--pair", default=None, help="Specific pair name to render (default: all)")
    parser.add_argument("--res", default=None, help="Override resolution as WxH (e.g. 1280x1024)")
    parser.add_argument("--samples", type=int, default=None, help="Override CYCLES samples")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate (default: 30)")
    parser.add_argument("--video", action="store_true", help="Compile frames into MP4 after rendering")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID (default: 0)")
    parser.add_argument("--skip_existing", action="store_true", help="Skip already-rendered frames")
    parser.add_argument("--max_frames", type=int, default=None, help="Max frames to render per pair (for testing)")
    return parser


# ---------------------------------------------------------------------------
# Pair discovery
# ---------------------------------------------------------------------------

def discover_pairs(data_dir):
    """Scan data_dir for matching *_speaker/ and *_listener/ subdirectory pairs."""
    data_path = Path(data_dir)
    speaker_dirs = {}
    listener_dirs = {}

    for d in sorted(data_path.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if name.endswith("_speaker"):
            pair_name = name[: -len("_speaker")]
            speaker_dirs[pair_name] = d
        elif name.endswith("_listener"):
            pair_name = name[: -len("_listener")]
            listener_dirs[pair_name] = d

    pairs = []
    for pair_name in sorted(speaker_dirs.keys()):
        if pair_name in listener_dirs:
            s_dir = speaker_dirs[pair_name]
            l_dir = listener_dirs[pair_name]
            # Skip empty dirs
            if any(s_dir.glob("*.obj")) and any(l_dir.glob("*.obj")):
                pairs.append((pair_name, str(s_dir), str(l_dir)))

    return pairs


def get_overlapping_frames(speaker_dir, listener_dir):
    """Return sorted list of OBJ basenames present in both directories."""
    speaker_objs = {f.name for f in Path(speaker_dir).glob("*.obj")}
    listener_objs = {f.name for f in Path(listener_dir).glob("*.obj")}
    overlap = sorted(speaker_objs & listener_objs)
    return overlap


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

    # Color management (Standard for accurate colors, slight gamma boost)
    scene.view_settings.view_transform = "Standard"
    scene.display_settings.display_device = "sRGB"

    # Optional overrides
    if samples is not None:
        scene.cycles.samples = samples

    if res is not None:
        try:
            w, h = res.split("x")
            scene.render.resolution_x = int(w)
            scene.render.resolution_y = int(h)
        except ValueError:
            print(f"Warning: invalid resolution '{res}', using .blend defaults")


def save_template_materials():
    """Extract materials from the two SMPL body meshes in the template scene.

    Returns (speaker_mat, listener_mat).
    """
    keep_names = {"Plane", "Plane.001"}
    body_objects = [
        obj for obj in bpy.context.scene.objects
        if obj.type == "MESH" and obj.name not in keep_names
    ]

    materials = []
    for obj in body_objects:
        mat = obj.active_material if obj.active_material else _fallback_material(obj.name)
        materials.append(mat)
        print(f"  Template body '{obj.name}': mat={mat.name}")

    if len(materials) >= 2:
        return materials[0], materials[1]
    elif len(materials) == 1:
        mat_copy = materials[0].copy()
        mat_copy.name = materials[0].name + "_copy"
        return materials[0], mat_copy
    else:
        print("Warning: no template bodies found, creating default materials")
        return _fallback_material("speaker_body"), _fallback_material("listener_body")


def _fallback_material(name):
    """Create a simple diffuse body material as fallback."""
    mat = bpy.data.materials.new(name=name)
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
    """Delete all MESH objects except floor planes (Plane, Plane.001).

    Keeps CAMERA, LIGHT, EMPTY types and named floor planes.
    """
    keep_names = {"Plane", "Plane.001"}
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name not in keep_names:
            obj.select_set(True)
    bpy.ops.object.delete()
    bpy.ops.object.select_all(action="DESELECT")


# ---------------------------------------------------------------------------
# OBJ import / export / cleanup
# ---------------------------------------------------------------------------

def import_obj(filepath, material, y_pos=0.0, flip_z=False):
    """Import an OBJ file, position it, apply material, shade smooth.

    Args:
        filepath: Path to OBJ file.
        material: Blender material to apply.
        y_pos: Y-axis position for the body.
        flip_z: If True, rotate 180° around Z axis (to face opposite direction).

    Returns:
        List of imported object names.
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

                # Apply Z-flip rotation if needed (combine with importer's X rotation)
                if flip_z:
                    obj.rotation_euler = (math.pi / 2, 0, math.pi)

                # Set Y position
                obj.location.y = y_pos

                # Lift to ground: compute world-space min Z and offset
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
# Video compilation
# ---------------------------------------------------------------------------

def compile_video(frames_dir, output_path, fps=30):
    """Compile numbered PNG frames into an MP4 using ffmpeg."""
    pattern = os.path.join(frames_dir, "frame_%04d.png")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        output_path,
    ]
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
    data_dir = os.path.abspath(args.data_dir)
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.isfile(blend_path):
        print(f"Error: blend file not found: {blend_path}")
        sys.exit(1)

    if not os.path.isdir(data_dir):
        print(f"Error: data directory not found: {data_dir}")
        sys.exit(1)

    # Discover pairs
    all_pairs = discover_pairs(data_dir)
    if not all_pairs:
        print(f"Error: no speaker/listener pairs found in {data_dir}")
        sys.exit(1)

    if args.pair:
        pairs = [(n, s, l) for n, s, l in all_pairs if n == args.pair]
        if not pairs:
            available = [n for n, _, _ in all_pairs]
            print(f"Error: pair '{args.pair}' not found. Available: {available}")
            sys.exit(1)
    else:
        pairs = all_pairs

    print(f"Found {len(pairs)} pair(s) to render")

    for pair_name, speaker_dir, listener_dir in pairs:
        print(f"\n{'='*60}")
        print(f"Rendering pair: {pair_name}")
        print(f"{'='*60}")

        # Fresh scene for each pair
        bpy.ops.wm.open_mainfile(filepath=blend_path)

        # Setup renderer
        setup_render(gpu=args.gpu, samples=args.samples, res=args.res)

        # Nudge floor planes slightly towards camera (+X) to close bottom gap
        for obj in bpy.context.scene.objects:
            if obj.name in ("Plane", "Plane.001"):
                obj.location.x += 0.6

        # Extract materials from template bodies BEFORE deleting them
        speaker_mat, listener_mat = save_template_materials()

        # Remove template SMPL bodies
        remove_template_bodies()

        # Get overlapping frames
        frames = get_overlapping_frames(speaker_dir, listener_dir)
        if not frames:
            print(f"Warning: no overlapping frames for {pair_name}, skipping")
            continue

        if args.max_frames is not None:
            frames = frames[:args.max_frames]

        print(f"Frames to render: {len(frames)} ({frames[0]} - {frames[-1]})")

        # Create output directory
        pair_output_dir = os.path.join(output_dir, pair_name)
        os.makedirs(pair_output_dir, exist_ok=True)

        for i, frame_file in enumerate(frames):
            frame_num = os.path.splitext(frame_file)[0]  # e.g. "0000"
            output_path = os.path.join(pair_output_dir, f"frame_{frame_num}.png")

            if args.skip_existing and os.path.isfile(output_path):
                print(f"  [{i+1}/{len(frames)}] frame_{frame_num}.png - skipped (exists)")
                continue

            # Import speaker and listener OBJs
            speaker_path = os.path.join(speaker_dir, frame_file)
            listener_path = os.path.join(listener_dir, frame_file)

            speaker_objs = import_obj(speaker_path, speaker_mat, y_pos=-0.5, flip_z=True)
            listener_objs = import_obj(listener_path, listener_mat, y_pos=0.6)

            # Render
            render_frame(output_path)

            # Cleanup imported objects
            delete_objects(set(speaker_objs + listener_objs))

            print(f"  [{i+1}/{len(frames)}] frame_{frame_num}.png")

        # Compile video if requested
        if args.video:
            video_path = os.path.join(pair_output_dir, f"{pair_name}.mp4")
            compile_video(pair_output_dir, video_path, fps=args.fps)

    print("\nDone.")


if __name__ == "__main__":
    main()
