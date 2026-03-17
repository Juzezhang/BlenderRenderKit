"""
NPZ-to-Render pipeline for single-person front-facing motion data.

Converts SMPLX NPZ motion data to OBJ meshes, then renders via Blender
with audio from the accompanying WAV file.

Run with system Python (not inside Blender):

    python render_single.py \
        --npz_dir data/my_sequences/ \
        --blend examples/blend/scene_template.blend \
        --output_dir output_eccv2026 \
        --video

Input data layout:
    data/{dataset}/{seq_name}/
        motion.npz    — poses:(N,165) expressions:(N,100) trans:(N,3) betas:(300,) mocap_frame_rate:25
        audio.wav     — PCM 16-bit, 22050Hz, mono
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

import numpy as np
import torch
import smplx


def parse_args():
    parser = argparse.ArgumentParser(description="Single-person NPZ → OBJ → Blender render pipeline")
    parser.add_argument("--npz_dir", required=True, help="Directory with sequence subdirs (each containing motion.npz)")
    parser.add_argument("--blend", required=True, help="Path to .blend template file")
    parser.add_argument("--output_dir", default="./output", help="Final rendered output directory")
    parser.add_argument("--obj_dir", default=None, help="Intermediate OBJ directory (default: output_dir/obj_tmp)")
    parser.add_argument("--smplx_path", default="/data/code/language_of_motion/model_files/smplx_models",
                        help="Path to SMPLX model files")
    parser.add_argument("--blender", default="./blender-3.3.6-linux-x64/blender", help="Path to Blender binary")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--seq", default=None, help="Specific sequence name to render (default: all)")
    parser.add_argument("--res", default=None, help="Override resolution as WxH (default: 1280x720)")
    parser.add_argument("--samples", type=int, default=None, help="Override CYCLES samples")
    parser.add_argument("--video", action="store_true", help="Compile frames into MP4 (with audio if available)")
    parser.add_argument("--skip_existing", action="store_true", help="Skip already-rendered frames")
    parser.add_argument("--max_frames", type=int, default=None, help="Max frames per sequence (for testing)")
    return parser.parse_args()


def _find_motion_npz(seq_dir):
    """Return the best motion NPZ in a directory.

    Priority: motion_with_face.npz > motion.npz > *_with_face.npz > any *.npz
    """
    # Fixed names first
    face_npz = seq_dir / "motion_with_face.npz"
    if face_npz.exists():
        return face_npz
    motion_npz = seq_dir / "motion.npz"
    if motion_npz.exists():
        return motion_npz

    # Search for any *_with_face.npz (exclude dyadic *_speaker_*/*_listener_* files)
    def _is_dyadic(f):
        return "_speaker" in f.stem or "_listener" in f.stem

    face_files = sorted(f for f in seq_dir.glob("*_with_face.npz") if not _is_dyadic(f))
    if face_files:
        return face_files[0]

    # Fall back to any .npz (exclude dyadic files)
    all_npz = sorted(f for f in seq_dir.glob("*.npz") if not _is_dyadic(f))
    if all_npz:
        return all_npz[0]

    return None


def _find_audio(seq_dir):
    """Return the first WAV file in a directory, preferring audio.wav."""
    audio_wav = seq_dir / "audio.wav"
    if audio_wav.exists():
        return str(audio_wav)
    wav_files = sorted(seq_dir.glob("*.wav"))
    if wav_files:
        return str(wav_files[0])
    return None


def discover_sequences(npz_dir, seq_filter=None):
    """Recursively scan for sequences containing motion NPZ files.

    Supports both flat layout ({seq}/motion.npz) and nested layout
    ({category}/{seq}/motion.npz). Prefers motion_with_face.npz over motion.npz.

    Returns list of (seq_rel_path, npz_path, audio_path|None).
    seq_rel_path preserves directory structure (e.g. "cospeech/seq_name" for nested layout).
    """
    npz_path = Path(npz_dir)
    sequences = []

    for child in sorted(npz_path.iterdir()):
        if not child.is_dir():
            continue

        # Check if this directory itself contains a motion NPZ (flat layout)
        motion_npz = _find_motion_npz(child)
        if motion_npz:
            seq_rel = child.name
            if seq_filter and child.name != seq_filter:
                continue
            audio_path = _find_audio(child)
            sequences.append((seq_rel, str(motion_npz), audio_path))
        else:
            # Check subdirectories (nested layout: category/seq/motion.npz)
            category = child.name
            for subchild in sorted(child.iterdir()):
                if not subchild.is_dir():
                    continue
                motion_npz = _find_motion_npz(subchild)
                if not motion_npz:
                    continue
                seq_rel = f"{category}/{subchild.name}"
                if seq_filter and subchild.name != seq_filter:
                    continue
                audio_path = _find_audio(subchild)
                sequences.append((seq_rel, str(motion_npz), audio_path))

    return sequences


def npz_to_vertices_single(npz_path, smplx_model, device):
    """Load NPZ, run SMPLX forward pass with full body motion.

    Unlike the dyadic version, this keeps:
    - Full lower body motion
    - Global orient
    - Translation (centered at frame 0)
    - All spine joints

    Returns (vertices_np, metadata_dict).
    """
    data = np.load(npz_path)
    poses = torch.from_numpy(data["poses"]).float().to(device)
    betas = torch.from_numpy(data["betas"]).float().to(device)
    expressions = torch.from_numpy(data["expressions"]).float().to(device)
    # Support both "trans" and "transl" field names
    trans_key = "trans" if "trans" in data else "transl"
    trans = torch.from_numpy(data[trans_key]).float().to(device)

    # Support both "mocap_frame_rate" and "fps" field names
    if "mocap_frame_rate" in data:
        fps = int(data["mocap_frame_rate"])
    elif "fps" in data:
        fps = int(data["fps"])
    else:
        fps = 25

    # Center translation at frame 0
    trans = trans - trans[0:1]

    # Pad/trim betas to match model
    num_betas = smplx_model.num_betas
    if betas.shape[0] < num_betas:
        betas = torch.cat([betas, torch.zeros(num_betas - betas.shape[0], device=device)])
    elif betas.shape[0] > num_betas:
        betas = betas[:num_betas]

    n = poses.shape[0]
    betas_tiled = betas.unsqueeze(0).expand(n, -1)

    # Extract pose components (full 165-dim SMPLX)
    global_orient = poses[:, :3]
    body_pose = poses[:, 3:66]
    jaw_pose = poses[:, 66:69]
    leye_pose = poses[:, 69:72]
    reye_pose = poses[:, 72:75]
    left_hand_pose = poses[:, 75:120]
    right_hand_pose = poses[:, 120:165]

    with torch.no_grad():
        output = smplx_model(
            betas=betas_tiled,
            transl=trans,
            expression=expressions,
            jaw_pose=jaw_pose,
            global_orient=global_orient,
            body_pose=body_pose,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
        )

    metadata = {"fps": fps, "n_frames": n}
    return output.vertices.cpu().numpy(), metadata


def write_obj(filepath, vertices, faces):
    """Write a mesh to OBJ format."""
    with open(filepath, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def convert_single_sequence(seq_name, npz_path, obj_dir, smplx_model, device,
                            max_frames=None, skip_existing=False):
    """Convert one sequence NPZ to per-frame OBJ files. Returns metadata dict."""
    seq_obj_dir = os.path.join(obj_dir, seq_name)
    os.makedirs(seq_obj_dir, exist_ok=True)

    # Check if OBJs already exist
    if skip_existing:
        existing_objs = sorted(Path(seq_obj_dir).glob("*.obj"))
        if existing_objs:
            n_frames = len(existing_objs)
            if max_frames is not None:
                n_frames = min(n_frames, max_frames)
            # Read fps from NPZ without full conversion
            data = np.load(npz_path)
            fps = int(data["mocap_frame_rate"]) if "mocap_frame_rate" in data else (int(data["fps"]) if "fps" in data else 25)
            print(f"  Skipping OBJ conversion: {n_frames} OBJs already exist in {seq_obj_dir}")
            return {"fps": fps, "n_frames": n_frames}

    print(f"  Converting: {npz_path}")
    vertices, metadata = npz_to_vertices_single(npz_path, smplx_model, device)
    n_frames = vertices.shape[0]
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)

    faces = smplx_model.faces
    for i in range(n_frames):
        obj_path = os.path.join(seq_obj_dir, f"{i:04d}.obj")
        write_obj(obj_path, vertices[i], faces)

    print(f"    Wrote {n_frames} OBJ files to {seq_obj_dir}")
    metadata["n_frames"] = n_frames
    return metadata


def main():
    args = parse_args()

    npz_dir = os.path.abspath(args.npz_dir)
    blend_path = os.path.abspath(args.blend)
    output_dir = os.path.abspath(args.output_dir)
    obj_dir = os.path.abspath(args.obj_dir) if args.obj_dir else os.path.join(output_dir, "obj_tmp")
    blender_path = os.path.abspath(args.blender)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(obj_dir, exist_ok=True)

    # --- Stage 1: NPZ → OBJ ---
    print("=" * 60)
    print("Stage 1: NPZ → OBJ conversion (single-person)")
    print("=" * 60)

    sequences = discover_sequences(npz_dir, seq_filter=args.seq)
    if not sequences:
        print(f"Error: no sequences found in {npz_dir} (looking for {{seq}}/motion.npz)")
        sys.exit(1)

    print(f"Found {len(sequences)} sequence(s): {[s[0] for s in sequences]}")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading SMPLX 2020 model from: {args.smplx_path}")
    smplx_model = smplx.create(
        args.smplx_path,
        model_type="smplx",
        gender="NEUTRAL_2020",
        use_face_contour=False,
        num_betas=300,
        num_expression_coeffs=100,
        ext="npz",
        use_pca=False,
    ).eval().to(device)

    seq_metadata = {}
    for seq_name, npz_path, audio_path in sequences:
        print(f"\nSequence: {seq_name}")
        metadata = convert_single_sequence(seq_name, npz_path, obj_dir, smplx_model, device,
                                              args.max_frames, skip_existing=args.skip_existing)
        metadata["audio_path"] = audio_path
        seq_metadata[seq_name] = metadata

    # --- Stage 2: Blender rendering ---
    print("\n" + "=" * 60)
    print("Stage 2: Blender rendering (front-face)")
    print("=" * 60)

    render_script = os.path.join(script_dir, "render_frontface.py")

    for seq_name, npz_path, audio_path in sequences:
        metadata = seq_metadata[seq_name]
        fps = metadata["fps"]

        seq_obj_dir = os.path.join(obj_dir, seq_name)
        cmd = [
            blender_path, "--background", "--python", render_script, "--",
            "--blend", blend_path,
            "--obj_dir", seq_obj_dir,
            "--output_dir", os.path.join(output_dir, seq_name),
            "--gpu", str(args.gpu),
            "--fps", str(fps),
        ]

        if audio_path:
            cmd += ["--audio", audio_path]
        if args.res:
            cmd += ["--res", args.res]
        if args.samples is not None:
            cmd += ["--samples", str(args.samples)]
        if args.video:
            cmd += ["--video"]
        if args.skip_existing:
            cmd += ["--skip_existing"]
        if args.max_frames is not None:
            cmd += ["--max_frames", str(args.max_frames)]

        print(f"\nRendering: {seq_name}")
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
