"""
NPZ-to-Render pipeline: convert SMPLX NPZ motion data to OBJ meshes, then render via Blender.

Run with system Python (not inside Blender):

  # DyadicMotion format (*_speaker.npz / *_listener.npz in flat dir):
    python render_npz.py \
        --npz_dir data/DyadicMotion/improvised/test/ \
        --blend data/V00_S2017_I00001161_seg004.blend \
        --output_dir output_npz

  # Convofusion format ({seq_name}/0/pred_smplx.npz = speaker, .../1/pred_smplx.npz = listener):
    python render_npz.py --format convofusion \
        --npz_dir data/convofusion/ \
        --blend data/V00_S2017_I00001161_seg004.blend \
        --output_dir output_convofusion
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

import numpy as np
import torch
import smplx


# Lower body joint indices within body_pose (21 joints, 0-indexed)
LOWER_BODY_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10]


def parse_args():
    parser = argparse.ArgumentParser(description="NPZ → OBJ → Blender render pipeline")
    parser.add_argument("--format", choices=["dyadic", "convofusion"], default="dyadic",
                        help="Data format: 'dyadic' (*_speaker.npz/*_listener.npz) or 'convofusion' (0/1 subdirs with pred_smplx.npz)")
    parser.add_argument("--npz_dir", required=True, help="Directory with NPZ data")
    parser.add_argument("--blend", required=True, help="Path to .blend template file")
    parser.add_argument("--output_dir", default="./output", help="Final rendered output directory")
    parser.add_argument("--obj_dir", default=None, help="Intermediate OBJ directory (default: output_dir/obj_tmp)")
    parser.add_argument("--smplx_path", default="/data/code/language_of_motion/model_files/smplx_models",
                        help="Path to SMPLX model files")
    parser.add_argument("--blender", default="./blender-3.3.6-linux-x64/blender", help="Path to Blender binary")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--pair", default=None, help="Specific pair name to render (default: all)")
    parser.add_argument("--res", default=None, help="Override resolution as WxH")
    parser.add_argument("--samples", type=int, default=None, help="Override CYCLES samples")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    parser.add_argument("--video", action="store_true", help="Compile frames into MP4")
    parser.add_argument("--skip_existing", action="store_true", help="Skip already-rendered frames")
    parser.add_argument("--max_frames", type=int, default=None, help="Max frames per pair (for testing)")
    return parser.parse_args()


def discover_npz_pairs(npz_dir, pair_filter=None):
    """Scan for matching *_speaker.npz / *_listener.npz pairs.

    Prefers *_speaker_with_face.npz / *_listener_with_face.npz when available.
    """
    npz_path = Path(npz_dir)
    speakers = {}
    listeners = {}

    for f in sorted(npz_path.glob("*.npz")):
        name = f.stem
        if name.endswith("_speaker_with_face"):
            pair_name = name[:-len("_speaker_with_face")]
            speakers[pair_name] = f  # with_face takes priority
        elif name.endswith("_speaker"):
            pair_name = name[:-len("_speaker")]
            if pair_name not in speakers:  # don't overwrite with_face
                speakers[pair_name] = f
        elif name.endswith("_listener_with_face"):
            pair_name = name[:-len("_listener_with_face")]
            listeners[pair_name] = f
        elif name.endswith("_listener"):
            pair_name = name[:-len("_listener")]
            if pair_name not in listeners:
                listeners[pair_name] = f

    pairs = []
    for pair_name in sorted(speakers.keys()):
        if pair_name in listeners:
            if pair_filter and pair_name != pair_filter:
                continue
            pairs.append((pair_name, speakers[pair_name], listeners[pair_name]))

    return pairs


def discover_convofusion_pairs(npz_dir, pair_filter=None):
    """Scan for convofusion pairs: {seq_name}/0/pred_smplx.npz (speaker) + .../1/pred_smplx.npz (listener)."""
    npz_path = Path(npz_dir)
    pairs = []

    for seq_dir in sorted(npz_path.iterdir()):
        if not seq_dir.is_dir():
            continue
        speaker_npz = seq_dir / "0" / "pred_smplx.npz"
        listener_npz = seq_dir / "1" / "pred_smplx.npz"
        if speaker_npz.exists() and listener_npz.exists():
            pair_name = seq_dir.name
            if pair_filter and pair_name != pair_filter:
                continue
            pairs.append((pair_name, speaker_npz, listener_npz))

    return pairs


def zero_lower_body(body_pose):
    """Zero out lower body joints in body_pose tensor (N, 63)."""
    for j in LOWER_BODY_JOINTS:
        body_pose[:, j * 3:(j + 1) * 3] = 0.0
    return body_pose


def npz_to_vertices(npz_path, smplx_model, device, zero_spine23=False):
    """Load NPZ, zero lower body/orient/trans, run SMPLX forward pass, return vertices.

    Args:
        zero_spine23: If True, also zero spine2 and spine3 joints (needed for
            convofusion data which has constant bias in these joints).
    """
    data = np.load(npz_path)
    poses = torch.from_numpy(data["poses"]).float().to(device)
    betas = torch.from_numpy(data["betas"]).float().to(device)
    expressions = torch.from_numpy(data["expressions"]).float().to(device)

    # Pad betas to match model's num_betas
    num_betas = smplx_model.num_betas
    if betas.shape[0] < num_betas:
        betas = torch.cat([betas, torch.zeros(num_betas - betas.shape[0], device=device)])
    elif betas.shape[0] > num_betas:
        betas = betas[:num_betas]

    n = poses.shape[0]
    betas_tiled = betas.unsqueeze(0).expand(n, -1)

    # Extract pose components
    body_pose = poses[:, 3:66]
    jaw_pose = poses[:, 66:69]
    leye_pose = poses[:, 69:72]
    reye_pose = poses[:, 72:75]
    left_hand_pose = poses[:, 75:120]
    right_hand_pose = poses[:, 120:165]

    # Zero spine1/2/3 to keep torso upright
    if zero_spine23:
        body_pose[:, 6:9] = 0.0    # spine1 (body_pose joint 2)
        body_pose[:, 15:18] = 0.0  # spine2 (body_pose joint 5)
        body_pose[:, 24:27] = 0.0  # spine3 (body_pose joint 8)

    # Zero lower body joints
    body_pose = zero_lower_body(body_pose)

    # Zero global orient and translation
    global_orient = torch.zeros(n, 3, device=device)
    transl = torch.zeros(n, 3, device=device)

    with torch.no_grad():
        output = smplx_model(
            betas=betas_tiled,
            transl=transl,
            expression=expressions,
            jaw_pose=jaw_pose,
            global_orient=global_orient,
            body_pose=body_pose,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
        )

    return output.vertices.cpu().numpy()


def write_obj(filepath, vertices, faces):
    """Write a mesh to OBJ format (manual, no trimesh dependency)."""
    with open(filepath, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            # OBJ faces are 1-indexed
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def convert_npz_pair(pair_name, speaker_npz, listener_npz, obj_dir, smplx_model, device,
                     max_frames=None, zero_spine23=False):
    """Convert one speaker/listener NPZ pair to per-frame OBJ files."""
    for role, npz_path in [("speaker", speaker_npz), ("listener", listener_npz)]:
        role_dir = os.path.join(obj_dir, f"{pair_name}_{role}")
        os.makedirs(role_dir, exist_ok=True)

        print(f"  Converting {role}: {npz_path}")
        vertices = npz_to_vertices(npz_path, smplx_model, device, zero_spine23)
        n_frames = vertices.shape[0]
        if max_frames is not None:
            n_frames = min(n_frames, max_frames)

        faces = smplx_model.faces
        for i in range(n_frames):
            obj_path = os.path.join(role_dir, f"{i:04d}.obj")
            write_obj(obj_path, vertices[i], faces)

        print(f"    Wrote {n_frames} OBJ files to {role_dir}")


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
    print("Stage 1: NPZ → OBJ conversion")
    print("=" * 60)

    if args.format == "convofusion":
        pairs = discover_convofusion_pairs(npz_dir, pair_filter=args.pair)
    else:
        pairs = discover_npz_pairs(npz_dir, pair_filter=args.pair)
    if not pairs:
        print(f"Error: no NPZ pairs found in {npz_dir} (format={args.format})")
        sys.exit(1)

    print(f"Found {len(pairs)} pair(s): {[p[0] for p in pairs]}")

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

    zero_spine23 = True
    print("Zeroing spine2 + spine3")

    for pair_name, speaker_npz, listener_npz in pairs:
        print(f"\nPair: {pair_name}")
        convert_npz_pair(pair_name, speaker_npz, listener_npz, obj_dir, smplx_model, device,
                         args.max_frames, zero_spine23=zero_spine23)

    # --- Stage 2: Blender rendering ---
    print("\n" + "=" * 60)
    print("Stage 2: Blender rendering")
    print("=" * 60)

    render_script = os.path.join(script_dir, "render_dyadic.py")
    cmd = [
        blender_path, "--background", "--python", render_script, "--",
        "--blend", blend_path,
        "--data_dir", obj_dir,
        "--output_dir", output_dir,
        "--gpu", str(args.gpu),
        "--fps", str(args.fps),
    ]

    if args.pair:
        cmd += ["--pair", args.pair]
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

    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
