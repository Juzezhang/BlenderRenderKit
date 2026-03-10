# BlenderRenderKit

Batch render paired speaker/listener human body meshes into high-quality images and videos using Blender's CYCLES renderer. Designed for dyadic motion research — visualizing two-person interactions from SMPLX motion data or pre-exported OBJ sequences.

<p align="center">
  <img src="docs/example_dyadic_1.png" width="45%" />
  <img src="docs/example_dyadic_2.png" width="45%" />
</p>
<p align="center">
  <img src="docs/example_dyadic_3.png" width="60%" />
</p>
<p align="center"><em>Example renders — dyadic speaker/listener interactions rendered with Blender CYCLES</em></p>

## Features

- **Two-stage pipeline**: NPZ (SMPLX params) → OBJ meshes → Blender rendered frames/video
- **OBJ-only mode**: directly render pre-exported OBJ speaker/listener pairs
- **Multiple data formats**: supports DyadicMotion (`*_speaker.npz / *_listener.npz`) and Convofusion (`0/1` subdirectory layout)
- **GPU-accelerated**: CUDA-based CYCLES rendering
- **Template-driven**: reuses `.blend` scene templates for camera, lighting, materials, and floor
- **Batch processing**: auto-discovers and renders all speaker/listener pairs
- **Video compilation**: optional MP4 output via ffmpeg

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **Blender 3.3.6** (Linux x64)
- **Python 3.8+** with `torch`, `smplx`, `numpy` (for NPZ pipeline)
- **ffmpeg** (for `--video` flag)
- **SMPLX model files** (for NPZ pipeline)

## Installation

```bash
# 1. Clone this repository
git clone git@github.com:Juzezhang/BlenderRenderKit.git
cd BlenderRenderKit

# 2. Download Blender 3.3.6
wget https://download.blender.org/release/Blender3.3/blender-3.3.6-linux-x64.tar.xz
tar xf blender-3.3.6-linux-x64.tar.xz
rm blender-3.3.6-linux-x64.tar.xz

# 3. Make render.sh executable
chmod +x render.sh

# 4. Verify
./blender-3.3.6-linux-x64/blender --version
```

## Quick Start

### Option 1: Render from OBJ files

```bash
# Render all pairs with video output
./render.sh \
    --blend data/your_template.blend \
    --data_dir data/dyadic_output_obj \
    --output_dir output \
    --video --fps 30

# Render a specific pair
./render.sh \
    --blend data/your_template.blend \
    --data_dir data/dyadic_output_obj \
    --pair V01_S0338_I00001105_seg002 \
    --output_dir output
```

### Option 2: Full NPZ-to-render pipeline

```bash
# DyadicMotion format
python render_npz.py \
    --npz_dir data/DyadicMotion/improvised/test/ \
    --blend data/your_template.blend \
    --output_dir output_npz \
    --video

# Convofusion format
python render_npz.py --format convofusion \
    --npz_dir data/convofusion/ \
    --blend data/your_template.blend \
    --output_dir output_convofusion \
    --video
```

## Command-Line Arguments

### `render_dyadic.py` (OBJ rendering via Blender)

| Argument | Required | Default | Description |
|---|---|---|---|
| `--blend` | Yes | — | Path to `.blend` template file |
| `--data_dir` | Yes | — | Directory with `*_speaker/` and `*_listener/` OBJ subdirs |
| `--output_dir` | No | `./output` | Output directory |
| `--pair` | No | all | Specific pair name to render |
| `--res` | No | from .blend | Override resolution as `WxH` (e.g. `1920x1080`) |
| `--samples` | No | from .blend | Override CYCLES render samples |
| `--fps` | No | `30` | Video frame rate |
| `--video` | No | off | Compile frames into MP4 |
| `--gpu` | No | `0` | GPU device ID |
| `--skip_existing` | No | off | Skip already-rendered frames |
| `--max_frames` | No | all | Limit frames per pair (for testing) |

### `render_npz.py` (full NPZ pipeline)

Includes all the above, plus:

| Argument | Default | Description |
|---|---|---|
| `--format` | `dyadic` | Data format: `dyadic` or `convofusion` |
| `--npz_dir` | — | Directory with NPZ motion data |
| `--obj_dir` | `output_dir/obj_tmp` | Intermediate OBJ output directory |
| `--smplx_path` | (see code) | Path to SMPLX model files |
| `--blender` | `./blender-3.3.6-linux-x64/blender` | Path to Blender binary |

## Data Formats

### OBJ input (for `render_dyadic.py`)

```
data_dir/
  {pair_name}_speaker/
    0000.obj, 0001.obj, ...
  {pair_name}_listener/
    0000.obj, 0001.obj, ...
```

### DyadicMotion NPZ (for `render_npz.py --format dyadic`)

```
npz_dir/
  {pair_name}_speaker.npz
  {pair_name}_listener.npz
```

### Convofusion NPZ (for `render_npz.py --format convofusion`)

```
npz_dir/
  {seq_name}/
    0/pred_smplx.npz   (speaker)
    1/pred_smplx.npz   (listener)
```

## Sample Data

The `examples/` directory contains sample inputs so you can try the pipeline immediately:

```
examples/
  blend/                                        # Blender scene template (camera, lights, floor only)
    scene_template.blend
  npz/                                          # NPZ sample (DyadicMotion format)
    V00_S2017_I00001160_seg012_speaker.npz
    V00_S2017_I00001160_seg012_listener.npz
  obj/                                          # OBJ sample (5 frames)
    sample_speaker/
      0000.obj ~ 0004.obj
    sample_listener/
      0000.obj ~ 0004.obj
```

**Try with OBJ sample:**
```bash
./render.sh \
    --blend examples/blend/scene_template.blend \
    --data_dir examples/obj \
    --output_dir output_sample \
    --max_frames 5
```

**Try with NPZ sample** (requires SMPLX model files):
```bash
python render_npz.py \
    --npz_dir examples/npz \
    --blend examples/blend/scene_template.blend \
    --output_dir output_sample_npz \
    --smplx_path /path/to/smplx_models
```

## Scene Template

The `.blend` template should contain:

- **Camera** — positioned for the desired view angle
- **Lights** — any lighting setup
- **Floor planes** — named `Plane` and `Plane.001`
- **Two SMPL body meshes** — used as material donors (their materials are extracted and applied to imported OBJs)

## Output

```
output_dir/
  {pair_name}/
    frame_0000.png
    frame_0001.png
    ...
    {pair_name}.mp4    (if --video)
```

## License

This project is for research use.
