# BlenderRenderKit

Batch render paired speaker/listener OBJ meshes into images and video using a Blender scene template.

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **ffmpeg** (for `--video` flag)

## Installation

```bash
# 1. Clone or copy this project
cd /data/code/blender_render

# 2. Download and install Blender 3.3.6
wget https://download.blender.org/release/Blender3.3/blender-3.3.6-linux-x64.tar.xz
tar xf blender-3.3.6-linux-x64.tar.xz
rm blender-3.3.6-linux-x64.tar.xz

# 3. Make render.sh executable
chmod +x render.sh

# 4. Verify Blender works
./blender-3.3.6-linux-x64/blender --version

# 5. Verify ffmpeg is available (needed for --video)
ffmpeg -version
```

## Quick Start

```bash
# Render a single pair
./render.sh \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --pair V01_S0338_I00001105_seg002 \
    --output_dir output

# Render all pairs with video output
./render.sh \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --output_dir output \
    --video --fps 30
```

Or call Blender directly:

```bash
./blender-3.3.6-linux-x64/blender --background --python render_dyadic.py -- \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --output_dir output
```

## Command-Line Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--blend` | Yes | — | Path to `.blend` template file |
| `--data_dir` | Yes | — | Directory containing speaker/listener OBJ subdirectories |
| `--output_dir` | No | `./output` | Output directory for rendered frames and video |
| `--pair` | No | all | Specific pair name to render |
| `--res` | No | from .blend | Override resolution as `WxH` (e.g. `1280x1024`) |
| `--samples` | No | from .blend | Override CYCLES render samples |
| `--fps` | No | `30` | Video frame rate |
| `--video` | No | off | Compile rendered frames into MP4 |
| `--gpu` | No | `0` | GPU device ID |
| `--skip_existing` | No | off | Skip frames that already have a rendered PNG |
| `--max_frames` | No | all | Max frames to render per pair (for testing) |

## Data Format

Input OBJ files must be organized as:

```
data_dir/
  {pair_name}_speaker/
    0000.obj
    0001.obj
    ...
  {pair_name}_listener/
    0000.obj
    0001.obj
    ...
```

- Each subdirectory pair is identified by matching `*_speaker/` and `*_listener/` suffixes
- OBJ files are numbered per frame (`0000.obj`, `0001.obj`, ...)
- Only frames present in **both** speaker and listener directories are rendered (set intersection)

## Scene Setup

The `.blend` template must contain:

- **Camera** — positioned and configured for the desired view
- **Lights** — any lighting setup (sun, area, point, etc.)
- **Floor planes** — named `Plane` and `Plane.001` (these are preserved during rendering)
- **Two SMPL body meshes** — used as material donors; their materials are extracted and applied to imported OBJs, then the template bodies are deleted

The script reuses everything from the `.blend` (camera position, lighting, resolution, render settings) unless overridden via CLI arguments.

## Output

```
output/
  {pair_name}/
    frame_0000.png
    frame_0001.png
    ...
    {pair_name}.mp4    (if --video)
```

## Examples

```bash
# Render one pair, low sample count for preview
./render.sh \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --pair V01_S0338_I00001105_seg002 \
    --samples 16 \
    --output_dir output_preview

# Render all pairs at custom resolution with video
./render.sh \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --res 1920x1080 \
    --video --fps 30 \
    --output_dir output

# Resume a partially completed render
./render.sh \
    --blend data/V00_S2017_I00001161_seg004.blend \
    --data_dir data/dyadic_output_0304_obj \
    --skip_existing \
    --output_dir output
```
